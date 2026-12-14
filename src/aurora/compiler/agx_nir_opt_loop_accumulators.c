/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/nir/nir.h"
#include "util/hash_table.h"

/*
 * Unrolling a loop over an array of accumulators can leave several identical
 * reductions in the surrounding loop. Ordinary CSE cannot break the cycle:
 * the phis have different back edges and the adds have different phi inputs.
 *
 * Within one loop, equal initial values and identical updates on the same
 * paths give equal values at the next iteration, including skipped updates.
 * Represent the accumulator operand by NULL to compare the two recurrences.
 */
struct accumulator_key {
   nir_def *initial;
   nir_block *join;
   nir_block *skip;
   nir_block *update;
   nir_def *src[3];
   nir_op op;
   unsigned fp_math_ctrl;
   uint8_t swizzle[3];
};

DERIVE_HASH_TABLE(accumulator_key)

static bool
match_accumulator(nir_phi_instr *phi, nir_block *preheader,
                  struct accumulator_key *key)
{
   if (phi->def.num_components != 1)
      return false;

   nir_def *next = NULL;
   nir_foreach_phi_src(src, phi) {
      if (src->pred == preheader)
         key->initial = src->src.ssa;
      else
         next = src->src.ssa;
   }

   if (!next || !key->initial || nir_def_is_undef(key->initial))
      return false;

   /* Optionally, one edge carries the accumulator through unchanged. */
   if (nir_def_is_phi(next)) {
      nir_phi_instr *join = nir_def_as_phi(next);
      key->join = join->instr.block;
      if (key->join == phi->instr.block || nir_block_num_preds(key->join) != 2)
         return false;

      next = NULL;
      nir_foreach_phi_src(src, join) {
         if (src->src.ssa == &phi->def)
            key->skip = src->pred;
         else
            next = src->src.ssa;
      }

      if (!key->skip || !next)
         return false;
   }

   if (!nir_def_is_alu(next))
      return false;

   nir_alu_instr *alu = nir_def_as_alu(next);
   if (alu->op != nir_op_fadd && alu->op != nir_op_ffma)
      return false;

   key->op = alu->op;
   key->update = alu->instr.block;
   key->fp_math_ctrl = alu->fp_math_ctrl;

   bool found = false;
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
      nir_def *src = alu->src[i].src.ssa;
      if (src == &phi->def) {
         if (found || (alu->op == nir_op_ffma && i != 2))
            return false;

         found = true;
      } else {
         key->src[i] = src;
         key->swizzle[i] = alu->src[i].swizzle[0];
      }
   }

   return found;
}

static bool
merge_accumulators(nir_loop *loop)
{
   nir_block *header = nir_loop_first_block(loop);
   if (nir_block_num_preds(header) != 2)
      return false;

   bool progress = false;
   struct hash_table *seen = NULL;
   nir_block *preheader = nir_loop_predecessor_block(loop);

   nir_foreach_phi(phi, header) {
      struct accumulator_key key;
      memset(&key, 0, sizeof(key));
      if (!match_accumulator(phi, preheader, &key))
         continue;

      if (!seen)
         seen = accumulator_key_table_create(NULL);

      struct hash_entry *entry = _mesa_hash_table_search(seen, &key);
      if (entry) {
         nir_def_rewrite_uses(&phi->def, entry->data);
         progress = true;
      } else {
         _mesa_hash_table_insert(seen, ralloc_memdup(seen, &key, sizeof(key)),
                                 &phi->def);
      }
   }

   if (seen)
      _mesa_hash_table_destroy(seen, NULL);

   return progress;
}

bool
agx_nir_opt_loop_accumulators(nir_shader *shader)
{
   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      bool changed = false;
      nir_foreach_loop(loop, impl)
         changed |= merge_accumulators(loop);

      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }

   return progress;
}
