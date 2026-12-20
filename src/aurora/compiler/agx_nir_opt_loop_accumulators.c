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
 * the phis have different back edges and the updates have different phi inputs.
 *
 * Within one loop, equal initial values and identical updates on the same
 * paths give equal values at the next iteration, including skipped updates
 * (whether represented via an if-join phi or a flattened bcsel). Represent
 * the accumulator operand canonically to compare the two recurrences.
 */
enum accumulator_operand_kind {
   ACC_OP_NONE = 0,
   ACC_OP_PHI,
   ACC_OP_CONST,
   ACC_OP_SSA,
};

struct accumulator_operand {
   nir_def *def;
   uint64_t const_val;
   uint8_t kind;
   uint8_t comp;
   uint8_t bit_size;
   uint8_t pad[5];
};

struct accumulator_key {
   struct accumulator_operand initial;
   struct accumulator_operand select_cond;
   struct accumulator_operand src[3];
   nir_block *join;
   nir_block *skip;
   nir_op op;
   uint32_t fp_math_ctrl;
   uint8_t bit_size;
   uint8_t select_mode;
   uint8_t no_signed_wrap;
   uint8_t no_unsigned_wrap;
   uint8_t pad[4];
};

DERIVE_HASH_TABLE(accumulator_key)

static bool
accumulator_op_supported(nir_op op)
{
   switch (op) {
   case nir_op_fadd:
   case nir_op_fsub:
   case nir_op_fmul:
   case nir_op_ffma:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_fmin_agx:
   case nir_op_fmax_agx:
   case nir_op_iadd:
   case nir_op_iadd3:
   case nir_op_isub:
   case nir_op_imul:
   case nir_op_imin:
   case nir_op_imax:
   case nir_op_umin:
   case nir_op_umax:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr:
   case nir_op_uadd_sat:
   case nir_op_iadd_sat:
   case nir_op_usub_sat:
   case nir_op_isub_sat:
      return true;
   default:
      return false;
   }
}

static void
encode_operand(struct accumulator_operand *out, nir_scalar s,
               nir_phi_instr *phi)
{
   out->bit_size = s.def->bit_size;

   if (phi && s.def == &phi->def) {
      out->kind = ACC_OP_PHI;
   } else if (nir_scalar_is_const(s)) {
      out->kind = ACC_OP_CONST;
      out->const_val = nir_scalar_as_uint(s);
   } else {
      out->kind = ACC_OP_SSA;
      out->def = s.def;
      out->comp = s.comp;
   }
}

static int
compare_operand(const struct accumulator_operand *a,
                const struct accumulator_operand *b)
{
   if (a->kind != b->kind)
      return (int)a->kind - (int)b->kind;
   if (a->bit_size != b->bit_size)
      return (int)a->bit_size - (int)b->bit_size;
   if (a->comp != b->comp)
      return (int)a->comp - (int)b->comp;
   if (a->const_val != b->const_val)
      return a->const_val < b->const_val ? -1 : 1;
   if (a->def != b->def)
      return (uintptr_t)a->def < (uintptr_t)b->def ? -1 : 1;
   return 0;
}

static void
sort_operands(struct accumulator_operand *a, struct accumulator_operand *b)
{
   if (compare_operand(b, a) < 0) {
      struct accumulator_operand tmp = *a;
      *a = *b;
      *b = tmp;
   }
}

static bool
match_accumulator(nir_phi_instr *phi, nir_block *preheader,
                  struct accumulator_key *key)
{
   if (phi->def.num_components != 1)
      return false;

   nir_def *init = NULL;
   nir_def *next = NULL;
   nir_foreach_phi_src(src, phi) {
      if (src->pred == preheader)
         init = src->src.ssa;
      else
         next = src->src.ssa;
   }

   if (!next || !init)
      return false;

   nir_scalar init_s = nir_scalar_resolved(init, 0);
   if (nir_def_is_undef(init_s.def))
      return false;

   encode_operand(&key->initial, init_s, NULL);
   key->bit_size = phi->def.bit_size;

   nir_scalar next_s = nir_scalar_resolved(next, 0);

   /* Optionally, one edge of an if-join carries the accumulator unchanged. */
   if (next_s.def->num_components == 1 && nir_def_is_phi(next_s.def)) {
      nir_phi_instr *join = nir_def_as_phi(next_s.def);
      key->join = join->instr.block;
      if (key->join == phi->instr.block || nir_block_num_preds(key->join) != 2)
         return false;

      nir_def *updated = NULL;
      nir_foreach_phi_src(src, join) {
         nir_scalar s = nir_scalar_resolved(src->src.ssa, 0);
         if (s.def == &phi->def)
            key->skip = src->pred;
         else
            updated = src->src.ssa;
      }

      if (!key->skip || !updated)
         return false;

      next_s = nir_scalar_resolved(updated, 0);
   }

   /* Optionally, a flattened bcsel carries the accumulator unchanged on one
    * arm: bcsel(cond, updated, phi) or bcsel(cond, phi, updated).
    */
   if (nir_scalar_is_alu(next_s) && nir_scalar_alu_op(next_s) == nir_op_bcsel) {
      nir_scalar s1 = nir_scalar_chase_alu_src(next_s, 1);
      nir_scalar s2 = nir_scalar_chase_alu_src(next_s, 2);

      if (s1.def == &phi->def && s2.def == &phi->def)
         return false;

      if (s2.def == &phi->def || s1.def == &phi->def) {
         bool on_true = (s2.def == &phi->def);
         nir_scalar updated = on_true ? s1 : s2;
         nir_scalar cond = nir_scalar_chase_alu_src(next_s, 0);

         while (cond.def->bit_size == 1 && nir_scalar_is_alu(cond) &&
                nir_scalar_alu_op(cond) == nir_op_inot) {
            cond = nir_scalar_chase_alu_src(cond, 0);
            on_true = !on_true;
         }

         if (nir_def_is_undef(cond.def))
            return false;

         key->select_mode = on_true ? 1 : 2;
         encode_operand(&key->select_cond, cond, phi);
         next_s = updated;
      }
   }

   if (nir_def_is_undef(next_s.def))
      return false;

   if (nir_scalar_is_alu(next_s) &&
       accumulator_op_supported(nir_scalar_alu_op(next_s))) {
      nir_alu_instr *alu = nir_scalar_as_alu(next_s);
      unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
      bool found = false;

      for (unsigned i = 0; i < num_inputs; ++i) {
         nir_scalar src_s = nir_scalar_chase_alu_src(next_s, i);
         if (nir_def_is_undef(src_s.def))
            return false;

         encode_operand(&key->src[i], src_s, phi);
         if (key->src[i].kind == ACC_OP_PHI)
            found = true;
      }

      if (found) {
         key->op = alu->op;
         key->fp_math_ctrl = alu->fp_math_ctrl;
         key->no_signed_wrap = alu->no_signed_wrap;
         key->no_unsigned_wrap = alu->no_unsigned_wrap;

         if (alu->op == nir_op_iadd3) {
            sort_operands(&key->src[0], &key->src[1]);
            sort_operands(&key->src[1], &key->src[2]);
            sort_operands(&key->src[0], &key->src[1]);
         } else if (nir_op_infos[alu->op].algebraic_properties &
                    NIR_OP_IS_2SRC_COMMUTATIVE) {
            sort_operands(&key->src[0], &key->src[1]);
         }

         return true;
      }

      memset(key->src, 0, sizeof(key->src));
   }

   /* Direct conditional latch: phi' = cond ? val : phi (via join or bcsel). */
   if (key->join || key->select_mode) {
      if (next_s.def == &phi->def)
         return false;

      key->op = nir_num_opcodes;
      encode_operand(&key->src[0], next_s, phi);
      return true;
   }

   return false;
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

   nir_foreach_phi_safe(phi, header) {
      struct accumulator_key key;
      memset(&key, 0, sizeof(key));
      if (!match_accumulator(phi, preheader, &key))
         continue;

      if (!seen)
         seen = accumulator_key_table_create(NULL);

      struct hash_entry *entry = _mesa_hash_table_search(seen, &key);
      if (entry) {
         nir_def_rewrite_uses(&phi->def, entry->data);
         nir_instr_remove(&phi->instr);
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
      unsigned iter = 0;
      bool iter_changed;
      do {
         iter_changed = false;
         nir_foreach_loop(loop, impl)
            iter_changed |= merge_accumulators(loop);
         changed |= iter_changed;
      } while (iter_changed && ++iter < 8);

      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }

   return progress;
}
