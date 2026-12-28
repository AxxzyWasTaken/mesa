/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Un-flatten wide contiguous runs of scalar bcsels sharing one condition into
 * an if/else diamond whose merge block holds the equivalent scalar phis.
 *
 * When a shader conditionally replaces a large aggregate state (e.g. a wide
 * loop-carried payload) via dozens of contiguous scalar bcsels sharing one
 * predicate, keeping the selects flat forces every old and new scalar field to
 * be simultaneously live in registers at the select block—causing severe
 * register spilling and unconditional stack reload/store cascades even on lanes
 * where the condition is false.
 *
 * Turning the run into an explicit if/else with scalar merge phis lets the
 * register allocator coalesce the unchanged-path phi source with the merge phi
 * (and surrounding loop-header phi webs) into a single stack slot, eliminating
 * unconditional memory traffic on the unchanged path and isolating the
 * conditional update onto the taken arm.
 */

#include "agx_nir.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"

#define AGX_UNFLATTEN_SELECT_MIN_RUN 16u

static bool
is_unflattenable_bcsel(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_bcsel)
      return false;

   if (alu->def.num_components != 1 || alu->def.bit_size < 16)
      return false;

   const nir_def *cond = alu->src[0].src.ssa;
   const nir_def *t_def = alu->src[1].src.ssa;
   const nir_def *f_def = alu->src[2].src.ssa;

   if (cond->bit_size != 1 || cond->num_components != 1 ||
       alu->src[0].swizzle[0] != 0)
      return false;

   if (t_def->num_components != 1 || alu->src[1].swizzle[0] != 0 ||
       t_def->bit_size != alu->def.bit_size)
      return false;

   if (f_def->num_components != 1 || alu->src[2].swizzle[0] != 0 ||
       f_def->bit_size != alu->def.bit_size)
      return false;

   if (t_def == f_def)
      return false;

   return true;
}

static bool
run_defines_def(const struct util_dynarray *run, const nir_def *def,
                const nir_block *block)
{
   if (nir_def_instr(def)->block != block)
      return false;

   util_dynarray_foreach(run, nir_alu_instr *, elem) {
      if (&(*elem)->def == def)
         return true;
   }
   return false;
}

static bool
run_is_profitable(const struct util_dynarray *run, const nir_block *block)
{
   const unsigned len = util_dynarray_num_elements(run, nir_alu_instr *);
   if (len < AGX_UNFLATTEN_SELECT_MIN_RUN)
      return false;

   unsigned external_ops = 0;
   util_dynarray_foreach(run, nir_alu_instr *, elem) {
      const nir_alu_instr *alu = *elem;
      for (unsigned s = 1; s <= 2; ++s) {
         const nir_instr *src_instr = nir_def_instr(alu->src[s].src.ssa);
         if (src_instr->block != block ||
             src_instr->type == nir_instr_type_phi)
            external_ops++;
      }
   }

   return external_ops >= len;
}

static void
unflatten_run(struct util_dynarray *run, nir_def *cond)
{
   const unsigned len = util_dynarray_num_elements(run, nir_alu_instr *);
   nir_alu_instr **alues = util_dynarray_begin(run);

   nir_builder b = nir_builder_at(nir_before_instr(&alues[0]->instr));
   nir_if *nif = nir_push_if(&b, cond);
   nir_pop_if(&b, nif);

   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
   b.cursor = nir_before_block(after);

   for (unsigned i = 0; i < len; ++i) {
      nir_alu_instr *sel = alues[i];
      nir_def *phi =
         nir_if_phi(&b, sel->src[1].src.ssa, sel->src[2].src.ssa);
      nir_def_replace(&sel->def, phi);
   }
}

static bool
unflatten_wide_selects_impl(nir_function_impl *impl)
{
   bool progress = false;
   struct util_dynarray run = UTIL_DYNARRAY_INIT;

   bool iter_progress;
   do {
      iter_progress = false;

      nir_foreach_block(block, impl) {
         util_dynarray_clear(&run);
         nir_def *run_cond = NULL;

         nir_foreach_instr(instr, block) {
            if (is_unflattenable_bcsel(instr)) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               nir_def *cond = alu->src[0].src.ssa;
               bool same_run =
                  run_cond == cond &&
                  !run_defines_def(&run, alu->src[1].src.ssa, block) &&
                  !run_defines_def(&run, alu->src[2].src.ssa, block);

               if (same_run) {
                  util_dynarray_append(&run, alu);
                  continue;
               }

               if (run_cond && run_is_profitable(&run, block)) {
                  unflatten_run(&run, run_cond);
                  iter_progress = true;
                  progress = true;
                  break;
               }

               util_dynarray_clear(&run);
               run_cond = cond;
               util_dynarray_append(&run, alu);
            } else {
               if (run_cond && run_is_profitable(&run, block)) {
                  unflatten_run(&run, run_cond);
                  iter_progress = true;
                  progress = true;
                  break;
               }

               util_dynarray_clear(&run);
               run_cond = NULL;
            }
         }

         if (iter_progress)
            break;

         if (run_cond && run_is_profitable(&run, block)) {
            unflatten_run(&run, run_cond);
            iter_progress = true;
            progress = true;
            break;
         }
      }
   } while (iter_progress);

   util_dynarray_fini(&run);
   return progress;
}

bool
agx_nir_unflatten_wide_selects(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_with_impl(func, impl, shader) {
      if (func->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      if (unflatten_wide_selects_impl(impl)) {
         nir_progress(true, impl, nir_metadata_none);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   return progress;
}
