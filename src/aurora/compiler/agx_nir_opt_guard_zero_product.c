/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

/*
 * Deferred lighting often computes a visibility factor before a large
 * conditional integral. If the only result of the branch is
 *
 *    w = cond ? expensive_weight() : 1
 *    contribution = w * (visibility * scale)
 *
 * a zero visibility makes either weight give the same product under relaxed
 * floating-point rules. Tighten the existing condition. Leave the products
 * and the accumulation in place, including any rounding of the accumulator.
 */
static bool
relaxed_mul(const nir_alu_instr *alu)
{
   return alu && alu->op == nir_op_fmul && alu->def.bit_size == 32 &&
          alu->def.num_components == 1 &&
          !(alu->fp_math_ctrl & (nir_fp_exact | nir_fp_preserve_sz_inf_nan));
}

/* A clamp is a plausible source of exact zeros, also when selected by
 * control flow. Testing a general floating-point input rarely pays off.
 */
static bool
is_clamped(nir_def *def)
{
   nir_alu_instr *alu = nir_def_as_alu_or_null(def);
   return alu && alu->op == nir_op_fsat;
}

static bool
may_clamp_to_zero(nir_def *def)
{
   if (is_clamped(def))
      return true;

   nir_phi_instr *phi = nir_def_as_phi_or_null(def);
   if (phi) {
      nir_foreach_phi_src(src, phi) {
         if (is_clamped(src->src.ssa))
            return true;
      }
   }

   return false;
}

static nir_def *
zero_factor(nir_def *weight, nir_block *pred, nir_block *merge)
{
   /* The scale must be consumed on every path through the merge. It is
    * unsafe to read a value computed only on one path before the branch.
    */
   nir_alu_instr *mul = NULL;
   nir_foreach_use_including_if(use, weight) {
      if (mul || nir_src_is_if(use) ||
          nir_src_use_instr(use)->type != nir_instr_type_alu)
         return NULL;

      mul = nir_instr_as_alu(nir_src_use_instr(use));
   }

   if (!relaxed_mul(mul) || mul->instr.block != merge)
      return NULL;

   nir_def *scale = mul->src[mul->src[0].src.ssa == weight ? 1 : 0].src.ssa;
   nir_alu_instr *inner = nir_def_as_alu_or_null(scale);
   if (!relaxed_mul(inner))
      return NULL;

   for (unsigned i = 0; i < 2; ++i) {
      nir_def *factor = inner->src[i].src.ssa;
      if (factor->num_components == 1 && may_clamp_to_zero(factor) &&
          nir_block_dominates(nir_def_instr(factor)->block, pred))
         return factor;
   }

   return NULL;
}

/* Only allow a pure, finite region. A texture with implicit gradients
 * requires keeping the original active mask of each contributing quad.
 */
static bool
expensive_weight(nir_if *nif, bool *needs_quad)
{
   unsigned alu = 0;
   nir_foreach_block_in_cf_node(block, &nif->cf_node) {
      if (block->cf_node.parent->type == nir_cf_node_loop)
         return false;

      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_alu:
            alu++;
            break;
         case nir_instr_type_phi:
         case nir_instr_type_load_const:
         case nir_instr_type_undef:
            break;
         case nir_instr_type_tex: {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->op != nir_texop_tex || tex->is_sparse)
               return false;
            *needs_quad = true;
            break;
         }
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_preamble)
               break;
            if (intr->intrinsic != nir_intrinsic_load_constant_agx &&
                intr->intrinsic != nir_intrinsic_load_agx)
               return false;

            unsigned access = nir_intrinsic_access(intr);
            if (access & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC))
               return false;

            /* A constant load is inherently read-only and reorderable. */
            if (intr->intrinsic == nir_intrinsic_load_agx &&
                (!(access & ACCESS_NON_WRITEABLE) ||
                 !(access & ACCESS_CAN_REORDER)))
               return false;
            break;
         }
         default:
            return false;
         }
      }
   }

   /* Amortise the vote and branch dependency over a substantial body. */
   return alu >= 128;
}

static bool
guard_product(nir_block *pred, nir_if *nif)
{
   nir_block *empty = nir_if_first_else_block(nif);
   if (!exec_list_is_singular(&nif->else_list) ||
       !exec_list_is_empty(&empty->instr_list))
      return false;

   nir_block *merge = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
   nir_phi_instr *phi = nir_first_phi_in_block(merge);
   if (!phi || nir_next_phi(phi) || phi->def.num_components != 1 ||
       phi->def.bit_size != 32)
      return false;

   nir_src *fallback = &nir_phi_get_src_from_block(phi, empty)->src;
   if (!nir_src_is_const(*fallback) || nir_src_as_float(*fallback) != 1.0f)
      return false;

   nir_def *factor = zero_factor(&phi->def, pred, merge);
   bool needs_quad = false;
   if (!factor || !expensive_weight(nif, &needs_quad))
      return false;

   nir_builder b = nir_builder_at(nir_before_cf_node(&nif->cf_node));
   /* Test the magnitude bits so a denormal cannot compare equal to zero. */
   nir_def *active = nir_ine_imm(&b, nir_iand_imm(&b, factor, 0x7fffffff), 0);
   if (needs_quad)
      active = nir_ine_imm(&b, nir_quad_ballot_agx(&b, 16, active), 0);

   nir_src_rewrite(&nif->condition, nir_iand(&b, nif->condition.ssa, active));
   return true;
}

bool
agx_nir_opt_guard_zero_product(nir_shader *shader)
{
   if (shader->info.stage != MESA_SHADER_FRAGMENT)
      return false;

   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_dominance);
      bool changed = false;
      nir_foreach_block(block, impl) {
         nir_if *nif = nir_block_get_following_if(block);
         if (nif)
            changed |= guard_product(block, nif);
      }

      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }
   return progress;
}
