/*
 * Copyright 2026 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "nir.h"
#include "nir_range_analysis.h"
#include "util/format/u_format.h"
#include "util/u_dynarray.h"

/* Applications like DXVK spam float control restriction flags on all ALU instructions.
 * Remove signed zero, Inf, NaN preserve flags if we can prove that no inputs/outputs
 * are zero/inf/NaN using range analysis.
 * For signed zero, we can go a step further by back propagating when signed zero are not
 * needed, which is a quite common. For example, any float comparison, cosinus, exp2, log2,
 * or addition with non zero value does not care about the sign of the inputs. Neither
 * do texture coordinates.
 * Drivers can also set no_signed_zero for fragment output stores based on state, blending,
 * fixed point or R11G11B10 formats do not care about the sign of zero.
 *
 * Future work:
 * For pre raster stages, position doesn't care, and we could back propagate information from
 * the FS for varyings, and interpolated varyings do not care anyway.
 */

enum {
   FP_CTRL_VISITED = BITFIELD_BIT(0),
   FP_CTRL_PRESERVE_SZ = BITFIELD_BIT(1),
};

struct opt_fp_ctrl_state {
   nir_fp_analysis_state fp_class_state;
   struct util_dynarray worklist;
};

static bool
src_mark_preserve_sz(nir_src *src, void *vstate)
{
   struct opt_fp_ctrl_state *state = vstate;
   nir_instr *def_instr = nir_def_instr(src->ssa);
   if (!(def_instr->pass_flags & FP_CTRL_PRESERVE_SZ)) {
      def_instr->pass_flags |= FP_CTRL_PRESERVE_SZ;
      if (def_instr->pass_flags & FP_CTRL_VISITED)
         util_dynarray_append(&state->worklist, def_instr);
   }
   return true;
}

static bool
format_ignores_signed_zero(enum pipe_format format)
{
   if (format == PIPE_FORMAT_NONE)
      return false;

   /* Unsigned float formats have no sign bit. */
   if (format == PIPE_FORMAT_R11G11B10_FLOAT ||
       format == PIPE_FORMAT_R9G9B9E5_FLOAT)
      return true;

   const struct util_format_description *desc = util_format_description(format);
   if (desc->layout != UTIL_FORMAT_LAYOUT_PLAIN)
      return false;

   for (unsigned i = 0; i < desc->nr_channels; i++) {
      if (desc->channel[i].type == UTIL_FORMAT_TYPE_VOID)
         continue;
      if (desc->channel[i].pure_integer ||
          desc->channel[i].type == UTIL_FORMAT_TYPE_FLOAT)
         return false;
   }

   return true;
}

static bool
can_prop_nsz(nir_alu_instr *alu)
{
   /* Only divide cares about the sign of zero even when the sign of zero
    * of the output doesn't matter.
    */
   switch (alu->op) {
   case nir_op_fdiv:
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fcopysign_pco:
      return false;
   default:
      return true;
   }
}

static bool
alu_can_drop_sz(nir_alu_instr *alu, struct opt_fp_ctrl_state *state,
                bool dest_is_float)
{
   if (!(alu->fp_math_ctrl & nir_fp_preserve_signed_zero))
      return true;

   switch (alu->op) {
   case nir_op_fisfinite:
   case nir_op_fisfinite32:
   case nir_op_fisnormal:
      return true;
   default:
      break;
   }

   if (dest_is_float && !(alu->instr.pass_flags & FP_CTRL_PRESERVE_SZ)) {
      if (can_prop_nsz(alu))
         return true;

      const fp_class_mask zero_or_sub =
         FP_CLASS_ANY_ZERO | FP_CLASS_LT_ZERO_GT_NEG_ONE |
         FP_CLASS_GT_ZERO_LT_POS_ONE;
      if ((alu->op == nir_op_frcp || alu->op == nir_op_frsq) &&
          !(nir_analyze_fp_class(&state->fp_class_state, alu->src[0].src.ssa) &
            zero_or_sub))
         return true;

      if (alu->op == nir_op_fdiv &&
          !(nir_analyze_fp_class(&state->fp_class_state, alu->src[1].src.ssa) &
            zero_or_sub))
         return true;
   }

   const nir_op_info *op_info = &nir_op_infos[(int)alu->op];
   fp_class_mask class_mask = 0;

   if (dest_is_float) {
      class_mask |= nir_analyze_fp_class(&state->fp_class_state, &alu->def);
      if (can_prop_nsz(alu) && !(class_mask & FP_CLASS_ANY_ZERO))
         return true;
   }

   for (unsigned i = 0; i < op_info->num_inputs; i++) {
      if (nir_alu_type_get_base_type(op_info->input_types[i]) == nir_type_float)
         class_mask |= nir_analyze_fp_class(&state->fp_class_state, alu->src[i].src.ssa);
   }

   return class_mask && !(class_mask & FP_CLASS_ANY_ZERO);
}

static void
prop_alu_sz(nir_alu_instr *alu, struct opt_fp_ctrl_state *state, bool initial)
{
   if (alu->op == nir_op_bcsel) {
      if (initial)
         src_mark_preserve_sz(&alu->src[0].src, state);

      if (alu->instr.pass_flags & FP_CTRL_PRESERVE_SZ) {
         src_mark_preserve_sz(&alu->src[1].src, state);
         src_mark_preserve_sz(&alu->src[2].src, state);
      }
      return;
   } else if (nir_op_is_vec_or_mov(alu->op)) {
      if (alu->instr.pass_flags & FP_CTRL_PRESERVE_SZ)
         nir_foreach_src(&alu->instr, src_mark_preserve_sz, state);
      return;
   } else if (alu->op == nir_op_fneg || alu->op == nir_op_fmin_agx ||
              alu->op == nir_op_fmax_agx) {
      if (alu->instr.pass_flags & FP_CTRL_PRESERVE_SZ)
         nir_foreach_src(&alu->instr, src_mark_preserve_sz, state);
      return;
   }

   /* Even when fdiv/frcp/frsq/fcopysign_pco itself does not carry
    * nir_fp_preserve_signed_zero, a zero divisor's sign flips +-inf (which is
    * observable without signed zero) and copysign observes the sign bit. */
   if (initial) {
      const fp_class_mask zero_or_sub =
         FP_CLASS_ANY_ZERO | FP_CLASS_LT_ZERO_GT_NEG_ONE |
         FP_CLASS_GT_ZERO_LT_POS_ONE;
      if ((alu->op == nir_op_frcp || alu->op == nir_op_frsq) &&
          (nir_analyze_fp_class(&state->fp_class_state, alu->src[0].src.ssa) &
           zero_or_sub))
         src_mark_preserve_sz(&alu->src[0].src, state);
      else if (alu->op == nir_op_fdiv &&
               (nir_analyze_fp_class(&state->fp_class_state, alu->src[1].src.ssa) &
                zero_or_sub))
         src_mark_preserve_sz(&alu->src[1].src, state);
      else if (alu->op == nir_op_fcopysign_pco)
         src_mark_preserve_sz(&alu->src[1].src, state);
   }

   const nir_op_info *op_info = &nir_op_infos[(int)alu->op];
   bool dest_is_float = nir_alu_type_get_base_type(op_info->output_type) == nir_type_float;

   if (!alu_can_drop_sz(alu, state, dest_is_float)) {
      /* Some alu never cares about the input sign of zero. */
      switch (alu->op) {
      case nir_op_fabs:
      case nir_op_fsat:
      case nir_op_fexp2:
      case nir_op_flog2:
      case nir_op_fcos:
      case nir_op_fcos_normalized_2_pi:
      case nir_op_fmulz:
      case nir_op_ffract:
         break;
      case nir_op_fdiv:
         /* When consumers don't observe the output's zero sign, only the
          * divisor's zero sign can affect the result (+/-inf). */
         if (alu->instr.pass_flags & FP_CTRL_PRESERVE_SZ)
            src_mark_preserve_sz(&alu->src[0].src, state);
         src_mark_preserve_sz(&alu->src[1].src, state);
         break;
      case nir_op_fmin: {
         bool had_neg_zero = false;
         for (unsigned i = 0; i < 2; i++) {
            fp_class_mask fp_class = nir_analyze_fp_class(&state->fp_class_state, alu->src[i].src.ssa);

            if (fp_class & (FP_CLASS_NAN | FP_CLASS_ANY_POS | FP_CLASS_POS_ZERO)) {
               src_mark_preserve_sz(&alu->src[!i].src, state);
            } else if (fp_class & FP_CLASS_NEG_ZERO) {
               /* If both operands can be -0.0, at least one needs to be preserved. */
               if (had_neg_zero)
                  src_mark_preserve_sz(&alu->src[!i].src, state);
               had_neg_zero = true;
            }
         }
         break;
      }

      case nir_op_fmax: {
         bool had_pos_zero = false;
         for (unsigned i = 0; i < 2; i++) {
            fp_class_mask fp_class = nir_analyze_fp_class(&state->fp_class_state, alu->src[i].src.ssa);

            if (fp_class & (FP_CLASS_NAN | FP_CLASS_ANY_NEG | FP_CLASS_NEG_ZERO)) {
               src_mark_preserve_sz(&alu->src[!i].src, state);
            } else if (fp_class & FP_CLASS_POS_ZERO) {
               /* If both operands can be +0.0, at least one needs to be preserved. */
               if (had_pos_zero)
                  src_mark_preserve_sz(&alu->src[!i].src, state);
               had_pos_zero = true;
            }
         }
         break;
      }
      case nir_op_fsub:
      case nir_op_fadd: {
         bool had_pos_zero = false;
         for (unsigned i = 0; i < 2; i++) {
            fp_class_mask fp_class = nir_analyze_fp_class(&state->fp_class_state, alu->src[i].src.ssa);

            bool negate = i == 1 && alu->op == nir_op_fsub;

            if (fp_class & (negate ? FP_CLASS_POS_ZERO : FP_CLASS_NEG_ZERO)) {
               src_mark_preserve_sz(&alu->src[!i].src, state);
            } else if (fp_class & (negate ? FP_CLASS_NEG_ZERO : FP_CLASS_POS_ZERO)) {
               /* If both operands can be +0.0, at least one needs to be preserved. */
               if (had_pos_zero)
                  src_mark_preserve_sz(&alu->src[!i].src, state);
               had_pos_zero = true;
            }
         }
         break;
      }

      case nir_op_ffmaz:
      case nir_op_fmadz:
         src_mark_preserve_sz(&alu->src[2].src, state);
         break;
      case nir_op_ffma:
      case nir_op_ffma_weak:
      case nir_op_fmad:
         if ((nir_analyze_fp_class(&state->fp_class_state, alu->src[2].src.ssa) & FP_CLASS_NEG_ZERO) &&
             !nir_alu_srcs_equal(alu, alu, 0, 1)) {
            src_mark_preserve_sz(&alu->src[0].src, state);
            src_mark_preserve_sz(&alu->src[1].src, state);
         }
         src_mark_preserve_sz(&alu->src[2].src, state);
         break;
      case nir_op_fmul:
         if (nir_alu_srcs_equal(alu, alu, 0, 1))
            break;
         FALLTHROUGH;
      default:
         for (unsigned i = 0; i < op_info->num_inputs; i++)
            src_mark_preserve_sz(&alu->src[i].src, state);
         break;
      }
   } else if (initial) {
      /* Only preserve signed zeros for non float operands. */
      for (unsigned i = 0; i < op_info->num_inputs; i++) {
         if (nir_alu_type_get_base_type(op_info->input_types[i]) != nir_type_float)
            src_mark_preserve_sz(&alu->src[i].src, state);
      }
   }
}

static bool
apply_alu_fp_math_ctrl(nir_alu_instr *alu, struct opt_fp_ctrl_state *state)
{
   if (!(alu->fp_math_ctrl & nir_fp_preserve_sz_inf_nan))
      return false;

   const nir_op_info *op_info = &nir_op_infos[(int)alu->op];
   unsigned old_fp_math_ctrl = alu->fp_math_ctrl;
   bool dest_is_float = nir_alu_type_get_base_type(op_info->output_type) == nir_type_float;

   if (alu_can_drop_sz(alu, state, dest_is_float))
      alu->fp_math_ctrl &= ~nir_fp_preserve_signed_zero;

   if (alu->fp_math_ctrl & nir_fp_preserve_sz_inf_nan) {
      fp_class_mask class_mask = 0;

      if (dest_is_float)
         class_mask |= nir_analyze_fp_class(&state->fp_class_state, &alu->def);

      for (unsigned i = 0; i < op_info->num_inputs; i++) {
         if (nir_alu_type_get_base_type(op_info->input_types[i]) == nir_type_float)
            class_mask |= nir_analyze_fp_class(&state->fp_class_state, alu->src[i].src.ssa);
      }

      /* If class_mask is 0, the opcode has no float operands/definition,
       * So it must be a special opcode, or operate on bfloats. Ignore these.
       */
      if (class_mask) {
         /* If none of the float operands or the definition can be zero/Inf/NaN,
          * remove the matching fp_math_ctrl flag.
          */
         if (!(class_mask & FP_CLASS_ANY_ZERO))
            alu->fp_math_ctrl &= ~nir_fp_preserve_signed_zero;
         if (!(class_mask & FP_CLASS_ANY_INF))
            alu->fp_math_ctrl &= ~nir_fp_preserve_inf;
         if (!(class_mask & FP_CLASS_NAN))
            alu->fp_math_ctrl &= ~nir_fp_preserve_nan;
      }
   }

   return alu->fp_math_ctrl != old_fp_math_ctrl;
}

static void
prop_tex_fp_math_ctrl(nir_tex_instr *tex, struct opt_fp_ctrl_state *state)
{
   for (unsigned i = 0; i < tex->num_srcs; i++) {
      /* Floating point tex sources don't care about sign of zero. */
      if (nir_tex_instr_src_type(tex, i) != nir_type_float)
         src_mark_preserve_sz(&tex->src[i].src, state);
   }
}

static void
prop_intrin_sz(nir_intrinsic_instr *intrin, struct opt_fp_ctrl_state *state,
               bool initial)
{
   switch (intrin->intrinsic) {
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_coarse:
   case nir_intrinsic_ddy_fine:
      if ((nir_intrinsic_fp_math_ctrl(intrin) & nir_fp_preserve_signed_zero) &&
          (intrin->instr.pass_flags & FP_CTRL_PRESERVE_SZ))
         src_mark_preserve_sz(&intrin->src[0], state);
      return;

   case nir_intrinsic_quad_swap_horizontal:
   case nir_intrinsic_quad_swap_vertical:
   case nir_intrinsic_quad_swap_diagonal:
   case nir_intrinsic_quad_broadcast:
   case nir_intrinsic_shuffle:
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_rotate:
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_read_first_invocation: {
      if (intrin->instr.pass_flags & FP_CTRL_PRESERVE_SZ)
         src_mark_preserve_sz(&intrin->src[0], state);
      if (initial) {
         const nir_intrinsic_info *info = &nir_intrinsic_infos[(int)intrin->intrinsic];
         for (unsigned i = 1; i < info->num_srcs; i++)
            src_mark_preserve_sz(&intrin->src[i], state);
      }
      return;
   }

   case nir_intrinsic_vote_feq:
      return;

   case nir_intrinsic_image_store:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_bindless_image_store: {
      if (!initial)
         return;
      const nir_intrinsic_info *info = &nir_intrinsic_infos[(int)intrin->intrinsic];
      bool data_nsz =
         nir_alu_type_get_base_type(nir_intrinsic_src_type(intrin)) == nir_type_float &&
         format_ignores_signed_zero(nir_intrinsic_format(intrin));
      for (unsigned i = 0; i < info->num_srcs; i++) {
         if (i == 3 && data_nsz)
            continue;
         src_mark_preserve_sz(&intrin->src[i], state);
      }
      return;
   }

   default:
      break;
   }

   if (!initial)
      return;

   if (!nir_intrinsic_has_io_semantics(intrin)) {
      nir_foreach_src(&intrin->instr, src_mark_preserve_sz, state);
      return;
   }

   nir_io_semantics sem = nir_intrinsic_io_semantics(intrin);
   const nir_intrinsic_info *info = &nir_intrinsic_infos[(int)intrin->intrinsic];

   if (info->has_dest) {
      nir_foreach_src(&intrin->instr, src_mark_preserve_sz, state);
   } else {
      /* For stores, propagate the signed zero information for the data source. */
      for (unsigned i = sem.no_signed_zero; i < info->num_srcs; i++)
         src_mark_preserve_sz(&intrin->src[i], state);
   }
}

static bool
apply_intrin_fp_math_ctrl(nir_intrinsic_instr *intrin)
{
   switch (intrin->intrinsic) {
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_coarse:
   case nir_intrinsic_ddy_fine: {
      unsigned fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intrin);
      if ((fp_math_ctrl & nir_fp_preserve_signed_zero) == 0 ||
          (intrin->instr.pass_flags & FP_CTRL_PRESERVE_SZ))
         return false;

      fp_math_ctrl &= ~nir_fp_preserve_signed_zero;
      nir_intrinsic_set_fp_math_ctrl(intrin, fp_math_ctrl);
      return true;
   }
   default:
      break;
   }

   if (!nir_intrinsic_has_io_semantics(intrin))
      return false;

   const nir_intrinsic_info *info = &nir_intrinsic_infos[(int)intrin->intrinsic];
   if (!info->has_dest)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intrin);
   if (!(intrin->instr.pass_flags & FP_CTRL_PRESERVE_SZ) && !sem.no_signed_zero) {
      sem.no_signed_zero = 1;
      nir_intrinsic_set_io_semantics(intrin, sem);
      return true;
   }

   return false;
}

static void
prop_instr_sz(nir_instr *instr, struct opt_fp_ctrl_state *state, bool initial)
{
   switch (instr->type) {
   case nir_instr_type_alu:
      prop_alu_sz(nir_instr_as_alu(instr), state, initial);
      break;
   case nir_instr_type_tex:
      if (initial)
         prop_tex_fp_math_ctrl(nir_instr_as_tex(instr), state);
      break;
   case nir_instr_type_intrinsic:
      prop_intrin_sz(nir_instr_as_intrinsic(instr), state, initial);
      break;
   case nir_instr_type_phi:
      if (instr->pass_flags & FP_CTRL_PRESERVE_SZ)
         nir_foreach_src(instr, src_mark_preserve_sz, state);
      break;
   default:
      if (initial)
         nir_foreach_src(instr, src_mark_preserve_sz, state);
      break;
   }
}

static bool
opt_fp_math_ctrl_impl(nir_function_impl *impl)
{
   bool any_work = false;
   nir_foreach_block_reverse(block, impl) {
      nir_foreach_instr_reverse(instr, block) {
         instr->pass_flags = 0;
         if (!any_work) {
            if (instr->type == nir_instr_type_alu) {
               if (nir_instr_as_alu(instr)->fp_math_ctrl &
                   nir_fp_preserve_sz_inf_nan)
                  any_work = true;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
               switch (intrin->intrinsic) {
               case nir_intrinsic_ddx:
               case nir_intrinsic_ddx_coarse:
               case nir_intrinsic_ddx_fine:
               case nir_intrinsic_ddy:
               case nir_intrinsic_ddy_coarse:
               case nir_intrinsic_ddy_fine:
                  if (nir_intrinsic_fp_math_ctrl(intrin) &
                      nir_fp_preserve_signed_zero)
                     any_work = true;
                  break;
               default:
                  if (nir_intrinsic_has_io_semantics(intrin) &&
                      nir_intrinsic_infos[(int)intrin->intrinsic].has_dest &&
                      !nir_intrinsic_io_semantics(intrin).no_signed_zero)
                     any_work = true;
                  break;
               }
            }
         }
      }
   }

   if (!any_work)
      return nir_no_progress(impl);

   struct opt_fp_ctrl_state state = {0};
   state.fp_class_state = nir_create_fp_analysis_state(impl);
   state.worklist = UTIL_DYNARRAY_INIT;

   /* Phase 1: compute the exact least fixpoint of FP_CTRL_PRESERVE_SZ via a
    * reverse walk plus a linear-time worklist for loop back-edges.
    */
   nir_foreach_block_reverse(block, impl) {
      nir_foreach_instr_reverse(instr, block) {
         prop_instr_sz(instr, &state, true);
         instr->pass_flags |= FP_CTRL_VISITED;
      }
   }

   while (util_dynarray_num_elements(&state.worklist, nir_instr *)) {
      nir_instr *instr = util_dynarray_pop(&state.worklist, nir_instr *);
      prop_instr_sz(instr, &state, false);
   }

   /* Phase 2: apply fp_math_ctrl and io_semantics.no_signed_zero updates now
    * that FP_CTRL_PRESERVE_SZ has converged across all loops.
    */
   bool progress = false;
   nir_foreach_block_reverse(block, impl) {
      nir_foreach_instr_reverse(instr, block) {
         if (instr->type == nir_instr_type_alu)
            progress |= apply_alu_fp_math_ctrl(nir_instr_as_alu(instr), &state);
         else if (instr->type == nir_instr_type_intrinsic)
            progress |= apply_intrin_fp_math_ctrl(nir_instr_as_intrinsic(instr));
      }
   }

   util_dynarray_fini(&state.worklist);
   nir_free_fp_analysis_state(&state.fp_class_state);

   return nir_progress(progress, impl, nir_metadata_all);
}

bool
nir_opt_fp_math_ctrl(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader)
      progress |= opt_fp_math_ctrl_impl(impl);

   return progress;
}
