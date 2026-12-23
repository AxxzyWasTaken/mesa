/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_nir_lower_softfloat64.h"
#include "hk_device.h"
#include "hk_physical_device.h"

#include "aurora/compiler/agx_compile.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "compiler/spirv/nir_spirv.h"
#include "util/bitset.h"
#include "util/macros.h"
#include "util/set.h"
#include "util/u_dynarray.h"

#include "float64_spv.h"

static bool
is_fp64_alu_op(const nir_alu_instr *alu)
{
   const nir_op_info *info = &nir_op_infos[alu->op];

   if (alu->def.bit_size == 64 &&
       nir_alu_type_get_base_type(info->output_type) == nir_type_float)
      return true;

   for (unsigned i = 0; i < info->num_inputs; ++i) {
      if (nir_src_bit_size(alu->src[i].src) == 64 &&
          nir_alu_type_get_base_type(info->input_types[i]) == nir_type_float)
         return true;
   }

   return false;
}

static bool
is_fp64_subgroup_op(const nir_intrinsic_instr *intr, UNUSED const void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_vote_feq:
      return intr->src[0].ssa->bit_size == 64;
   case nir_intrinsic_subgroup_partition_nv:
      return intr->src[0].ssa->bit_size == 64 &&
             nir_alu_type_get_base_type(nir_intrinsic_src_type(intr)) ==
                nir_type_float;
   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
   case nir_intrinsic_partitioned_reduce_nv:
   case nir_intrinsic_partitioned_inclusive_scan_nv:
   case nir_intrinsic_partitioned_exclusive_scan_nv: {
      if (intr->def.bit_size != 64)
         return false;
      nir_op red_op = nir_intrinsic_reduction_op(intr);
      return nir_alu_type_get_base_type(nir_op_infos[red_op].output_type) ==
             nir_type_float;
   }
   default:
      return false;
   }
}

static bool
is_fp64_subgroup_pre_lower_op(const nir_intrinsic_instr *intr,
                              UNUSED const void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_vote_feq:
      return intr->src[0].ssa->bit_size == 64;
   case nir_intrinsic_subgroup_partition_nv:
      return intr->src[0].ssa->bit_size == 64 &&
             nir_alu_type_get_base_type(nir_intrinsic_src_type(intr)) ==
                nir_type_float;
   default:
      return false;
   }
}

bool
hk_nir_instr_uses_float64(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_alu)
      return is_fp64_alu_op(nir_instr_as_alu(instr));
   if (instr->type == nir_instr_type_intrinsic)
      return is_fp64_subgroup_op(nir_instr_as_intrinsic(instr), NULL);
   return false;
}

bool
hk_nir_uses_float64(const nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (hk_nir_instr_uses_float64(instr))
               return true;
         }
      }
   }

   return false;
}

static nir_def *
flush_fp16_subnormals(nir_builder *b, nir_def *val)
{
   nir_def *is_sub = nir_ieq_imm(b, nir_iand_imm(b, val, 0x7c00u), 0);
   return nir_bcsel(b, is_sub, nir_iand_imm(b, val, 0x8000u), val);
}

static nir_def *
flush_fp32_subnormals(nir_builder *b, nir_def *val)
{
   nir_def *is_sub = nir_ieq_imm(b, nir_iand_imm(b, val, 0x7f800000u), 0);
   return nir_bcsel(b, is_sub, nir_iand_imm(b, val, 0x80000000u), val);
}

/* Exact IEEE-754 binary64 -> binary16 conversion with single rounding
 * (round-to-nearest-even or round-toward-zero), avoiding the double rounding
 * that a two-step f64 -> f32 -> f16 conversion would introduce. */
static nir_def *
lower_f64_to_f16(nir_builder *b, nir_def *src, bool rtz, bool ftz)
{
   nir_def *lo = nir_unpack_64_2x32_split_x(b, src);
   nir_def *hi = nir_unpack_64_2x32_split_y(b, src);

   nir_def *sign16 = nir_iand_imm(b, nir_ushr_imm(b, hi, 16), 0x8000u);
   nir_def *exp64 = nir_iand_imm(b, nir_ushr_imm(b, hi, 20), 0x7ffu);
   nir_def *frac_hi = nir_iand_imm(b, hi, 0x000fffffu);
   nir_def *frac_nz = nir_ine_imm(b, nir_ior(b, frac_hi, lo), 0);

   /* NaN / Inf (exp64 == 0x7ff). */
   nir_def *nan_bits =
      nir_ior(b, nir_ior_imm(b, sign16, 0x7e00u), nir_ushr_imm(b, frac_hi, 10));
   nir_def *inf_bits = nir_ior_imm(b, sign16, 0x7c00u);
   nir_def *nan_or_inf = nir_bcsel(b, frac_nz, nan_bits, inf_bits);

   /* Overflow (exp64 >= 1039, i.e. biased fp16 exponent >= 31). */
   nir_def *ovf_bits =
      nir_ior_imm(b, sign16, rtz ? 0x7bffu : 0x7c00u);

   /* Normal fp16 (1009 <= exp64 <= 1038). */
   nir_def *e16 = nir_iadd_imm(b, exp64, -1008);
   nir_def *norm_m10 = nir_ushr_imm(b, frac_hi, 10);
   nir_def *norm_base = nir_iadd(b, nir_ishl_imm(b, e16, 10), norm_m10);
   nir_def *norm_val;
   if (rtz) {
      norm_val = nir_ior(b, sign16, norm_base);
   } else {
      nir_def *round_bit = nir_iand_imm(b, nir_ushr_imm(b, frac_hi, 9), 1u);
      nir_def *sticky =
         nir_b2i32(b, nir_ine_imm(b, nir_ior(b, nir_iand_imm(b, frac_hi, 0x1ffu), lo), 0));
      nir_def *inc = nir_iand(b, round_bit, nir_ior(b, sticky, nir_iand_imm(b, norm_m10, 1u)));
      norm_val = nir_ior(b, sign16, nir_iadd(b, norm_base, inc));
   }

   /* Subnormal fp16 (998 <= exp64 <= 1008): shift s = 1009 - exp64 in [1..11].
    * Clamp s to [1..11] so shifts are always well-defined even on other lanes. */
   nir_def *sub_val;
   if (rtz && ftz) {
      sub_val = sign16;
   } else {
      nir_def *s_raw = nir_isub(b, nir_imm_int(b, 1009), exp64);
      nir_def *s = nir_umin(b, nir_umax(b, s_raw, nir_imm_int(b, 1)),
                            nir_imm_int(b, 11));
      nir_def *sig = nir_ior_imm(b, frac_hi, 0x00100000u);
      nir_def *sh_m10 = nir_iadd_imm(b, s, 10); /* [11..21] */
      nir_def *sub_m10 = nir_ushr(b, sig, sh_m10);
      if (rtz) {
         sub_val = nir_ior(b, sign16, sub_m10);
      } else {
         nir_def *sh_rnd = nir_iadd_imm(b, s, 9); /* [10..20] */
         nir_def *round_bit = nir_iand_imm(b, nir_ushr(b, sig, sh_rnd), 1u);
         nir_def *rem_mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), sh_rnd), -1);
         nir_def *sticky =
            nir_b2i32(b, nir_ine_imm(b, nir_ior(b, nir_iand(b, sig, rem_mask), lo), 0));
         nir_def *inc = nir_iand(b, round_bit, nir_ior(b, sticky, nir_iand_imm(b, sub_m10, 1u)));
         nir_def *sub_mag = nir_iadd(b, sub_m10, inc);
         if (ftz) {
            /* Under RTNE + FTZ16, values that round up to the smallest normal
             * (0x0400 = 2^-14) keep that normal result, while rounded
             * subnormals flush to signed zero. */
            sub_mag = nir_bcsel(b, nir_ult_imm(b, sub_mag, 0x0400u),
                                nir_imm_int(b, 0), sub_mag);
         }
         sub_val = nir_ior(b, sign16, sub_mag);
      }
   }

   /* Underflow (exp64 < 998): strictly below 2^-25, rounds to signed zero. */
   nir_def *res = nir_bcsel(b, nir_ult_imm(b, exp64, 998), sign16, sub_val);
   res = nir_bcsel(b, nir_uge_imm(b, exp64, 1009), norm_val, res);
   res = nir_bcsel(b, nir_uge_imm(b, exp64, 1039), ovf_bits, res);
   res = nir_bcsel(b, nir_ieq_imm(b, exp64, 0x7ffu), nan_or_inf, res);
   return nir_u2u16(b, res);
}

/* Exact IEEE-754 binary64 -> binary32 conversion with round-toward-zero
 * (used when the shader requests RoundingModeRTZ on 32-bit floats, since
 * float64.glsl's __fp64_to_fp32 always rounds to nearest-even). */
static nir_def *
lower_f64_to_f32_rtz(nir_builder *b, nir_def *src, bool ftz)
{
   nir_def *lo = nir_unpack_64_2x32_split_x(b, src);
   nir_def *hi = nir_unpack_64_2x32_split_y(b, src);

   nir_def *sign32 = nir_iand_imm(b, hi, 0x80000000u);
   nir_def *exp64 = nir_iand_imm(b, nir_ushr_imm(b, hi, 20), 0x7ffu);
   nir_def *frac_hi = nir_iand_imm(b, hi, 0x000fffffu);
   nir_def *frac_nz = nir_ine_imm(b, nir_ior(b, frac_hi, lo), 0);
   nir_def *mant23 =
      nir_ior(b, nir_ishl_imm(b, frac_hi, 3), nir_ushr_imm(b, lo, 29));

   /* NaN / Inf (exp64 == 0x7ff). */
   nir_def *nan_bits = nir_ior(b, nir_ior_imm(b, sign32, 0x7fc00000u), mant23);
   nir_def *inf_bits = nir_ior_imm(b, sign32, 0x7f800000u);
   nir_def *nan_or_inf = nir_bcsel(b, frac_nz, nan_bits, inf_bits);

   /* Overflow (exp64 >= 1151, i.e. |x| >= 2^128): RTZ clamps to max finite. */
   nir_def *ovf_bits = nir_ior_imm(b, sign32, 0x7f7fffffu);

   /* Normal fp32 (897 <= exp64 <= 1150). */
   nir_def *e32 = nir_iadd_imm(b, exp64, -896);
   nir_def *norm_val =
      nir_ior(b, sign32, nir_ior(b, nir_ishl_imm(b, e32, 23), mant23));

   /* Subnormal fp32 (874 <= exp64 <= 896): shift s = 897 - exp64 in [1..23]. */
   nir_def *sub_val;
   if (ftz) {
      sub_val = sign32;
   } else {
      nir_def *s_raw = nir_isub(b, nir_imm_int(b, 897), exp64);
      nir_def *s = nir_umin(b, nir_umax(b, s_raw, nir_imm_int(b, 1)),
                            nir_imm_int(b, 23));
      nir_def *sig24 = nir_ior_imm(b, mant23, 0x00800000u);
      sub_val = nir_ior(b, sign32, nir_ushr(b, sig24, s));
   }

   /* Underflow (exp64 < 874): strictly below 2^-149, truncates to +-0.0. */
   nir_def *res = nir_bcsel(b, nir_ult_imm(b, exp64, 874), sign32, sub_val);
   res = nir_bcsel(b, nir_uge_imm(b, exp64, 897), norm_val, res);
   res = nir_bcsel(b, nir_uge_imm(b, exp64, 1151), ovf_bits, res);
   res = nir_bcsel(b, nir_ieq_imm(b, exp64, 0x7ffu), nan_or_inf, res);
   return res;
}

static bool
lower_fp64_extra_alu(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   b->cursor = nir_before_instr(&alu->instr);
   const unsigned mode = b->shader->info.float_controls_execution_mode;
   nir_def *rep = NULL;

   switch (alu->op) {
   case nir_op_f2f64: {
      nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
      if (src->bit_size == 16) {
         if (nir_is_denorm_flush_to_zero(mode, 16))
            src = flush_fp16_subnormals(b, src);
         rep = nir_f2f64(b, nir_f2f32(b, src));
      } else if (src->bit_size == 32 && nir_is_denorm_flush_to_zero(mode, 32)) {
         /* float64.glsl's __fp32_to_fp64() reads raw bits and normalizes FP32
          * subnormals into non-zero FP64 values unless flushed beforehand. */
         nir_def *flushed = flush_fp32_subnormals(b, src);
         nir_src_rewrite(&alu->src[0].src, flushed);
         for (unsigned c = 0; c < alu->def.num_components; c++)
            alu->src[0].swizzle[c] = c;
         return true;
      }
      break;
   }
   case nir_op_f2f32: {
      nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
      if (src->bit_size != 64)
         return false;
      const bool ftz = nir_is_denorm_flush_to_zero(mode, 32);
      if (nir_is_rounding_mode_rtz(mode, 32)) {
         rep = lower_f64_to_f32_rtz(b, src, ftz);
      } else if (ftz) {
         /* float64.glsl's __fp64_to_fp32() emits integer bit-packing that
          * produces raw FP32 subnormals; flush post-rounding so values that
          * round up to the smallest normal (+-2^-126) survive intact. */
         b->cursor = nir_after_instr(&alu->instr);
         nir_def *flushed = flush_fp32_subnormals(b, &alu->def);
         nir_def_rewrite_uses_after(&alu->def, flushed);
         return true;
      }
      break;
   }
   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2f16_rtz: {
      nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
      if (src->bit_size != 64)
         return false;
      const bool rtz = alu->op == nir_op_f2f16_rtz ||
                       (alu->op == nir_op_f2f16 &&
                        nir_is_rounding_mode_rtz(mode, 16));
      const bool ftz = nir_is_denorm_flush_to_zero(mode, 16);
      rep = lower_f64_to_f16(b, src, rtz, ftz);
      break;
   }
   case nir_op_i2f64: {
      nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
      if (src->bit_size < 32)
         rep = nir_i2f64(b, nir_i2i32(b, src));
      break;
   }
   case nir_op_u2f64: {
      nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
      if (src->bit_size < 32)
         rep = nir_u2f64(b, nir_u2u32(b, src));
      break;
   }
   case nir_op_f2i8:
   case nir_op_f2i16: {
      nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
      if (src->bit_size == 64)
         rep = nir_i2iN(b, nir_f2i32(b, src), alu->def.bit_size);
      break;
   }
   case nir_op_f2u8:
   case nir_op_f2u16: {
      nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
      if (src->bit_size == 64)
         rep = nir_u2uN(b, nir_f2u32(b, src), alu->def.bit_size);
      break;
   }
   case nir_op_ffma:
   case nir_op_ffma_weak: {
      if (alu->def.bit_size == 64) {
         rep = nir_fmad(b, nir_ssa_for_alu_src(b, alu, 0),
                        nir_ssa_for_alu_src(b, alu, 1),
                        nir_ssa_for_alu_src(b, alu, 2));
      }
      break;
   }
   default:
      return false;
   }

   if (!rep)
      return false;

   nir_def_replace(&alu->def, rep);
   return true;
}

nir_shader *
hk_create_softfloat64_shader(void)
{
   const struct spirv_to_nir_options spirv_options = {
      .create_library = true,
   };

   nir_shader *nir = spirv_to_nir(float64_spv_source,
                                  ARRAY_SIZE(float64_spv_source), NULL,
                                  MESA_SHADER_COMPUTE, "main", &spirv_options,
                                  &agx_nir_options);
   if (!nir)
      return NULL;

   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   nir_remove_non_exported(nir);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_deref);

   nir_lower_constant_to_temp(nir);
   NIR_PASS(_, nir, nir_lower_variable_initializers, (nir_variable_mode)~0);
   NIR_PASS(_, nir, nir_opt_find_array_copies);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_dce);

   NIR_PASS(_, nir, nir_lower_var_copies);

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);

   const nir_opt_peephole_select_options peephole_select_options = {
      .limit = 16,
      .indirect_load_ok = false,
      .expensive_alu_ok = true,
   };

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_peephole_select,
               &peephole_select_options);
      NIR_PASS(progress, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      NIR_PASS(progress, nir, nir_opt_dce);
   } while (progress);

   NIR_PASS(_, nir, nir_opt_gcm, true);
   NIR_PASS(_, nir, nir_opt_dce);

   return nir;
}

/* Lower 64-bit float subgroup reduce/scan intrinsics using a compact
 * log2(cluster_size)-iteration loop rather than nir_lower_subgroups()'s
 * unrolled full+partial dual expansion. Vector reductions share a single
 * ballot, mask, buddy-index walk and loop across all components. */
static bool
lower_fp64_subgroup_reduce_instr(nir_builder *b, nir_intrinsic_instr *intr,
                                 UNUSED void *data)
{
   bool partitioned = false;
   nir_intrinsic_op base_op = intr->intrinsic;

   switch (intr->intrinsic) {
   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
      break;
   case nir_intrinsic_partitioned_reduce_nv:
      partitioned = true;
      base_op = nir_intrinsic_reduce;
      break;
   case nir_intrinsic_partitioned_inclusive_scan_nv:
      partitioned = true;
      base_op = nir_intrinsic_inclusive_scan;
      break;
   case nir_intrinsic_partitioned_exclusive_scan_nv:
      partitioned = true;
      base_op = nir_intrinsic_exclusive_scan;
      break;
   default:
      return false;
   }

   if (intr->def.bit_size != 64)
      return false;

   const nir_op red_op = nir_intrinsic_reduction_op(intr);
   if (nir_alu_type_get_base_type(nir_op_infos[red_op].output_type) !=
       nir_type_float)
      return false;

   const unsigned num_comps = intr->def.num_components;
   assert(num_comps >= 1 && num_comps <= NIR_MAX_VEC_COMPONENTS);

   b->cursor = nir_before_instr(&intr->instr);

   const unsigned subgroup_size = 32;
   unsigned cluster_size = subgroup_size;
   if (!partitioned && nir_intrinsic_has_cluster_size(intr)) {
      cluster_size = nir_intrinsic_cluster_size(intr);
      if (cluster_size == 0 || cluster_size > subgroup_size)
         cluster_size = subgroup_size;
   }

   nir_def *val = intr->src[0].ssa;
   if (!partitioned && base_op == nir_intrinsic_reduce && cluster_size == 1) {
      nir_def_replace(&intr->def, val);
      return true;
   }

   nir_def *mask = nir_ballot(b, 1, 32, nir_imm_true(b));
   if (partitioned) {
      nir_def *pmask = nir_u2u32(b, nir_channel(b, intr->src[1].ssa, 0));
      mask = nir_iand(b, mask, pmask);
   } else if (cluster_size < subgroup_size) {
      nir_def *idx = nir_load_subgroup_invocation(b);
      nir_def *cluster = nir_iand_imm(b, idx, ~(uint32_t)(cluster_size - 1));
      nir_def *cmask =
         nir_ishl(b, nir_imm_int(b, BITFIELD_MASK(cluster_size)), cluster);
      mask = nir_iand(b, mask, cmask);
   }

   nir_def *lt_mask = nir_load_subgroup_lt_mask(b, 1, 32);
   nir_def *init_rem = nir_iand(b, mask, lt_mask);
   const unsigned steps = util_logbase2(cluster_size);

   nir_def *accum_comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < num_comps; ++c)
      accum_comps[c] = nir_channel(b, val, c);

   if (steps > 0) {
      nir_variable *data_vars[NIR_MAX_VEC_COMPONENTS];
      for (unsigned c = 0; c < num_comps; ++c) {
         data_vars[c] = nir_local_variable_create(b->impl, glsl_uint64_t_type(),
                                                  "fp64_sg_d");
         nir_store_var(b, data_vars[c], accum_comps[c], 1);
      }
      nir_variable *rem_var =
         nir_local_variable_create(b->impl, glsl_uint_type(), "fp64_sg_r");
      nir_variable *step_var =
         nir_local_variable_create(b->impl, glsl_uint_type(), "fp64_sg_i");

      nir_store_var(b, rem_var, init_rem, 1);
      nir_store_var(b, step_var, nir_imm_int(b, 0), 1);

      nir_loop *loop = nir_push_loop(b);
      loop->control = nir_loop_control_dont_unroll;
      {
         nir_def *step = nir_load_var(b, step_var);
         nir_push_if(b, nir_uge_imm(b, step, steps));
         nir_jump(b, nir_jump_break);
         nir_pop_if(b, NULL);

         nir_def *cur_rem = nir_load_var(b, rem_var);
         nir_def *has_buddy = nir_ine_imm(b, cur_rem, 0);
         nir_def *buddy = nir_ufind_msb(b, cur_rem);

         for (unsigned c = 0; c < num_comps; ++c) {
            nir_def *cur_data = nir_load_var(b, data_vars[c]);
            nir_def *buddy_data = nir_shuffle(b, cur_data, buddy);
            nir_def *combined = nir_build_alu2(b, red_op, cur_data, buddy_data);
            nir_store_var(b, data_vars[c],
                          nir_bcsel(b, has_buddy, combined, cur_data), 1);
         }

         nir_def *buddy_rem = nir_shuffle(b, cur_rem, buddy);
         nir_store_var(b, rem_var,
                       nir_bcsel(b, has_buddy, buddy_rem, nir_imm_int(b, 0)),
                       1);
         nir_store_var(b, step_var, nir_iadd_imm(b, step, 1), 1);
      }
      nir_pop_loop(b, loop);

      for (unsigned c = 0; c < num_comps; ++c)
         accum_comps[c] = nir_load_var(b, data_vars[c]);
   }

   nir_def *res_comps[NIR_MAX_VEC_COMPONENTS];
   switch (base_op) {
   case nir_intrinsic_inclusive_scan:
      for (unsigned c = 0; c < num_comps; ++c)
         res_comps[c] = accum_comps[c];
      break;
   case nir_intrinsic_reduce: {
      nir_def *top = nir_ufind_msb(b, mask);
      for (unsigned c = 0; c < num_comps; ++c)
         res_comps[c] = nir_shuffle(b, accum_comps[c], top);
      break;
   }
   case nir_intrinsic_exclusive_scan: {
      nir_def *has_buddy = nir_ine_imm(b, init_rem, 0);
      nir_def *buddy = nir_ufind_msb(b, init_rem);
      nir_const_value ident = nir_alu_binop_identity(red_op, 64);
      nir_def *identity = nir_build_imm(b, 1, 64, &ident);
      for (unsigned c = 0; c < num_comps; ++c) {
         nir_def *buddy_data = nir_shuffle(b, accum_comps[c], buddy);
         res_comps[c] = nir_bcsel(b, has_buddy, buddy_data, identity);
      }
      break;
   }
   default:
      UNREACHABLE("unhandled subgroup op");
   }

   nir_def *res = num_comps == 1 ? res_comps[0] : nir_vec(b, res_comps, num_comps);
   nir_def_replace(&intr->def, res);
   return true;
}

static bool
hk_nir_uses_fp64_subgroups(const nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                is_fp64_subgroup_op(nir_instr_as_intrinsic(instr), NULL))
               return true;
         }
      }
   }

   return false;
}

static bool
lower_subgroup_size_32(nir_builder *b, nir_intrinsic_instr *intr,
                       UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_subgroup_size)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_int(b, 32));
   return true;
}

bool
hk_nir_lower_fp64_subgroups(nir_shader *nir)
{
   if (!hk_nir_uses_fp64_subgroups(nir))
      return false;

   /* Ray-tracing megakernels skip agx_preprocess_nir() before soft-FP64
    * lowering, so gl_SubgroupSize may still be symbolic. Fold it to 32 first
    * so dead cluster-size guards (> 32) are eliminated before FP64 expansion. */
   if (nir_shader_intrinsics_pass(nir, lower_subgroup_size_32,
                                  nir_metadata_control_flow, NULL)) {
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_dead_cf);
      NIR_PASS(_, nir, nir_opt_dce);
   }

   const nir_lower_subgroups_options subgroup_opts = {
      .subgroup_size = 32,
      .ballot_bit_size = 32,
      .ballot_components = 1,
      .lower_to_scalar = true,
      .lower_vote_feq = true,
      .lower_partitioned = true,
      .filter = is_fp64_subgroup_pre_lower_op,
   };
   bool progress = false;
   bool sg_progress;
   do {
      sg_progress = false;
      NIR_PASS(sg_progress, nir, nir_lower_subgroups, &subgroup_opts);
      progress |= sg_progress;
   } while (sg_progress);

   if (nir_shader_intrinsics_pass(nir, lower_fp64_subgroup_reduce_instr,
                                  nir_metadata_none, NULL)) {
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      progress = true;
   }

   return progress;
}

static bool
lower_fadd_rtne64(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (alu->op != nir_op_fadd_rtne || alu->def.bit_size != 64)
      return false;

   alu->op = nir_op_fadd;
   return true;
}


/* ------------------------------------------------------------------------ */
/* Out-of-line software FP64 arithmetic outlining                           */
/* ------------------------------------------------------------------------ */

/* When a shader contains many scalar 64-bit fadd/fmul operations (for example
 * clustered subgroup ray-tracing pipelines with hundreds of soft-FP64 sites),
 * inlining float64.glsl at every site bloats the NIR and backend IR by orders
 * of magnitude.
 *
 * Outline repeated 64-bit fadd and fmul calls into a single shared helper per
 * region inside a structured state-machine loop. Preorder block numbering with
 * subgroup-minimum PC dispatch (plus explicit loop latches when `continue` is
 * present) preserves exact structured reconvergence at every if-join, loop
 * latch, and loop exit, so subgroup/quad/barrier operations execute with the
 * exact same active lane mask as the original structured CFG.
 *
 * When a shader wraps independent heavy regions inside an outer dispatcher
 * (such as a continuation-mode ray-tracing megakernel), descend into each
 * self-contained heavy region so outer dispatcher state does not bloat the
 * state-machine live set. Non-FP64 control-flow subtrees (such as ray-tracing
 * traversal loops) stay completely intact. Cross-state live values are colored
 * via exact dataflow liveness over the state graph to keep loop-carried state
 * minimal. */

#define FP64_OUTLINE_TRIGGER_THRESHOLD 4u
#define FP64_OUTLINE_MIN_PER_OP        2u
#define FP64_OUTLINE_DESCEND_THRESHOLD 16u
#define SM_PC_DONE                     UINT32_MAX

enum sm_fp64_op {
   SM_FP64_OP_NONE = 0,
   SM_FP64_OP_FADD = 1,
   SM_FP64_OP_FMUL = 2,
};

enum sm_item_kind {
   SM_ITEM_INSTR,
   SM_ITEM_CF,
   SM_ITEM_PHI_COPY,
};

struct sm_phi_pair {
   nir_def *phi_def;
   nir_def *src_def;
};

struct sm_item {
   enum sm_item_kind kind;
   union {
      nir_instr *instr;
      struct {
         nir_cf_node *cf_node;
         nir_block *join_block; /* non-NULL if join_block has phis for cf_node */
         uint32_t cf_id;
      } cf;
      struct {
         struct sm_phi_pair *pairs;
         unsigned count;
      } phi_copy;
   };
};

enum sm_term_kind {
   SM_TERM_NONE = 0,
   SM_TERM_JUMP,
   SM_TERM_BRANCH,
   SM_TERM_FP64_CALL,
};

struct sm_state {
   struct util_dynarray items; /* struct sm_item */
   enum sm_term_kind term;
   nir_def *cond;        /* SM_TERM_BRANCH */
   nir_alu_instr *call;  /* SM_TERM_FP64_CALL */
   nir_def *recv_def;    /* non-NULL if this state receives fp64_res on entry */
   uint32_t target0;     /* JUMP target / BRANCH true / FP64_CALL next */
   uint32_t target1;     /* BRANCH false */
};

struct sm_loop_ctx {
   struct sm_loop_ctx *parent;
   nir_block *header_block;
   nir_block *exit_block;
   uint32_t header_state;
   bool needs_latch;
   struct util_dynarray break_states; /* uint32_t */
   struct util_dynarray cont_states;  /* uint32_t */
};

struct sm_slot {
   unsigned bit_size;
   unsigned num_components;
   nir_variable *var;
   BITSET_WORD *occupied_states;
};

struct sm_ctx {
   void *mem_ctx;
   nir_shader *nir;
   nir_function_impl *impl;
   struct exec_list *root_cf_list;
   bool is_subregion;
   bool outline_fadd;
   bool outline_fmul;
   bool failed;

   struct set *hot_cf;
   struct set *region_blocks; /* blocks belonging to root_cf_list */
   struct util_dynarray states; /* struct sm_state */
   uint32_t next_cf_id;

   /* Per original SSA def index (0 .. ssa_alloc - 1) */
   unsigned ssa_alloc;
   uint32_t *def_state;     /* state defining SSA def, or UINT32_MAX if external */
   uint32_t *def_cf_id;     /* cf_id if defined inside SM_ITEM_CF, else 0 */
   nir_def **ssa_defs;      /* original nir_def* by index */
   bool *is_hot_phi;        /* true for phis in flattened merge blocks */
   bool *is_exported;       /* true if defined in region & used outside region */
   int32_t *val_id;         /* dense cross-state value ID, or -1 */
   unsigned num_vals;
   uint32_t *val_ssa_index; /* val_id -> original ssa index */

   /* Colored slot variables */
   struct util_dynarray slots; /* struct sm_slot */
   int32_t *val_slot;          /* val_id -> slot index */

   /* Runtime state-machine variables */
   nir_variable *pc_var;
   nir_variable *op_var;
   nir_variable *arg0_var;
   nir_variable *arg1_var;
   nir_variable *res_var;

   /* Original source defs for rematerialized intrinsics and derefs, snapshotted
    * before Pass 3 mutates moved instructions in place. */
   nir_def ***orig_srcs;

   /* Per-state local def cache during Pass 3 */
   nir_def **local_def;
   uint32_t *local_gen;
   uint32_t cur_gen;
};

static bool
sm_is_outlined_alu(const struct sm_ctx *ctx, const nir_instr *instr)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.bit_size != 64 || alu->def.num_components != 1)
      return false;

   if (alu->op == nir_op_fadd && ctx->outline_fadd)
      return true;
   if (alu->op == nir_op_fmul && ctx->outline_fmul)
      return true;
   return false;
}

/* Intrinsics that AGX or downstream Vulkan passes chase directly via
 * nir_src_as_intrinsic() (or emit nothing for), so they must never be carried
 * across state boundaries through slot variables or phis. */
static bool
sm_is_must_chase_intrinsic(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (nir_intrinsic_is_load_barycentric(intr->intrinsic))
      return true;

   switch (intr->intrinsic) {
   case nir_intrinsic_bindless_image_agx:
   case nir_intrinsic_bindless_sampler_agx:
   case nir_intrinsic_hk_border_sampler_agx:
   case nir_intrinsic_vulkan_resource_index:
   case nir_intrinsic_vulkan_resource_reindex:
   case nir_intrinsic_load_vulkan_descriptor:
      return true;
   default:
      return false;
   }
}

/* Pure intrinsics rematerialized per state (both zero-source system values /
 * uniforms and must-chase handle/barycentric intrinsics with sources). Their
 * transitive non-remat sources are carried across states instead of the
 * intrinsic result itself. */
static bool
sm_is_remat_intrinsic(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   if (sm_is_must_chase_intrinsic(instr))
      return true;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_subgroup_invocation:
   case nir_intrinsic_load_subgroup_lt_mask:
   case nir_intrinsic_load_subgroup_le_mask:
   case nir_intrinsic_load_subgroup_gt_mask:
   case nir_intrinsic_load_subgroup_ge_mask:
   case nir_intrinsic_load_subgroup_eq_mask:
   case nir_intrinsic_load_preamble:
   case nir_intrinsic_load_descriptor_set_agx:
   case nir_intrinsic_load_root_agx:
   case nir_intrinsic_load_from_texture_handle_agx:
   case nir_intrinsic_load_global_invocation_id:
   case nir_intrinsic_load_local_invocation_id:
   case nir_intrinsic_load_local_invocation_index:
   case nir_intrinsic_load_workgroup_id:
   case nir_intrinsic_load_num_workgroups:
   case nir_intrinsic_load_ray_launch_id:
   case nir_intrinsic_load_ray_launch_size:
      return true;
   default:
      return false;
   }
}

static bool
split_fmad64_instr(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (alu->op != nir_op_fmad || alu->def.bit_size != 64 ||
       alu->def.num_components != 1)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   b->fp_math_ctrl = alu->fp_math_ctrl;
   nir_def *a = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *c0 = nir_ssa_for_alu_src(b, alu, 1);
   nir_def *c1 = nir_ssa_for_alu_src(b, alu, 2);
   nir_def *prod = nir_fmul(b, a, c0);
   nir_def *sum = nir_fadd(b, prod, c1);
   nir_def_replace(&alu->def, sum);
   return true;
}

static bool
sm_cf_list_has_continue(struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         nir_instr *last = nir_block_last_instr(block);
         if (last && last->type == nir_instr_type_jump &&
             nir_instr_as_jump(last)->type == nir_jump_continue)
            return true;
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (sm_cf_list_has_continue(&nif->then_list) ||
             sm_cf_list_has_continue(&nif->else_list))
            return true;
         break;
      }
      case nir_cf_node_loop:
         break;
      default:
         break;
      }
   }
   return false;
}

static void
sm_collect_region_blocks(struct exec_list *cf_list, struct set *blocks)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      nir_foreach_block_in_cf_node(b, node) {
         _mesa_set_add(blocks, b);
      }
   }
}

/* Mark every CF node containing an outlined op (or a jump escaping into an
 * enclosing hot loop / returning from the function). */
static bool
sm_mark_hot_cf_list(struct sm_ctx *ctx, struct exec_list *cf_list,
                    bool in_loop, bool *has_escaping_jump)
{
   bool any_hot = false;
   bool escaping = false;

   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_call) {
               ctx->failed = true;
               return false;
            }
            if (sm_is_outlined_alu(ctx, instr)) {
               _mesa_set_add(ctx->hot_cf, node);
               any_hot = true;
            } else if (instr->type == nir_instr_type_jump) {
               nir_jump_type jt = nir_instr_as_jump(instr)->type;
               if (jt == nir_jump_halt) {
                  ctx->failed = true;
                  return false;
               } else if (jt == nir_jump_return) {
                  if (ctx->is_subregion) {
                     ctx->failed = true;
                     return false;
                  }
                  escaping = true;
               } else if (jt == nir_jump_break || jt == nir_jump_continue) {
                  if (!in_loop) {
                     /* Escapes out of subregion into an outer loop. */
                     ctx->failed = true;
                     return false;
                  }
                  escaping = true;
               }
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         bool t_esc = false, e_esc = false;
         bool t_hot = sm_mark_hot_cf_list(ctx, &nif->then_list, in_loop, &t_esc);
         if (ctx->failed)
            return false;
         bool e_hot = sm_mark_hot_cf_list(ctx, &nif->else_list, in_loop, &e_esc);
         if (ctx->failed)
            return false;
         if (t_hot || e_hot) {
            _mesa_set_add(ctx->hot_cf, node);
            any_hot = true;
         }
         if (t_esc || e_esc)
            escaping = true;
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (nir_loop_has_continue_construct(loop)) {
            ctx->failed = true;
            return false;
         }
         bool body_esc = false;
         bool body_hot = sm_mark_hot_cf_list(ctx, &loop->body, true, &body_esc);
         if (ctx->failed)
            return false;
         if (body_hot) {
            _mesa_set_add(ctx->hot_cf, node);
            any_hot = true;
         } else {
            nir_foreach_block_in_cf_node(b, node) {
               nir_instr *last = nir_block_last_instr(b);
               if (last && last->type == nir_instr_type_jump) {
                  nir_jump_type jt = nir_instr_as_jump(last)->type;
                  if (jt == nir_jump_halt) {
                     ctx->failed = true;
                     return false;
                  } else if (jt == nir_jump_return) {
                     if (ctx->is_subregion) {
                        ctx->failed = true;
                        return false;
                     }
                     _mesa_set_add(ctx->hot_cf, node);
                     any_hot = true;
                     escaping = true;
                     break;
                  }
               }
            }
         }
         break;
      }
      default:
         break;
      }
   }

   if (has_escaping_jump)
      *has_escaping_jump = escaping;
   return any_hot;
}

static bool
sm_promote_escaping_ifs(struct sm_ctx *ctx, struct exec_list *cf_list,
                        bool in_hot_loop)
{
   bool has_esc = false;

   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         nir_instr *last = nir_block_last_instr(block);
         if (last && last->type == nir_instr_type_jump) {
            nir_jump_type jt = nir_instr_as_jump(last)->type;
            if (jt == nir_jump_return || jt == nir_jump_halt)
               has_esc = true;
            else if (in_hot_loop &&
                     (jt == nir_jump_break || jt == nir_jump_continue))
               has_esc = true;
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         bool t_esc = sm_promote_escaping_ifs(ctx, &nif->then_list, in_hot_loop);
         bool e_esc = sm_promote_escaping_ifs(ctx, &nif->else_list, in_hot_loop);
         if (t_esc || e_esc) {
            _mesa_set_add(ctx->hot_cf, node);
            has_esc = true;
         }
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         bool is_hot = _mesa_set_search(ctx->hot_cf, node) != NULL;
         bool b_esc = sm_promote_escaping_ifs(ctx, &loop->body, is_hot);
         if (b_esc && !is_hot) {
            bool has_ret = false;
            nir_foreach_block_in_cf_node(b, node) {
               nir_instr *last = nir_block_last_instr(b);
               if (last && last->type == nir_instr_type_jump) {
                  nir_jump_type jt = nir_instr_as_jump(last)->type;
                  if (jt == nir_jump_return || jt == nir_jump_halt) {
                     has_ret = true;
                     break;
                  }
               }
            }
            if (has_ret) {
               _mesa_set_add(ctx->hot_cf, node);
               sm_promote_escaping_ifs(ctx, &loop->body, true);
               has_esc = true;
            }
         } else if (is_hot) {
            nir_foreach_block_in_cf_node(b, node) {
               nir_instr *last = nir_block_last_instr(b);
               if (last && last->type == nir_instr_type_jump) {
                  nir_jump_type jt = nir_instr_as_jump(last)->type;
                  if (jt == nir_jump_return || jt == nir_jump_halt) {
                     has_esc = true;
                     break;
                  }
               }
            }
         }
         break;
      }
      default:
         break;
      }
   }

   return has_esc;
}

static uint32_t
sm_alloc_state(struct sm_ctx *ctx)
{
   uint32_t id = util_dynarray_num_elements(&ctx->states, struct sm_state);
   struct sm_state st = {0};
   util_dynarray_init(&st.items, ctx->mem_ctx);
   st.target0 = SM_PC_DONE;
   st.target1 = SM_PC_DONE;
   util_dynarray_append_typed(&ctx->states, struct sm_state, st);
   return id;
}

static struct sm_state *
sm_get_state(struct sm_ctx *ctx, uint32_t id)
{
   return util_dynarray_element(&ctx->states, struct sm_state, id);
}

static void
sm_append_phi_copy(struct sm_ctx *ctx, uint32_t state_id,
                   nir_block *merge_block, nir_block *pred_block)
{
   if (!merge_block || !pred_block)
      return;

   unsigned count = 0;
   nir_foreach_phi(phi, merge_block) {
      if (list_is_empty(&phi->def.uses))
         continue;
      nir_foreach_phi_src(psrc, phi) {
         if (psrc->pred == pred_block) {
            count++;
            break;
         }
      }
   }
   if (count == 0)
      return;

   struct sm_phi_pair *pairs =
      ralloc_array(ctx->mem_ctx, struct sm_phi_pair, count);
   unsigned idx = 0;
   nir_foreach_phi(phi, merge_block) {
      if (list_is_empty(&phi->def.uses))
         continue;
      nir_foreach_phi_src(psrc, phi) {
         if (psrc->pred == pred_block) {
            pairs[idx].phi_def = &phi->def;
            pairs[idx].src_def = psrc->src.ssa;
            idx++;
            break;
         }
      }
   }
   assert(idx == count);

   struct sm_item item = {
      .kind = SM_ITEM_PHI_COPY,
      .phi_copy = { .pairs = pairs, .count = count },
   };
   util_dynarray_append_typed(&sm_get_state(ctx, state_id)->items,
                              struct sm_item, item);
}

static bool
sm_block_has_phis(nir_block *block)
{
   nir_instr *first = nir_block_first_instr(block);
   return first && first->type == nir_instr_type_phi;
}

static bool
sm_cf_list_is_empty_block(struct exec_list *cf_list)
{
   if (!exec_list_is_singular(cf_list))
      return false;
   nir_cf_node *only = exec_node_data(nir_cf_node, exec_list_get_head(cf_list), node);
   if (only->type != nir_cf_node_block)
      return false;
   return exec_list_is_empty(&nir_cf_node_as_block(only)->instr_list);
}

static void
sm_mark_merge_phis(struct sm_ctx *ctx, nir_block *merge_block, uint32_t state_id)
{
   nir_foreach_phi(phi, merge_block) {
      if (list_is_empty(&phi->def.uses))
         continue;
      ctx->is_hot_phi[phi->def.index] = true;
      ctx->def_state[phi->def.index] = state_id;
   }
}

static uint32_t
sm_build_cf_list(struct sm_ctx *ctx, struct exec_list *cf_list,
                 uint32_t cur_state, struct sm_loop_ctx *loop_ctx,
                 nir_block **last_block_out)
{
   nir_block *last_block = NULL;

   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (cur_state == UINT32_MAX)
         break;

      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         last_block = block;

         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_phi)
               continue;

            if (instr->type == nir_instr_type_jump) {
               nir_jump_type jt = nir_instr_as_jump(instr)->type;
               struct sm_state *st = sm_get_state(ctx, cur_state);
               if (jt == nir_jump_break) {
                  assert(loop_ctx != NULL);
                  sm_append_phi_copy(ctx, cur_state, loop_ctx->exit_block, block);
                  st = sm_get_state(ctx, cur_state);
                  st->term = SM_TERM_JUMP;
                  util_dynarray_append_typed(&loop_ctx->break_states, uint32_t,
                                             cur_state);
               } else if (jt == nir_jump_continue) {
                  assert(loop_ctx != NULL);
                  sm_append_phi_copy(ctx, cur_state, loop_ctx->header_block, block);
                  st = sm_get_state(ctx, cur_state);
                  st->term = SM_TERM_JUMP;
                  util_dynarray_append_typed(&loop_ctx->cont_states, uint32_t,
                                             cur_state);
               } else {
                  st->term = SM_TERM_JUMP;
                  st->target0 = SM_PC_DONE;
               }
               cur_state = UINT32_MAX;
               break;
            }

            if (sm_is_outlined_alu(ctx, instr)) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               uint32_t next_state = sm_alloc_state(ctx);
               struct sm_state *st = sm_get_state(ctx, cur_state);
               st->term = SM_TERM_FP64_CALL;
               st->call = alu;
               st->target0 = next_state;

               struct sm_state *nst = sm_get_state(ctx, next_state);
               nst->recv_def = &alu->def;
               ctx->def_state[alu->def.index] = next_state;

               cur_state = next_state;
               continue;
            }

            struct sm_item item = {
               .kind = SM_ITEM_INSTR,
               .instr = instr,
            };
            util_dynarray_append_typed(&sm_get_state(ctx, cur_state)->items,
                                       struct sm_item, item);
            nir_def *def = nir_instr_def(instr);
            if (def)
               ctx->def_state[def->index] = cur_state;
         }
         break;
      }

      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         nir_block *join_block = nir_cf_node_as_block(nir_cf_node_next(node));

         if (!_mesa_set_search(ctx->hot_cf, node)) {
            uint32_t cf_id = ++ctx->next_cf_id;
            nir_block *jb = sm_block_has_phis(join_block) ? join_block : NULL;
            struct sm_item item = {
               .kind = SM_ITEM_CF,
               .cf = { .cf_node = node, .join_block = jb, .cf_id = cf_id },
            };
            util_dynarray_append_typed(&sm_get_state(ctx, cur_state)->items,
                                       struct sm_item, item);
            nir_foreach_block_in_cf_node(b, node) {
               nir_foreach_instr(instr, b) {
                  nir_def *def = nir_instr_def(instr);
                  if (def) {
                     ctx->def_state[def->index] = cur_state;
                     ctx->def_cf_id[def->index] = cf_id;
                  }
               }
            }
            if (jb) {
               nir_foreach_phi(phi, jb) {
                  ctx->def_state[phi->def.index] = cur_state;
                  ctx->def_cf_id[phi->def.index] = cf_id;
               }
            }
            break;
         }

         const bool has_join_phis = sm_block_has_phis(join_block);
         const bool empty_then = !has_join_phis && sm_cf_list_is_empty_block(&nif->then_list);
         const bool empty_else = !has_join_phis && sm_cf_list_is_empty_block(&nif->else_list);

         uint32_t branch_state = cur_state;
         uint32_t then_entry = UINT32_MAX, then_end = UINT32_MAX;
         uint32_t else_entry = UINT32_MAX, else_end = UINT32_MAX;
         nir_block *then_last = NULL, *else_last = NULL;

         if (!empty_then) {
            then_entry = sm_alloc_state(ctx);
            then_end = sm_build_cf_list(ctx, &nif->then_list, then_entry,
                                        loop_ctx, &then_last);
         }
         if (!empty_else) {
            else_entry = sm_alloc_state(ctx);
            else_end = sm_build_cf_list(ctx, &nif->else_list, else_entry,
                                        loop_ctx, &else_last);
         }

         bool need_join = empty_then || empty_else ||
                          then_end != UINT32_MAX || else_end != UINT32_MAX;
         uint32_t join_state = need_join ? sm_alloc_state(ctx) : UINT32_MAX;
         if (need_join)
            sm_mark_merge_phis(ctx, join_block, join_state);

         struct sm_state *bst = sm_get_state(ctx, branch_state);
         bst->term = SM_TERM_BRANCH;
         bst->cond = nif->condition.ssa;
         bst->target0 = empty_then ? join_state : then_entry;
         bst->target1 = empty_else ? join_state : else_entry;

         if (then_end != UINT32_MAX) {
            sm_append_phi_copy(ctx, then_end, join_block, then_last);
            struct sm_state *tst = sm_get_state(ctx, then_end);
            tst->term = SM_TERM_JUMP;
            tst->target0 = join_state;
         }
         if (else_end != UINT32_MAX) {
            sm_append_phi_copy(ctx, else_end, join_block, else_last);
            struct sm_state *est = sm_get_state(ctx, else_end);
            est->term = SM_TERM_JUMP;
            est->target0 = join_state;
         }

         cur_state = join_state;
         break;
      }

      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         nir_block *pre_block = nir_cf_node_as_block(nir_cf_node_prev(node));
         nir_block *header_block = nir_loop_first_block(loop);
         nir_block *exit_block = nir_cf_node_as_block(nir_cf_node_next(node));

         if (!_mesa_set_search(ctx->hot_cf, node)) {
            uint32_t cf_id = ++ctx->next_cf_id;
            nir_block *jb = sm_block_has_phis(exit_block) ? exit_block : NULL;
            struct sm_item item = {
               .kind = SM_ITEM_CF,
               .cf = { .cf_node = node, .join_block = jb, .cf_id = cf_id },
            };
            util_dynarray_append_typed(&sm_get_state(ctx, cur_state)->items,
                                       struct sm_item, item);
            nir_foreach_block_in_cf_node(b, node) {
               nir_foreach_instr(instr, b) {
                  nir_def *def = nir_instr_def(instr);
                  if (def) {
                     ctx->def_state[def->index] = cur_state;
                     ctx->def_cf_id[def->index] = cf_id;
                  }
               }
            }
            if (jb) {
               nir_foreach_phi(phi, jb) {
                  ctx->def_state[phi->def.index] = cur_state;
                  ctx->def_cf_id[phi->def.index] = cf_id;
               }
            }
            break;
         }

         sm_append_phi_copy(ctx, cur_state, header_block, pre_block);

         uint32_t header_state = sm_alloc_state(ctx);
         sm_mark_merge_phis(ctx, header_block, header_state);

         struct sm_state *pst = sm_get_state(ctx, cur_state);
         pst->term = SM_TERM_JUMP;
         pst->target0 = header_state;

         struct sm_loop_ctx lctx = {
            .parent = loop_ctx,
            .header_block = header_block,
            .exit_block = exit_block,
            .header_state = header_state,
            .needs_latch = sm_cf_list_has_continue(&loop->body),
         };
         util_dynarray_init(&lctx.break_states, ctx->mem_ctx);
         util_dynarray_init(&lctx.cont_states, ctx->mem_ctx);

         nir_block *body_last = NULL;
         uint32_t body_end = sm_build_cf_list(ctx, &loop->body, header_state,
                                              &lctx, &body_last);

         if (lctx.needs_latch) {
            uint32_t latch_state = sm_alloc_state(ctx);
            if (body_end != UINT32_MAX) {
               sm_append_phi_copy(ctx, body_end, header_block, body_last);
               struct sm_state *bst = sm_get_state(ctx, body_end);
               bst->term = SM_TERM_JUMP;
               bst->target0 = latch_state;
            }
            util_dynarray_foreach(&lctx.cont_states, uint32_t, cs) {
               sm_get_state(ctx, *cs)->target0 = latch_state;
            }
            struct sm_state *lst = sm_get_state(ctx, latch_state);
            lst->term = SM_TERM_JUMP;
            lst->target0 = header_state;
         } else {
            assert(util_dynarray_num_elements(&lctx.cont_states, uint32_t) == 0);
            if (body_end != UINT32_MAX) {
               sm_append_phi_copy(ctx, body_end, header_block, body_last);
               struct sm_state *bst = sm_get_state(ctx, body_end);
               bst->term = SM_TERM_JUMP;
               bst->target0 = header_state;
            }
         }

         if (util_dynarray_num_elements(&lctx.break_states, uint32_t) > 0) {
            uint32_t exit_state = sm_alloc_state(ctx);
            sm_mark_merge_phis(ctx, exit_block, exit_state);
            util_dynarray_foreach(&lctx.break_states, uint32_t, bs) {
               sm_get_state(ctx, *bs)->target0 = exit_state;
            }
            cur_state = exit_state;
         } else {
            cur_state = UINT32_MAX;
         }
         break;
      }

      default:
         UNREACHABLE("unexpected cf_node type");
      }
   }

   if (last_block_out)
      *last_block_out = last_block;
   return cur_state;
}

static bool
sm_ensure_val_id(struct sm_ctx *ctx, nir_def *def)
{
   if (ctx->val_id[def->index] >= 0)
      return true;
   if (def->num_components > 4 ||
       (def->bit_size != 1 && def->bit_size != 8 &&
        def->bit_size != 16 && def->bit_size != 32 &&
        def->bit_size != 64)) {
      ctx->failed = true;
      return false;
   }
   ctx->val_id[def->index] = (int32_t)(ctx->num_vals++);
   return true;
}

static void
sm_mark_use_val(struct sm_ctx *ctx, nir_def *def, uint32_t use_state,
                uint32_t cur_cf_id)
{
   /* Defs outside the subregion dominate the whole outer_loop directly. */
   if (ctx->def_state[def->index] == UINT32_MAX)
      return;

   nir_instr *parent = nir_def_instr(def);
   if (parent->type == nir_instr_type_load_const ||
       parent->type == nir_instr_type_undef)
      return;

   if (sm_is_remat_intrinsic(parent)) {
      if (cur_cf_id != 0 && ctx->def_cf_id[def->index] == cur_cf_id)
         return;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(parent);
      unsigned num_srcs = nir_intrinsic_infos[intr->intrinsic].num_srcs;
      for (unsigned i = 0; i < num_srcs; ++i)
         sm_mark_use_val(ctx, intr->src[i].ssa, use_state, 0);
      return;
   }

   if (parent->type == nir_instr_type_deref) {
      if (cur_cf_id != 0 && ctx->def_cf_id[def->index] == cur_cf_id)
         return;
      nir_deref_instr *deref = nir_instr_as_deref(parent);
      switch (deref->deref_type) {
      case nir_deref_type_var:
         return;
      case nir_deref_type_struct:
      case nir_deref_type_array_wildcard:
         sm_mark_use_val(ctx, deref->parent.ssa, use_state, 0);
         return;
      case nir_deref_type_array:
      case nir_deref_type_ptr_as_array:
         sm_mark_use_val(ctx, deref->parent.ssa, use_state, 0);
         sm_mark_use_val(ctx, deref->arr.index.ssa, use_state, 0);
         return;
      case nir_deref_type_cast:
         sm_mark_use_val(ctx, deref->parent.ssa, use_state, 0);
         return;
      default:
         ctx->failed = true;
         return;
      }
   }

   if (ctx->def_state[def->index] != use_state || ctx->is_hot_phi[def->index])
      sm_ensure_val_id(ctx, def);
}

struct sm_use_cb_data {
   struct sm_ctx *ctx;
   uint32_t state_id;
   uint32_t cf_id;
   BITSET_WORD *uses_bs;
};

static void
sm_record_use_bitset(struct sm_ctx *ctx, nir_def *def, uint32_t state_id,
                     uint32_t cf_id, BITSET_WORD *uses_bs)
{
   if (ctx->def_state[def->index] == UINT32_MAX)
      return;

   nir_instr *parent = nir_def_instr(def);
   if (parent->type == nir_instr_type_load_const ||
       parent->type == nir_instr_type_undef)
      return;

   if (sm_is_remat_intrinsic(parent)) {
      if (cf_id != 0 && ctx->def_cf_id[def->index] == cf_id)
         return;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(parent);
      unsigned num_srcs = nir_intrinsic_infos[intr->intrinsic].num_srcs;
      for (unsigned i = 0; i < num_srcs; ++i)
         sm_record_use_bitset(ctx, intr->src[i].ssa, state_id, 0, uses_bs);
      return;
   }

   if (parent->type == nir_instr_type_deref) {
      if (cf_id != 0 && ctx->def_cf_id[def->index] == cf_id)
         return;
      nir_deref_instr *deref = nir_instr_as_deref(parent);
      switch (deref->deref_type) {
      case nir_deref_type_var:
         return;
      case nir_deref_type_struct:
      case nir_deref_type_array_wildcard:
         sm_record_use_bitset(ctx, deref->parent.ssa, state_id, 0, uses_bs);
         return;
      case nir_deref_type_array:
      case nir_deref_type_ptr_as_array:
         sm_record_use_bitset(ctx, deref->parent.ssa, state_id, 0, uses_bs);
         sm_record_use_bitset(ctx, deref->arr.index.ssa, state_id, 0, uses_bs);
         return;
      case nir_deref_type_cast:
         sm_record_use_bitset(ctx, deref->parent.ssa, state_id, 0, uses_bs);
         return;
      default:
         return;
      }
   }

   int32_t vid = ctx->val_id[def->index];
   if (vid >= 0 &&
       (ctx->def_state[def->index] != state_id || ctx->is_hot_phi[def->index])) {
      BITSET_SET(uses_bs, (unsigned)vid);
   }
}

static bool
sm_visit_src_cb(nir_src *src, void *_data)
{
   struct sm_use_cb_data *d = _data;
   if (d->uses_bs)
      sm_record_use_bitset(d->ctx, src->ssa, d->state_id, d->cf_id, d->uses_bs);
   else
      sm_mark_use_val(d->ctx, src->ssa, d->state_id, d->cf_id);
   return true;
}

static void
sm_visit_cf_node_if_conds(nir_cf_node *node, nir_foreach_src_cb cb, void *data)
{
   switch (node->type) {
   case nir_cf_node_if: {
      nir_if *nif = nir_cf_node_as_if(node);
      cb(&nif->condition, data);
      foreach_list_typed(nir_cf_node, child, node, &nif->then_list)
         sm_visit_cf_node_if_conds(child, cb, data);
      foreach_list_typed(nir_cf_node, child, node, &nif->else_list)
         sm_visit_cf_node_if_conds(child, cb, data);
      break;
   }
   case nir_cf_node_loop: {
      nir_loop *loop = nir_cf_node_as_loop(node);
      foreach_list_typed(nir_cf_node, child, node, &loop->body)
         sm_visit_cf_node_if_conds(child, cb, data);
      break;
   }
   default:
      break;
   }
}

static void
sm_scan_state_uses(struct sm_ctx *ctx, uint32_t s, BITSET_WORD *uses_bs,
                   BITSET_WORD *defs_bs)
{
   struct sm_state *st = sm_get_state(ctx, s);
   struct sm_use_cb_data cb = {
      .ctx = ctx,
      .state_id = s,
      .cf_id = 0,
      .uses_bs = uses_bs,
   };

   if (st->recv_def && defs_bs) {
      int32_t vid = ctx->val_id[st->recv_def->index];
      if (vid >= 0)
         BITSET_SET(defs_bs, (unsigned)vid);
   }

   util_dynarray_foreach(&st->items, struct sm_item, item) {
      switch (item->kind) {
      case SM_ITEM_INSTR: {
         cb.cf_id = 0;
         nir_foreach_src(item->instr, sm_visit_src_cb, &cb);
         if (defs_bs) {
            nir_def *def = nir_instr_def(item->instr);
            if (def && ctx->val_id[def->index] >= 0)
               BITSET_SET(defs_bs, (unsigned)ctx->val_id[def->index]);
         }
         break;
      }
      case SM_ITEM_CF: {
         cb.cf_id = item->cf.cf_id;
         sm_visit_cf_node_if_conds(item->cf.cf_node, sm_visit_src_cb, &cb);
         nir_foreach_block_in_cf_node(b, item->cf.cf_node) {
            nir_foreach_instr(instr, b) {
               nir_foreach_src(instr, sm_visit_src_cb, &cb);
               if (defs_bs) {
                  nir_def *def = nir_instr_def(instr);
                  if (def && ctx->val_id[def->index] >= 0)
                     BITSET_SET(defs_bs, (unsigned)ctx->val_id[def->index]);
               }
            }
         }
         if (item->cf.join_block) {
            nir_foreach_phi(phi, item->cf.join_block) {
               nir_foreach_src(&phi->instr, sm_visit_src_cb, &cb);
               if (defs_bs && ctx->val_id[phi->def.index] >= 0)
                  BITSET_SET(defs_bs, (unsigned)ctx->val_id[phi->def.index]);
            }
         }
         break;
      }
      case SM_ITEM_PHI_COPY: {
         for (unsigned i = 0; i < item->phi_copy.count; ++i) {
            nir_def *pdef = item->phi_copy.pairs[i].phi_def;
            nir_def *sdef = item->phi_copy.pairs[i].src_def;
            if (uses_bs) {
               sm_record_use_bitset(ctx, sdef, s, 0, uses_bs);
            } else {
               sm_mark_use_val(ctx, sdef, s, 0);
               if (!sm_ensure_val_id(ctx, pdef))
                  return;
            }
            if (defs_bs && ctx->val_id[pdef->index] >= 0)
               BITSET_SET(defs_bs, (unsigned)ctx->val_id[pdef->index]);
         }
         break;
      }
      }
   }

   if (st->term == SM_TERM_BRANCH) {
      if (uses_bs)
         sm_record_use_bitset(ctx, st->cond, s, 0, uses_bs);
      else
         sm_mark_use_val(ctx, st->cond, s, 0);
   } else if (st->term == SM_TERM_FP64_CALL) {
      for (unsigned i = 0; i < 2; ++i) {
         if (uses_bs)
            sm_record_use_bitset(ctx, st->call->src[i].src.ssa, s, 0, uses_bs);
         else
            sm_mark_use_val(ctx, st->call->src[i].src.ssa, s, 0);
      }
   }
}

static const struct glsl_type *
sm_slot_glsl_type(unsigned bit_size, unsigned num_components)
{
   enum glsl_base_type base;
   switch (bit_size) {
   case 1:  base = GLSL_TYPE_BOOL; break;
   case 8:  base = GLSL_TYPE_UINT8; break;
   case 16: base = GLSL_TYPE_UINT16; break;
   case 32: base = GLSL_TYPE_UINT; break;
   case 64: base = GLSL_TYPE_UINT64; break;
   default: UNREACHABLE("unsupported slot bit size");
   }
   return glsl_vector_type(base, num_components);
}

static bool
sm_color_slots(struct sm_ctx *ctx)
{
   const uint32_t num_states =
      util_dynarray_num_elements(&ctx->states, struct sm_state);

   /* Mark any def produced inside the subregion and used outside it. */
   if (ctx->is_subregion) {
      for (unsigned idx = 0; idx < ctx->ssa_alloc; ++idx) {
         if (ctx->def_state[idx] == UINT32_MAX)
            continue;
         nir_def *def = ctx->ssa_defs[idx];
         bool ext_use = false;
         nir_foreach_use_including_if(src, def) {
            nir_block *ub = nir_src_is_if(src)
               ? nir_cf_node_as_block(nir_cf_node_prev(&nir_src_use_if(src)->cf_node))
               : nir_src_use_instr(src)->block;
            if (!_mesa_set_search(ctx->region_blocks, ub)) {
               ext_use = true;
               break;
            }
         }
         if (ext_use) {
            nir_instr *def_instr = nir_def_instr(def);
            if (def_instr->type == nir_instr_type_deref ||
                sm_is_must_chase_intrinsic(def_instr)) {
               ctx->failed = true;
               return false;
            }
            ctx->is_exported[idx] = true;
            if (!sm_ensure_val_id(ctx, def))
               return false;
         }
      }
   }

   for (uint32_t s = 0; s < num_states; ++s) {
      sm_scan_state_uses(ctx, s, NULL, NULL);
      if (ctx->failed)
         return false;
   }

   if (ctx->num_vals == 0)
      return true;

   const unsigned V = ctx->num_vals;
   ctx->val_ssa_index = ralloc_array(ctx->mem_ctx, uint32_t, V);
   for (unsigned idx = 0; idx < ctx->ssa_alloc; ++idx) {
      if (ctx->val_id[idx] >= 0)
         ctx->val_ssa_index[ctx->val_id[idx]] = idx;
   }

   const unsigned v_words = BITSET_WORDS(V);
   BITSET_WORD *uses = rzalloc_array(ctx->mem_ctx, BITSET_WORD, num_states * v_words);
   BITSET_WORD *defs = rzalloc_array(ctx->mem_ctx, BITSET_WORD, num_states * v_words);
   BITSET_WORD *live_in = rzalloc_array(ctx->mem_ctx, BITSET_WORD, num_states * v_words);
   BITSET_WORD *live_out = rzalloc_array(ctx->mem_ctx, BITSET_WORD, num_states * v_words);
   BITSET_WORD *exit_live = rzalloc_array(ctx->mem_ctx, BITSET_WORD, v_words);

   for (unsigned v = 0; v < V; ++v) {
      if (ctx->is_exported[ctx->val_ssa_index[v]])
         BITSET_SET(exit_live, v);
   }

   for (uint32_t s = 0; s < num_states; ++s) {
      sm_scan_state_uses(ctx, s, uses + s * v_words, defs + s * v_words);
   }

   /* Standard backward dataflow liveness over the state graph. Exported
    * values are live at SM_PC_DONE (virtual exit state num_states). */
   bool changed;
   do {
      changed = false;
      for (int64_t s = (int64_t)num_states - 1; s >= 0; --s) {
         struct sm_state *st = sm_get_state(ctx, (uint32_t)s);
         BITSET_WORD *out = live_out + s * v_words;
         BITSET_WORD *in = live_in + s * v_words;
         BITSET_WORD *u = uses + s * v_words;
         BITSET_WORD *d = defs + s * v_words;

         uint32_t succs[2] = { SM_PC_DONE, SM_PC_DONE };
         unsigned nsucc = 0;
         bool reaches_done = false;
         if (st->term == SM_TERM_JUMP || st->term == SM_TERM_FP64_CALL) {
            if (st->target0 == SM_PC_DONE)
               reaches_done = true;
            else
               succs[nsucc++] = st->target0;
         } else if (st->term == SM_TERM_BRANCH) {
            if (st->target0 == SM_PC_DONE)
               reaches_done = true;
            else
               succs[nsucc++] = st->target0;
            if (st->target1 == SM_PC_DONE)
               reaches_done = true;
            else if (st->target1 != st->target0)
               succs[nsucc++] = st->target1;
         } else {
            reaches_done = true;
         }

         for (unsigned w = 0; w < v_words; ++w) {
            BITSET_WORD new_out = reaches_done ? exit_live[w] : 0;
            for (unsigned k = 0; k < nsucc; ++k)
               new_out |= live_in[succs[k] * v_words + w];
            BITSET_WORD new_in = u[w] | (new_out & ~d[w]);
            if (new_out != out[w] || new_in != in[w]) {
               out[w] = new_out;
               in[w] = new_in;
               changed = true;
            }
         }
      }
   } while (changed);

   /* Include virtual exit slot `num_states` so exported values never share
    * slots with each other at region exit. */
   const unsigned s_words = BITSET_WORDS(num_states + 1);
   BITSET_WORD *active = rzalloc_array(ctx->mem_ctx, BITSET_WORD, V * s_words);

   for (uint32_t s = 0; s < num_states; ++s) {
      BITSET_WORD *u = uses + s * v_words;
      BITSET_WORD *d = defs + s * v_words;
      BITSET_WORD *in = live_in + s * v_words;
      BITSET_WORD *out = live_out + s * v_words;
      for (unsigned w = 0; w < v_words; ++w) {
         BITSET_WORD mask = u[w] | d[w] | in[w] | out[w];
         while (mask) {
            unsigned bit = ffsll(mask) - 1;
            mask &= ~(BITSET_WORD)(1ull << bit);
            unsigned vid = w * BITSET_WORDBITS + bit;
            BITSET_SET(active + vid * s_words, s);
         }
      }
   }
   for (unsigned v = 0; v < V; ++v) {
      if (ctx->is_exported[ctx->val_ssa_index[v]])
         BITSET_SET(active + v * s_words, num_states);
   }

   ctx->val_slot = ralloc_array(ctx->mem_ctx, int32_t, V);
   util_dynarray_init(&ctx->slots, ctx->mem_ctx);

   for (unsigned v = 0; v < V; ++v) {
      nir_def *def = ctx->ssa_defs[ctx->val_ssa_index[v]];
      BITSET_WORD *v_act = active + v * s_words;
      int32_t found = -1;

      unsigned nslots = util_dynarray_num_elements(&ctx->slots, struct sm_slot);
      for (unsigned k = 0; k < nslots; ++k) {
         struct sm_slot *sl = util_dynarray_element(&ctx->slots, struct sm_slot, k);
         if (sl->bit_size != def->bit_size ||
             sl->num_components != def->num_components)
            continue;
         bool conflict = false;
         for (unsigned w = 0; w < s_words; ++w) {
            if (sl->occupied_states[w] & v_act[w]) {
               conflict = true;
               break;
            }
         }
         if (!conflict) {
            for (unsigned w = 0; w < s_words; ++w)
               sl->occupied_states[w] |= v_act[w];
            found = (int32_t)k;
            break;
         }
      }

      if (found < 0) {
         struct sm_slot sl = {
            .bit_size = def->bit_size,
            .num_components = def->num_components,
            .var = nir_local_variable_create(
               ctx->impl,
               sm_slot_glsl_type(def->bit_size, def->num_components),
               "fp64_sm_slot"),
            .occupied_states = ralloc_array(ctx->mem_ctx, BITSET_WORD, s_words),
         };
         memcpy(sl.occupied_states, v_act, s_words * sizeof(BITSET_WORD));
         found = (int32_t)nslots;
         util_dynarray_append_typed(&ctx->slots, struct sm_slot, sl);
      }

      ctx->val_slot[v] = found;
   }

   return true;
}

static nir_variable *
sm_def_slot_var(struct sm_ctx *ctx, const nir_def *def)
{
   int32_t vid = ctx->val_id[def->index];
   if (vid < 0)
      return NULL;
   struct sm_slot *sl =
      util_dynarray_element(&ctx->slots, struct sm_slot, ctx->val_slot[vid]);
   return sl->var;
}

static nir_def *
sm_resolve_src(nir_builder *b, struct sm_ctx *ctx, nir_def *orig)
{
   /* External SSA defs dominate the entire outlined subregion directly. */
   if (ctx->def_state[orig->index] == UINT32_MAX)
      return orig;

   if (ctx->local_gen[orig->index] == ctx->cur_gen)
      return ctx->local_def[orig->index];

   nir_def *res = NULL;
   nir_instr *parent = nir_def_instr(orig);
   if (sm_is_remat_intrinsic(parent)) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(parent);
      unsigned num_srcs = nir_intrinsic_infos[intr->intrinsic].num_srcs;
      nir_def *resolved_srcs[NIR_MAX_VEC_COMPONENTS];
      assert(num_srcs <= ARRAY_SIZE(resolved_srcs));
      if (num_srcs > 0) {
         nir_def **orig_s = ctx->orig_srcs[orig->index];
         assert(orig_s != NULL);
         for (unsigned i = 0; i < num_srcs; ++i)
            resolved_srcs[i] = sm_resolve_src(b, ctx, orig_s[i]);
      }

      nir_intrinsic_instr *clone =
         nir_instr_as_intrinsic(nir_instr_clone(ctx->nir, parent));
      for (unsigned i = 0; i < num_srcs; ++i)
         clone->src[i] = nir_src_for_ssa(resolved_srcs[i]);
      nir_builder_instr_insert(b, &clone->instr);
      res = &clone->def;
      ctx->local_def[orig->index] = res;
      ctx->local_gen[orig->index] = ctx->cur_gen;
      return res;
   }

   switch (parent->type) {
   case nir_instr_type_load_const: {
      nir_load_const_instr *lc = nir_instr_as_load_const(parent);
      res = nir_build_imm(b, lc->def.num_components, lc->def.bit_size, lc->value);
      break;
   }
   case nir_instr_type_undef:
      res = nir_undef(b, orig->num_components, orig->bit_size);
      break;
   case nir_instr_type_deref: {
      nir_deref_instr *deref = nir_instr_as_deref(parent);
      nir_def **orig_s = ctx->orig_srcs[orig->index];
      switch (deref->deref_type) {
      case nir_deref_type_var:
         res = &nir_build_deref_var(b, deref->var)->def;
         break;
      case nir_deref_type_struct: {
         assert(orig_s != NULL);
         nir_deref_instr *dp =
            nir_src_as_deref(nir_src_for_ssa(sm_resolve_src(b, ctx, orig_s[0])));
         res = &nir_build_deref_struct(b, dp, deref->strct.index)->def;
         break;
      }
      case nir_deref_type_array: {
         assert(orig_s != NULL);
         nir_deref_instr *dp =
            nir_src_as_deref(nir_src_for_ssa(sm_resolve_src(b, ctx, orig_s[0])));
         nir_def *idx = sm_resolve_src(b, ctx, orig_s[1]);
         res = &nir_build_deref_array(b, dp, idx)->def;
         break;
      }
      case nir_deref_type_array_wildcard: {
         assert(orig_s != NULL);
         nir_deref_instr *dp =
            nir_src_as_deref(nir_src_for_ssa(sm_resolve_src(b, ctx, orig_s[0])));
         res = &nir_build_deref_array_wildcard(b, dp)->def;
         break;
      }
      case nir_deref_type_ptr_as_array: {
         assert(orig_s != NULL);
         nir_deref_instr *dp =
            nir_src_as_deref(nir_src_for_ssa(sm_resolve_src(b, ctx, orig_s[0])));
         nir_def *idx = sm_resolve_src(b, ctx, orig_s[1]);
         res = &nir_build_deref_ptr_as_array(b, dp, idx)->def;
         break;
      }
      case nir_deref_type_cast: {
         assert(orig_s != NULL);
         nir_def *dp = sm_resolve_src(b, ctx, orig_s[0]);
         res = &nir_build_deref_cast_with_alignment(
            b, dp, deref->modes, deref->type, deref->cast.ptr_stride,
            deref->cast.align_mul, deref->cast.align_offset)->def;
         break;
      }
      default:
         UNREACHABLE("unhandled deref type");
      }
      break;
   }
   default: {
      nir_variable *var = sm_def_slot_var(ctx, orig);
      assert(var != NULL);
      res = nir_load_var(b, var);
      break;
   }
   }

   ctx->local_def[orig->index] = res;
   ctx->local_gen[orig->index] = ctx->cur_gen;
   return res;
}

struct sm_rewrite_data {
   nir_builder *b;
   struct sm_ctx *ctx;
   uint32_t cf_id;
};

static bool
sm_rewrite_src_cb(nir_src *src, void *_data)
{
   struct sm_rewrite_data *d = _data;
   nir_def *orig = src->ssa;
   if (d->cf_id != 0 && d->ctx->def_cf_id[orig->index] == d->cf_id)
      return true;
   nir_def *rep = sm_resolve_src(d->b, d->ctx, orig);
   if (rep != orig)
      nir_src_rewrite(src, rep);
   return true;
}

static void
sm_emit_state(nir_builder *b, struct sm_ctx *ctx, uint32_t s)
{
   struct sm_state *st = sm_get_state(ctx, s);
   ctx->cur_gen = s + 1;

   if (st->recv_def) {
      nir_def *res = nir_load_var(b, ctx->res_var);
      ctx->local_def[st->recv_def->index] = res;
      ctx->local_gen[st->recv_def->index] = ctx->cur_gen;
      nir_variable *var = sm_def_slot_var(ctx, st->recv_def);
      if (var)
         nir_store_var(b, var, res, 1);
   }

   util_dynarray_foreach(&st->items, struct sm_item, item) {
      switch (item->kind) {
      case SM_ITEM_INSTR: {
         struct sm_rewrite_data rw = { .b = b, .ctx = ctx, .cf_id = 0 };
         nir_foreach_src(item->instr, sm_rewrite_src_cb, &rw);
         nir_instr_remove(item->instr);
         nir_builder_instr_insert(b, item->instr);
         nir_def *def = nir_instr_def(item->instr);
         if (def) {
            ctx->local_def[def->index] = def;
            ctx->local_gen[def->index] = ctx->cur_gen;
            nir_variable *var = sm_def_slot_var(ctx, def);
            if (var)
               nir_store_var(b, var, def, BITFIELD_MASK(def->num_components));
         }
         break;
      }

      case SM_ITEM_CF: {
         struct sm_rewrite_data rw = {
            .b = b,
            .ctx = ctx,
            .cf_id = item->cf.cf_id,
         };
         sm_visit_cf_node_if_conds(item->cf.cf_node, sm_rewrite_src_cb, &rw);
         nir_foreach_block_in_cf_node(blk, item->cf.cf_node) {
            nir_foreach_instr(instr, blk) {
               nir_foreach_src(instr, sm_rewrite_src_cb, &rw);
            }
         }
         if (item->cf.join_block) {
            nir_foreach_phi(phi, item->cf.join_block) {
               nir_foreach_src(&phi->instr, sm_rewrite_src_cb, &rw);
            }
         }

         struct util_dynarray exported_defs;
         util_dynarray_init(&exported_defs, ctx->mem_ctx);
         nir_foreach_block_in_cf_node(blk, item->cf.cf_node) {
            nir_foreach_instr(instr, blk) {
               nir_def *def = nir_instr_def(instr);
               if (def) {
                  ctx->local_def[def->index] = def;
                  ctx->local_gen[def->index] = ctx->cur_gen;
                  if (sm_def_slot_var(ctx, def))
                     util_dynarray_append_typed(&exported_defs, nir_def *, def);
               }
            }
         }
         if (item->cf.join_block) {
            nir_foreach_phi(phi, item->cf.join_block) {
               ctx->local_def[phi->def.index] = &phi->def;
               ctx->local_gen[phi->def.index] = ctx->cur_gen;
               if (sm_def_slot_var(ctx, &phi->def))
                  util_dynarray_append_typed(&exported_defs, nir_def *, &phi->def);
            }
         }

         nir_cf_list sub;
         nir_cursor end_cur = item->cf.join_block
            ? nir_after_phis(item->cf.join_block)
            : nir_after_cf_node(item->cf.cf_node);
         nir_cf_extract(&sub, nir_before_cf_node(item->cf.cf_node), end_cur);
         b->cursor = nir_cf_reinsert(&sub, b->cursor);

         util_dynarray_foreach(&exported_defs, nir_def *, dp) {
            nir_def *def = *dp;
            nir_variable *var = sm_def_slot_var(ctx, def);
            nir_store_var(b, var, def, BITFIELD_MASK(def->num_components));
         }
         break;
      }

      case SM_ITEM_PHI_COPY: {
         const unsigned count = item->phi_copy.count;
         nir_def **vals = ralloc_array(ctx->mem_ctx, nir_def *, count);
         for (unsigned i = 0; i < count; ++i)
            vals[i] = sm_resolve_src(b, ctx, item->phi_copy.pairs[i].src_def);
         for (unsigned i = 0; i < count; ++i) {
            nir_def *pdef = item->phi_copy.pairs[i].phi_def;
            nir_variable *var = sm_def_slot_var(ctx, pdef);
            assert(var != NULL);
            nir_store_var(b, var, vals[i], BITFIELD_MASK(pdef->num_components));
         }
         break;
      }
      }
   }

   switch (st->term) {
   case SM_TERM_JUMP:
      nir_store_var(b, ctx->pc_var, nir_imm_int(b, st->target0), 1);
      break;
   case SM_TERM_BRANCH: {
      nir_def *cond = sm_resolve_src(b, ctx, st->cond);
      nir_def *next = nir_bcsel(b, cond, nir_imm_int(b, st->target0),
                                nir_imm_int(b, st->target1));
      nir_store_var(b, ctx->pc_var, next, 1);
      break;
   }
   case SM_TERM_FP64_CALL: {
      nir_alu_instr *alu = st->call;
      nir_def *a0 = nir_channel(b, sm_resolve_src(b, ctx, alu->src[0].src.ssa),
                                alu->src[0].swizzle[0]);
      nir_def *a1 = nir_channel(b, sm_resolve_src(b, ctx, alu->src[1].src.ssa),
                                alu->src[1].swizzle[0]);
      uint32_t op_id = alu->op == nir_op_fadd ? SM_FP64_OP_FADD : SM_FP64_OP_FMUL;
      nir_store_var(b, ctx->arg0_var, a0, 1);
      nir_store_var(b, ctx->arg1_var, a1, 1);
      nir_store_var(b, ctx->op_var, nir_imm_int(b, op_id), 1);
      nir_store_var(b, ctx->pc_var, nir_imm_int(b, st->target0), 1);
      break;
   }
   case SM_TERM_NONE:
      nir_store_var(b, ctx->pc_var, nir_imm_int(b, SM_PC_DONE), 1);
      break;
   }
}

static void
sm_emit_binary_dispatch(nir_builder *b, struct sm_ctx *ctx, nir_def *exec_pc,
                        uint32_t lo, uint32_t hi)
{
   if (lo == hi) {
      sm_emit_state(b, ctx, lo);
      return;
   }

   uint32_t mid = lo + (hi - lo) / 2;
   nir_push_if(b, nir_ule_imm(b, exec_pc, mid));
   sm_emit_binary_dispatch(b, ctx, exec_pc, lo, mid);
   nir_push_else(b, NULL);
   sm_emit_binary_dispatch(b, ctx, exec_pc, mid + 1, hi);
   nir_pop_if(b, NULL);
}

struct sm_fp64_counts {
   unsigned fadd;
   unsigned fmul;
   unsigned fmad;
   unsigned direct_ops; /* heavy ops in top-level blocks of cf_list */
};

static struct sm_fp64_counts
sm_count_cf_list_ops(struct exec_list *cf_list)
{
   struct sm_fp64_counts c = {0};
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_block) {
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->def.bit_size != 64 || alu->def.num_components != 1)
               continue;
            if (alu->op == nir_op_fadd) { c.fadd++; c.direct_ops++; }
            else if (alu->op == nir_op_fmul) { c.fmul++; c.direct_ops++; }
            else if (alu->op == nir_op_fmad) { c.fmad++; c.direct_ops += 2; }
         }
      } else {
         nir_foreach_block_in_cf_node(block, node) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->def.bit_size != 64 || alu->def.num_components != 1)
                  continue;
               if (alu->op == nir_op_fadd) c.fadd++;
               else if (alu->op == nir_op_fmul) c.fmul++;
               else if (alu->op == nir_op_fmad) c.fmad++;
            }
         }
      }
   }
   return c;
}

static bool
sm_cf_list_has_escaping_jump(struct exec_list *cf_list, bool in_loop)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_instr *last = nir_block_last_instr(nir_cf_node_as_block(node));
         if (last && last->type == nir_instr_type_jump) {
            nir_jump_type jt = nir_instr_as_jump(last)->type;
            if (jt == nir_jump_return || jt == nir_jump_halt)
               return true;
            if (!in_loop && (jt == nir_jump_break || jt == nir_jump_continue))
               return true;
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (sm_cf_list_has_escaping_jump(&nif->then_list, in_loop) ||
             sm_cf_list_has_escaping_jump(&nif->else_list, in_loop))
            return true;
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (sm_cf_list_has_escaping_jump(&loop->body, true))
            return true;
         break;
      }
      default:
         break;
      }
   }
   return false;
}

static bool
sm_outline_single_region(nir_shader *nir, nir_function_impl *impl,
                         struct exec_list *cf_list, bool is_subregion)
{
   if (is_subregion && sm_cf_list_has_escaping_jump(cf_list, false))
      return false;

   struct sm_fp64_counts counts = sm_count_cf_list_ops(cf_list);
   if (counts.fadd + counts.fmad < FP64_OUTLINE_TRIGGER_THRESHOLD &&
       counts.fmul + counts.fmad < FP64_OUTLINE_TRIGGER_THRESHOLD)
      return false;

   const bool outline_fadd =
      (counts.fadd + counts.fmad) >= FP64_OUTLINE_MIN_PER_OP;
   const bool outline_fmul =
      (counts.fmul + counts.fmad) >= FP64_OUTLINE_MIN_PER_OP;

   nir_index_ssa_defs(impl);

   void *mem_ctx = ralloc_context(NULL);
   struct sm_ctx ctx = {
      .mem_ctx = mem_ctx,
      .nir = nir,
      .impl = impl,
      .root_cf_list = cf_list,
      .is_subregion = is_subregion,
      .outline_fadd = outline_fadd,
      .outline_fmul = outline_fmul,
      .hot_cf = _mesa_pointer_set_create(mem_ctx),
      .region_blocks = _mesa_pointer_set_create(mem_ctx),
      .ssa_alloc = impl->ssa_alloc,
   };
   util_dynarray_init(&ctx.states, mem_ctx);
   sm_collect_region_blocks(cf_list, ctx.region_blocks);

   if (!sm_mark_hot_cf_list(&ctx, cf_list, false, NULL) || ctx.failed) {
      ralloc_free(mem_ctx);
      return false;
   }
   sm_promote_escaping_ifs(&ctx, cf_list, false);

   ctx.def_state = ralloc_array(mem_ctx, uint32_t, ctx.ssa_alloc);
   ctx.def_cf_id = rzalloc_array(mem_ctx, uint32_t, ctx.ssa_alloc);
   ctx.ssa_defs = rzalloc_array(mem_ctx, nir_def *, ctx.ssa_alloc);
   ctx.is_hot_phi = rzalloc_array(mem_ctx, bool, ctx.ssa_alloc);
   ctx.is_exported = rzalloc_array(mem_ctx, bool, ctx.ssa_alloc);
   ctx.val_id = ralloc_array(mem_ctx, int32_t, ctx.ssa_alloc);
   memset(ctx.def_state, 0xff, ctx.ssa_alloc * sizeof(uint32_t));
   memset(ctx.val_id, 0xff, ctx.ssa_alloc * sizeof(int32_t));

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (def)
            ctx.ssa_defs[def->index] = def;
      }
   }

   /* Pass 1: build flat preorder states. */
   uint32_t entry_state = sm_alloc_state(&ctx);
   uint32_t end_state = sm_build_cf_list(&ctx, cf_list, entry_state, NULL, NULL);
   if (end_state != UINT32_MAX) {
      struct sm_state *est = sm_get_state(&ctx, end_state);
      est->term = SM_TERM_JUMP;
      est->target0 = SM_PC_DONE;
   }

   /* Pass 2: exact dataflow liveness + slot coloring. */
   if (!sm_color_slots(&ctx)) {
      ralloc_free(mem_ctx);
      return false;
   }


   /* Pass 3: emit outer state-machine loop right before the old region, move
    * instructions and intact CF subtrees into it, rewrite exported defs, then
    * delete the old region tail. */
   ctx.pc_var = nir_local_variable_create(impl, glsl_uint_type(), "fp64_sm_pc");
   ctx.op_var = nir_local_variable_create(impl, glsl_uint_type(), "fp64_sm_op");
   ctx.arg0_var = nir_local_variable_create(impl, glsl_uint64_t_type(), "fp64_sm_a0");
   ctx.arg1_var = nir_local_variable_create(impl, glsl_uint64_t_type(), "fp64_sm_a1");
   ctx.res_var = nir_local_variable_create(impl, glsl_uint64_t_type(), "fp64_sm_res");

   ctx.orig_srcs = rzalloc_array(mem_ctx, nir_def **, ctx.ssa_alloc);
   for (unsigned idx = 0; idx < ctx.ssa_alloc; ++idx) {
      if (ctx.def_state[idx] == UINT32_MAX)
         continue;
      nir_instr *instr = nir_def_instr(ctx.ssa_defs[idx]);
      if (instr->type == nir_instr_type_deref) {
         nir_deref_instr *deref = nir_instr_as_deref(instr);
         switch (deref->deref_type) {
         case nir_deref_type_struct:
         case nir_deref_type_array_wildcard:
         case nir_deref_type_cast: {
            nir_def **s = ralloc_array(mem_ctx, nir_def *, 1);
            s[0] = deref->parent.ssa;
            ctx.orig_srcs[idx] = s;
            break;
         }
         case nir_deref_type_array:
         case nir_deref_type_ptr_as_array: {
            nir_def **s = ralloc_array(mem_ctx, nir_def *, 2);
            s[0] = deref->parent.ssa;
            s[1] = deref->arr.index.ssa;
            ctx.orig_srcs[idx] = s;
            break;
         }
         default:
            break;
         }
      } else if (sm_is_remat_intrinsic(instr)) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         unsigned num_srcs = nir_intrinsic_infos[intr->intrinsic].num_srcs;
         if (num_srcs > 0) {
            nir_def **s = ralloc_array(mem_ctx, nir_def *, num_srcs);
            for (unsigned i = 0; i < num_srcs; ++i)
               s[i] = intr->src[i].ssa;
            ctx.orig_srcs[idx] = s;
         }
      }
   }

   ctx.local_def = rzalloc_array(mem_ctx, nir_def *, ctx.ssa_alloc);
   ctx.local_gen = rzalloc_array(mem_ctx, uint32_t, ctx.ssa_alloc);

   const uint32_t num_states =
      util_dynarray_num_elements(&ctx.states, struct sm_state);

   nir_builder b = nir_builder_at(nir_before_cf_list(cf_list));
   nir_store_var(&b, ctx.pc_var, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, ctx.op_var, nir_imm_int(&b, SM_FP64_OP_NONE), 1);

   nir_loop *outer_loop = nir_push_loop(&b);
   outer_loop->control = nir_loop_control_dont_unroll;
   {
      nir_def *cur_pc = nir_load_var(&b, ctx.pc_var);
      nir_def *exec_pc =
         nir_reduce(&b, cur_pc, .reduction_op = nir_op_umin, .cluster_size = 0);
      nir_break_if(&b, nir_ieq_imm(&b, exec_pc, SM_PC_DONE));

      nir_push_if(&b, nir_ieq(&b, cur_pc, exec_pc));
      sm_emit_binary_dispatch(&b, &ctx, exec_pc, 0, num_states - 1);
      nir_pop_if(&b, NULL);

      nir_def *op = nir_load_var(&b, ctx.op_var);
      nir_push_if(&b, nir_ine_imm(&b, op, SM_FP64_OP_NONE));
      {
         nir_def *a0 = nir_load_var(&b, ctx.arg0_var);
         nir_def *a1 = nir_load_var(&b, ctx.arg1_var);
         if (outline_fadd && outline_fmul) {
            nir_push_if(&b, nir_ieq_imm(&b, op, SM_FP64_OP_FADD));
            {
               b.fp_math_ctrl = nir_fp_exact;
               nir_store_var(&b, ctx.res_var, nir_fadd(&b, a0, a1), 1);
            }
            nir_push_else(&b, NULL);
            {
               b.fp_math_ctrl = nir_fp_exact;
               nir_store_var(&b, ctx.res_var, nir_fmul(&b, a0, a1), 1);
            }
            nir_pop_if(&b, NULL);
         } else {
            b.fp_math_ctrl = nir_fp_exact;
            nir_def *r = outline_fadd ? nir_fadd(&b, a0, a1)
                                      : nir_fmul(&b, a0, a1);
            nir_store_var(&b, ctx.res_var, r, 1);
         }
         nir_store_var(&b, ctx.op_var, nir_imm_int(&b, SM_FP64_OP_NONE), 1);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_loop(&b, outer_loop);

   /* Reload exported defs right after outer_loop and rewrite all external uses
    * before deleting the emptied original region tail. */
   if (is_subregion) {
      nir_foreach_block_in_cf_node(blk, &outer_loop->cf_node)
         _mesa_set_add(ctx.region_blocks, blk);

      b.cursor = nir_after_cf_node(&outer_loop->cf_node);
      for (unsigned idx = 0; idx < ctx.ssa_alloc; ++idx) {
         if (!ctx.is_exported[idx])
            continue;
         nir_def *orig = ctx.ssa_defs[idx];
         nir_variable *var = sm_def_slot_var(&ctx, orig);
         assert(var != NULL);
         nir_def *reloaded = nir_load_var(&b, var);
         nir_foreach_use_including_if_safe(src, orig) {
            nir_block *ub = nir_src_is_if(src)
               ? nir_cf_node_as_block(nir_cf_node_prev(&nir_src_use_if(src)->cf_node))
               : nir_src_use_instr(src)->block;
            if (!_mesa_set_search(ctx.region_blocks, ub))
               nir_src_rewrite(src, reloaded);
         }
      }
   }

   /* Delete the emptied original CF tree after outer_loop (and after exported
    * reloads). */
   nir_cf_list old_tail;
   nir_cursor tail_start = is_subregion
      ? b.cursor
      : nir_after_cf_node(&outer_loop->cf_node);
   nir_cf_extract(&old_tail, tail_start, nir_after_cf_list(cf_list));
   nir_cf_delete(&old_tail);

   nir_progress(true, impl, nir_metadata_none);
   ralloc_free(mem_ctx);
   return true;
}

/* Decide whether to descend into self-contained heavy subregions (e.g., stages
 * inside a continuation dispatcher loop) or outline cf_list as a whole. */
static bool
sm_outline_cf_list_recursive(nir_shader *nir, nir_function_impl *impl,
                             struct exec_list *cf_list, bool is_subregion,
                             bool allow_outline_self)
{
   struct sm_fp64_counts total = sm_count_cf_list_ops(cf_list);
   if (total.fadd + total.fmad < FP64_OUTLINE_TRIGGER_THRESHOLD &&
       total.fmul + total.fmad < FP64_OUTLINE_TRIGGER_THRESHOLD)
      return false;

   /* If this cf_list has no direct FP64 ops of its own and every heavy child
    * branch is a self-contained region with >= DESCEND_THRESHOLD ops (or tiny),
    * descend so outer dispatcher state is kept out of the inner state machines. */
   if (total.direct_ops == 0) {
      bool can_descend = false;
      bool bad_child = false;

      foreach_list_typed(nir_cf_node, node, node, cf_list) {
         if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            struct exec_list *lists[2] = { &nif->then_list, &nif->else_list };
            for (unsigned i = 0; i < 2; ++i) {
               struct sm_fp64_counts c = sm_count_cf_list_ops(lists[i]);
               unsigned h = c.fadd + c.fmul + 2 * c.fmad;
               if (h == 0)
                  continue;
               if (h >= FP64_OUTLINE_DESCEND_THRESHOLD &&
                   !sm_cf_list_has_escaping_jump(lists[i], false)) {
                  can_descend = true;
               } else if (h >= FP64_OUTLINE_TRIGGER_THRESHOLD) {
                  bad_child = true;
               }
            }
         } else if (node->type == nir_cf_node_loop) {
            nir_loop *loop = nir_cf_node_as_loop(node);
            struct sm_fp64_counts c = sm_count_cf_list_ops(&loop->body);
            unsigned h = c.fadd + c.fmul + 2 * c.fmad;
            if (h == 0)
               continue;
            /* Descend into a loop body only if it contains no direct ops of
             * its own (e.g. a top-level scheduler loop dispatching stages). */
            if (c.direct_ops == 0 && h >= FP64_OUTLINE_DESCEND_THRESHOLD) {
               can_descend = true;
            } else {
               bad_child = true;
            }
         }
      }

      if (can_descend && !bad_child) {
         bool progress = false;
         foreach_list_typed(nir_cf_node, node, node, cf_list) {
            if (node->type == nir_cf_node_if) {
               nir_if *nif = nir_cf_node_as_if(node);
               progress |= sm_outline_cf_list_recursive(nir, impl, &nif->then_list, true, true);
               progress |= sm_outline_cf_list_recursive(nir, impl, &nif->else_list, true, true);
            } else if (node->type == nir_cf_node_loop) {
               nir_loop *loop = nir_cf_node_as_loop(node);
               /* Never outline loop->body directly as a subregion (its first
                * block may carry loop-header phis); only descend into its
                * child branches. */
               progress |= sm_outline_cf_list_recursive(nir, impl, &loop->body, true, false);
            }
         }
         if (progress)
            return true;
      }
   }

   if (!allow_outline_self)
      return false;

   return sm_outline_single_region(nir, impl, cf_list, is_subregion);
}

/* Component c of an output value, for a store behind the loop. Constants are
 * built again there. nir_lower_io() splits a double only at the store: take it
 * whole and split it behind the loop, or the loop holds both. */
static nir_def *
sm_rebuild_output(nir_builder *b, nir_def *value, unsigned c)
{
   nir_scalar s = nir_scalar_resolved(value, c);
   if (nir_def_instr(s.def)->type == nir_instr_type_undef)
      return nir_undef(b, 1, value->bit_size);
   if (nir_scalar_is_const(s))
      return nir_imm_intN_t(b, nir_scalar_as_uint(s), value->bit_size);
   if (!nir_scalar_is_alu(s))
      return nir_mov_scalar(b, s);

   unsigned half;
   switch (nir_scalar_alu_op(s)) {
   case nir_op_unpack_64_2x32:
      half = s.comp;
      break;
   case nir_op_unpack_64_2x32_split_x:
      half = 0;
      break;
   case nir_op_unpack_64_2x32_split_y:
      half = 1;
      break;
   default:
      return nir_mov_scalar(b, s);
   }
   nir_def *whole = nir_mov_scalar(b, nir_scalar_chase_alu_src(s, 0));
   return half ? nir_unpack_64_2x32_split_y(b, whole)
               : nir_unpack_64_2x32_split_x(b, whole);
}

/* Main runs inside the state-machine loop, but a vertex program writes its
 * outputs in one bundle at the end (agx3_g17p_vertex_output_count()). Move the
 * output stores of a vertex or evaluation shader to the end of main and cut
 * them off into tail. What they read of main is then exported from the loop
 * like any other value of a subregion.
 *
 * nir_lower_io_vars_to_temporaries() left every store at the top level and at
 * a constant offset, and returns are lowered. In any other shader the place of
 * a store matters: then cut nothing. */
static bool
sm_cut_outputs(nir_function_impl *impl, nir_cf_list *tail)
{
   if (sm_cf_list_has_escaping_jump(&impl->body, false))
      return false;

   struct util_dynarray stores = UTIL_DYNARRAY_INIT;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
         if (store->intrinsic != nir_intrinsic_store_output)
            continue;
         if (block->cf_node.parent->type != nir_cf_node_function ||
             !nir_src_is_const(store->src[1])) {
            util_dynarray_fini(&stores);
            return false;
         }
         util_dynarray_append(&stores, store);
      }
   }

   nir_builder b = nir_builder_at(nir_after_impl(impl));
   nir_instr *first = NULL;
   util_dynarray_foreach(&stores, nir_intrinsic_instr *, it) {
      nir_intrinsic_instr *store = *it;
      nir_def *offset = nir_imm_int(&b, nir_src_as_uint(store->src[1]));
      if (!first)
         first = nir_def_instr(offset);

      nir_def *value = store->src[0].ssa;
      nir_def *comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned c = 0; c < value->num_components; ++c) {
         comps[c] = nir_intrinsic_write_mask(store) & BITFIELD_BIT(c)
                       ? sm_rebuild_output(&b, value, c)
                       : nir_undef(&b, 1, value->bit_size);
      }
      nir_src_rewrite(&store->src[0],
                      nir_vec(&b, comps, value->num_components));
      nir_src_rewrite(&store->src[1], offset);
      nir_instr_move(b.cursor, &store->instr);
      b.cursor = nir_after_instr(&store->instr);
   }
   util_dynarray_fini(&stores);
   if (!first)
      return false;

   nir_cf_extract(tail, nir_before_instr(first), nir_after_impl(impl));
   return true;
}

static bool
hk_nir_outline_softfloat64(nir_shader *nir)
{
   if (!exec_list_is_singular(&nir->functions))
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return false;

   struct sm_fp64_counts counts = sm_count_cf_list_ops(&impl->body);
   if (counts.fadd + counts.fmad < FP64_OUTLINE_TRIGGER_THRESHOLD &&
       counts.fmul + counts.fmad < FP64_OUTLINE_TRIGGER_THRESHOLD)
      return false;

   /* float64.glsl implements __fmad64(a, b, c) as __fadd64(__fmul64(a, b), c).
    * Split fmad64 so it shares the outlined fmul64 and fadd64 helpers. */
   if (counts.fmad > 0) {
      NIR_PASS(_, nir, nir_shader_alu_pass, split_fmad64_instr,
               nir_metadata_control_flow, NULL);
   }

   nir_cf_list tail;
   const bool cut = (nir->info.stage == MESA_SHADER_VERTEX ||
                     nir->info.stage == MESA_SHADER_TESS_EVAL) &&
                    sm_cut_outputs(impl, &tail);

   /* Without the tail, main is a subregion like any other. */
   bool progress =
      sm_outline_cf_list_recursive(nir, impl, &impl->body, cut, true);

   if (cut) {
      nir_cf_reinsert(&tail, nir_after_impl(impl));
      /* The outliner numbered the values without those of the tail. */
      nir_index_ssa_defs(impl);
      progress = nir_progress(true, impl, nir_metadata_none);
   }
   return progress;
}

static bool
lower_softfloat64_impl(nir_shader *nir, const nir_shader *softfp64)
{
   assert(softfp64 != NULL);

   /* Scalarize vector FP64 ALU (including fdot/fdph) and expand high-level
    * 64-bit float ops before software FP64 inlining. */
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
   NIR_PASS(_, nir, nir_lower_frexp);

   /* Fallback for shaders that bypass hk_preprocess_nir_internal() (such as
    * ray-tracing megakernels); ordinary shaders already ran this pass before
    * agx_preprocess_nir(). */
   NIR_PASS(_, nir, hk_nir_lower_fp64_subgroups);

   NIR_PASS(_, nir, nir_lower_flrp, 64, false);
   NIR_PASS(_, nir, nir_opt_algebraic);
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
   NIR_PASS(_, nir, nir_shader_alu_pass, lower_fp64_extra_alu,
            nir_metadata_control_flow, NULL);

   /* First expand compound FP64 operations that float64.glsl does not define
    * directly (fdiv, frcp, fsqrt, frsq, fceil, fmod, fsub, fsat) into
    * primitive ops (fadd, fmul, fmad, fneg, fmin, fmax, etc.).
    *
    * Also take ftrunc, ffloor, ffract and fround_even from nir_lower_doubles
    * rather than float64.glsl: __ftrunc64() returns +0.0 for every negative
    * value above -1.0, and __fround64() rounds -0.75 to 0.0, ignores the low
    * word when it detects a tie and never rounds ties to even past 2^20.
    * nir_lower_doubles builds them from integer masks and a 2^52 add, keeping
    * the sign of zero and rounding ties to even. */
   const nir_lower_doubles_options compound_opts =
      nir_lower_ddiv | nir_lower_drcp | nir_lower_dsqrt | nir_lower_drsq |
      nir_lower_dceil | nir_lower_dmod | nir_lower_dsub | nir_lower_dsat |
      nir_lower_dtrunc | nir_lower_dfloor | nir_lower_dfract |
      nir_lower_dround_even;
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_doubles, NULL, compound_opts);
   } while (progress);

   /* lower_round_even adds 2^52 with fadd_rtne so the add rounds to nearest
    * even whatever the shader's FP64 rounding mode. float64.glsl's fadd always
    * rounds to nearest even. */
   NIR_PASS(_, nir, nir_shader_alu_pass, lower_fadd_rtne64,
            nir_metadata_control_flow, NULL);

   /* Fold constant FP64 expressions and clean up before deciding whether to
    * outline repeated 64-bit fadd/fmul calls. */
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dce);

   if (hk_nir_outline_softfloat64(nir)) {
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
   }

   /* Inline float64.glsl implementations for all remaining FP64 primitives. */
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_doubles, softfp64,
               nir_lower_fp64_full_software);
   } while (progress);

   /* Clean up the inlined softfp64 helper temporaries and dead branches. */
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_algebraic);
   NIR_PASS(_, nir, nir_opt_dce);

   nir->info.bit_sizes_float &= ~64;
   assert(!hk_nir_uses_float64(nir) && "unlowered 64-bit float op remains");
   return true;
}

bool
hk_nir_lower_softfloat64_with_lib(nir_shader *nir, const nir_shader *softfp64)
{
   if (!hk_nir_uses_float64(nir))
      return false;

   return lower_softfloat64_impl(nir, softfp64);
}

static const nir_shader *
hk_ensure_softfloat64(struct hk_physical_device *pdev)
{
   simple_mtx_lock(&pdev->float64_lock);
   if (!pdev->float64_shader)
      pdev->float64_shader = hk_create_softfloat64_shader();
   const nir_shader *lib = pdev->float64_shader;
   simple_mtx_unlock(&pdev->float64_lock);
   return lib;
}

bool
hk_nir_lower_softfloat64(struct hk_device *dev, nir_shader *nir)
{
   if (!hk_nir_uses_float64(nir))
      return false;

   const nir_shader *lib = hk_ensure_softfloat64(hk_device_physical(dev));
   if (!lib)
      return false;

   return lower_softfloat64_impl(nir, lib);
}
