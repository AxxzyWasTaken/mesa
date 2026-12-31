/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * G18G preserves fp32 denormals in hardware. When a shader requests
 * DenormFlushToZero(32), flush fp32 denormals to zero (preserving sign,
 * ±0, normals, ±inf, and NaNs bit-for-bit) in software:
 *
 * - Early (before nir_lower_frexp): flush fp32 inputs to frexp_sig/frexp_exp,
 *   which lower to raw integer bit extraction and untyped bcsel.
 * - Late (after nir_opt_algebraic_late): flush fp32 inputs to float-consuming
 *   ALU instructions (including fmin_agx/fmax_agx, whose NIR opcode types are
 *   untyped uint32) and native fp32 fmin/fmax subgroup reductions/scans,
 *   preserving raw bits for loads, stores, selects, and bitcasts.
 * - Flush fp32 results of float-producing ALU instructions and non-texelFetch
 *   texture instructions (preserving the integer residency channel on sparse
 *   samples).
 * - For fabs and fneg, flush the output instead of the input so backend
 *   modifier folding cannot bypass the flush.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/set.h"
#include "agx_nir.h"

static bool
fp32_type(nir_alu_type type, unsigned bit_size)
{
   return bit_size == 32 &&
          nir_alu_type_get_base_type(type) == nir_type_float;
}

static bool
is_texel_fetch(nir_texop op)
{
   switch (op) {
   case nir_texop_txf:
   case nir_texop_txf_ms:
   case nir_texop_txf_ms_fb:
   case nir_texop_fragment_fetch_amd:
   case nir_texop_fragment_mask_fetch_amd:
      return true;
   default:
      return false;
   }
}

static bool
is_fp32_denorm_bits(uint32_t bits)
{
   return (bits & 0x7f800000u) == 0 && (bits & 0x007fffffu) != 0;
}

static bool
is_const_comp_without_fp32_denorm(nir_def *def, unsigned comp)
{
   if (nir_def_instr(def)->type != nir_instr_type_load_const)
      return false;

   nir_load_const_instr *lc = nir_instr_as_load_const(nir_def_instr(def));
   if (lc->def.bit_size != 32 || comp >= lc->def.num_components)
      return false;

   return !is_fp32_denorm_bits(lc->value[comp].u32);
}

static bool
is_const_without_fp32_denorm(nir_def *def)
{
   if (nir_def_instr(def)->type != nir_instr_type_load_const)
      return false;

   nir_load_const_instr *lc = nir_instr_as_load_const(nir_def_instr(def));
   if (lc->def.bit_size != 32)
      return false;

   for (unsigned c = 0; c < lc->def.num_components; ++c) {
      if (is_fp32_denorm_bits(lc->value[c].u32))
         return false;
   }
   return true;
}

/* Flush fp32 denormals to zero preserving sign bit. (x & 0x7f800000) == 0
 * matches ±0 and ±denorm; masking with 0x80000000 turns ±denorm into ±0 while
 * leaving ±0, normals, ±inf, and NaNs (including payload bits) untouched. */
static nir_def *
flush_fp32(nir_builder *b, nir_def *x)
{
   if (nir_def_instr(x)->type == nir_instr_type_load_const) {
      nir_load_const_instr *lc = nir_instr_as_load_const(nir_def_instr(x));
      nir_const_value vals[NIR_MAX_VEC_COMPONENTS];
      bool changed = false;
      for (unsigned c = 0; c < lc->def.num_components; ++c) {
         uint32_t bits = lc->value[c].u32;
         if (is_fp32_denorm_bits(bits)) {
            bits &= 0x80000000u;
            changed = true;
         }
         vals[c] = nir_const_value_for_uint(bits, 32);
      }
      return changed ? nir_build_imm(b, lc->def.num_components, 32, vals) : x;
   }

   nir_def *exp_zero = nir_ieq_imm(b, nir_iand_imm(b, x, 0x7f800000u), 0);
   return nir_bcsel(b, exp_zero, nir_iand_imm(b, x, 0x80000000u), x);
}

static bool
already_flushed(struct set *flushed, nir_def *def)
{
   return (flushed && _mesa_set_search(flushed, def) != NULL) ||
          is_const_without_fp32_denorm(def);
}

static bool
scalar_already_flushed(struct set *flushed, nir_scalar s)
{
   return (flushed && _mesa_set_search(flushed, s.def) != NULL) ||
          is_const_comp_without_fp32_denorm(s.def, s.comp);
}

/* Resolve through bit-exact mov/vec chains per used component so sparse
 * texture float channels and vectors assembled from flushed scalars avoid
 * redundant input flushes without trusting unflushed sibling channels (such
 * as a sparse texture's integer residency component). */
static bool
alu_src_already_flushed(struct set *flushed, const nir_alu_src *src,
                        unsigned num_comp)
{
   if (already_flushed(flushed, src->src.ssa))
      return true;

   for (unsigned c = 0; c < num_comp; ++c) {
      nir_scalar s = nir_scalar_resolved(src->src.ssa, src->swizzle[c]);
      if (!scalar_already_flushed(flushed, s))
         return false;
   }
   return true;
}

static void
mark_flushed(struct set **flushed, nir_def *def)
{
   if (!*flushed)
      *flushed = _mesa_pointer_set_create(NULL);
   _mesa_set_add(*flushed, def);
}

/* Multiplying a flushed fp32 value by ±0.0 or a constant with |c| >= 1.0
 * (including ±inf) can never underflow a normal into a denormal under any
 * rounding mode. */
static bool
fmul_src_preserves_normal_magnitude(const nir_alu_src *src, unsigned num_comp)
{
   for (unsigned c = 0; c < num_comp; ++c) {
      nir_scalar s = nir_scalar_resolved(src->src.ssa, src->swizzle[c]);
      if (nir_def_instr(s.def)->type != nir_instr_type_load_const)
         return false;

      nir_load_const_instr *lc = nir_instr_as_load_const(nir_def_instr(s.def));
      if (lc->def.bit_size != 32 || s.comp >= lc->def.num_components)
         return false;

      uint32_t abs_bits = lc->value[s.comp].u32 & 0x7fffffffu;
      if (abs_bits != 0 &&
          (abs_bits < 0x3f800000u || abs_bits > 0x7f800000u))
         return false;
   }
   return true;
}

static bool
op_output_cannot_be_denorm_with_flushed_inputs(nir_alu_instr *alu)
{
   switch (alu->op) {
   case nir_op_i2f32:
   case nir_op_u2f32:
   case nir_op_b2f32:
   case nir_op_fceil:
   case nir_op_ffloor:
   case nir_op_ftrunc:
   case nir_op_fround_even:
   case nir_op_fsign:
   case nir_op_fsat:
   case nir_op_fsqrt:
   case nir_op_frsq:
   case nir_op_flog2:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_fmin_agx:
   case nir_op_fmax_agx:
   case nir_op_f2fmp:
   case nir_op_unpack_half_2x16:
   case nir_op_fquantize2f16:
      return true;
   case nir_op_fmul:
      return fmul_src_preserves_normal_magnitude(&alu->src[0],
                                                 alu->def.num_components) ||
             fmul_src_preserves_normal_magnitude(&alu->src[1],
                                                 alu->def.num_components);
   case nir_op_f2f32:
      return nir_src_bit_size(alu->src[0].src) <= 16;
   default:
      return false;
   }
}

static bool
def_already_flushed(struct set *flushed, nir_def *def)
{
   if (already_flushed(flushed, def))
      return true;

   for (unsigned c = 0; c < def->num_components; ++c) {
      nir_scalar s = nir_scalar_resolved(def, c);
      if (!scalar_already_flushed(flushed, s))
         return false;
   }
   return true;
}

static bool
agx_lower_g18_ftz_early_instr(nir_builder *b, nir_instr *instr,
                              UNUSED void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if ((alu->op != nir_op_frexp_sig && alu->op != nir_op_frexp_exp) ||
       nir_src_bit_size(alu->src[0].src) != 32)
      return false;

   unsigned num_comp = nir_ssa_alu_instr_src_components(alu, 0);
   if (alu_src_already_flushed(NULL, &alu->src[0], num_comp))
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *src = nir_mov_alu(b, alu->src[0], num_comp);
   nir_def *flushed = flush_fp32(b, src);
   nir_src_rewrite(&alu->src[0].src, flushed);
   for (unsigned c = 0; c < num_comp; ++c)
      alu->src[0].swizzle[c] = c;
   return true;
}

bool
agx_nir_lower_g18_ftz_early(nir_shader *nir)
{
   if (!nir_is_denorm_flush_to_zero(nir->info.float_controls_execution_mode, 32))
      return false;

   return nir_shader_instructions_pass(
      nir, agx_lower_g18_ftz_early_instr,
      nir_metadata_block_index | nir_metadata_dominance, NULL);
}

static bool
agx_lower_g18_ftz_instr(nir_builder *b, nir_instr *instr, void *data)
{
   struct set **flushed = data;
   bool progress = false;

   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      const nir_op_info *info = &nir_op_infos[alu->op];

      if (alu->op == nir_op_fcanonicalize && alu->def.bit_size == 32) {
         b->cursor = nir_before_instr(&alu->instr);
         nir_def *src = nir_mov_alu(b, alu->src[0], alu->def.num_components);
         nir_def *res =
            alu_src_already_flushed(*flushed, &alu->src[0],
                                    alu->def.num_components)
               ? src
               : flush_fp32(b, src);
         mark_flushed(flushed, res);
         nir_def_replace(&alu->def, res);
         return true;
      }

      /* fmin_agx and fmax_agx operate on fp32 values but declare uint32
       * operand/output types in NIR so constant folding preserves raw bits. */
      const bool is_fminmax_agx =
         (alu->op == nir_op_fmin_agx || alu->op == nir_op_fmax_agx) &&
         alu->def.bit_size == 32;

      /* For fabs/fneg we flush the output instead of the input: one flush
       * instead of two, and keeping the integer select after fabs/fneg stops
       * backend modifier folding from bypassing the flush. */
      const bool sign_op = alu->op == nir_op_fabs || alu->op == nir_op_fneg;

      if (!sign_op) {
         for (unsigned i = 0; i < info->num_inputs; ++i) {
            if (!is_fminmax_agx &&
                !fp32_type(info->input_types[i],
                           nir_src_bit_size(alu->src[i].src)))
               continue;
            unsigned num_comp = nir_ssa_alu_instr_src_components(alu, i);
            if (alu_src_already_flushed(*flushed, &alu->src[i], num_comp))
               continue;

            b->cursor = nir_before_instr(&alu->instr);
            nir_def *src = nir_mov_alu(b, alu->src[i], num_comp);
            nir_def *f = flush_fp32(b, src);
            nir_src_rewrite(&alu->src[i].src, f);
            for (unsigned c = 0; c < num_comp; ++c)
               alu->src[i].swizzle[c] = c;
            progress = true;
         }
      }

      if (!is_fminmax_agx && !fp32_type(info->output_type, alu->def.bit_size))
         return progress;

      if (sign_op &&
          alu_src_already_flushed(*flushed, &alu->src[0],
                                  alu->def.num_components)) {
         mark_flushed(flushed, &alu->def);
         return progress;
      }

      if (!sign_op && op_output_cannot_be_denorm_with_flushed_inputs(alu)) {
         mark_flushed(flushed, &alu->def);
         return progress;
      }

      b->cursor = nir_after_instr(&alu->instr);
      nir_def *res = flush_fp32(b, &alu->def);
      mark_flushed(flushed, res);
      nir_def_rewrite_uses_after(&alu->def, res);
      return true;
   }

   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      if (is_texel_fetch(tex->op))
         return false;
      if (nir_alu_type_get_type_size(tex->dest_type) == tex->def.bit_size &&
          fp32_type(tex->dest_type, tex->def.bit_size)) {
         b->cursor = nir_after_instr(&tex->instr);
         if (tex->is_sparse) {
            if (tex->def.num_components < 2)
               return false;
            const unsigned n_float = tex->def.num_components - 1;
            nir_def *flushed_texels =
               flush_fp32(b, nir_trim_vector(b, &tex->def, n_float));
            mark_flushed(flushed, flushed_texels);
            nir_def *comps[NIR_MAX_VEC_COMPONENTS];
            for (unsigned c = 0; c < n_float; ++c) {
               comps[c] = nir_channel(b, flushed_texels, c);
               mark_flushed(flushed, comps[c]);
            }
            comps[n_float] = nir_channel(b, &tex->def, n_float);
            nir_def *res = nir_vec(b, comps, tex->def.num_components);
            nir_def_rewrite_uses_after(&tex->def, res);
            return true;
         }
         nir_def *res = flush_fp32(b, &tex->def);
         mark_flushed(flushed, res);
         nir_def_rewrite_uses_after(&tex->def, res);
         return true;
      }
      return false;
   }

   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if ((intr->intrinsic == nir_intrinsic_reduce ||
           intr->intrinsic == nir_intrinsic_inclusive_scan ||
           intr->intrinsic == nir_intrinsic_exclusive_scan) &&
          intr->def.bit_size == 32) {
         const nir_op red_op = nir_intrinsic_reduction_op(intr);
         if (red_op == nir_op_fmin || red_op == nir_op_fmax) {
            bool changed = false;
            if (!def_already_flushed(*flushed, intr->src[0].ssa)) {
               b->cursor = nir_before_instr(&intr->instr);
               nir_def *f = flush_fp32(b, intr->src[0].ssa);
               mark_flushed(flushed, f);
               nir_src_rewrite(&intr->src[0], f);
               changed = true;
            }
            /* Hardware fp32 fmin/fmax subgroup reductions and scans return one
             * of their lane inputs (or canonical NaN / ±inf identity), so with
             * flushed inputs the result cannot be a denormal. */
            mark_flushed(flushed, &intr->def);
            return changed;
         }
      }
      return false;
   }

   return false;
}

bool
agx_nir_lower_g18_ftz(nir_shader *nir)
{
   struct set *flushed = NULL;
   bool progress = nir_shader_instructions_pass(
      nir, agx_lower_g18_ftz_instr,
      nir_metadata_block_index | nir_metadata_dominance, &flushed);
   if (flushed)
      _mesa_set_destroy(flushed, NULL);
   return progress;
}
