/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * AGX hardware preserves fp16 denormals on every generation. When a shader
 * requests DenormFlushToZero(16), flush fp16 denormals to zero (preserving
 * sign, ±0, normals, ±inf, and NaNs bit-for-bit) in software:
 *
 * - Early (before nir_lower_frexp and subgroup lowering): flush fp16 inputs to
 *   frexp_sig/frexp_exp (which lower to raw bit extraction) and to 16-bit
 *   float subgroup reductions/scans (whose single-lane clusters can return the
 *   input directly).
 * - Late (after nir_opt_algebraic_late): flush fp16 inputs to float-consuming
 *   ALU instructions (preserving raw bits for loads, stores, selects, and
 *   bitcasts), and flush fp16 results of float-producing ALU instructions and
 *   non-texelFetch texture instructions (preserving the integer residency
 *   channel on sparse samples).
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/set.h"
#include "agx_nir.h"

static bool
fp16_type(nir_alu_type type, unsigned bit_size)
{
   return bit_size == 16 &&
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
is_fp16_denorm_bits(uint16_t bits)
{
   return (bits & 0x7c00u) == 0 && (bits & 0x03ffu) != 0;
}

static bool
is_const_without_fp16_denorm(nir_def *def)
{
   if (nir_def_instr(def)->type != nir_instr_type_load_const)
      return false;

   nir_load_const_instr *lc = nir_instr_as_load_const(nir_def_instr(def));
   for (unsigned c = 0; c < lc->def.num_components; ++c) {
      if (is_fp16_denorm_bits(lc->value[c].u16))
         return false;
   }
   return true;
}

/* Flush fp16 denormals to zero preserving sign bit. (x & 0x7c00) == 0 matches
 * ±0 and ±denorm; masking with 0x8000 turns ±denorm into ±0 while leaving ±0,
 * normals, ±inf, and NaNs (including payload bits) untouched. */
static nir_def *
flush_fp16(nir_builder *b, nir_def *x)
{
   if (nir_def_instr(x)->type == nir_instr_type_load_const) {
      nir_load_const_instr *lc = nir_instr_as_load_const(nir_def_instr(x));
      nir_const_value vals[NIR_MAX_VEC_COMPONENTS];
      bool changed = false;
      for (unsigned c = 0; c < lc->def.num_components; ++c) {
         uint16_t bits = lc->value[c].u16;
         if (is_fp16_denorm_bits(bits)) {
            bits &= 0x8000u;
            changed = true;
         }
         vals[c] = nir_const_value_for_uint(bits, 16);
      }
      return changed ? nir_build_imm(b, lc->def.num_components, 16, vals) : x;
   }

   nir_def *exp_zero = nir_ieq_imm(b, nir_iand_imm(b, x, 0x7c00u), 0);
   return nir_bcsel(b, exp_zero, nir_iand_imm(b, x, 0x8000u), x);
}

static bool
scalar_already_flushed(struct set *flushed, nir_scalar s, unsigned depth)
{
   s = nir_scalar_resolved(s.def, s.comp);
   if (flushed && _mesa_set_search(flushed, s.def) != NULL)
      return true;
   if (nir_scalar_is_const(s))
      return !is_fp16_denorm_bits((uint16_t)nir_scalar_as_uint(s));
   if (depth > 0 && nir_scalar_is_alu(s) &&
       nir_scalar_alu_op(s) == nir_op_bcsel) {
      return scalar_already_flushed(flushed, nir_scalar_chase_alu_src(s, 1),
                                    depth - 1) &&
             scalar_already_flushed(flushed, nir_scalar_chase_alu_src(s, 2),
                                    depth - 1);
   }
   return false;
}

static bool
alu_src_already_flushed(struct set *flushed, const nir_alu_instr *alu,
                        unsigned src_idx)
{
   const unsigned num_comp = nir_ssa_alu_instr_src_components(alu, src_idx);
   for (unsigned c = 0; c < num_comp; ++c) {
      nir_scalar s =
         nir_get_scalar(alu->src[src_idx].src.ssa, alu->src[src_idx].swizzle[c]);
      if (!scalar_already_flushed(flushed, s, 4))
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

static bool
fmul_const_cannot_produce_fp16_denorm(const nir_alu_instr *alu,
                                      unsigned src_idx)
{
   const unsigned num_comp = alu->def.num_components;
   for (unsigned c = 0; c < num_comp; ++c) {
      nir_scalar s = nir_scalar_resolved(alu->src[src_idx].src.ssa,
                                         alu->src[src_idx].swizzle[c]);
      if (!nir_scalar_is_const(s))
         return false;
      const uint16_t bits = (uint16_t)nir_scalar_as_uint(s);
      /* ±0.0 produces ±0.0 or NaN; |c| >= 1.0 (exp >= 15, including ±inf and
       * NaN) cannot scale a flushed fp16 normal into a subnormal. */
      if ((bits & 0x7fffu) != 0 && (bits & 0x7c00u) < 0x3c00u)
         return false;
   }
   return true;
}

static bool
op_output_cannot_be_denorm_with_flushed_inputs(const nir_alu_instr *alu)
{
   switch (alu->op) {
   case nir_op_i2f16:
   case nir_op_u2f16:
   case nir_op_b2f16:
   case nir_op_fceil:
   case nir_op_ffloor:
   case nir_op_ftrunc:
   case nir_op_fround_even:
   case nir_op_fsign:
   case nir_op_fsat:
   case nir_op_fclamp_pos:
   case nir_op_fsqrt:
   case nir_op_frsq:
   case nir_op_flog2:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_fmin_agx:
   case nir_op_fmax_agx:
      return true;
   case nir_op_fmul:
      return fmul_const_cannot_produce_fp16_denorm(alu, 0) ||
             fmul_const_cannot_produce_fp16_denorm(alu, 1);
   default:
      return false;
   }
}

static bool
agx_lower_fp16_ftz_early_instr(nir_builder *b, nir_instr *instr,
                               UNUSED void *data)
{
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if ((alu->op != nir_op_frexp_sig && alu->op != nir_op_frexp_exp) ||
          nir_src_bit_size(alu->src[0].src) != 16 ||
          is_const_without_fp16_denorm(alu->src[0].src.ssa))
         return false;

      b->cursor = nir_before_instr(&alu->instr);
      unsigned num_comp = nir_ssa_alu_instr_src_components(alu, 0);
      nir_def *src = nir_mov_alu(b, alu->src[0], num_comp);
      nir_def *flushed = flush_fp16(b, src);
      nir_src_rewrite(&alu->src[0].src, flushed);
      for (unsigned c = 0; c < num_comp; ++c)
         alu->src[0].swizzle[c] = c;
      return true;
   }

   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_reduce:
      case nir_intrinsic_inclusive_scan:
      case nir_intrinsic_exclusive_scan:
      case nir_intrinsic_partitioned_reduce_nv:
      case nir_intrinsic_partitioned_inclusive_scan_nv:
      case nir_intrinsic_partitioned_exclusive_scan_nv:
         break;
      default:
         return false;
      }

      if (intr->def.bit_size != 16)
         return false;

      nir_op red_op = nir_intrinsic_reduction_op(intr);
      if (red_op != nir_op_fadd && red_op != nir_op_fmul &&
          red_op != nir_op_fmin && red_op != nir_op_fmax)
         return false;

      if (is_const_without_fp16_denorm(intr->src[0].ssa))
         return false;

      b->cursor = nir_before_instr(&intr->instr);
      nir_src_rewrite(&intr->src[0], flush_fp16(b, intr->src[0].ssa));
      return true;
   }

   return false;
}

bool
agx_nir_lower_fp16_ftz_early(nir_shader *nir)
{
   if (!nir_is_denorm_flush_to_zero(nir->info.float_controls_execution_mode, 16))
      return false;

   return nir_shader_instructions_pass(
      nir, agx_lower_fp16_ftz_early_instr,
      nir_metadata_block_index | nir_metadata_dominance, NULL);
}

static bool
agx_lower_fp16_ftz_instr(nir_builder *b, nir_instr *instr, void *data)
{
   struct set **flushed = data;
   bool progress = false;

   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      const nir_op_info *info = &nir_op_infos[alu->op];

      if (alu->op == nir_op_fcanonicalize && alu->def.bit_size == 16) {
         b->cursor = nir_before_instr(&alu->instr);
         nir_def *src = nir_mov_alu(b, alu->src[0], alu->def.num_components);
         nir_def *res =
            alu_src_already_flushed(*flushed, alu, 0)
               ? src
               : flush_fp16(b, src);
         mark_flushed(flushed, res);
         nir_def_replace(&alu->def, res);
         return true;
      }

      if (alu->op == nir_op_bcsel && alu->def.bit_size == 16) {
         if (alu_src_already_flushed(*flushed, alu, 1) &&
             alu_src_already_flushed(*flushed, alu, 2))
            mark_flushed(flushed, &alu->def);
         return false;
      }

      /* For fabs/fneg we flush the output instead of the input: one flush
       * instead of two, and keeping the integer select after fabs/fneg stops
       * backend modifier folding from bypassing the flush. */
      const bool sign_op = alu->op == nir_op_fabs || alu->op == nir_op_fneg;

      if (!sign_op) {
         for (unsigned i = 0; i < info->num_inputs; ++i) {
            if (!fp16_type(info->input_types[i],
                           nir_src_bit_size(alu->src[i].src)))
               continue;
            if (alu_src_already_flushed(*flushed, alu, i))
               continue;

            b->cursor = nir_before_instr(&alu->instr);
            unsigned num_comp = nir_ssa_alu_instr_src_components(alu, i);
            nir_def *src = nir_mov_alu(b, alu->src[i], num_comp);
            nir_def *f = flush_fp16(b, src);
            nir_src_rewrite(&alu->src[i].src, f);
            for (unsigned c = 0; c < num_comp; ++c)
               alu->src[i].swizzle[c] = c;
            progress = true;
         }
      }

      if (!fp16_type(info->output_type, alu->def.bit_size))
         return progress;

      if (sign_op && alu_src_already_flushed(*flushed, alu, 0)) {
         mark_flushed(flushed, &alu->def);
         return progress;
      }

      if (!sign_op &&
          op_output_cannot_be_denorm_with_flushed_inputs(alu)) {
         mark_flushed(flushed, &alu->def);
         return progress;
      }

      b->cursor = nir_after_instr(&alu->instr);
      nir_def *res = flush_fp16(b, &alu->def);
      mark_flushed(flushed, res);
      nir_def_rewrite_uses_after(&alu->def, res);
      return true;
   }

   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      if (is_texel_fetch(tex->op))
         return false;
      if (nir_alu_type_get_type_size(tex->dest_type) == tex->def.bit_size &&
          fp16_type(tex->dest_type, tex->def.bit_size)) {
         b->cursor = nir_after_instr(&tex->instr);
         if (tex->is_sparse) {
            if (tex->def.num_components < 2)
               return false;
            const unsigned n_float = tex->def.num_components - 1;
            nir_def *flushed_texels =
               flush_fp16(b, nir_trim_vector(b, &tex->def, n_float));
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
         nir_def *res = flush_fp16(b, &tex->def);
         mark_flushed(flushed, res);
         nir_def_rewrite_uses_after(&tex->def, res);
         return true;
      }
      return false;
   }

   return false;
}

bool
agx_nir_lower_fp16_ftz(nir_shader *nir)
{
   if (!nir_is_denorm_flush_to_zero(nir->info.float_controls_execution_mode, 16))
      return false;

   struct set *flushed = NULL;
   bool progress = nir_shader_instructions_pass(
      nir, agx_lower_fp16_ftz_instr,
      nir_metadata_block_index | nir_metadata_dominance, &flushed);
   if (flushed)
      _mesa_set_destroy(flushed, NULL);
   return progress;
}
