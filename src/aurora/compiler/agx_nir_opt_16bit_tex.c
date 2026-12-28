/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_compiler.h"
#include "agx_nir.h"
#include "agx_nir_texture.h"
#include "nir.h"

/*
 * Narrow 32-bit float texture sample/fetch instructions directly to 16-bit
 * returns (AGX3_TEX_W16) when every consumer is an unrestricted float32 ->
 * float16 conversion (f2f16 / f2fmp).
 *
 * This eliminates the trailing f2f16 conversions and reduces vec3/vec4 texture
 * destination footprints from 6/8 halves to 4 halves.
 *
 * Target constraints:
 * - AGX3B (G15/G16/G17P): supports AGX3_TEX_W16 on both immediate (ep3) and
 *   indexed/register/uniform (ep4) samples and fetches.
 * - AGX3C / AGX3D (G17S/G17G/G18G): supports AGX3_TEX_W16 on samples and
 *   immediate-descriptor fetches; agx3_tex_encode_fetch() refuses W16 on
 *   non-immediate AGX3C fetches, so those stay 32-bit.
 * - AGX2 is excluded by the caller.
 */

static bool
tex_op_supports_w16(const nir_tex_instr *tex, bool agx3b, bool m5)
{
   if (tex->is_sparse)
      return false;

   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txd:
   case nir_texop_txl:
   case nir_texop_tg4:
      return true;

   case nir_texop_txf:
   case nir_texop_txf_ms:
      if (agx3b)
         return true;
      if (!m5)
         return false;

      /* AGX3C (M5) agx3_tex_encode_fetch() only admits AGX3_TEX_W16 with
       * immediate descriptor operands (texture_index <= 15, no dynamic
       * texture offset/handle, no sampler handle). */
      if (tex->texture_index > 15)
         return false;
      if (nir_tex_instr_src_index(tex, nir_tex_src_texture_offset) >= 0)
         return false;
      if (nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0)
         return false;
      if (nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) >= 0 &&
          !(tex->backend_flags & AGX_TEXTURE_FLAG_TABLE_INDEX))
         return false;
      return true;

   default:
      return false;
   }
}

static bool
try_narrow_tex_16bit(nir_tex_instr *tex, bool agx3b, bool m5)
{
   if (tex->dest_type != nir_type_float32 || tex->def.bit_size != 32)
      return false;

   if (!tex_op_supports_w16(tex, agx3b, m5))
      return false;

   if (list_is_empty(&tex->def.uses))
      return false;

   /* Every use must be an unrestricted f32 -> f16 narrowing (no exact /
    * NoContraction, no SignedZeroInfNanPreserve, no explicit RTZ/RTNE). */
   nir_foreach_use_including_if(use, &tex->def) {
      if (nir_src_is_if(use))
         return false;

      nir_instr *parent = nir_src_use_instr(use);
      if (parent->type != nir_instr_type_alu)
         return false;

      nir_alu_instr *alu = nir_instr_as_alu(parent);
      if (alu->op != nir_op_f2f16 && alu->op != nir_op_f2fmp)
         return false;
      if (alu->def.bit_size != 16)
         return false;
      if (alu->fp_math_ctrl & (nir_fp_exact | nir_fp_preserve_sz_inf_nan))
         return false;
   }

   nir_foreach_use(use, &tex->def) {
      nir_alu_instr *alu = nir_instr_as_alu(nir_src_use_instr(use));
      alu->op = nir_op_mov;
      alu->fp_math_ctrl = nir_op_valid_fp_math_ctrl(alu->op, alu->fp_math_ctrl);
   }

   tex->def.bit_size = 16;
   tex->dest_type = nir_type_float16;
   return true;
}

bool
agx_nir_opt_16bit_tex_returns(nir_shader *nir, bool agx3b, bool m5)
{
   if (!agx3b && !m5)
      return false;

   /* Leave shaders with explicit FP16 float-control rounding or FTZ
    * requirements on the 32-bit + explicit ALU conversion path. AGX3
    * hardware W16 preserves FP16 denorms natively, so DENORM_PRESERVE_FP16
    * is safe. */
   const uint32_t mode = nir->info.float_controls_execution_mode;
   if (nir_get_rounding_mode_from_float_controls(mode, nir_type_float16) !=
       nir_rounding_mode_undef)
      return false;
   if (nir_is_denorm_flush_to_zero(mode, 16))
      return false;

   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      if (!impl->function->is_entrypoint) {
         nir_no_progress(impl);
         continue;
      }

      bool impl_progress = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            impl_progress |=
               try_narrow_tex_16bit(nir_instr_as_tex(instr), agx3b, m5);
         }
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}
