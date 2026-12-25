/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_nir_lower_robust_image.h"

#include "agx_pack.h"
#include "nir.h"
#include "nir_builder.h"

static bool
should_lower_robust_image(const nir_intrinsic_instr *intr, const void *data)
{
   const bool *gen9_bounds = data;

   /* Image atomics lower to raw memory and always need an explicit bounds
    * predicate, and so do 64-bit atomic loads and stores. The hardware bounds
    * other accesses to the view, but for a multisampled load on Gen9, which it
    * clamps to the edge texel. agx_nir_lower_texture_early() bounds
    * multisampled stores, which address raw samples. */
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
      if ((nir_intrinsic_access(intr) & ACCESS_ATOMIC) &&
          intr->def.bit_size == 64)
         return true;
      return *gen9_bounds &&
             nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_MS;
   case nir_intrinsic_image_deref_store:
      return (nir_intrinsic_access(intr) & ACCESS_ATOMIC) &&
             nir_src_bit_size(intr->src[3]) == 64;
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
      return true;
   default:
      return false;
   }
}

/* robustImageAccess2 returns (0,0,0,1) out of bounds for a view whose format
 * has no alpha channel and (0,0,0,0) otherwise. A load without a format
 * qualifier reads that from the native texture descriptor: hk packs the
 * format's swizzle into it, so the alpha swizzle is the constant one exactly
 * for alpha-less formats, and the null descriptor swizzles alpha to zero.
 * hk_nir_lower_descriptors resolves the descriptor read. */
static nir_def *
formatless_oob_alpha(nir_builder *b, nir_intrinsic_instr *load,
                     UNUSED const void *data)
{
   const nir_alu_type type = nir_intrinsic_dest_type(load);
   const unsigned bit_size = load->def.bit_size;
   nir_def *zero = nir_imm_zero(b, 1, bit_size);
   nir_def *one = nir_alu_type_get_base_type(type) == nir_type_float
                     ? nir_imm_floatN_t(b, 1, bit_size)
                     : nir_imm_intN_t(b, 1, bit_size);

   nir_def *word0 = nir_load_image_descriptor_word_agx(b, load->src[0].ssa);
   nir_def *swizzle_a = nir_ubitfield_extract_imm(b, word0, 25, 3);
   return nir_bcsel(b, nir_ieq_imm(b, swizzle_a, AGX_CHANNEL_1), one, zero);
}

static bool
mark_lowered_access_in_bounds(UNUSED nir_builder *b,
                              nir_intrinsic_instr *intr, void *data)
{
   if (!should_lower_robust_image(intr, data))
      return false;

   nir_intrinsic_set_access(intr,
                            nir_intrinsic_access(intr) | ACCESS_IN_BOUNDS);
   return true;
}

static bool
scalar_fits_u16(const nir_shader *nir, nir_scalar s, unsigned depth)
{
   if (depth == 0 || !s.def)
      return false;

   if (s.def->bit_size <= 16)
      return true;

   if (nir_scalar_is_const(s))
      return nir_scalar_as_uint(s) <= UINT16_MAX;

   const nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_intrinsic) {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (nir->info.stage == MESA_SHADER_COMPUTE &&
          !nir->info.workgroup_size_variable) {
         if (intr->intrinsic == nir_intrinsic_load_local_invocation_id &&
             s.comp < 3 && nir->info.workgroup_size[s.comp] > 0)
            return true;
         if (intr->intrinsic == nir_intrinsic_load_local_invocation_index) {
            const uint64_t total = (uint64_t)nir->info.workgroup_size[0] *
                                   nir->info.workgroup_size[1] *
                                   nir->info.workgroup_size[2];
            return total > 0 && total <= (uint64_t)UINT16_MAX + 1u;
         }
      }
      return false;
   }

   if (!nir_scalar_is_alu(s))
      return false;

   const nir_alu_instr *alu = nir_scalar_as_alu(s);
   switch (alu->op) {
   case nir_op_u2u32:
   case nir_op_u2u64:
      return scalar_fits_u16(nir, nir_scalar_chase_alu_src(s, 0), depth - 1);

   case nir_op_b2i32:
   case nir_op_b2i64:
      return true;

   case nir_op_iand:
   case nir_op_umin:
      return scalar_fits_u16(nir, nir_scalar_chase_alu_src(s, 0), depth - 1) ||
             scalar_fits_u16(nir, nir_scalar_chase_alu_src(s, 1), depth - 1);

   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_umax:
      return scalar_fits_u16(nir, nir_scalar_chase_alu_src(s, 0), depth - 1) &&
             scalar_fits_u16(nir, nir_scalar_chase_alu_src(s, 1), depth - 1);

   case nir_op_bcsel:
      return scalar_fits_u16(nir, nir_scalar_chase_alu_src(s, 1), depth - 1) &&
             scalar_fits_u16(nir, nir_scalar_chase_alu_src(s, 2), depth - 1);

   case nir_op_umod: {
      nir_scalar d = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(d))
         return false;
      const uint64_t mod = nir_scalar_as_uint(d);
      return mod > 0 && mod <= (uint64_t)UINT16_MAX + 1u;
   }

   case nir_op_udiv: {
      nir_scalar d = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(d))
         return false;
      const uint64_t div = nir_scalar_as_uint(d);
      if (div == 0)
         return false;
      return (alu->def.bit_size == 32 && div > UINT16_MAX) ||
             scalar_fits_u16(nir, nir_scalar_chase_alu_src(s, 0), depth - 1);
   }

   case nir_op_ushr: {
      if (scalar_fits_u16(nir, nir_scalar_chase_alu_src(s, 0), depth - 1))
         return true;
      if (alu->def.bit_size == 32) {
         nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(sh) && (nir_scalar_as_uint(sh) & 31u) >= 16u)
            return true;
      }
      return false;
   }

   case nir_op_ubitfield_extract: {
      nir_scalar off_s = nir_scalar_chase_alu_src(s, 1);
      nir_scalar bits_s = nir_scalar_chase_alu_src(s, 2);
      if (!nir_scalar_is_const(bits_s))
         return false;
      const int64_t bits = nir_scalar_as_int(bits_s);
      if (bits == 0)
         return true;
      if (bits < 0 || bits > 16 || !nir_scalar_is_const(off_s))
         return false;
      const int64_t off = nir_scalar_as_int(off_s);
      return off >= 0 && off + bits <= (int64_t)alu->def.bit_size;
   }

   default:
      return false;
   }
}

/* A Gen9 image write packs its array layer apart from x and y. Keep a layer
 * past 16 bits outside every view should the hardware take only the low half. */
static bool
saturate_store_layer(nir_builder *b, nir_intrinsic_instr *intr,
                     UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_image_deref_store ||
       (nir_intrinsic_access(intr) & ACCESS_IN_BOUNDS))
      return false;

   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   if (dim == GLSL_SAMPLER_DIM_MS ||
       !(nir_intrinsic_image_array(intr) || dim == GLSL_SAMPLER_DIM_CUBE))
      return false;

   const unsigned c = nir_image_intrinsic_coord_components(intr) - 1;
   nir_def *coord = intr->src[1].ssa;
   if (scalar_fits_u16(b->shader, nir_scalar_resolved(coord, c), 6))
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *layer =
      nir_umin(b, nir_channel(b, coord, c), nir_imm_int(b, UINT16_MAX));
   nir_src_rewrite(&intr->src[1], nir_vector_insert_imm(b, coord, layer, c));
   return true;
}

bool
hk_nir_lower_robust_image_access(nir_shader *nir, bool gen9_bounds)
{
   bool progress =
      nir_lower_robust_access_cb(nir, should_lower_robust_image,
                                 gen9_bounds ? formatless_oob_alpha : NULL,
                                 &gen9_bounds);

   /* The surviving access is inside the predicate inserted above. Tell the
    * later AGX image lowering that it must not add its own second bounds
    * query around the cloned instruction. */
   if (progress) {
      nir_shader_intrinsics_pass(nir, mark_lowered_access_in_bounds,
                                 nir_metadata_all, &gen9_bounds);
   }

   if (gen9_bounds) {
      progress |= nir_shader_intrinsics_pass(nir, saturate_store_layer,
                                             nir_metadata_control_flow, NULL);
   }

   return progress;
}
