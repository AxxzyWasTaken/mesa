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

   b->cursor = nir_before_instr(&intr->instr);
   const unsigned c = nir_image_intrinsic_coord_components(intr) - 1;
   nir_def *coord = intr->src[1].ssa;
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
