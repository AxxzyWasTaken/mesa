/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_nir_lower_robust_image.h"

#include "agx_pack.h"
#include "nir.h"
#include "nir_builder.h"

struct hk_robust_image_lowering {
   bool lower_ms_loads;
   bool lower_stores;
};

static bool
should_lower_robust_image(const nir_intrinsic_instr *intr, const void *data)
{
   const struct hk_robust_image_lowering *options = data;

   /* Image atomics lower to raw memory and always need an explicit bounds
    * predicate, and so do 64-bit atomic loads and stores. The hardware bounds
    * other accesses to the view, except where the options say otherwise. */
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
      if ((nir_intrinsic_access(intr) & ACCESS_ATOMIC) &&
          intr->def.bit_size == 64)
         return true;
      return options->lower_ms_loads &&
             nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_MS;
   case nir_intrinsic_image_deref_store:
      if ((nir_intrinsic_access(intr) & ACCESS_ATOMIC) &&
          nir_src_bit_size(intr->src[3]) == 64)
         return true;
      return options->lower_stores;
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

bool
hk_nir_lower_robust_image_access(nir_shader *nir, bool lower_ms_loads,
                                 bool lower_stores)
{
   const struct hk_robust_image_lowering options = {
      .lower_ms_loads = lower_ms_loads,
      .lower_stores = lower_stores,
   };

   const bool progress =
      nir_lower_robust_access_cb(nir, should_lower_robust_image,
                                 lower_ms_loads ? formatless_oob_alpha : NULL,
                                 &options);

   /* The surviving access is inside the predicate inserted above. Tell the
    * later AGX image lowering that it must not add its own second bounds
    * query around the cloned instruction. */
   if (progress) {
      nir_shader_intrinsics_pass(nir, mark_lowered_access_in_bounds,
                                 nir_metadata_all, (void *)&options);
   }

   return progress;
}
