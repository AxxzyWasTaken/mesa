/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_descriptor_set_layout.h"
#include "hk_sampler.h"

void
hk_descriptor_set_layout_hash(struct hk_descriptor_set_layout *layout)
{
   struct mesa_blake3 blake3_ctx;
   _mesa_blake3_init(&blake3_ctx);

#define BLAKE3_UPDATE_VALUE(x) \
   _mesa_blake3_update(&blake3_ctx, &(x), sizeof(x))
   /* Ordinary shader proofs distinguish pushed CPU snapshots from allocated
    * sets. Binding layouts alone cannot identify that proof domain. The
    * Vulkan shader cache consumes this hash, so separate both kinds here. */
   const bool push = layout->vk.flags &
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
   BLAKE3_UPDATE_VALUE(push);
   /* Descriptor-buffer and update-after-bind-pool sets are never snapshotted on
    * the CPU at record time (HK_FEAT_DESCRIPTOR_BUFFER / hk_static_set_mask()),
    * so shaders compile differently for them. */
   const VkDescriptorSetLayoutCreateFlags buffer_flags = layout->vk.flags &
      (VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT |
       VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT |
       VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT);
   BLAKE3_UPDATE_VALUE(buffer_flags);
   BLAKE3_UPDATE_VALUE(layout->descriptor_generation);
   BLAKE3_UPDATE_VALUE(layout->native_sampler_indices);
   BLAKE3_UPDATE_VALUE(layout->non_variable_descriptor_buffer_size);
   BLAKE3_UPDATE_VALUE(layout->vk.dynamic_descriptor_count);
   BLAKE3_UPDATE_VALUE(layout->binding_count);

   for (uint32_t b = 0; b < layout->binding_count; b++) {
      BLAKE3_UPDATE_VALUE(layout->binding[b].type);
      BLAKE3_UPDATE_VALUE(layout->binding[b].flags);
      BLAKE3_UPDATE_VALUE(layout->binding[b].array_size);
      BLAKE3_UPDATE_VALUE(layout->binding[b].offset);
      BLAKE3_UPDATE_VALUE(layout->binding[b].stride);
      BLAKE3_UPDATE_VALUE(layout->binding[b].dynamic_buffer_index);

      if (layout->binding[b].immutable_samplers != NULL) {
         for (uint32_t i = 0; i < layout->binding[b].array_size; i++) {
            const struct hk_sampler *sampler =
               layout->binding[b].immutable_samplers[i];
            const bool has_sampler = sampler != NULL;
            BLAKE3_UPDATE_VALUE(has_sampler);
            /* These shader-visible values were initialized with the sampler.
             * Samples add an immutable sampler's LOD bias as a shader
             * constant, or drop hk_d3d_nearest_mip's no-op adjustment at
             * explicit level 0 (hk_lower_g17p_sampler_bias(),
             * hk_nir_fold_known_lod_bias()). */
            if (sampler != NULL) {
               BLAKE3_UPDATE_VALUE(sampler->has_border);
               BLAKE3_UPDATE_VALUE(sampler->deferred_rgba4_border);
               BLAKE3_UPDATE_VALUE(sampler->minmax_flags);
               BLAKE3_UPDATE_VALUE(sampler->mip_lod_bias);
               BLAKE3_UPDATE_VALUE(sampler->d3d_nearest_mip_noop_at_zero);
               BLAKE3_UPDATE_VALUE(sampler->min_filter);
               BLAKE3_UPDATE_VALUE(sampler->mag_filter);
               const bool has_ycbcr = sampler->vk.ycbcr_conversion != NULL;
               BLAKE3_UPDATE_VALUE(has_ycbcr);
               if (has_ycbcr)
                  BLAKE3_UPDATE_VALUE(sampler->ycbcr);
            }
         }
      }
   }
#undef BLAKE3_UPDATE_VALUE
   _mesa_blake3_final(&blake3_ctx, layout->vk.blake3);

   if (!layout->has_immutable_samplers) {
      layout->immutable_samplers_hash = 0;
      return;
   }

   struct mesa_blake3 imm_ctx;
   _mesa_blake3_init(&imm_ctx);
#define IMM_UPDATE(x) _mesa_blake3_update(&imm_ctx, &(x), sizeof(x))
   for (uint32_t b = 0; b < layout->binding_count; b++) {
      const struct hk_descriptor_set_binding_layout *binding =
         &layout->binding[b];
      if (!binding->immutable_samplers)
         continue;
      IMM_UPDATE(b);
      IMM_UPDATE(binding->type);
      IMM_UPDATE(binding->offset);
      IMM_UPDATE(binding->stride);
      IMM_UPDATE(binding->array_size);
      for (uint32_t i = 0; i < binding->array_size; i++) {
         const struct hk_sampler *sampler = binding->immutable_samplers[i];
         const bool present = sampler != NULL;
         IMM_UPDATE(present);
         if (!present)
            continue;
         IMM_UPDATE(sampler->plane_count);
         const unsigned planes =
            MIN2(sampler->plane_count, (unsigned)ARRAY_SIZE(sampler->planes));
         for (unsigned p = 0; p < planes; p++) {
            const bool has_hw = sampler->planes[p].hw != NULL;
            IMM_UPDATE(has_hw);
            if (has_hw) {
               IMM_UPDATE(sampler->planes[p].hw->index);
               IMM_UPDATE(sampler->planes[p].hw->key);
            }
            const bool has_unbiased = sampler->planes[p].unbiased != NULL;
            IMM_UPDATE(has_unbiased);
            if (has_unbiased)
               IMM_UPDATE(sampler->planes[p].unbiased->index);
         }
         const bool has_r4_hw = sampler->rgba4_clamp_1_hw != NULL;
         IMM_UPDATE(has_r4_hw);
         if (has_r4_hw)
            IMM_UPDATE(sampler->rgba4_clamp_1_hw->index);
         const bool has_r4_unbiased = sampler->rgba4_clamp_1_unbiased != NULL;
         IMM_UPDATE(has_r4_unbiased);
         if (has_r4_unbiased)
            IMM_UPDATE(sampler->rgba4_clamp_1_unbiased->index);
         IMM_UPDATE(sampler->lod_bias_fp16);
         IMM_UPDATE(sampler->mip_lod_bias);
         IMM_UPDATE(sampler->minmax_flags);
         IMM_UPDATE(sampler->minmax_orig_word);
         IMM_UPDATE(sampler->has_border);
         IMM_UPDATE(sampler->deferred_rgba4_border);
         IMM_UPDATE(sampler->border_is_int);
         IMM_UPDATE(sampler->custom_border);
         const bool has_ycbcr = sampler->vk.ycbcr_conversion != NULL;
         IMM_UPDATE(has_ycbcr);
         if (has_ycbcr)
            IMM_UPDATE(sampler->ycbcr);
      }
   }
#undef IMM_UPDATE
   blake3_hash imm_hash;
   _mesa_blake3_final(&imm_ctx, imm_hash);
   uint64_t h = 0;
   memcpy(&h, imm_hash, sizeof(h));
   layout->immutable_samplers_hash = h ? h : 1u;
}
