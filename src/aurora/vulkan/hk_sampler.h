/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_device.h"
#include "hk_physical_device.h"
#include "hk_private.h"

#include "vk_sampler.h"
#include "vk_ycbcr_conversion.h"

#include "vk_format.h"

/* LOD has six fractional bits, so one step moves x.5 to the upper level
 * (hk_d3d_nearest_mip). */
#define HK_D3D_NEAREST_MIP_BIAS (1.0f / 64.0f)

struct hk_sampler {
   struct vk_sampler vk;
   VkClearColorValue custom_border;
   bool has_border;
   /* The recorded border is VkBorderColor integer data. A float-typed
    * sample of a scaled view converts it to the texel value. */
   bool border_is_int;
   /* Deferred G17P FLOAT_OPAQUE_BLACK sampler: planes[0] holds native
    * OPAQUE_BLACK, planes[1] holds TRANSPARENT_BLACK, and rgba4_clamp_1_*
    * holds OPAQUE_WHITE so descriptors stay valid if an RGBA4 view is created
    * later and flips border_emulation to 1. */
   bool deferred_rgba4_border;
   struct hk_rc_sampler *rgba4_clamp_1_hw;
   struct hk_rc_sampler *rgba4_clamp_1_unbiased;

   /* Shader-visible immutable sampling state for explicit reconstruction. */
   struct vk_ycbcr_conversion_state ycbcr;
   VkFilter min_filter, mag_filter;
   float mip_lod_bias;
   /* mip_lod_bias is strictly hk_d3d_nearest_mip's +1/64 over an API bias of
    * 0, and every sampler property that could distinguish LOD 0 from +1/64
    * (mag/min filter, anisotropy, comparison, unnormalized coordinates, YCbCr,
    * reduction mode) makes +1/64 a no-op at explicit level 0. */
   bool d3d_nearest_mip_noop_at_zero;
   /* Provably identity-safe when sampling pixel centers at mip 0 of a >= 2x2
    * 2D image (non-compare, normalized, zero API bias, weighted average, no
    * border/YCbCr/min-max emulation, and non-border wrap when linear-filtered).
    * Per-slot booleans record the exact flag passed to
    * hk_sampler_heap_note_copy_1to1_safe() for each hardware heap entry so
    * deduplicated slots are evaluated from their own packed hardware state and
    * unbalanced refcounts cannot occur on destroy. */
   bool copy_1to1_safe;
   bool copy_1to1_safe_noted;
   bool plane_hw_copy_1to1_safe[2];
   bool plane_unbiased_copy_1to1_safe[2];
   bool rgba4_hw_copy_1to1_safe;
   bool rgba4_unbiased_copy_1to1_safe;

   uint8_t plane_count;
   uint16_t lod_bias_fp16;
   /* Bits 12..13 of hk_sampled_image_descriptor_sw::scaled_conversion for
    * emulated MIN/MAX samplers on Gen4/Gen4_HAL200; 0 for weighted average,
    * point-only samplers, or native Gen5 hardware minmax. */
   uint16_t minmax_flags;
   /* AGX2 only: original packed Gen4 sampler state word (filters, LOD clamps,
    * wrap, coordinates) while planes[0..1].hw hold point-tap heap samplers. */
   struct agx_sampler_packed minmax_orig_word;

   struct {
      struct hk_rc_sampler *hw;
      /* G17P explicit-bias samples combine both biases before quantization. */
      struct hk_rc_sampler *unbiased;
   } planes[2];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_sampler, vk.base, VkSampler,
                               VK_OBJECT_TYPE_SAMPLER)

VkBorderColor hk_fold_custom_border_color(enum agx_chip chip,
                                          bool scaled_sampling,
                                          const VkSamplerCreateInfo *info);

/* VK_EXT_descriptor_buffer capture/replay data of a sampler: each plane's
 * sampler heap indices plus one, 0 for none. */
struct hk_sampler_capture {
   uint16_t hw[2];
   uint16_t unbiased[2];
};
