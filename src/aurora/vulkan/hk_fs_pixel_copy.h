/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "nir.h"

struct vk_descriptor_set_layout;

enum hk_fs_copy_kind {
   HK_FS_COPY_NONE = 0,
   /* texelFetch(tex, ivec2(px, py), 0) */
   HK_FS_COPY_TXF,
   /* texture / textureLod(tex, base * scale + bias, 0.0) */
   HK_FS_COPY_AFFINE_UV,
};

enum hk_fs_copy_scalar_src {
   HK_FS_COPY_SCALAR_CONST = 0,
   HK_FS_COPY_SCALAR_UBO,
   HK_FS_COPY_SCALAR_PUSH,
   HK_FS_COPY_SCALAR_TEX_DIM,
};

enum hk_fs_copy_output_type {
   HK_FS_COPY_OUT_FLOAT = 0,
   HK_FS_COPY_OUT_UINT,
   HK_FS_COPY_OUT_SINT,
};

struct hk_fs_copy_scalar {
   uint8_t src; /* enum hk_fs_copy_scalar_src */
   bool neg;
   bool inv;
   /* CONST: IEEE-754 float32 bits.
    * UBO / PUSH: 4-byte-aligned byte offset.
    * TEX_DIM: 0 for width, 1 for height. */
   uint32_t value;
};

/* Pure POD summary of a fragment shader that is provably a side-effect-free
 * 1:1 pixel copy from a single static 2D texture to FRAG_RESULT_DATA0.
 * Stored inside hk_shader_info, so it must never retain pointers. */
struct hk_fs_copy_1to1 {
   uint8_t kind;                /* enum hk_fs_copy_kind */
   uint8_t output_type;         /* enum hk_fs_copy_output_type */
   uint8_t identity_components; /* 1..4 consecutive channels copied verbatim */
   uint8_t pixel_origin_int;    /* bit 0 = X, bit 1 = Y: base is integer px */

   uint16_t tex_set, tex_binding;
   uint16_t samp_set, samp_binding;
   uint32_t tex_array_idx;
   uint32_t samp_array_idx;
   /* Push-constant-indexed sampler array (e.g. DXVK 2048-entry bindless
    * sampler heap indexed by a 16-bit push constant):
    *   raw = load_u{samp_idx_bits}(push + samp_idx_push_off)
    *   idx = min((raw >> samp_idx_shift) & samp_idx_mask, samp_idx_clamp) */
   bool samp_idx_is_push;
   uint8_t samp_idx_bits;  /* 8, 16, or 32 */
   uint8_t samp_idx_shift; /* 0..31 */
   uint16_t samp_idx_push_off;
   uint32_t samp_idx_mask;
   uint32_t samp_idx_clamp; /* UINT32_MAX if unclamped in NIR */

   /* Compiled push-descriptor offset + 1 (0 = no proven push binding).
    * When samp_idx_is_push, samp_push_off holds element 0's offset + 1 and
    * samp_push_array_size bounds the element index. */
   uint16_t tex_push_off;
   uint16_t samp_push_off;
   uint32_t samp_push_array_size;
   bool tex_push_native_sampler_idx;
   bool samp_push_native_sampler_idx;
   bool tex_push_combined;

   /* Single UBO supplying any HK_FS_COPY_SCALAR_UBO operands (if ubo_bytes > 0). */
   uint16_t ubo_set, ubo_binding;
   uint32_t ubo_array_idx;
   uint16_t ubo_push_off; /* Compiled layout offset + 1 */
   uint32_t ubo_min_offset;
   uint32_t ubo_bytes;

   /* Affine UV parameters for X (0) and Y (1):
    * coord[a] = base[a] * scale[a] + bias[a]. */
   struct hk_fs_copy_scalar scale[2];
   struct hk_fs_copy_scalar bias[2];
};

/* Maximum surface dimension for which float32 (x + 0.5) * fl(1/dim) stays
 * strictly within 0.0005 texels of the exact pixel center across [0, dim-1]. */
#define HK_FS_COPY_MAX_DIM 8192u

struct hk_fs_copy_1to1 hk_fs_analyze_pixel_copy(const nir_shader *fs);

void hk_fs_copy_populate_push_offsets(
   struct hk_fs_copy_1to1 *c, unsigned set_layout_count,
   struct vk_descriptor_set_layout *const *set_layouts,
   uint32_t sampled_desc_stride);

/* Evaluate whether the affine UV parameters in @scale / @bias produce an exact
 * 1:1 identity mapping over [0, width) x [0, height). Any PUSH scalars must
 * already have been resolved into CONST bits by the caller; UBO scalars read
 * from @ubo_bytes (which covers [ubo_min_offset, ubo_min_offset + ubo_size)). */
bool hk_fs_copy_eval_affine_1to1(const struct hk_fs_copy_scalar scale[2],
                                 const struct hk_fs_copy_scalar bias[2],
                                 uint8_t pixel_origin_int,
                                 uint32_t ubo_min_offset,
                                 const uint8_t *ubo_data, uint32_t ubo_size,
                                 uint32_t width, uint32_t height);
