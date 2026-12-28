/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Pure-C canonical pre-fusion key packing and record-flag framing for the
 * FS2CS warm disk cache.
 *
 * Pre-fusion keying hashes the serialized VS/FS NIR snapshots together with a
 * canonicalized, padding-free, shader-ID-free representation of hk_fs2cs_key.
 * On a warm disk-cache hit, hk_fs2cs_get_or_compile() loads the compiled
 * compute shader and its uses_txd metadata directly without deserializing
 * VS/FS NIR, running hk_nir_build_fs2cs(), or re-serializing the fused CS NIR.
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HK_FS2CS_PREFUSION_HEADER_BYTES 12u
#define HK_FS2CS_PREFUSION_VELEM_BYTES  11u
#define HK_FS2CS_PREFUSION_RT_BYTES     7u

#define HK_FS2CS_PREFUSION_FLAG_USES_TXD (1u << 0)
#define HK_FS2CS_PREFUSION_VALID_FLAGS   (HK_FS2CS_PREFUSION_FLAG_USES_TXD)

static inline void
hk_fs2cs_put_le16(uint8_t *dst, uint16_t v)
{
   dst[0] = (uint8_t)(v & 0xffu);
   dst[1] = (uint8_t)((v >> 8) & 0xffu);
}

static inline void
hk_fs2cs_put_le32(uint8_t *dst, uint32_t v)
{
   dst[0] = (uint8_t)(v & 0xffu);
   dst[1] = (uint8_t)((v >> 8) & 0xffu);
   dst[2] = (uint8_t)((v >> 16) & 0xffu);
   dst[3] = (uint8_t)((v >> 24) & 0xffu);
}

/* Pack the non-ID, non-array scalar fields of hk_fs2cs_key into 12 deterministic
 * bytes with zero uninitialized padding. */
static inline void
hk_fs2cs_pack_key_header(uint8_t out[HK_FS2CS_PREFUSION_HEADER_BYTES],
                         uint32_t attribs_read, uint8_t num_verts,
                         uint8_t topology, bool indexed, bool needs_dst_read,
                         bool dynamic_strides, bool raw_tex_desc,
                         bool legacy_vbo, bool no_tex_extent_spare,
                         uint8_t vbo_robustness, uint8_t rt_count,
                         uint8_t pbe_set, uint8_t block_fmt,
                         uint8_t block_fmt1, bool no_compute_cprog,
                         bool roll_block_fast_loop, bool stencil_test,
                         bool subrect_clear, bool primitive_restart)
{
   hk_fs2cs_put_le32(out + 0, attribs_read);
   out[4] = num_verts;
   out[5] = topology;
   out[6] = (uint8_t)((indexed ? (1u << 0) : 0u) |
                      (needs_dst_read ? (1u << 1) : 0u) |
                      (dynamic_strides ? (1u << 2) : 0u) |
                      (raw_tex_desc ? (1u << 3) : 0u) |
                      (legacy_vbo ? (1u << 4) : 0u) |
                      (no_tex_extent_spare ? (1u << 5) : 0u) |
                      (((uint32_t)vbo_robustness & 0x3u) << 6));
   out[7] = rt_count;
   out[8] = pbe_set;
   out[9] = block_fmt;
   out[10] = (uint8_t)((no_compute_cprog ? (1u << 0) : 0u) |
                       (roll_block_fast_loop ? (1u << 1) : 0u) |
                       (stencil_test ? (1u << 2) : 0u) |
                       (subrect_clear ? (1u << 3) : 0u) |
                       (primitive_restart ? (1u << 4) : 0u));
   out[11] = block_fmt1;
}

/* Pack one agx_velem_key into 11 deterministic bytes, stripping _pad0/_pad1. */
static inline void
hk_fs2cs_pack_velem_fields(uint8_t out[HK_FS2CS_PREFUSION_VELEM_BYTES],
                           uint32_t divisor, uint16_t stride, uint16_t offset,
                           uint8_t format, bool instanced, bool unaligned,
                           bool has_binding, uint8_t binding, bool has_offset,
                           bool stride_in_base)
{
   hk_fs2cs_put_le32(out + 0, divisor);
   hk_fs2cs_put_le16(out + 4, stride);
   hk_fs2cs_put_le16(out + 6, offset);
   out[8] = format;
   out[9] = (uint8_t)((instanced ? (1u << 0) : 0u) |
                      (unaligned ? (1u << 1) : 0u) |
                      (has_binding ? (1u << 2) : 0u) |
                      (((uint32_t)binding & 0x1fu) << 3));
   out[10] = (uint8_t)((has_offset ? (1u << 0) : 0u) |
                       (stride_in_base ? (1u << 1) : 0u));
}

/* Pack one hk_fs2cs_rt_key into 7 deterministic bytes, stripping _pad0/_pad1
 * and zeroing unused blend state when blend_enable is false. */
static inline void
hk_fs2cs_pack_rt_fields(uint8_t out[HK_FS2CS_PREFUSION_RT_BYTES],
                        uint8_t base_type, uint8_t clamp_mode,
                        uint8_t write_mask, uint8_t fs_loc, bool blend_enable,
                        uint8_t float_rtz, bool block_dst_read,
                        uint8_t color_op, uint8_t alpha_op, uint8_t src_color,
                        uint8_t dst_color, uint8_t src_alpha,
                        uint8_t dst_alpha)
{
   out[0] = (uint8_t)(((uint32_t)base_type & 0x3u) |
                      (((uint32_t)clamp_mode & 0x3u) << 2) |
                      (((uint32_t)write_mask & 0xfu) << 4));
   out[1] = (uint8_t)(((uint32_t)fs_loc & 0x3u) |
                      (blend_enable ? (1u << 2) : 0u) |
                      (((uint32_t)float_rtz & 0x3u) << 3) |
                      (block_dst_read ? (1u << 5) : 0u));
   if (blend_enable) {
      out[2] = (uint8_t)(((uint32_t)color_op & 0xfu) |
                         (((uint32_t)alpha_op & 0xfu) << 4));
      out[3] = src_color;
      out[4] = dst_color;
      out[5] = src_alpha;
      out[6] = dst_alpha;
   } else {
      out[2] = 0u;
      out[3] = 0u;
      out[4] = 0u;
      out[5] = 0u;
      out[6] = 0u;
   }
}

static inline uint8_t
hk_fs2cs_prefusion_flags_encode(bool uses_txd)
{
   return uses_txd ? HK_FS2CS_PREFUSION_FLAG_USES_TXD : 0u;
}

static inline bool
hk_fs2cs_prefusion_flags_decode(uint8_t flags, bool *uses_txd_out)
{
   if (flags & ~HK_FS2CS_PREFUSION_VALID_FLAGS)
      return false;
   if (uses_txd_out)
      *uses_txd_out = (flags & HK_FS2CS_PREFUSION_FLAG_USES_TXD) != 0;
   return true;
}

#ifdef __cplusplus
}
#endif
