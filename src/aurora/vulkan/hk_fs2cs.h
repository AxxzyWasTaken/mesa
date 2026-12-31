/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * General 1-draw fullscreen render-pass-to-compute lowering (FS2CS) for
 * depthless passes and passes whose bound depth/stencil attachments are
 * untouched.
 *
 * On M5, dependent render passes must serialize TA after the previous render's
 * 3D work. Single-draw fullscreen render passes with no depth/stencil access
 * (bloom, blur, downsample, upsample, tone-map, post-process, composite) pay
 * ~17-50 us of TA/3D kick and handoff overhead per pass. Lowering eligible
 * 1-draw passes into native CDM compute dispatches that evaluate the vertex
 * shader, perform exact homogeneous rasterization with 2x2 quad derivatives,
 * run the fragment shader, and store through hardware PBE eliminates the TA/3D
 * handoff and lets consecutive passes coalesce into one CDM stream separated
 * by hardware cache-flush barriers.
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "agx_chip.h"
#include "agx_device.h"
#include "agx_inflight_cache_core.h"
#include "agx_linker.h"
#include "agx_nir.h"
#include "agx_nir_lower_vbo.h"
#include "agx_viewport.h"
#include "hk_early_reject.h"
#include "hk_fs2cs_key_core.h"
#include "hk_native_descriptor_pack.h"
#include "nir.h"
#include "util/disk_cache.h"
#include "util/hash_table.h"
#include "util/simple_mtx.h"
#include "util/u_atomic.h"
#include "vk_graphics_state.h"
#include "vulkan/vulkan_core.h"

struct ail_layout;
struct hk_cmd_buffer;
struct hk_cs;
struct hk_device;
struct hk_fs2cs_multidraw;
struct hk_image_view;
struct hk_shader;
struct hk_root_descriptor_table;

enum hk_fs2cs_topology {
   HK_FS2CS_TOPO_TRI_LIST = 0,
   HK_FS2CS_TOPO_TRI_STRIP = 1,
   HK_FS2CS_TOPO_TRI_FAN = 2,
};

#define HK_FS2CS_MAX_COALESCED_BATCH 512u
#define HK_FS2CS_MAX_PIXELS_HAL300 600000u
/* Classic and HAL200 command streams (AGX2, G15, HAL200) benefit from folding
 * a 1024x640 top bloom level into the same compute stream. HAL300 typed kicks
 * have lower per-kick overhead and cross the tile-vs-compute store breakeven
 * earlier, so keep the tighter 600k cap there. */
/* On M6 (G18G / AGX3D), hardware 3D tile kicks are much cheaper than earlier
 * generations, so a standalone full-screen compute pass loses above ~160x160
 * (32k px), while passes that coalesce into a compute stream stay faster through
 * 512x512 (262k px) without splitting chains into extra VDM/CDM handoffs. */
#define HK_FS2CS_MAX_PIXELS_AGX3D_STANDALONE 32768u
#define HK_FS2CS_MAX_PIXELS_AGX3D_COALESCED  262144u
#define HK_FS2CS_MAX_PIXELS (1024u * 640u)

static inline uint64_t
hk_fs2cs_max_pixels_for_stream(enum agx_chip chip, bool coalescing)
{
   if (agx_chip_is_agx3d(chip))
      return coalescing ? HK_FS2CS_MAX_PIXELS_AGX3D_COALESCED
                        : HK_FS2CS_MAX_PIXELS_AGX3D_STANDALONE;
   if (agx_chip_command_stream_generation(chip) == AGX_CS_GENERATION_HAL300)
      return HK_FS2CS_MAX_PIXELS_HAL300;
   return HK_FS2CS_MAX_PIXELS;
}

static inline uint64_t
hk_fs2cs_max_pixels(enum agx_chip chip)
{
   return hk_fs2cs_max_pixels_for_stream(chip, true);
}

#define HK_FS2CS_MAX_RTS 4
#define HK_FS2CS_MAX_TRIS 8u
#define HK_FS2CS_MAX_DRAWS 4u
#define HK_FS2CS_MULTIDRAW_MAX_PIXELS (256u * 256u)
/* Read-only stencil FS2CS fetches S8_UINT across the full dispatch area and,
 * on compressed LOAD passes, reads dst and rewrites 32x32 tiles even where
 * stencil fails, whereas hardware 3D rejects failing fragments in early-Z/S
 * and keeps multi-draw passes in tile memory. Restricting read-only stencil
 * to single-draw passes at <= 256x256 (65,536 px) keeps the working set in L2
 * where full CDM dispatch stays at or below VDM's tiling-only floor even at
 * 0% stencil pass rate, while large or multi-draw sparse masks stay on 3D. */
#define HK_FS2CS_STENCIL_MAX_PIXELS (256u * 256u)
/* The loop over the triangles of a draw runs the vertex shader and the triangle
 * setup again for each pixel and each triangle, so its time grows with pixels
 * times triangles. On M1 it passes the time of a render at about 750k. The
 * limit is HK_FS2CS_MAX_TRIS triangles at 256x256, or two at 512x512. */
#define HK_FS2CS_MULTI_TRI_MAX_PIXEL_TRIS (256u * 256u * HK_FS2CS_MAX_TRIS)
#define HK_FS2CS_NUM_VERTS_MULTI_TRI 0u
/* A blended quad on a tiny target has almost nothing to shade, so what counts is
 * the fixed time of a step. On M5 a chain of such steps, each reading what the
 * step before it wrote, takes about 15 us per step as dispatches with a flush
 * between them, at 64x64 and at 128x128 alike, and 9 to 12 us as renders. The
 * limit is the largest target that was measured. */
#define HK_FS2CS_TINY_BLEND_QUAD_MAX_PIXELS (128u * 128u)

/* Whether a draw is faster as a render although a dispatch can do it. */
static inline bool
hk_fs2cs_tiny_blend_quad_prefers_render(enum agx_chip chip, uint32_t num_tris,
                                        bool blend_or_mask, uint64_t pixels)
{
   return agx_chip_g17_m5(chip) && num_tris >= 2 && blend_or_mask &&
          pixels <= HK_FS2CS_TINY_BLEND_QUAD_MAX_PIXELS;
}

enum hk_fs2cs_rt_base_type {
   HK_FS2CS_RT_FLOAT = 0,
   HK_FS2CS_RT_UINT = 1,
   HK_FS2CS_RT_SINT = 2,
};

enum hk_fs2cs_rt_clamp {
   HK_FS2CS_CLAMP_NONE = 0,
   HK_FS2CS_CLAMP_UNORM = 1,
   HK_FS2CS_CLAMP_SNORM = 2,
};

enum hk_fs2cs_float_rtz {
   HK_FS2CS_FLOAT_RTZ_NONE = 0,
   HK_FS2CS_FLOAT_RTZ_F16 = 1,
   HK_FS2CS_FLOAT_RTZ_R11G11B10F = 2,
};

enum hk_fs2cs_param_flags {
   HK_FS2CS_FLAG_CULL_FRONT = BITFIELD_BIT(0),
   HK_FS2CS_FLAG_CULL_BACK = BITFIELD_BIT(1),
   HK_FS2CS_FLAG_FRONT_CCW = BITFIELD_BIT(2),
   HK_FS2CS_FLAG_DEPTH_CLAMP = BITFIELD_BIT(3),
   HK_FS2CS_FLAG_Z_NEG1_TO_1 = BITFIELD_BIT(4),
   HK_FS2CS_FLAG_PROVOKING_LAST = BITFIELD_BIT(5),
   HK_FS2CS_FLAG_DEPTH_CLIP_DISABLE = BITFIELD_BIT(6),
};

/* Per-dispatch uniform parameter block passed via root.draw.geometry_params. */
struct hk_fs2cs_params {
   float vp_scale_x, vp_scale_y, vp_trans_x, vp_trans_y;
   float vp_z_scale, vp_z_bias;
   float vp_min_z, vp_max_z;
   /* In whole pixels: hk_fs2cs_viewport_pixel_range(). */
   float vp_min_x, vp_max_x;
   float vp_min_y, vp_max_y;

   int32_t origin_x, origin_y;
   int32_t disp_x0, disp_y0, disp_x1, disp_y1;
   int32_t ra_x0, ra_y0, ra_x1, ra_y1;
   int32_t sc_x0, sc_y0, sc_x1, sc_y1;
   int32_t clear_x0, clear_y0, clear_x1, clear_y1;

   uint32_t clear_color[HK_FS2CS_MAX_RTS][4];
   float blend_constants[4];

   uint32_t first_vertex;
   int32_t vertex_offset;
   uint32_t first_instance;
   uint32_t flags;
   uint32_t load_clear_mask;
   uint32_t num_tris;
   uint32_t prims_per_inst;
   uint32_t index_count;

   uint64_t index_buffer_addr;
   uint32_t index_buffer_range_B;
   uint32_t index_size_B;
   int32_t mip_w, mip_h;

   /* Packed read-only stencil test state per face (when key->stencil_test):
    * bits [2:0]   = VkCompareOp (0..7)
    * bits [15:8]  = compare_mask & 0xff
    * bits [23:16] = (reference & compare_mask) & 0xff */
   uint32_t stencil_front;
   uint32_t stencil_back;
   uint32_t restart_index;
   uint32_t instance_count;
};

static inline uint32_t
hk_fs2cs_pack_stencil_face(const struct vk_stencil_test_face_state *face)
{
   const uint32_t op = (uint32_t)face->op.compare & 0x7u;
   const uint32_t cm = face->compare_mask & 0xffu;
   const uint32_t ref_m = (face->reference & cm) & 0xffu;
   return op | (cm << 8) | (ref_m << 16);
}

/* The rows or columns that a viewport shows, from *min to *max - 1. These draws
 * are filled triangles with one sample per pixel, in its center, so this is the
 * scissor that the same draw gets in a render (hk_viewport_pixel_inset()). The
 * shader compares pixel centers with it, which are never on an edge.
 */
static inline void
hk_fs2cs_viewport_pixel_range(float start, float size, unsigned limit,
                              unsigned *min, unsigned *max)
{
   const struct agx_pixel_inset center = agx_pixel_inset_samples(0x88, 1);

   agx_viewport_pixel_range(start, start + size, center.left, center.right,
                            limit, min, max);
}

/* AGX3B compressed 32x32 compute imageblock + block-store (IMGWBLK) mode.
 * HK_FS2CS_BLOCK_NONE uses scalar bindless_image_store (M5 Gen10 compressed
 * storage PBE, or uncompressed targets on AGX3B). */
enum hk_fs2cs_block_fmt {
   HK_FS2CS_BLOCK_NONE = 0,
   HK_FS2CS_BLOCK_U8NORM_4,
   HK_FS2CS_BLOCK_S8NORM_4,
   HK_FS2CS_BLOCK_SRGBA8_4,
   HK_FS2CS_BLOCK_U8NORM_1,
   HK_FS2CS_BLOCK_S8NORM_1,
   HK_FS2CS_BLOCK_SRGBA8_1,
   HK_FS2CS_BLOCK_I8_4,
   HK_FS2CS_BLOCK_I8_1,
   HK_FS2CS_BLOCK_RGB10A2,
   HK_FS2CS_BLOCK_RG11B10F,
   HK_FS2CS_BLOCK_F16_1,
   HK_FS2CS_BLOCK_F16_2,
   HK_FS2CS_BLOCK_F16_4,
   HK_FS2CS_BLOCK_I16_1,
   HK_FS2CS_BLOCK_I16_2,
   HK_FS2CS_BLOCK_I16_4,
   HK_FS2CS_BLOCK_I32_1,
   HK_FS2CS_BLOCK_I32_2,
   HK_FS2CS_BLOCK_I32_4,
   HK_FS2CS_BLOCK_U8NORM_2,
   HK_FS2CS_BLOCK_S8NORM_2,
   HK_FS2CS_BLOCK_SRGBA8_2,
   HK_FS2CS_BLOCK_I8_2,
};

struct hk_fs2cs_rt_key {
   uint8_t base_type : 2;      /* enum hk_fs2cs_rt_base_type */
   uint8_t clamp_mode : 2;     /* enum hk_fs2cs_rt_clamp */
   uint8_t write_mask : 4;     /* 4-bit mask (0xf when all format channels written) */
   uint8_t fs_loc : 2;         /* mapped FS output location (0..HK_FS2CS_MAX_RTS-1) */
   uint8_t blend_enable : 1;
   uint8_t float_rtz : 2;      /* enum hk_fs2cs_float_rtz */
   uint8_t block_dst_read : 1; /* 1 when this block-store RT reads dst (LOAD/unaligned) */
   uint8_t _pad0 : 2;
   uint8_t color_op : 4;       /* VkBlendOp (0..4) */
   uint8_t alpha_op : 4;       /* VkBlendOp (0..4) */
   uint8_t _pad1;
   uint8_t src_color;          /* VkBlendFactor (0..14) */
   uint8_t dst_color;          /* VkBlendFactor (0..14) */
   uint8_t src_alpha;          /* VkBlendFactor (0..14) */
   uint8_t dst_alpha;          /* VkBlendFactor (0..14) */
};

/* Compile-time cache key for a fused VS+FS->CS compute kernel. */
struct hk_fs2cs_key {
   uint64_t vs_id;
   uint64_t fs_id;
   uint32_t attribs_read;
   struct agx_velem_key attribs[AGX_MAX_ATTRIBS];
   uint8_t num_verts;           /* 3, 4, 6, or HK_FS2CS_NUM_VERTS_MULTI_TRI (0) */
   uint8_t topology;            /* enum hk_fs2cs_topology */
   uint8_t indexed : 1;         /* 0 or 1 */
   uint8_t needs_dst_read : 1;  /* 0 or 1 -> 16x16 tile-aligned WG + barrier */
   uint8_t dynamic_strides : 1; /* 0 or 1 */
   uint8_t raw_tex_desc : 1;    /* 0 = AGX3 heap index, 1 = AGX2 raw tex desc */
   uint8_t legacy_vbo : 1;      /* 0 = agx_nir_lower_vbo_raw (AGX3), 1 = agx_nir_lower_vbo (AGX2) */
   uint8_t no_tex_extent_spare : 1; /* 1 when !agx_chip_texture_descriptor_spare_word() */
   uint8_t vbo_robustness : 2;  /* enum agx_robustness_level */
   uint8_t rt_count;            /* 1..HK_FS2CS_MAX_RTS */
   uint8_t pbe_set;             /* descriptor set slot carrying RT PBEs (+ texs) */
   uint8_t block_fmt;           /* RT0 enum hk_fs2cs_block_fmt (0 = scalar PBE) */
   uint8_t block_fmt1;          /* RT1 enum hk_fs2cs_block_fmt (0 = scalar PBE) */
   uint8_t no_compute_cprog : 1;     /* 1 when device lacks compute CProg preambles */
   uint8_t roll_block_fast_loop : 1; /* 1 to keep AGX3B block-store quadrant loops rolled */
   uint8_t stencil_test : 1;         /* 1 when read-only S8_UINT stencil test active */
   uint8_t subrect_clear : 1;        /* 1 when clear_x0..y1 bounds a deferred CmdClearAttachments */
   uint8_t primitive_restart : 1;    /* 1 when indexed draw enables primitive restart */
   uint8_t _pad_blk : 3;
   struct hk_fs2cs_rt_key rts[HK_FS2CS_MAX_RTS];
};

#define HK_FS2CS_PREFUSION_KEY_MAX_BYTES                                       \
   (HK_FS2CS_PREFUSION_HEADER_BYTES +                                          \
    AGX_MAX_ATTRIBS * HK_FS2CS_PREFUSION_VELEM_BYTES +                         \
    HK_FS2CS_MAX_RTS * HK_FS2CS_PREFUSION_RT_BYTES)

/* Pack @key into deterministic canonical bytes excluding vs_id/fs_id and all
 * struct/bitfield padding. Returns byte length written (0 if invalid or cap
 * is too small). */
static inline size_t
hk_fs2cs_pack_canonical_key(const struct hk_fs2cs_key *key, uint8_t *out,
                            size_t cap)
{
   if (!key || !out || key->rt_count < 1 || key->rt_count > HK_FS2CS_MAX_RTS)
      return 0;

   const size_t attrib_bytes =
      key->attribs_read ? (size_t)AGX_MAX_ATTRIBS * HK_FS2CS_PREFUSION_VELEM_BYTES
                        : 0u;
   const size_t total = HK_FS2CS_PREFUSION_HEADER_BYTES + attrib_bytes +
                        (size_t)key->rt_count * HK_FS2CS_PREFUSION_RT_BYTES;
   if (total > cap)
      return 0;

   uint8_t *p = out;
   hk_fs2cs_pack_key_header(p, key->attribs_read, key->num_verts, key->topology,
                            key->indexed != 0, key->needs_dst_read != 0,
                            key->dynamic_strides != 0, key->raw_tex_desc != 0,
                            key->legacy_vbo != 0, key->no_tex_extent_spare != 0,
                            key->vbo_robustness, key->rt_count, key->pbe_set,
                            key->block_fmt, key->block_fmt1,
                            key->no_compute_cprog != 0,
                            key->roll_block_fast_loop != 0,
                            key->stencil_test != 0,
                            key->subrect_clear != 0,
                            key->primitive_restart != 0);
   p += HK_FS2CS_PREFUSION_HEADER_BYTES;

   if (key->attribs_read != 0) {
      for (unsigned i = 0; i < AGX_MAX_ATTRIBS; ++i) {
         const struct agx_velem_key *a = &key->attribs[i];
         hk_fs2cs_pack_velem_fields(p, a->divisor, a->stride, a->offset,
                                    a->format, a->instanced, a->unaligned,
                                    a->has_binding, a->binding, a->has_offset,
                                    a->stride_in_base);
         p += HK_FS2CS_PREFUSION_VELEM_BYTES;
      }
   }

   for (unsigned i = 0; i < key->rt_count; ++i) {
      const struct hk_fs2cs_rt_key *r = &key->rts[i];
      hk_fs2cs_pack_rt_fields(p, r->base_type, r->clamp_mode, r->write_mask,
                              r->fs_loc, r->blend_enable != 0, r->float_rtz,
                              r->block_dst_read != 0, r->color_op, r->alpha_op,
                              r->src_color, r->dst_color, r->src_alpha,
                              r->dst_alpha);
      p += HK_FS2CS_PREFUSION_RT_BYTES;
   }

   return (size_t)(p - out);
}

enum hk_fs2cs_refusal {
   HK_FS2CS_REFUSE_DISABLED = 0,
   HK_FS2CS_REFUSE_NOT_FIRST_DRAW,
   HK_FS2CS_REFUSE_PASS_SHAPE,
   HK_FS2CS_REFUSE_RT_COUNT,
   HK_FS2CS_REFUSE_DEPTH_STENCIL,
   HK_FS2CS_REFUSE_ATTACHMENT,
   HK_FS2CS_REFUSE_DRAW_SHAPE,
   HK_FS2CS_REFUSE_MAX_PIXELS,
   HK_FS2CS_REFUSE_DYNAMIC_STATE,
   HK_FS2CS_REFUSE_BLEND,
   HK_FS2CS_REFUSE_WRITEMASK,
   HK_FS2CS_REFUSE_SHADERS,
   HK_FS2CS_REFUSE_VBO,
   HK_FS2CS_REFUSE_PBE,
   HK_FS2CS_REFUSE_COMPILE,
   HK_FS2CS_REFUSE_TXD,
   HK_FS2CS_REFUSE_DISPATCH,
   HK_FS2CS_REFUSE_FLUSHED_MIDPASS,
   HK_FS2CS_REFUSE_MERGED,
   HK_FS2CS_REFUSE_COUNT,
};

struct hk_fs2cs_stats {
   uint64_t hits;
   uint64_t coalesced;
   uint64_t compiled;
   uint64_t cache_hits;
   uint64_t refusals[HK_FS2CS_REFUSE_COUNT];
};

struct hk_fs2cs_cache {
   struct agx_inflight_cache_sync sync;
   struct hash_table *ht;
   uint64_t next_shader_id;
   struct hk_fs2cs_stats stats;
};

/* Deferred draw state embedded in struct hk_cmd_buffer. */
struct hk_fs2cs_pending {
   bool pending;
   /* The draw came from a secondary command buffer and outlived its
    * vkCmdExecuteCommands(). The graphics state is what the secondary left
    * bound, and is invalidated as soon as the draw is recorded. */
   bool holds_secondary_state;
   /* Currently replaying secondary command buffers inside
    * vkCmdExecuteCommands(). Multi-draw deferral is disabled during secondary
    * replay so multiple draws or secondaries flush in exact order. */
   bool in_secondary_exec;
   /* The application ended the pass, but the driver did not yet: whether the
    * draw should run as a dispatch depends on what follows the pass
    * (hk_fs2cs_hold_end()). */
   bool end_held;
   /* What followed: a pass that continues the tile pass of this one, or work
    * that shares a compute stream with the dispatch. */
   bool merge_follows;
   bool stream_follows;
   bool compute_follows;
   /* The subpass that ended, if it was one of a render pass object. */
   struct vk_render_pass *held_render_pass;
   uint32_t held_subpass_idx;
   /* Inline barrier fast queue used while end_held is true before any general
    * command or overflowing barrier forces vk.cmd_queue allocation/replay.
    * Chronological order is always inline_barriers[0..inline_barrier_count-1]
    * followed by vk.cmd_queue.cmds (when has_cmd_queue_cmds is true). */
#define HK_FS2CS_INLINE_BARRIERS_MAX 4u
#define HK_FS2CS_INLINE_MEM_MAX      4u
#define HK_FS2CS_INLINE_BUF_MAX      2u
#define HK_FS2CS_INLINE_IMG_MAX      4u
   struct {
      VkDependencyFlags dep_flags;
      uint8_t mem_off, mem_cnt;
      uint8_t buf_off, buf_cnt;
      uint8_t img_off, img_cnt;
   } inline_barriers[HK_FS2CS_INLINE_BARRIERS_MAX];
   VkMemoryBarrier2 inline_mem[HK_FS2CS_INLINE_MEM_MAX];
   VkBufferMemoryBarrier2 inline_buf[HK_FS2CS_INLINE_BUF_MAX];
   VkImageMemoryBarrier2 inline_img[HK_FS2CS_INLINE_IMG_MAX];
   uint8_t inline_barrier_count;
   uint8_t inline_mem_count;
   uint8_t inline_buf_count;
   uint8_t inline_img_count;
   uint8_t inline_rp_mask;
   bool has_cmd_queue_cmds;
   /* The barriers in vk.cmd_queue, and which of them the runtime recorded for a
    * render pass object (vk_command_buffer::runtime_rp_barrier). */
   uint32_t held_barriers;
   uint32_t held_rp_barriers;
   bool indexed;
   uint32_t count;
   uint32_t instance_count;
   uint32_t first;
   int32_t vertex_offset;
   uint32_t first_instance;
   uint64_t saved_dyn_gen;
   struct vk_dynamic_graphics_state saved_dyn;
   struct vk_vertex_input_state saved_vi;
   bool has_saved_vi;
   /* Small 1-RT passes (<= HK_FS2CS_MULTIDRAW_MAX_PIXELS, no push descriptors)
    * may defer up to HK_FS2CS_MAX_DRAWS draws across graphics pipeline/shader/
    * descriptor/descriptor-buffer/VB/IB binds by snapshotting each draw's
    * state lazily into @multidraw on the first state mutation. */
   uint8_t draw_count;
   bool multidraw_eligible;
   bool last_draw_captured;
   struct hk_fs2cs_multidraw *multidraw;
   /* Deferred subrect single-RT colour vkCmdClearAttachments() issued at the
    * start of a fresh pass before any draw (or an incomplete-renderArea
    * LOAD_OP_CLEAR deferred from hk_begin_rendering()). Fused into Draw 0 via
    * params.clear_x0..y1 + load_clear_mask if the pass executes through FS2CS,
    * or emitted via hk_cmd_clear_attachments_emit() on fallback/flush. */
   bool pending_clear;
   bool pending_clear_from_begin_rendering;
   VkClearAttachment pending_clear_att;
   VkClearRect pending_clear_rect;
   int32_t pending_clear_x0, pending_clear_y0;
   int32_t pending_clear_x1, pending_clear_y1;
   /* Deferred clear carried across an empty clear-only pass boundary into the
    * immediately following LOAD_OP_LOAD pass on the exact same single color
    * attachment (consumed in hk_CmdBeginRendering()). */
   bool carried_clear;
   const struct hk_image_view *carried_clear_iview;
   VkClearAttachment carried_clear_att;
   VkClearRect carried_clear_rect;
   int32_t carried_clear_x0, carried_clear_y0;
   int32_t carried_clear_x1, carried_clear_y1;
   /* Transient read-image bloom passed from fs2cs_dispatch_prepared() into
    * hk_fs2cs_dispatch_m5()/hk_fs2cs_dispatch_g17p() without changing their
    * ABI (which unit tests wrap via -Wl,--wrap=). */
   uint64_t dispatch_read_bloom;
   bool has_dispatch_read_bloom;
};

/* Reconstruct the idx-th inline held barrier into @dep. */
static inline void
hk_fs2cs_inline_barrier_dep(const struct hk_fs2cs_pending *p, unsigned idx,
                            VkDependencyInfo *dep)
{
   assert(idx < p->inline_barrier_count);
   const uint8_t mem_cnt = p->inline_barriers[idx].mem_cnt;
   const uint8_t buf_cnt = p->inline_barriers[idx].buf_cnt;
   const uint8_t img_cnt = p->inline_barriers[idx].img_cnt;
   *dep = (VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .dependencyFlags = p->inline_barriers[idx].dep_flags,
      .memoryBarrierCount = mem_cnt,
      .pMemoryBarriers =
         mem_cnt ? &p->inline_mem[p->inline_barriers[idx].mem_off] : NULL,
      .bufferMemoryBarrierCount = buf_cnt,
      .pBufferMemoryBarriers =
         buf_cnt ? &p->inline_buf[p->inline_barriers[idx].buf_off] : NULL,
      .imageMemoryBarrierCount = img_cnt,
      .pImageMemoryBarriers =
         img_cnt ? &p->inline_img[p->inline_barriers[idx].img_off] : NULL,
   };
}

/* Chips supported by HK_FS2CS: AGX2 (M1/M2), AGX3B (Gen9), and HAL300 (M5/G18G). */
static inline bool
hk_fs2cs_supported_chip(enum agx_chip chip)
{
   return agx_chip_agx3_path(chip) || agx_chip_is_agx2(chip);
}

/* First descriptor-set slot past all sets referenced by VS/FS fs2cs_nir. */
unsigned hk_fs2cs_pbe_set(const struct hk_shader *vs,
                          const struct hk_shader *fs);

/* Diagnostic stats reporting (HK_FS2CS_STATS / HK_FS2CS_STATS_FILE). */
bool hk_fs2cs_stats_enabled(void);

/* AGX3B compressed block-store format mapping helpers. */
#define HK_FS2CS_BLOCK_STORE_MAX_RTS      2u
#define HK_FS2CS_BLOCK_STORE_MAX_STRIDE_B 16u

static inline unsigned
hk_fs2cs_block_store_max_rts(const struct agx_device *dev)
{
   /* Two-RT block-store holds outputs across 4 quadrants and needs compute
    * CProg preambles to keep per-thread GPRs within the 1024-thread tier.
    * Legacy G15 firmware without COMPUTE_TI_SPILL_LAUNCH lacks compute CProg
    * preambles, so keep it at 1 RT to avoid wasted cold compiles that fail
    * the 104-GPR gate. */
   return agx_dev_native_compute_preamble(dev) ? HK_FS2CS_BLOCK_STORE_MAX_RTS
                                               : 1u;
}

enum hk_fs2cs_block_fmt hk_fs2cs_block_fmt_for_pipe(enum pipe_format fmt);
unsigned hk_fs2cs_block_fmt_stride_B(enum hk_fs2cs_block_fmt fmt);

static inline enum hk_fs2cs_block_fmt
hk_fs2cs_key_rt_block_fmt(const struct hk_fs2cs_key *key, unsigned rt)
{
   if (rt == 0)
      return (enum hk_fs2cs_block_fmt)key->block_fmt;
   if (rt == 1)
      return (enum hk_fs2cs_block_fmt)key->block_fmt1;
   return HK_FS2CS_BLOCK_NONE;
}

static inline bool
hk_fs2cs_key_uses_block_store(const struct hk_fs2cs_key *key)
{
   return key->block_fmt != HK_FS2CS_BLOCK_NONE ||
          key->block_fmt1 != HK_FS2CS_BLOCK_NONE;
}

/* On AGX3 devices without native compute CProg preambles (e.g. G18G), hoist
 * the dispatch-uniform vertex shader, triangle setup, full-cover test, and
 * affine varying planes into thread-0 workgroup shared memory using 16x16
 * workgroups so the remaining 7 of 8 warps skip setup ALU and avoid carrying
 * setup/slow-path values in GPRs across the fast shading path. */
static inline bool
hk_fs2cs_wg_hoist_setup(const struct hk_fs2cs_key *key)
{
   return key->no_compute_cprog && !hk_fs2cs_key_uses_block_store(key) &&
          key->num_verts != HK_FS2CS_NUM_VERTS_MULTI_TRI;
}

static inline uint32_t
hk_fs2cs_wg_size(const struct hk_fs2cs_key *key)
{
   return (hk_fs2cs_key_uses_block_store(key) || key->needs_dst_read ||
           hk_fs2cs_wg_hoist_setup(key))
             ? 16u
             : 8u;
}

/* Compute per-RT byte offsets within a 32x32 AGX3B compute imageblock tile
 * and total per-pixel imageblock stride (<= HK_FS2CS_BLOCK_STORE_MAX_STRIDE_B
 * so 4 concurrent workgroups fit within the 64 KiB core SRAM budget). */
static inline bool
hk_fs2cs_block_layout(const struct hk_fs2cs_key *key,
                      uint8_t tile_off_out[HK_FS2CS_BLOCK_STORE_MAX_RTS],
                      uint8_t *stride_out)
{
   if (!key || !hk_fs2cs_key_uses_block_store(key) ||
       key->rt_count < 1 || key->rt_count > HK_FS2CS_BLOCK_STORE_MAX_RTS ||
       (key->rt_count < 2 && key->block_fmt1 != HK_FS2CS_BLOCK_NONE))
      return false;

   unsigned off = 0;
   for (unsigned rt = 0; rt < HK_FS2CS_BLOCK_STORE_MAX_RTS; ++rt) {
      if (tile_off_out)
         tile_off_out[rt] = 0;
      if (rt >= key->rt_count)
         continue;
      const enum hk_fs2cs_block_fmt bfmt = hk_fs2cs_key_rt_block_fmt(key, rt);
      if (bfmt == HK_FS2CS_BLOCK_NONE)
         continue;
      const unsigned s = hk_fs2cs_block_fmt_stride_B(bfmt);
      if (s == 0)
         return false;
      const unsigned align = MIN2(s, 8u);
      off = ALIGN_POT(off, align);
      if (off > UINT8_MAX || s > HK_FS2CS_BLOCK_STORE_MAX_STRIDE_B - off)
         return false;
      if (tile_off_out)
         tile_off_out[rt] = (uint8_t)off;
      off += s;
   }
   if (off == 0)
      return false;
   if (stride_out)
      *stride_out = (uint8_t)off;
   return true;
}

/* AGX3B 32x32 block-store FS2CS evaluates four 16x16 quadrants per thread
 * with all four outputs live across a barrier before IMGWBLK.
 *
 * - On devices without native compute CProg preambles (legacy G15 firmware),
 *   uniform setup stays in GPRs across a rolled loop, so keep the 48-GPR
 *   pre-compile cap and unrolled fast loop.
 * - On compute-CProg AGX3B devices (agx_dev_native_compute_preamble()),
 *   uniform VS setup and affine varying planes hoist into uniform registers.
 *   Single-RT, non-multi-tri fragment shaders that fit the 1024-thread
 *   full-occupancy tier (<= 104 GPRs, e.g., multi-tap blurs/TAA/prefilters
 *   that expand register use to hide texture latency) are admitted with a
 *   rolled 4-quadrant loop (keeping <= 48-GPR shaders unrolled) and still
 *   gated strictly by the 104-GPR, zero-spill CS check. Multi-triangle draws
 *   keep the 48-GPR cap because they re-run the VS per pixel per triangle and
 *   already roll their loops.
 * - Standalone (non-coalesced, non-compute-followed) passes using the rolled
 *   >48-GPR path are capped at 256x256 (kick-latency-bound targets) so large
 *   standalone heavy shaders stay on hardware 3D without extra cold compiles or
 *   rolled-loop overhead.
 * - Two-RT block-store passes hold outputs for both RTs across quadrants, so
 *   keep the tighter 32-GPR pre-compile cap there. */
#define HK_FS2CS_BLOCK_STORE_MAX_FS_GPRS                 48u
#define HK_FS2CS_BLOCK_STORE_CPROG_MAX_FS_GPRS           104u
#define HK_FS2CS_BLOCK_STORE_2MRT_MAX_FS_GPRS            32u
#define HK_FS2CS_BLOCK_STORE_MAX_CS_GPRS                 104u
#define HK_FS2CS_BLOCK_STORE_HEAVY_STANDALONE_MAX_PIXELS (256u * 256u)

static inline unsigned
hk_fs2cs_block_store_max_fs_gprs(const struct agx_device *dev)
{
   return agx_chip_native_agx3(dev->chip) &&
                agx_dev_native_compute_preamble(dev)
             ? HK_FS2CS_BLOCK_STORE_CPROG_MAX_FS_GPRS
             : HK_FS2CS_BLOCK_STORE_MAX_FS_GPRS;
}

static inline bool
hk_fs2cs_block_store_fs_ok(unsigned nr_gprs)
{
   return nr_gprs <= HK_FS2CS_BLOCK_STORE_MAX_FS_GPRS;
}

static inline bool
hk_fs2cs_block_store_fs_ok_for_dev(const struct agx_device *dev,
                                   unsigned nr_gprs, bool multi_tri)
{
   return nr_gprs <= (multi_tri ? HK_FS2CS_BLOCK_STORE_MAX_FS_GPRS
                                : hk_fs2cs_block_store_max_fs_gprs(dev));
}

static inline bool
hk_fs2cs_block_store_roll_fast_loop(const struct agx_device *dev,
                                    unsigned rt_count, bool multi_tri,
                                    unsigned fs_nr_gprs)
{
   return rt_count == 1 && !multi_tri && agx_chip_native_agx3(dev->chip) &&
          agx_dev_native_compute_preamble(dev) &&
          fs_nr_gprs > HK_FS2CS_BLOCK_STORE_MAX_FS_GPRS;
}

static inline uint64_t
hk_fs2cs_block_store_max_pixels(enum agx_chip chip, bool shares_stream,
                                bool rolled_heavy)
{
   const uint64_t base = hk_fs2cs_max_pixels_for_stream(chip, shares_stream);
   if (rolled_heavy && !shares_stream)
      return MIN2(base,
                  (uint64_t)HK_FS2CS_BLOCK_STORE_HEAVY_STANDALONE_MAX_PIXELS);
   return base;
}

static inline bool
hk_fs2cs_block_store_2mrt_fs_ok(unsigned nr_gprs)
{
   return nr_gprs <= HK_FS2CS_BLOCK_STORE_2MRT_MAX_FS_GPRS;
}

static inline bool
hk_fs2cs_block_store_cs_ok(unsigned nr_gprs, unsigned scratch_size,
                           unsigned spills, unsigned fills)
{
   return nr_gprs <= HK_FS2CS_BLOCK_STORE_MAX_CS_GPRS &&
          scratch_size == 0 && spills == 0 && fills == 0;
}

/* Device cache lifecycle. */
void hk_fs2cs_cache_init(struct hk_device *dev);
void hk_fs2cs_cache_finish(struct hk_device *dev);
void hk_fs2cs_cache_evict_shader(struct hk_device *dev, uint64_t shader_id);

/* NIR eligibility and fused compute shader builder (hk_nir_fs2cs.c). */
bool hk_fs2cs_vs_eligible(const nir_shader *vs);
bool hk_fs2cs_fs_eligible(const nir_shader *fs, const struct hk_shader *shader);
nir_shader *hk_nir_build_fs2cs(const nir_shader *vs_src,
                               const nir_shader *fs_src,
                               const struct hk_fs2cs_key *key,
                               struct agx_robustness vbo_rs,
                               bool *out_uses_txd);

/* Descriptor table uploaded into root.sets[key.pbe_set].
 *
 * Hardware PBE stores read raw 32-byte descriptors at pbe[rt] (offset rt * 32).
 * On HAL300 (raw_tex_desc == 0), agx_nir_lower_g17g_indexed_reads() rewrites
 * bindless_image_load(off) to load a 32-bit dev->sampled_images heap index
 * from set + off + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET (+64 B) and requires
 * 8-byte alignment on off. Placing each RT's heap index at tex_heap[rt].index
 * (offset 128 + rt * 8) yields off = 64 + rt * 8 (8-byte aligned).
 * On AGX2 (raw_tex_desc == 1), bindless_image_load(off) reads a raw texture
 * descriptor directly from set + off, placed at tex[rt] (offset 128 + rt * 32). */
#define HK_FS2CS_STENCIL_TEX_SLOT HK_FS2CS_MAX_RTS
#define HK_FS2CS_MAX_TEX_SLOTS    (HK_FS2CS_MAX_RTS + 1)

struct hk_fs2cs_desc_table {
   struct hk_native_pbe_descriptor pbe[HK_FS2CS_MAX_RTS];
   union {
      struct {
         uint32_t index;
         uint32_t _pad;
      } tex_heap[HK_FS2CS_MAX_TEX_SLOTS];
      struct hk_native_texture_descriptor tex[HK_FS2CS_MAX_TEX_SLOTS];
   };
};

#define HK_FS2CS_TEX_DESC_OFF(rt)                                              \
   ((uint32_t)(offsetof(struct hk_fs2cs_desc_table, tex_heap) +                \
               (rt) * sizeof(((struct hk_fs2cs_desc_table *)0)->tex_heap[0]) - \
               AGX_G17P_STORAGE_HEAP_INDEX_OFFSET))

/* Decide whether scalar FS2CS PBE packing must force an uncompressed
 * descriptor on chips without native compressed storage PBE (AGX2, explicit
 * g17p_uncompressed_eot, or uncompressed tail mip levels of compressed images). */
bool hk_fs2cs_pbe_force_uncompressed(enum agx_chip chip,
                                     const struct ail_layout *layout,
                                     unsigned level,
                                     bool g17p_uncompressed_eot);

/* PBE and texture descriptor packing / heap lookup for single-sample 2D RTs. */
bool hk_image_view_pack_fs2cs_pbe_ex(struct hk_device *dev,
                                     const struct hk_image_view *view,
                                     bool force_uncompressed,
                                     struct hk_native_pbe_descriptor *out);
bool hk_image_view_pack_fs2cs_pbe(struct hk_device *dev,
                                  const struct hk_image_view *view,
                                  struct hk_native_pbe_descriptor *out);
bool hk_image_view_pack_fs2cs_tex(struct hk_device *dev,
                                  const struct hk_image_view *view,
                                  struct hk_native_texture_descriptor *out);
bool hk_image_view_get_fs2cs_tex_heap_index(struct hk_device *dev,
                                            struct hk_image_view *view,
                                            uint32_t *index_out);
bool hk_image_view_pack_fs2cs_stencil_tex(
   struct hk_device *dev, const struct hk_image_view *view,
   struct hk_native_texture_descriptor *out);
bool hk_image_view_get_fs2cs_stencil_tex_heap_index(struct hk_device *dev,
                                                    struct hk_image_view *view,
                                                    uint32_t *index_out);

/* Normalize clear color channels absent from `fmt` to match texture fetch
 * swizzles (0 for missing RGB, 1.0f / 1u for missing alpha). */
void hk_fs2cs_normalize_clear_color(enum pipe_format fmt, const uint32_t in[4],
                                    uint32_t out[4]);

/* Check whether an attachment's layout, image usage, per-attachment
 * VkAttachmentFeedbackLoopInfoEXT, and active pipeline/dynamic feedback-loop
 * mask permit FS2CS without a color feedback-loop hazard. */
bool hk_fs2cs_attachment_layout_ok(VkImageLayout layout,
                                   VkImageUsageFlags image_usage,
                                   bool att_feedback_loop,
                                   VkImageAspectFlags feedback_loops);

/* Check whether a bound depth or stencil attachment's layout, image usage,
 * per-attachment VkAttachmentFeedbackLoopInfoEXT, and active pipeline/dynamic
 * feedback-loop mask permit FS2CS without deferring a feedback-loop pass. */
static inline bool
hk_fs2cs_ds_layout_ok(VkImageLayout layout, VkImageUsageFlags image_usage,
                      bool att_feedback_loop,
                      VkImageAspectFlags feedback_loops,
                      VkImageAspectFlags aspect)
{
   if (layout == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT ||
       att_feedback_loop)
      return false;
   if (layout == VK_IMAGE_LAYOUT_GENERAL && (feedback_loops & aspect) &&
       (image_usage & VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT))
      return false;
   return true;
}

/* Whether a bound depth or stencil attachment's load/store/resolve ops leave
 * memory unchanged when no draw reads, tests, or writes that aspect. */
static inline bool
hk_fs2cs_ds_attachment_untouched_ok(VkAttachmentLoadOp load_op,
                                    VkAttachmentStoreOp store_op,
                                    VkResolveModeFlagBits resolve_mode)
{
   return resolve_mode == VK_RESOLVE_MODE_NONE &&
          (load_op == VK_ATTACHMENT_LOAD_OP_LOAD ||
           load_op == VK_ATTACHMENT_LOAD_OP_DONT_CARE ||
           load_op == VK_ATTACHMENT_LOAD_OP_NONE) &&
          (store_op == VK_ATTACHMENT_STORE_OP_STORE ||
           store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE ||
           store_op == VK_ATTACHMENT_STORE_OP_NONE);
}

/* Whether the draw's dynamic depth/stencil state is compatible with FS2CS:
 * depth must remain untouched, and stencil must be strictly read-only (no
 * active face may write stencil). Sets *uses_stencil_out to true iff an active
 * non-culled face performs a non-ALWAYS stencil comparison that requires
 * sampling the stencil attachment. Assumes polygon fill topology and no FS
 * depth/stencil export or input-attachment read (hk_fs2cs_fs_eligible()). */
static inline bool
hk_fs2cs_ds_state_ok(bool has_depth, bool has_stencil,
                     const struct vk_dynamic_graphics_state *dyn,
                     bool *uses_stencil_out)
{
   if (uses_stencil_out)
      *uses_stencil_out = false;

   if (!has_depth && !has_stencil)
      return true;

   /* Borealis VDM rejects non-identity depth bounds with
    * VK_ERROR_FEATURE_NOT_PRESENT regardless of face culling. */
   if (has_depth && hk_depth_bounds_test_active(&dyn->ds))
      return false;

   const bool front_active = !(dyn->rs.cull_mode & VK_CULL_MODE_FRONT_BIT);
   const bool back_active = !(dyn->rs.cull_mode & VK_CULL_MODE_BACK_BIT);
   if (!front_active && !back_active)
      return true;

   if (has_depth && dyn->ds.depth.test_enable &&
       (dyn->ds.depth.write_enable ||
        dyn->ds.depth.compare_op != VK_COMPARE_OP_ALWAYS))
      return false;

   if (has_stencil && dyn->ds.stencil.test_enable) {
      /* Depth never fails and always passes when we reach here. */
      if (front_active &&
          hk_stencil_face_may_write(&dyn->ds.stencil.front, false, true))
         return false;
      if (back_active &&
          hk_stencil_face_may_write(&dyn->ds.stencil.back, false, true))
         return false;

      const bool front_tests =
         front_active &&
         dyn->ds.stencil.front.op.compare != VK_COMPARE_OP_ALWAYS;
      const bool back_tests =
         back_active &&
         dyn->ds.stencil.back.op.compare != VK_COMPARE_OP_ALWAYS;
      if (front_tests || back_tests) {
         if (uses_stencil_out)
            *uses_stencil_out = true;
      }
   }

   return true;
}

/* Whether the draw's dynamic depth/stencil state neither discards fragments
 * nor reads/writes any active depth or stencil attachment. */
static inline bool
hk_fs2cs_ds_state_untouched(bool has_depth, bool has_stencil,
                            const struct vk_dynamic_graphics_state *dyn)
{
   bool uses_stencil = false;
   return hk_fs2cs_ds_state_ok(has_depth, has_stencil, dyn, &uses_stencil) &&
          !uses_stencil;
}

/* Whether the fragment shader writes the output mapped to an attachment's
 * fs_loc (either directly via loc_written or via gl_FragColor broadcast_rt0). */
static inline bool
hk_fs2cs_rt_written(const struct agx_fs_epilog_link_info *link, uint8_t fs_loc)
{
   const unsigned src = link->broadcast_rt0 ? 0 : fs_loc;
   return (link->loc_written & BITFIELD_BIT(src)) != 0;
}

/* Deferred draw hooks called from hk_cmd_draw.c / hk_cmd_buffer.c. */
bool hk_fs2cs_get_bound_shaders(struct hk_cmd_buffer *cmd,
                                struct hk_shader **vs_out,
                                struct hk_shader **fs_out);
bool hk_fs2cs_try_defer_clear(struct hk_cmd_buffer *cmd,
                              uint32_t filtered_count,
                              const VkClearAttachment *filtered,
                              uint32_t rect_count, const VkClearRect *rects);
bool hk_fs2cs_try_defer_begin_clear(struct hk_cmd_buffer *cmd,
                                    const VkClearAttachment *att,
                                    const VkClearRect *rect);
bool hk_fs2cs_try_defer_draw(struct hk_cmd_buffer *cmd, bool indexed,
                             uint32_t count, uint32_t instance_count,
                             uint32_t first, int32_t vertex_offset,
                             uint32_t first_instance);
void hk_fs2cs_flush_pending_slow(struct hk_cmd_buffer *cmd);

/* A draw that FS2CS refused follows a deferred clear: clear in the background
 * program of the pass if that can be done (hk_try_fold_clear_rect()).
 * Otherwise the clear stays deferred, for hk_fs2cs_flush_pending_slow(). */
void hk_fs2cs_fold_pending_clear(struct hk_cmd_buffer *cmd);
void hk_fs2cs_before_state_change_slow(struct hk_cmd_buffer *cmd);
bool hk_fs2cs_execute_pending(struct hk_cmd_buffer *cmd);
void hk_cmd_clear_attachments_emit(struct hk_cmd_buffer *cmd,
                                   uint32_t filtered_count,
                                   const VkClearAttachment *filtered,
                                   uint32_t rect_count,
                                   const VkClearRect *rects);

/* The end of a pass with a deferred draw waits for the next command that does
 * more than set state. See hk_fs2cs_hold_end(). */
bool hk_fs2cs_hold_end(struct hk_cmd_buffer *cmd);
bool hk_fs2cs_hold_barrier(struct hk_cmd_buffer *cmd,
                           const VkDependencyInfo *info);
void hk_fs2cs_release_end_slow(struct hk_cmd_buffer *cmd,
                               const VkRenderingInfo *next,
                               bool compute_follows);
bool hk_fs2cs_order_in_stream_bloom(struct hk_cmd_buffer *cmd,
                                    const struct hk_cs *vdm_cs,
                                    struct hk_cs *open_cs,
                                    bool overlaps_open_cs, uint64_t read_bloom,
                                    uint64_t write_bloom);
bool hk_fs2cs_order_in_stream(struct hk_cmd_buffer *cmd,
                              const struct hk_cs *vdm_cs,
                              struct hk_cs *open_cs, bool overlaps_open_cs);
void hk_fs2cs_read_img_scope(const struct hk_cmd_buffer *cmd,
                             const struct hk_shader *vs,
                             const struct hk_shader *fs,
                             uint64_t *read_bloom_out,
                             uint8_t *cdm_ro_stages_out);
/* Add the images the bound descriptors let a pass of these shaders read to
 * cs->fs2cs_reads, after its dispatch was recorded in cs. */
void hk_fs2cs_note_reads(const struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                         const struct hk_shader *vs,
                         const struct hk_shader *fs);

/* Implemented in hk_cmd_draw.c for fallback replay and VBO root refresh. */
void hk_fs2cs_replay_draw(struct hk_cmd_buffer *cmd, bool indexed,
                          uint32_t count, uint32_t first, int32_t vertex_offset,
                          uint32_t first_instance);
void hk_fs2cs_replay_draw_instanced(struct hk_cmd_buffer *cmd, bool indexed,
                                    uint32_t count, uint32_t instance_count,
                                    uint32_t first, int32_t vertex_offset,
                                    uint32_t first_instance);
void hk_fs2cs_refresh_vbo_root(struct hk_cmd_buffer *cmd,
                               const struct hk_shader *vs,
                               const struct vk_dynamic_graphics_state *dyn);

/* Implemented in hk_cmd_dispatch.c: native CDM launches with graphics root. */
uint64_t hk_fs2cs_color_att_write_bloom(const struct hk_cmd_buffer *cmd);
bool hk_fs2cs_dispatch_m5(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                          struct hk_shader *s,
                          const struct hk_root_descriptor_table *root_copy,
                          uint64_t root_gpu, uint32_t tiles_x,
                          uint32_t tiles_y, uint32_t wg_sz, void **record_out);
bool hk_fs2cs_dispatch_g17p(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            struct hk_shader *s,
                            const struct hk_root_descriptor_table *root_copy,
                            uint64_t root_gpu, uint32_t tiles_x,
                            uint32_t tiles_y, uint32_t wg_sz,
                            void **record_out);
bool hk_fs2cs_dispatch_agx2(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            struct hk_shader *s, uint64_t root_gpu,
                            uint32_t tiles_x, uint32_t tiles_y, uint32_t wg_sz,
                            void **record_out);
bool hk_fs2cs_dispatch_precomp_agx2(struct hk_cmd_buffer *cmd,
                                    struct hk_cs *cs, uint32_t grid_x,
                                    uint32_t grid_y, uint32_t grid_z,
                                    unsigned idx, const void *data,
                                    size_t data_size);

/* Lookup or compile a fused FS2CS compute shader for (vs, fs, key). */
struct hk_shader *hk_fs2cs_get_or_compile(struct hk_device *dev,
                                          const struct hk_shader *vs,
                                          const struct hk_shader *fs,
                                          const struct hk_fs2cs_key *key,
                                          bool *uses_txd_out);

/* Implemented in hk_shader.c: compile fused CS NIR into an hk_shader, plus
 * pre-fusion warm disk-cache load/store helpers for hk_fs2cs_get_or_compile(). */
struct hk_shader *hk_fs2cs_compile_shader(struct hk_device *dev,
                                          nir_shader *cs_nir,
                                          unsigned set_count);
struct hk_shader *hk_fs2cs_compile_shader_direct(struct hk_device *dev,
                                                 nir_shader *cs_nir,
                                                 unsigned set_count);
struct hk_shader *hk_fs2cs_prefusion_disk_load(struct hk_device *dev,
                                               const struct hk_shader *vs,
                                               const struct hk_shader *fs,
                                               const struct hk_fs2cs_key *key,
                                               bool *uses_txd_out,
                                               cache_key disk_key_out,
                                               bool *cacheable_out);
void hk_fs2cs_prefusion_disk_store(struct hk_device *dev,
                                   const struct hk_shader *cs, bool uses_txd,
                                   const cache_key disk_key);
void hk_fs2cs_destroy_shader(struct hk_device *dev, struct hk_shader *cs);
