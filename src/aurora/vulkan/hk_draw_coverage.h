/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_frame_anatomy.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "util/half_float.h"
#include <fenv.h>
#include <float.h>
#include <math.h>

/* This reference is valid for the lifetime of a submitted draw, just like
 * its GPU address. Do not sample application bytes during recording. */
static inline const char *
hk_cover_input_miss(struct hk_cover_input input)
{
   struct hk_device_memory *mem = input.mem;
   const char *miss = hk_cover_range_miss(mem, input.offset, input.size);
   if (miss)
      return miss;
   if (p_atomic_read(&mem->has_image_binding) &&
       !p_atomic_read(&mem->cover_image_ranges))
      return "image_alias";
   if (p_atomic_read(&mem->cover_bda)) {
      const struct hk_device *dev = (const struct hk_device *)mem->vk.base.device;
      if (!dev || p_atomic_read(&dev->cover_physical_writes))
         return unlikely(mem->cover_notes) ? "gpu_written(bda)" : "bda";
   }
   return NULL;
}

/* A pending snapshot is visible only to the queue preparing it, and
 * only for operations following that copy in the original submission. */
struct hk_cover_order {
   const struct hk_cover_shadow *pending;
   const struct hk_queue *queue;
   const struct hk_cover_wait_points *waits;
   uint32_t cmd_index, copy_count;
   struct hk_cover_detail *detail;
};

static inline bool
hk_cover_wait_points_cover(const struct hk_cover_wait_points *waits,
                           const struct hk_queue *writer, uint64_t point,
                           bool copying)
{
   if (!waits || !writer || !point)
      return false;
   for (uint8_t i = 0; i < waits->count; ++i) {
      if (waits->entries[i].queue != writer)
         continue;
      const uint64_t ordered =
         copying ? waits->entries[i].copy_point : waits->entries[i].draw_point;
      if (ordered >= point)
         return true;
   }
   return false;
}

static inline bool
hk_cover_shadow_writer_retired(const struct hk_cover_shadow *s)
{
   if (!s->writer || !__atomic_load_n(&s->finished, __ATOMIC_ACQUIRE))
      return false;
   const uint64_t point = __atomic_load_n(&s->writer_point, __ATOMIC_ACQUIRE);
   if (!point)
      return false;
   return hk_queue_timeline_point_retired(s->dev, s->writer, point);
}

static inline bool
hk_cover_visible_scoped(const struct hk_cover_shadow *s,
                        struct hk_cover_order order, bool copying)
{
   if (s->rewritten && s->writer != order.queue &&
       !hk_cover_shadow_writer_retired(s)) {
      if (!__atomic_load_n(&s->finished, __ATOMIC_ACQUIRE))
         return false;
      const uint64_t point =
         __atomic_load_n(&s->writer_point, __ATOMIC_ACQUIRE);
      if (!hk_cover_wait_points_cover(order.waits, s->writer, point, copying))
         return false;
   }
   for (const struct hk_cover_shadow *p = order.pending; p; p = p->submit_next) {
      if (p == s)
         return p->cmd_index < order.cmd_index ||
                (p->cmd_index == order.cmd_index && p->copy_index < order.copy_count);
   }
   return !s->transient && p_atomic_read(&s->ready);
}

static inline bool
hk_cover_visible(const struct hk_cover_shadow *s, struct hk_cover_order order)
{
   return hk_cover_visible_scoped(s, order, false);
}

static inline uint32_t
hk_cover_mem_property_flags(const struct hk_device_memory *mem)
{
   if (!mem || !mem->vk.base.device)
      return mem && mem->host_visible ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                                      : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
   struct hk_device *dev = (struct hk_device *)mem->vk.base.device;
   const struct hk_physical_device *pdev = hk_device_physical(dev);
   if (pdev && mem->vk.memory_type_index < pdev->mem_type_count)
      return pdev->mem_types[mem->vk.memory_type_index].propertyFlags;
   return mem->host_visible ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                            : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
}

static inline uint32_t
hk_cover_diag_dev_bytes(const struct hk_device_memory *mem,
                        const struct hk_queue *queue)
{
   const struct hk_device *dev =
      (mem && mem->vk.base.device)
         ? (const struct hk_device *)mem->vk.base.device
         : ((queue && queue->vk.base.device)
               ? (const struct hk_device *)queue->vk.base.device
               : NULL);
   return dev ? p_atomic_read(&dev->cover_shadow_bytes) : 0;
}

static inline const char *
hk_cover_invalid_sub_reason(uint8_t cause, bool not_ready)
{
   if (not_ready) {
      switch ((enum hk_cover_retire_reason)cause) {
      case HK_COVER_RETIRE_DEPENDENCY:   return "not_ready_dependency";
      case HK_COVER_RETIRE_STAGING_FAIL: return "not_ready_staging_fail";
      default:                           return "not_ready";
      }
   }
   switch ((enum hk_cover_retire_reason)cause) {
   case HK_COVER_RETIRE_GPU_WRITE:    return "invalid_gpu_write";
   case HK_COVER_RETIRE_DEPENDENCY:   return "invalid_dependency";
   case HK_COVER_RETIRE_OVERLAP_COPY: return "invalid_overlap_copy";
   case HK_COVER_RETIRE_STAGING_FAIL: return "invalid_staging_fail";
   case HK_COVER_RETIRE_UPDATE:       return "invalid_update";
   case HK_COVER_RETIRE_FILL:         return "invalid_fill";
   case HK_COVER_RETIRE_DEV_BUDGET:   return "invalid_dev_budget";
   case HK_COVER_RETIRE_BO_BYTES:     return "invalid_bo_bytes";
   case HK_COVER_RETIRE_BO_ENTRIES:   return "invalid_bo_entries";
   default:                           return "invalid";
   }
}

/* A host-visible intermediate can be overwritten by the host after this
 * submission. Use only its ordered pending bytes, never publish them or
 * fall through to a stale CPU map for any part of a GPU destination.
 * When the returned pointer comes from a shadow, *shadow_out receives a
 * reference that the caller must drop via hk_cover_shadow_unref(). */
static inline const uint8_t *
hk_cover_resolve_ref(struct hk_cover_input input, uint32_t *available,
                     struct hk_cover_order order, const char **miss,
                     bool copying, struct hk_cover_shadow **shadow_out)
{
   struct hk_device_memory *mem = input.mem;
   *available = input.size;
   *shadow_out = NULL;
   if (!mem)
      return NULL;

   if (mem->cover_private || unlikely(p_atomic_read(&mem->cover_transient))) {
      const uint8_t *map = NULL;
      bool gpu = mem->cover_private;
      bool retired_hit = false;
      const char *sub_reason = NULL;
      uint64_t ov_off = 0, orig_off = 0;
      uint32_t ov_sz = 0, orig_sz = 0;
      enum hk_cover_retire_reason retire_reason = HK_COVER_RETIRE_UNKNOWN;
      unsigned bo_entries = 0, bo_quads = 0, bo_large = 0;
      simple_mtx_lock(&mem->shader_reach.lock);
      /* A claim invalidates every older version of its range, so at most one
       * visible shadow holds the first byte, whatever the order. */
      hk_cover_foreach_overlap_locked(s, mem, input.offset,
                                      input.offset + input.size) {
         gpu = true;
         const uint64_t off = input.offset - s->offset;
         if (off < s->size && !s->invalid &&
             hk_cover_visible_scoped(s, order, copying)) {
            *available = MIN2(input.size, s->size - off);
            p_atomic_inc(&s->refs);
            *shadow_out = s;
            map = s->data + off;
            break;
         }
      }
      if (map && !copying) {
         struct hk_cover_shadow *s = *shadow_out;
         __atomic_store_n(&s->used_by_cover, true, __ATOMIC_RELAXED);
         hk_cover_shadow_update_quad_locked(mem, s);
         /* Promote matched cover-draw shadows to MRU head so LRU
          * eviction preserves hot static VB quads over cold uploads. */
         hk_cover_shadow_promote_locked(mem, s);
      }
      if (!map && mem->cover_retired_ranges.size &&
          hk_cover_retired_range_overlaps_locked(mem, input.offset,
                                                 input.size)) {
         gpu = true;
         retired_hit = true;
      }
      if (unlikely(gpu && !map && !copying && order.detail &&
                   !order.detail->text[0])) {
         for (const struct hk_cover_shadow *s = mem->cover_shadows; s;
              s = s->next) {
            const uint64_t off = input.offset - s->offset;
            if (!sub_reason && input.offset < s->offset + s->size &&
                s->offset < input.offset + input.size) {
               ov_off = s->offset;
               ov_sz = s->size;
               if (off >= s->size)
                  sub_reason = "offset_mismatch";
               else if (s->invalid)
                  sub_reason =
                     hk_cover_invalid_sub_reason(s->invalid_cause, false);
               else if (s->rewritten && s->writer != order.queue &&
                        !hk_cover_shadow_writer_retired(s))
                  sub_reason = "unretired_cross_queue";
               else
                  sub_reason =
                     hk_cover_invalid_sub_reason(s->invalid_cause, true);
            }
            bo_entries++;
            if (!s->marker &&
                __atomic_load_n(&s->quad_candidate, __ATOMIC_ACQUIRE))
               bo_quads++;
            if (!s->marker && s->size > HK_COVER_SMALL_COPY_MAX)
               bo_large++;
         }
         if (retired_hit) {
            retire_reason = hk_cover_retired_range_reason_locked(
               mem, input.offset, input.size, &orig_off, &orig_sz);
         }
      }
      if (gpu && miss && (!map || *available != input.size))
         *miss = (mem->cover_shadows || mem->cover_retired_ranges.size)
                    ? "private src_snap_miss=1"
                    : "private src_has_snap=0";
      simple_mtx_unlock(&mem->shader_reach.lock);
      if (unlikely(gpu && !map && !copying && order.detail &&
                   !order.detail->text[0])) {
         const uint32_t dev_bytes = hk_cover_diag_dev_bytes(mem, order.queue);
         const uint32_t mem_flags = hk_cover_mem_property_flags(mem);
         if (sub_reason) {
            snprintf(order.detail->text, sizeof(order.detail->text),
                     "reason=%s off=%" PRIu64 " sz=%u s_off=%" PRIu64 " s_sz=%u "
                     "bo_sz=%" PRIu64 " bo_entries=%u(%uq/%ul) dev_bytes=%u "
                     "mem_flags=0x%x",
                     sub_reason, input.offset, input.size, ov_off, ov_sz,
                     mem->vk.size, bo_entries, bo_quads, bo_large, dev_bytes,
                     mem_flags);
         } else if (retired_hit && orig_sz &&
                    (orig_off != input.offset || orig_sz != input.size)) {
            snprintf(order.detail->text, sizeof(order.detail->text),
                     "reason=%s off=%" PRIu64 " sz=%u orig=%" PRIu64 "+%u "
                     "bo_sz=%" PRIu64 " bo_entries=%u(%uq/%ul) dev_bytes=%u "
                     "mem_flags=0x%x",
                     hk_cover_retire_reason_name(retire_reason), input.offset,
                     input.size, orig_off, orig_sz, mem->vk.size, bo_entries,
                     bo_quads, bo_large, dev_bytes, mem_flags);
         } else {
            const char *why_str =
               retired_hit ? hk_cover_retire_reason_name(retire_reason)
               : mem->host_visible ? "never_copied_host_vis"
                                   : "never_copied_dev_only";
            snprintf(order.detail->text, sizeof(order.detail->text),
                     "reason=%s off=%" PRIu64 " sz=%u bo_sz=%" PRIu64
                     " bo_entries=%u(%uq/%ul) dev_bytes=%u mem_flags=0x%x",
                     why_str, input.offset, input.size, mem->vk.size,
                     bo_entries, bo_quads, bo_large, dev_bytes, mem_flags);
         }
      }
      if (gpu)
         return map;
   }
   if (!copying && !p_atomic_read(&mem->cover_mapped)) {
      if (unlikely(order.detail && !order.detail->text[0])) {
         const uint32_t dev_bytes = hk_cover_diag_dev_bytes(mem, order.queue);
         const uint32_t mem_flags = hk_cover_mem_property_flags(mem);
         snprintf(order.detail->text, sizeof(order.detail->text),
                  "reason=%s off=%" PRIu64 " sz=%u bo_sz=%" PRIu64
                  " bo_entries=0 dev_bytes=%u mem_flags=0x%x",
                  mem->host_visible ? "never_copied_host_vis"
                                    : "never_copied_dev_only",
                  input.offset, input.size, mem->vk.size, dev_bytes, mem_flags);
      }
      return NULL;
   }
   /* The application may move its mapping. Use only the independent
    * whole-BO mapping retained until FreeMemory. */
   const uint8_t *map = hk_device_memory_copy_map(mem);
   if (!map && miss)
      *miss = "map";
   return map ? map + input.offset : NULL;
}

static inline const uint8_t *
hk_cover_map(struct hk_cover_input input, uint32_t *available,
             struct hk_cover_order order,
             struct hk_cover_shadow **shadow_out)
{
   return hk_cover_resolve_ref(input, available, order, NULL, false,
                               shadow_out);
}

struct hk_cover_copy {
   struct hk_cover_input src, dst; /* NULL src.mem for inline updates. */
   struct hk_cover_shadow *shadow;
   bool staging;
};

/* Release every shadow reference owned by a command buffer on reset or
 * destruction. Never dereference copy->dst.mem here: Vulkan permits freeing
 * destination memory before resetting or destroying a command buffer. */
static inline void
hk_cover_clear_cmd_copies(struct hk_cmd_buffer *cmd)
{
   util_dynarray_foreach(&cmd->cover_copies, struct hk_cover_copy, copy) {
      if (copy->shadow) {
         __atomic_store_n(&copy->shadow->abandoned, true, __ATOMIC_RELEASE);
         hk_cover_shadow_unref(copy->shadow);
      }
   }
   util_dynarray_clear(&cmd->cover_copies);
}

static inline bool
hk_cover_f32_quad_prefilter(uint32_t bits)
{
   const uint32_t mag = bits & 0x7fffffffu;
   /* Zero, or normal float in [2^-15 (half-texel at 16384), 65536.0]. */
   return mag == 0 || (mag >= 0x38000000u && mag <= 0x47800000u);
}

static inline bool
hk_cover_is_tri_coord(float v)
{
   if (!isfinite(v) || fabsf(v) > 65536.0f)
      return false;
   const float q = v * 4.0f;
   return q == floorf(q);
}

/* Eviction-priority hint ONLY (never bypasses hk_cover_evaluate_ordered()).
 * Recognizes 3-vertex axis-aligned fullscreen triangles and 4/6-vertex
 * axis-aligned cover quads (NDC [-1,1], UV [0,1], centered [-0.5,0.5],
 * sub-unit/half-texel/aspect-scaled quads, or orthographic screen quads up to
 * 65536x65536). */
static inline bool
hk_cover_pts_form_quad_or_tri(const float *xs, const float *ys, unsigned count)
{
   if (count != 3 && count != 4 && count != 6)
      return false;
   float min_x = xs[0], max_x = xs[0], min_y = ys[0], max_y = ys[0];
   for (unsigned i = 0; i < count; ++i) {
      if (!isfinite(xs[i]) || !isfinite(ys[i]) ||
          fabsf(xs[i]) > 65536.0f || fabsf(ys[i]) > 65536.0f)
         return false;
      if (count == 3 &&
          (!hk_cover_is_tri_coord(xs[i]) || !hk_cover_is_tri_coord(ys[i])))
         return false;
      min_x = MIN2(min_x, xs[i]);
      max_x = MAX2(max_x, xs[i]);
      min_y = MIN2(min_y, ys[i]);
      max_y = MAX2(max_y, ys[i]);
   }
   const float dx = max_x - min_x;
   const float dy = max_y - min_y;
   if (count == 3) {
      if (dx < 1.0f || dy < 1.0f)
         return false;
   } else {
      if (dx < 1e-3f || dy < 1e-3f)
         return false;
   }
   uint32_t corners = 0;
   uint32_t tri0 = 0, tri1 = 0;
   for (unsigned i = 0; i < count; ++i) {
      const bool lx = xs[i] == min_x, hx = xs[i] == max_x;
      const bool ly = ys[i] == min_y, hy = ys[i] == max_y;
      if ((!lx && !hx) || (!ly && !hy))
         return false;
      const uint32_t bit = 1u << ((hx ? 1u : 0u) | (hy ? 2u : 0u));
      corners |= bit;
      if (count == 6) {
         if (i < 3)
            tri0 |= bit;
         else
            tri1 |= bit;
      }
   }
   if (count == 3)
      return corners == 0x7u || corners == 0xbu || corners == 0xdu ||
             corners == 0xeu;
   if (count == 6)
      return corners == 0xfu && util_bitcount(tri0) == 3 &&
             util_bitcount(tri1) == 3;
   return corners == 0xfu;
}

static inline bool
hk_cover_slice_is_f32_quad_axes(const uint8_t *base, uint32_t stride,
                                uint32_t x_off, uint32_t y_off, unsigned count)
{
   float xs[6], ys[6];
   for (unsigned i = 0; i < count; ++i) {
      const uint8_t *v = base + (size_t)i * stride;
      uint32_t bx, by;
      memcpy(&bx, v + x_off, 4);
      memcpy(&by, v + y_off, 4);
      if (!hk_cover_f32_quad_prefilter(bx) ||
          !hk_cover_f32_quad_prefilter(by))
         return false;
      xs[i] = uif(bx);
      ys[i] = uif(by);
   }
   return hk_cover_pts_form_quad_or_tri(xs, ys, count);
}

/* Planar 4-vertex vec3 (48 B, stride 12) fallback for rotated/trapezoidal
 * 2D cover quads with a constant depth/normal axis (never matches curved 3D
 * meshes where all three coordinates vary). */
static inline bool
hk_cover_slice_is_f32_vec3_planar_quad(const uint8_t *base)
{
   float p[4][3];
   for (unsigned i = 0; i < 4; ++i) {
      for (unsigned c = 0; c < 3; ++c) {
         uint32_t b;
         memcpy(&b, base + (size_t)i * 12 + c * 4, 4);
         if (!hk_cover_f32_quad_prefilter(b))
            return false;
         p[i][c] = uif(b);
      }
   }
   static const uint8_t plane[3][3] = {
      {2, 0, 1}, /* constant Z -> XY plane */
      {1, 0, 2}, /* constant Y -> XZ plane (Z-up engines) */
      {0, 1, 2}, /* constant X -> YZ plane */
   };
   for (unsigned pi = 0; pi < 3; ++pi) {
      const unsigned ca = plane[pi][0], ax = plane[pi][1], ay = plane[pi][2];
      if (p[0][ca] != p[1][ca] || p[0][ca] != p[2][ca] || p[0][ca] != p[3][ca])
         continue;
      float min_x = p[0][ax], max_x = p[0][ax];
      float min_y = p[0][ay], max_y = p[0][ay];
      bool distinct = true;
      for (unsigned i = 0; i < 4; ++i) {
         min_x = MIN2(min_x, p[i][ax]);
         max_x = MAX2(max_x, p[i][ax]);
         min_y = MIN2(min_y, p[i][ay]);
         max_y = MAX2(max_y, p[i][ay]);
         for (unsigned j = i + 1; j < 4; ++j) {
            if (p[i][ax] == p[j][ax] && p[i][ay] == p[j][ay]) {
               distinct = false;
               break;
            }
         }
         if (!distinct)
            break;
      }
      if (!distinct || max_x - min_x < 1e-3f || max_y - min_y < 1e-3f)
         continue;
      const float x0 = p[0][ax], y0 = p[0][ay];
      const float x1 = p[1][ax], y1 = p[1][ay];
      const float x2 = p[2][ax], y2 = p[2][ay];
      const float x3 = p[3][ax], y3 = p[3][ay];
      const float c_strip0 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
      const float c_strip1 = (x1 - x2) * (y3 - y2) - (y1 - y2) * (x3 - x2);
      const float c_fan1 = (x2 - x0) * (y3 - y0) - (y2 - y0) * (x3 - x0);
      if ((fabsf(c_strip0) >= 1e-6f && fabsf(c_strip1) >= 1e-6f) ||
          (fabsf(c_strip0) >= 1e-6f && fabsf(c_fan1) >= 1e-6f))
         return true;
   }
   return false;
}

static inline bool
hk_cover_slice_is_f16_quad_axes(const uint8_t *base, uint32_t stride,
                                uint32_t x_off, uint32_t y_off, unsigned count)
{
   float xs[6], ys[6], sxs[6], sys[6];
   bool f16_ok = true, snorm_ok = (stride >= 8);
   for (unsigned i = 0; i < count; ++i) {
      uint16_t bx, by;
      memcpy(&bx, base + (size_t)i * stride + x_off, 2);
      memcpy(&by, base + (size_t)i * stride + y_off, 2);
      if (((bx & 0x7fffu) && (bx & 0x7fffu) < 0x400u) ||
          ((by & 0x7fffu) && (by & 0x7fffu) < 0x400u)) {
         f16_ok = false;
      } else {
         xs[i] = _mesa_half_to_float(bx);
         ys[i] = _mesa_half_to_float(by);
      }
      if (snorm_ok) {
         int16_t ix = (int16_t)bx, iy = (int16_t)by;
         if ((ix && ix > -32767 && ix < 32767) ||
             (iy && iy > -32767 && iy < 32767)) {
            snorm_ok = false;
         } else {
            sxs[i] = ix < 0 ? -1.0f : (ix > 0 ? 1.0f : 0.0f);
            sys[i] = iy < 0 ? -1.0f : (iy > 0 ? 1.0f : 0.0f);
         }
      }
   }
   return (f16_ok && hk_cover_pts_form_quad_or_tri(xs, ys, count)) ||
          (snorm_ok && hk_cover_pts_form_quad_or_tri(sxs, sys, count));
}

static inline bool
hk_cover_bytes_is_quad_candidate(const uint8_t *data, uint32_t size,
                                 uint8_t dst_flags)
{
   if (!data || !size || size > HK_COVER_SMALL_COPY_MAX)
      return false;

   /* Tiny index buffers for 3-, 4-, or 6-vertex fullscreen draws (u16/u32). */
   if ((dst_flags & (HK_COVER_DST_IB | HK_COVER_DST_XFER)) && size <= 24) {
      if (size == 6 || size == 8 || size == 12) {
         const unsigned n = size / 2;
         uint32_t seen = 0;
         bool ok = true;
         for (unsigned i = 0; i < n; ++i) {
            uint16_t idx;
            memcpy(&idx, data + 2 * i, 2);
            if (idx >= 8) {
               ok = false;
               break;
            }
            seen |= 1u << idx;
         }
         if (ok && util_bitcount(seen) >= 3)
            return true;
      }
      if (size == 12 || size == 16 || size == 24) {
         const unsigned n = size / 4;
         uint32_t seen = 0;
         bool ok = true;
         for (unsigned i = 0; i < n; ++i) {
            uint32_t idx;
            memcpy(&idx, data + 4 * i, 4);
            if (idx >= 8) {
               ok = false;
               break;
            }
            seen |= 1u << idx;
         }
         if (ok && util_bitcount(seen) >= 3)
            return true;
      }
   }

   if (!(dst_flags & (HK_COVER_DST_VB | HK_COVER_DST_XFER)))
      return false;

   static const uint8_t counts[] = {6, 4, 3};
   static const uint8_t f32_strides[] = {
      12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 8,
   };
   for (unsigned ci = 0; ci < ARRAY_SIZE(counts); ++ci) {
      const unsigned c = counts[ci];
      for (unsigned si = 0; si < ARRAY_SIZE(f32_strides); ++si) {
         const uint32_t stride = f32_strides[si];
         if (size != c * stride)
            continue;
         for (uint32_t aoff = 0; aoff <= 24 && aoff + 8 <= stride; aoff += 4) {
            if (hk_cover_slice_is_f32_quad_axes(data, stride, aoff, aoff + 4, c))
               return true;
            if (aoff + 12 <= stride &&
                hk_cover_slice_is_f32_quad_axes(data, stride, aoff, aoff + 8, c))
               return true;
         }
      }
   }
   if (size == 48 && hk_cover_slice_is_f32_vec3_planar_quad(data))
      return true;

   static const uint8_t f16_strides[] = {4, 6, 8, 12, 16};
   for (unsigned ci = 0; ci < ARRAY_SIZE(counts); ++ci) {
      const unsigned c = counts[ci];
      for (unsigned si = 0; si < ARRAY_SIZE(f16_strides); ++si) {
         const uint32_t stride = f16_strides[si];
         if (size != c * stride)
            continue;
         if (hk_cover_slice_is_f16_quad_axes(data, stride, 0, 2, c))
            return true;
         if (stride >= 6 &&
             (hk_cover_slice_is_f16_quad_axes(data, stride, 0, 4, c) ||
              hk_cover_slice_is_f16_quad_axes(data, stride, 2, 4, c)))
            return true;
      }
   }

   /* Embedded float32 quad inside a slightly padded <= 256 B VB upload. */
   static const uint8_t sub_strides[] = {12, 16, 20, 24, 28, 32, 8};
   for (uint32_t pos = 0; pos + 24 <= size; pos += 4) {
      uint32_t u0, u1, u2 = 0;
      memcpy(&u0, data + pos, 4);
      memcpy(&u1, data + pos + 4, 4);
      const bool has_u2 = pos + 12 <= size;
      if (has_u2)
         memcpy(&u2, data + pos + 8, 4);
      const bool ok0 = hk_cover_f32_quad_prefilter(u0);
      const bool ok1 = hk_cover_f32_quad_prefilter(u1);
      const bool ok2 = has_u2 && hk_cover_f32_quad_prefilter(u2);
      if ((unsigned)ok0 + (unsigned)ok1 + (unsigned)ok2 < 2)
         continue;
      for (unsigned ci = 0; ci < ARRAY_SIZE(counts); ++ci) {
         const unsigned c = counts[ci];
         for (unsigned si = 0; si < ARRAY_SIZE(sub_strides); ++si) {
            const uint32_t stride = sub_strides[si];
            const uint32_t span = c * stride;
            if (span > size - pos)
               continue;
            if (ok0 && ok1 &&
                hk_cover_slice_is_f32_quad_axes(data + pos, stride, 0, 4, c))
               return true;
            if (stride >= 12) {
               if (ok0 && ok2 &&
                   hk_cover_slice_is_f32_quad_axes(data + pos, stride, 0, 8, c))
                  return true;
               if (ok1 && ok2 &&
                   hk_cover_slice_is_f32_quad_axes(data + pos, stride, 4, 8, c))
                  return true;
            }
         }
      }
   }
   return false;
}

#define HK_COVER_SALVAGE_MAX 8

struct hk_cover_salvage_slice {
   uint64_t offset;
   uint32_t size;
   uint8_t data[HK_COVER_SMALL_COPY_MAX];
};

struct hk_cover_salvage_buf {
   unsigned count;
   struct hk_cover_salvage_slice slices[HK_COVER_SALVAGE_MAX];
};

/* The first three vertices of a supported quad or triangle are three different
 * corners of a rectangle, so on each axis they have exactly two values.
 * Return one bit per stride that can still match.  This never rejects a real
 * quad or triangle.
 */
static inline uint32_t
hk_cover_salvage_viable(const uint8_t *data, uint32_t avail,
                        const uint8_t *strides, unsigned stride_count,
                        bool xy, bool xz, bool yz)
{
   uint32_t viable = 0;
   for (unsigned si = 0; si < stride_count; ++si) {
      const uint32_t stride = strides[si];
      if (3 * stride > avail)
         continue;
      const unsigned comps = stride >= 12 ? 3 : 2;
      float v[3][3];
      for (unsigned i = 0; i < 3; ++i)
         memcpy(v[i], data + (size_t)i * stride, comps * 4);
      bool two[3] = {false, false, false};
      for (unsigned c = 0; c < comps; ++c)
         two[c] = (v[0][c] == v[1][c]) + (v[0][c] == v[2][c]) +
                     (v[1][c] == v[2][c]) == 1;
      viable |= (uint32_t)((xy && two[0] && two[1]) ||
                           (xz && two[0] && two[2]) ||
                           (yz && two[1] && two[2])) << si;
   }
   return viable;
}

static inline void
hk_cover_salvage_scan_locked(struct hk_device_memory *mem,
                             const struct hk_cover_shadow *s,
                             uint64_t skip_lo, uint64_t skip_hi,
                             struct hk_cover_salvage_buf *out)
{
   out->count = 0;
   if (!mem->cover_private || s->marker || s->invalid || s->transient ||
       s->size <= HK_COVER_SMALL_COPY_MAX ||
       !(s->dst_flags & (HK_COVER_DST_VB | HK_COVER_DST_XFER)) ||
       !__atomic_load_n(&s->ready, __ATOMIC_ACQUIRE))
      return;

   static const uint8_t counts[] = {6, 4, 3};
   static const uint8_t strides[] = {12, 16, 20, 24, 28, 32, 8};
   for (uint32_t pos = 0;
        pos + 24 <= s->size && out->count < HK_COVER_SALVAGE_MAX; pos += 4) {
      uint32_t u0, u1, u2 = 0;
      memcpy(&u0, s->data + pos, 4);
      memcpy(&u1, s->data + pos + 4, 4);
      const bool has_u2 = pos + 12 <= s->size;
      if (has_u2)
         memcpy(&u2, s->data + pos + 8, 4);
      /* Fast-skip 64-byte all-zero runs: for any stride <= 32 and off <= 8,
       * every start in [pos, pos+20) has v0 == v1 == (0,0), which cannot form
       * a non-degenerate quad or triangle. */
      if ((u0 | u1 | u2) == 0 && pos + 64 <= s->size) {
         uint64_t acc = 0;
         for (uint32_t z = 8; z < 64; z += 8) {
            uint64_t w;
            memcpy(&w, s->data + pos + z, 8);
            acc |= w;
         }
         if (!acc) {
            pos += 16;
            continue;
         }
      }
      const bool ok0 = hk_cover_f32_quad_prefilter(u0);
      const bool ok1 = hk_cover_f32_quad_prefilter(u1);
      const bool ok2 = has_u2 && hk_cover_f32_quad_prefilter(u2);
      if ((unsigned)ok0 + (unsigned)ok1 + (unsigned)ok2 < 2)
         continue;
      const uint32_t viable = hk_cover_salvage_viable(
         s->data + pos, s->size - pos, strides, ARRAY_SIZE(strides),
         ok0 && ok1, ok0 && ok2, ok1 && ok2);
      if (!viable)
         continue;
      uint32_t matched_span = 0;
      for (unsigned ci = 0; ci < ARRAY_SIZE(counts) && !matched_span; ++ci) {
         const unsigned c = counts[ci];
         for (unsigned si = 0; si < ARRAY_SIZE(strides); ++si) {
            if (!(viable & (1u << si)))
               continue;
            const uint32_t stride = strides[si];
            const uint32_t span = c * stride;
            if (span > HK_COVER_SMALL_COPY_MAX || span > s->size - pos)
               continue;
            const uint64_t abs_lo = s->offset + pos;
            const uint64_t abs_hi = abs_lo + span;
            if (skip_lo < skip_hi && abs_lo < skip_hi && skip_lo < abs_hi)
               continue;
            uint32_t cand_span = span;
            bool hit =
               (ok0 && ok1 &&
                hk_cover_slice_is_f32_quad_axes(s->data + pos, stride, 0, 4, c)) ||
               (stride >= 12 && ok0 && ok2 &&
                hk_cover_slice_is_f32_quad_axes(s->data + pos, stride, 0, 8, c));
            if (!hit && stride >= 12 && ok1 && ok2 &&
                hk_cover_slice_is_f32_quad_axes(s->data + pos, stride, 4, 8, c)) {
               /* Only treat (4, 8) as a YZ quad at pos when component +0 is
                * constant across all c vertices, so padding before an XY quad
                * at pos+4 cannot steal the match and drop its final 4 bytes.
                * When padding equals the XY quad's constant Z, widen by 4 B so
                * the salvaged slice covers both [pos, pos+span) and
                * [pos+4, pos+4+span). */
               bool const_x = true;
               for (unsigned i = 1; i < c; ++i) {
                  uint32_t ux;
                  memcpy(&ux, s->data + pos + (size_t)i * stride, 4);
                  if (ux != u0) {
                     const_x = false;
                     break;
                  }
               }
               if (const_x) {
                  if (pos + 4 + span <= s->size) {
                     uint32_t tail_z;
                     memcpy(&tail_z, s->data + pos + span, 4);
                     if (tail_z == u0) {
                        if (span + 4 <= HK_COVER_SMALL_COPY_MAX) {
                           cand_span = span + 4;
                           hit = true;
                        }
                     } else {
                        hit = true;
                     }
                  } else {
                     hit = true;
                  }
               }
            }
            if (!hit)
               continue;
            const uint64_t abs_hi_eff = abs_lo + cand_span;
            if (skip_lo < skip_hi && abs_lo < skip_hi && skip_lo < abs_hi_eff)
               continue;
            bool overlaps_other = false;
            hk_cover_foreach_overlap_locked(o, mem, abs_lo, abs_hi_eff) {
               if (o != s) {
                  overlaps_other = true;
                  break;
               }
            }
            if (!overlaps_other) {
               matched_span = cand_span;
               break;
            }
         }
      }
      if (matched_span) {
         struct hk_cover_salvage_slice *sl = &out->slices[out->count++];
         sl->offset = s->offset + pos;
         sl->size = matched_span;
         memcpy(sl->data, s->data + pos, matched_span);
         pos += matched_span - 4;
      }
   }
}

static inline bool
hk_cover_shadow_is_tiny_vb(const struct hk_cover_shadow *s)
{
   return !s->marker && s->size <= HK_COVER_TINY_VB_MAX &&
          (s->dst_flags & (HK_COVER_DST_VB | HK_COVER_DST_IB | HK_COVER_DST_XFER));
}

static inline bool
hk_cover_evict_one_locked(struct hk_device_memory *mem, bool match_tier,
                          bool want_small, bool allow_tiny_vb, bool allow_quad,
                          bool allow_used, enum hk_cover_retire_reason reason,
                          uint32_t max_salvage_charge,
                          uint32_t *freed_payload_out,
                          uint32_t *freed_charge_out);

static inline uint32_t
hk_cover_salvage_commit_locked(struct hk_device_memory *mem,
                               struct hk_device *dev,
                               struct hk_queue *writer, uint64_t writer_point,
                               bool rewritten, uint8_t dst_flags,
                               const struct hk_cover_salvage_buf *buf,
                               uint32_t max_salvage_charge)
{
   if (!buf->count || !dev)
      return 0;
   unsigned small_n = mem->cover_tier_count[1];
   unsigned small_bytes = mem->cover_tier_bytes[1];
   uint32_t total_charge = 0;
   for (unsigned i = 0; i < buf->count; ++i) {
      const struct hk_cover_salvage_slice *sl = &buf->slices[i];
      while (small_n >= HK_COVER_SMALL_SHADOW_MAX ||
             small_bytes + sl->size > HK_COVER_SMALL_SHADOW_BUDGET) {
         const enum hk_cover_retire_reason sr =
            small_n >= HK_COVER_SMALL_SHADOW_MAX ? HK_COVER_RETIRE_BO_ENTRIES
                                                 : HK_COVER_RETIRE_BO_BYTES;
         uint32_t freed_p = 0;
         if (!hk_cover_evict_one_locked(mem, true, true, true, false, false, sr,
                                        0, &freed_p, NULL))
            break;
         small_n--;
         small_bytes = small_bytes > freed_p ? small_bytes - freed_p : 0;
      }
      if (small_n >= HK_COVER_SMALL_SHADOW_MAX ||
          small_bytes + sl->size > HK_COVER_SMALL_SHADOW_BUDGET)
         break;
      const uint32_t charge = HK_COVER_SHADOW_OVERHEAD + sl->size;
      if (total_charge > max_salvage_charge ||
          charge > max_salvage_charge - total_charge)
         break;
      bool charged = false;
      for (;;) {
         const uint32_t used = p_atomic_read(&dev->cover_shadow_bytes);
         if (used > HK_COVER_DEVICE_BUDGET - charge)
            break;
         if (p_atomic_cmpxchg(&dev->cover_shadow_bytes, used, used + charge) ==
             used) {
            charged = true;
            break;
         }
      }
      if (!charged)
         break;
      struct hk_cover_shadow *q = calloc(1, sizeof(*q) + sl->size);
      if (!q) {
         p_atomic_add(&dev->cover_shadow_bytes, -(int)charge);
         break;
      }
      q->dev = dev;
      q->writer = writer;
      q->offset = sl->offset;
      q->writer_point = writer_point;
      q->size = sl->size;
      q->refs = 1;
      q->claimed = true;
      q->ready = true;
      q->finished = true;
      q->abandoned = true;
      q->rewritten = rewritten;
      q->quad_candidate = true;
      q->dst_flags = dst_flags;
      memcpy(q->data, sl->data, sl->size);
      hk_cover_shadow_link_locked(mem, q);
      small_n++;
      small_bytes += sl->size;
      total_charge += charge;
   }
   return total_charge;
}

/* hk_cover_range_fully_written_locked() for the range of a shadow. A range that
 * cover_writes does not contain stays that way until their union grows, so do
 * not search again before that. Call with mem->shader_reach.lock held. */
static inline bool
hk_cover_shadow_overwritten_locked(const struct hk_device_memory *mem,
                                   struct hk_cover_shadow *s)
{
   const uint32_t gen = mem->cover_writes_gen + 1;
   /* cover_gpu_written stands for every byte and is set without the lock. */
   if (s->unwritten_gen == gen && !p_atomic_read(&mem->cover_gpu_written))
      return false;
   if (hk_cover_range_fully_written_locked(mem, s->offset, s->size))
      return true;
   s->unwritten_gen = gen;
   return false;
}

/* The last queue that reclaiming asked about, and how far it was. */
struct hk_cover_retired_memo {
   struct hk_queue *queue;
   uint64_t done;
   bool peeked; /* done is current, not just the last point anyone noted. */
};

/* hk_cover_shadow_writer_retired() of a finished shadow with a writer. */
static inline bool
hk_cover_point_retired_memo(struct hk_device *dev, struct hk_queue *queue,
                            uint64_t point, struct hk_cover_retired_memo *memo)
{
   if (!point)
      return false;
   if (memo->queue == queue) {
      if (memo->done >= point)
         return true;
      if (memo->peeked)
         return false;
   }
   const bool retired = hk_queue_timeline_point_retired(dev, queue, point);
   *memo = (struct hk_cover_retired_memo){
      .queue = queue,
      .done = p_atomic_read_u64(&queue->drm.signalled_value),
      .peeked = !retired,
   };
   return retired;
}

/* Reclaim shadows that can no longer supply bytes or race any later write.
 * A claimed shadow that is neither invalid nor transient never qualifies and is
 * in neither list. Returns exact bytes freed from dev->cover_shadow_bytes.
 * Call with mem->shader_reach.lock held. */
static inline uint32_t
hk_cover_reclaim_shadows_locked(struct hk_device_memory *mem)
{
   uint32_t freed_bytes = 0;
   struct hk_cover_shadow *next;
   for (struct hk_cover_shadow *s = mem->cover_unclaimed_shadows; s; s = next) {
      next = s->index.reclaim_next;
      if (likely(!__atomic_load_n(&s->abandoned, __ATOMIC_RELAXED)))
         continue;
      __atomic_thread_fence(__ATOMIC_ACQUIRE);
      if (p_atomic_read(&s->refs) == 1)
         freed_bytes += hk_cover_shadow_charge(s);
      hk_cover_shadow_unlink_locked(mem, s);
   }

   if (!mem->cover_invalid_shadows)
      return freed_bytes;

   const uint32_t gen = mem->cover_writes_gen + 1;
   if (mem->cover_reclaim_skip_gen == gen &&
       !p_atomic_read(&mem->cover_gpu_written) &&
       (!mem->cover_reclaim_skip_queue ||
        !hk_queue_timeline_point_retired(mem->cover_invalid_shadows->dev,
                                         mem->cover_reclaim_skip_queue,
                                         mem->cover_reclaim_skip_point)))
      return freed_bytes;

   struct hk_cover_retired_memo memo = {0};
   bool can_skip = true;
   struct hk_queue *skip_queue = NULL;
   uint64_t skip_point = 0;
   for (struct hk_cover_shadow *s = mem->cover_invalid_shadows; s; s = next) {
      next = s->index.reclaim_next;
      bool reclaim = s->invalid && hk_cover_shadow_overwritten_locked(mem, s);
      if (!reclaim) {
         struct hk_queue *writer = s->writer;
         if (!writer || !__atomic_load_n(&s->finished, __ATOMIC_ACQUIRE)) {
            can_skip = false;
            continue;
         }
         const uint64_t point =
            __atomic_load_n(&s->writer_point, __ATOMIC_ACQUIRE);
         if (!hk_cover_point_retired_memo(s->dev, writer, point, &memo)) {
            /* The point of a finished shadow is final. Zero never retires. */
            if (point) {
               if (skip_queue && skip_queue != writer)
                  can_skip = false;
               skip_point = skip_queue ? MIN2(skip_point, point) : point;
               skip_queue = writer;
            }
            continue;
         }
         enum hk_cover_retire_reason r =
            (enum hk_cover_retire_reason)s->invalid_cause;
         if (r == HK_COVER_RETIRE_UNKNOWN) {
            r = s->transient ? HK_COVER_RETIRE_HOST_MAP
                : s->marker  ? HK_COVER_RETIRE_STAGING_FAIL
                             : HK_COVER_RETIRE_UNKNOWN;
         }
         const bool prio =
            !s->marker && __atomic_load_n(&s->quad_candidate, __ATOMIC_ACQUIRE);
         reclaim = hk_cover_retired_range_note_locked_ex(mem, s->offset,
                                                         s->size, r, prio);
      }
      if (!reclaim) {
         can_skip = false;
         continue;
      }
      if (p_atomic_read(&s->refs) == 1)
         freed_bytes += hk_cover_shadow_charge(s);
      hk_cover_shadow_unlink_locked(mem, s);
   }
   mem->cover_reclaim_skip_gen = can_skip ? gen : 0;
   mem->cover_reclaim_skip_queue = skip_queue;
   mem->cover_reclaim_skip_point = skip_point;
   return freed_bytes;
}

/* Sum bytes that can actually be reclaimed from mem->cover_shadows under the
 * given tier/tiny_vb/quad/used filter so global budget misses never fruitlessly
 * drain static VB quads on mem. Call with mem->shader_reach.lock held. */
static inline uint32_t
hk_cover_evictable_charge_locked(const struct hk_device_memory *mem,
                                 bool match_tier, bool want_small,
                                 bool allow_tiny_vb, bool allow_quad,
                                 bool allow_used)
{
   if (match_tier && !mem->cover_tier_count[want_small])
      return 0;
   uint32_t total = 0;
   for (const struct hk_cover_shadow *s = mem->cover_shadows; s; s = s->next) {
      if (!s->claimed || !hk_cover_shadow_writer_retired(s) ||
          p_atomic_read(&s->refs) != 1)
         continue;
      const bool s_small = s->marker || s->size <= HK_COVER_SMALL_COPY_MAX;
      if (match_tier && s_small != want_small)
         continue;
      if (!allow_used && __atomic_load_n(&s->used_by_cover, __ATOMIC_RELAXED))
         continue;
      if (!allow_quad && !s->marker &&
          __atomic_load_n(&s->quad_candidate, __ATOMIC_ACQUIRE))
         continue;
      if (!allow_tiny_vb && hk_cover_shadow_is_tiny_vb(s))
         continue;
      const uint32_t c = hk_cover_shadow_charge(s);
      if (c > UINT32_MAX - total)
         return UINT32_MAX;
      total += c;
   }
   return total;
}

/* Evict the least-recently-used hardware-retired shadow whose sole remaining
 * reference is mem->cover_shadows from a private allocation, strictly in order:
 *   1. zero-payload markers
 *   2. non-quad, non-tiny-VB unused snapshots
 *   3. non-quad tiny (<= 64 B) VB/IB/XFER unused snapshots (when allow_tiny_vb)
 *   4. quad_candidate unused snapshots (only when allow_quad)
 *   5. used_by_cover snapshots (only when allow_used)
 * Call with mem->shader_reach.lock held so no new reader can acquire a
 * reference while refs == 1 is observed and unlinking immediately frees bytes. */
static inline bool
hk_cover_evict_one_locked(struct hk_device_memory *mem, bool match_tier,
                          bool want_small, bool allow_tiny_vb, bool allow_quad,
                          bool allow_used, enum hk_cover_retire_reason reason,
                          uint32_t max_salvage_charge,
                          uint32_t *freed_payload_out,
                          uint32_t *freed_charge_out)
{
   if (match_tier && !mem->cover_tier_count[want_small])
      return false;
   struct hk_cover_shadow *marker_victim = NULL;
   struct hk_cover_shadow *nonquad_victim = NULL;
   struct hk_cover_shadow *tiny_vb_victim = NULL;
   struct hk_cover_shadow *quad_victim = NULL;
   struct hk_cover_shadow *used_victim = NULL;
   for (struct hk_cover_shadow *s = mem->cover_shadows; s; s = s->next) {
      if (!s->claimed || !hk_cover_shadow_writer_retired(s) ||
          p_atomic_read(&s->refs) != 1)
         continue;
      const bool s_small = s->marker || s->size <= HK_COVER_SMALL_COPY_MAX;
      if (match_tier && s_small != want_small)
         continue;
      const bool s_used = __atomic_load_n(&s->used_by_cover, __ATOMIC_RELAXED);
      if (!allow_used && s_used)
         continue;
      const bool s_quad =
         !s->marker && __atomic_load_n(&s->quad_candidate, __ATOMIC_ACQUIRE);
      if (!allow_quad && s_quad)
         continue;
      const bool s_tiny_vb = !s_quad && hk_cover_shadow_is_tiny_vb(s);
      if (!allow_tiny_vb && s_tiny_vb)
         continue;
      if (s->marker)
         marker_victim = s;
      else if (s_used)
         used_victim = s;
      else if (s_quad)
         quad_victim = s;
      else if (s_tiny_vb)
         tiny_vb_victim = s;
      else
         nonquad_victim = s;
   }
   struct hk_cover_shadow *victim =
      marker_victim   ? marker_victim
      : nonquad_victim ? nonquad_victim
      : tiny_vb_victim ? tiny_vb_victim
      : quad_victim    ? quad_victim
                       : used_victim;
   if (!victim)
      return false;
   struct hk_cover_shadow *s = victim;
   const bool s_quad =
      !s->marker && __atomic_load_n(&s->quad_candidate, __ATOMIC_ACQUIRE);
   const bool s_used = __atomic_load_n(&s->used_by_cover, __ATOMIC_RELAXED);
   const enum hk_cover_retire_reason eff_reason =
      s->invalid_cause ? (enum hk_cover_retire_reason)s->invalid_cause : reason;
   if (!hk_cover_retired_range_note_locked_ex(mem, s->offset, s->size,
                                              eff_reason, s_quad || s_used))
      return false;

   const uint32_t payload = s->marker ? 0 : s->size;
   const uint32_t charge = hk_cover_shadow_charge(s);
   uint32_t salvage_cap = max_salvage_charge;
   if (reason == HK_COVER_RETIRE_DEV_BUDGET) {
      const uint32_t min_salv =
         (HK_COVER_SHADOW_OVERHEAD + 24u) * 2u;
      const uint32_t half = charge >= min_salv ? (charge / 2u) : 0u;
      salvage_cap = MIN2(salvage_cap, half);
   }
   struct hk_cover_salvage_buf salvage = {0};
   if (salvage_cap >= HK_COVER_SHADOW_OVERHEAD + 24 && !s->marker &&
       s->size > HK_COVER_SMALL_COPY_MAX)
      hk_cover_salvage_scan_locked(mem, s, 0, 0, &salvage);

   struct hk_device *s_dev = s->dev;
   struct hk_queue *s_writer = s->writer;
   const uint64_t s_pt = __atomic_load_n(&s->writer_point, __ATOMIC_ACQUIRE);
   const bool s_rewritten = s->rewritten;
   const uint8_t s_dst_flags = s->dst_flags;

   hk_cover_shadow_unlink_locked(mem, s);

   uint32_t salvaged_charge = 0;
   if (salvage.count) {
      salvaged_charge = hk_cover_salvage_commit_locked(
         mem, s_dev, s_writer, s_pt, s_rewritten, s_dst_flags, &salvage,
         salvage_cap);
   }
   if (freed_payload_out)
      *freed_payload_out = payload;
   if (freed_charge_out)
      *freed_charge_out =
         charge > salvaged_charge ? (charge - salvaged_charge) : 0;
   return true;
}

/* Reclaim cold retired large shadows (and, if still short, non-quad small
 * shadows: markers/>64B/non-VB first, then <=64B non-quad VB last) across
 * cover_private slabs when the global device budget is full. Never evicts
 * quad_candidate or used_by_cover shadows across slabs.
 * Caller MUST NOT hold any mem->shader_reach.lock so lock order stays
 * dev->image_va_binds_lock -> other->shader_reach.lock. */
static inline uint32_t
hk_cover_evict_global(struct hk_device *dev, uint32_t target, bool large_only)
{
   if (!dev || !target)
      return 0;
   uint32_t freed = 0;
   const unsigned passes = large_only ? 1 : 3;
   simple_mtx_lock(&dev->image_va_binds_lock);
   for (unsigned pass = 0; pass < passes && freed < target; ++pass) {
      rb_tree_foreach(struct hk_device_memory, other, &dev->cover_inputs,
                      cover_node) {
         if (freed >= target)
            break;
         if (!other->cover_private ||
             !p_atomic_read(&other->cover_has_shadows))
            continue;
         simple_mtx_lock(&other->shader_reach.lock);
         if (other->cover_shadows) {
            if (pass == 0)
               freed += hk_cover_reclaim_shadows_locked(other);
            const bool want_small = (pass > 0);
            const bool allow_tiny_vb = (pass != 1);
            const uint32_t salvage_cap = want_small ? 0 : UINT32_MAX;
            while (freed < target) {
               uint32_t net_charge = 0;
               if (!hk_cover_evict_one_locked(other, true, want_small,
                                              allow_tiny_vb, false, false,
                                              HK_COVER_RETIRE_DEV_BUDGET,
                                              salvage_cap, NULL, &net_charge))
                  break;
               freed += net_charge ? net_charge : 1;
            }
         }
         simple_mtx_unlock(&other->shader_reach.lock);
      }
   }
   simple_mtx_unlock(&dev->image_va_binds_lock);
   return freed;
}

/* Preserve the destination veto in two-hop frame anatomy notes. */
static inline const char *
hk_cover_destination_miss(struct hk_cover_input input)
{
   const char *miss = hk_cover_input_miss(input);
   if (!miss)
      return NULL;
   if (unlikely(input.mem->cover_notes)) {
      if (!strcmp(miss, "image_alias"))
         return "dst_image_alias";
      if (!strcmp(miss, "gpu_written(bda)"))
         return "dst_bda";
      if (!strcmp(miss, "gpu_written(storage)"))
         return "dst_storage";
   }
   return "dst_written";
}

struct hk_cover_tier_usage {
   unsigned n;
   unsigned bytes;
   unsigned quad_n;
   unsigned quad_bytes;
};

static inline void
hk_cover_tier_usage_locked(const struct hk_device_memory *mem, bool is_small,
                           struct hk_cover_tier_usage *out)
{
   *out = (struct hk_cover_tier_usage){
      .n = mem->cover_tier_count[is_small],
      .bytes = mem->cover_tier_bytes[is_small],
      .quad_n = is_small ? mem->cover_quad_count : 0,
      .quad_bytes = is_small ? mem->cover_quad_bytes : 0,
   };
}

static inline bool
hk_cover_bo_budget_fits(bool is_small, bool incoming_quad,
                        const struct hk_cover_tier_usage *u, unsigned payload,
                        unsigned max_count, unsigned max_bytes)
{
   if (u->n >= max_count || u->bytes + payload > max_bytes)
      return false;
   if (is_small && !incoming_quad) {
      /* Reserve a protected floor inside the small tier for proven quad=1 /
       * used=1 shadows so an unretired non-quad/unknown upload burst cannot
       * consume the final quad slots or bytes. */
      const unsigned n_nonquad = u->n - u->quad_n;
      const unsigned b_nonquad = u->bytes - u->quad_bytes;
      if (n_nonquad >= HK_COVER_SMALL_SHADOW_MAX - HK_COVER_SMALL_QUAD_FLOOR ||
          b_nonquad + payload >
             HK_COVER_SMALL_SHADOW_BUDGET - HK_COVER_SMALL_QUAD_BYTES)
         return false;
   }
   return true;
}

/* A large snapshot that nothing can read or race any more. Call with
 * mem->shader_reach.lock held. */
static inline bool
hk_cover_retirable_large_locked(const struct hk_cover_shadow *s)
{
   return !s->marker && s->size > HK_COVER_SMALL_COPY_MAX && s->claimed &&
          hk_cover_shadow_writer_retired(s) && p_atomic_read(&s->refs) == 1;
}

/* Keep ordered transfers separate from sticky allocation hazards. A marker
 * records an unknown transfer without ever supplying bytes. A later small
 * staging upload may replace it in submission order, never recording order. */
static inline const char *
hk_cover_reserve_copy(struct hk_cmd_buffer *cmd, const struct hk_buffer *src,
                      const struct hk_buffer *dst, const VkBufferCopy2 *r,
                      const void *inline_data,
                      enum hk_cover_retire_reason marker_reason)
{
   struct hk_device_memory *mem = dst->va_bind_mem;
   const bool marker = !src && !inline_data;
   const bool staging = dst->vk.usage & VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
   if (!mem || (marker && !staging) ||
       (!mem->cover_private && ((!marker && r->size > HK_COVER_SMALL_COPY_MAX) ||
                                !mem->cover_size || mem->cover_reject)))
      return "dst_not_private";
   if (!r->size || r->size > HK_COVER_COPY_MAX)
      return "size";
   if (r->dstOffset > dst->vk.size || r->size > dst->vk.size - r->dstOffset ||
       !dst->va_bind_tracked)
      return "dst_range";
   if (!(dst->vk.usage & (VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                          VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)))
      return "dst_usage";
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT))
      return "reusable";
   struct hk_cover_input from = {0};
   if (!inline_data && !marker) {
      if (!src->va_bind_mem || !src->va_bind_mem->cover_size ||
          !src->va_bind_tracked)
         return "untracked";
      if (src->va_bind_mem->cover_reject)
         return src->va_bind_mem->cover_reject;
      if (r->srcOffset > src->vk.size || r->size > src->vk.size - r->srcOffset)
         return "src_range";
      from = (struct hk_cover_input){
         src->va_bind_mem, src->va_bind_lo + r->srcOffset, r->size,
      };
      const char *miss = hk_cover_input_miss(from);
      if (miss)
         return miss;
   }
   struct hk_cover_input to = {mem, dst->va_bind_lo + r->dstOffset, r->size};
   const char *miss = hk_cover_destination_miss(to);
   if (miss)
      return miss;

   const uint8_t dst_flags =
      ((dst->vk.usage & VK_BUFFER_USAGE_VERTEX_BUFFER_BIT) ? HK_COVER_DST_VB : 0) |
      ((dst->vk.usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT) ? HK_COVER_DST_IB : 0) |
      ((dst->vk.usage & VK_BUFFER_USAGE_TRANSFER_SRC_BIT) ? HK_COVER_DST_XFER : 0);
   const bool is_small = marker || to.size <= HK_COVER_SMALL_COPY_MAX;
   /* Only inline uploads whose bytes are already known at record time can
    * claim quad_candidate priority. GPU-only vkCmdCopyBuffer uploads and
    * write-only markers have unknown payloads here and are treated as
    * non-quad so an unretired burst can never evict proven quad=1 shadows. */
   const bool incoming_quad =
      !marker && inline_data && to.size <= HK_COVER_SMALL_COPY_MAX &&
      hk_cover_bytes_is_quad_candidate((const uint8_t *)inline_data, to.size,
                                       dst_flags);
   const unsigned max_bytes =
      is_small ? HK_COVER_SMALL_SHADOW_BUDGET : HK_COVER_SHADOW_BUDGET;
   const unsigned max_count =
      is_small ? HK_COVER_SMALL_SHADOW_MAX : HK_COVER_LARGE_SHADOW_MAX;
   const unsigned payload = marker ? 0 : to.size;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const uint32_t charge = HK_COVER_SHADOW_OVERHEAD + payload;
   const uint32_t reserve =
      is_small ? 0 : (to.size > 4096 ? 512 * 1024 : 256 * 1024);
   const uint32_t limit = HK_COVER_DEVICE_BUDGET - reserve;
   if (charge > limit)
      return "device_budget";

   bool tried_global_large = false;
   bool tried_global_small = false;
retry_lock:
   simple_mtx_lock(&mem->shader_reach.lock);
   if (mem->cover_shadows)
      hk_cover_reclaim_shadows_locked(mem);
   /* Keep small (<= 256 B) forwarding/quad-VB shadows in a separate per-memory
    * tier so large pool uploads cannot starve them. All snapshots still count
    * against the global device cap. */
   bool retire_large_overlaps = false;
   hk_cover_foreach_overlap_locked(s, mem, to.offset, to.offset + to.size) {
      const bool full_small_replace =
         !marker && to.size <= HK_COVER_SMALL_COPY_MAX &&
         to.offset <= s->offset && s->offset + s->size <= to.offset + to.size;
      if ((!marker && to.size > HK_COVER_SMALL_COPY_MAX) ||
          (!staging && !full_small_replace)) {
         /* Allow a private copy to cleanly retire an older hardware-retired
          * large (> 256 B) pool shadow covering this sub-range (salvaging
          * any disjoint embedded quads) rather than failing with overlap. */
         if (!marker && mem->cover_private &&
             hk_cover_retirable_large_locked(s)) {
            retire_large_overlaps = true;
            continue;
         }
         simple_mtx_unlock(&mem->shader_reach.lock);
         return "overlap";
      }
   }
   while (unlikely(retire_large_overlaps)) {
      /* The most recently used first: the shadows salvaged from one count
       * against the budgets and the overlaps of the next. */
      struct hk_cover_shadow *s = NULL;
      hk_cover_foreach_overlap_locked(o, mem, to.offset, to.offset + to.size) {
         if (hk_cover_retirable_large_locked(o) &&
             (!s || o->index.seq > s->index.seq))
            s = o;
      }
      if (!s)
         break;
      if (!hk_cover_retired_range_note_locked_ex(
             mem, s->offset, s->size, HK_COVER_RETIRE_OVERLAP_COPY, false)) {
         simple_mtx_unlock(&mem->shader_reach.lock);
         return "overlap";
      }
      struct hk_cover_salvage_buf salvage = {0};
      hk_cover_salvage_scan_locked(mem, s, to.offset, to.offset + to.size,
                                   &salvage);
      struct hk_device *s_dev = s->dev;
      struct hk_queue *s_writer = s->writer;
      const uint64_t s_pt = __atomic_load_n(&s->writer_point, __ATOMIC_ACQUIRE);
      const bool s_rewritten = s->rewritten;
      const uint8_t s_dst_flags = s->dst_flags;
      hk_cover_shadow_unlink_locked(mem, s);
      hk_cover_salvage_commit_locked(mem, s_dev, s_writer, s_pt, s_rewritten,
                                     s_dst_flags, &salvage, UINT32_MAX);
   }
   struct hk_cover_tier_usage usage;
   hk_cover_tier_usage_locked(mem, is_small, &usage);
   while (mem->cover_private &&
          !hk_cover_bo_budget_fits(is_small, incoming_quad, &usage, payload,
                                   max_count, max_bytes)) {
      const unsigned n_nonquad = usage.n - usage.quad_n;
      const unsigned b_nonquad = usage.bytes - usage.quad_bytes;
      const bool nonquad_entries_full =
         is_small && !incoming_quad &&
         n_nonquad >= HK_COVER_SMALL_SHADOW_MAX - HK_COVER_SMALL_QUAD_FLOOR;
      const bool nonquad_bytes_full =
         is_small && !incoming_quad &&
         b_nonquad + payload >
            HK_COVER_SMALL_SHADOW_BUDGET - HK_COVER_SMALL_QUAD_BYTES;
      const enum hk_cover_retire_reason r_why =
         (usage.n >= max_count || nonquad_entries_full)
            ? HK_COVER_RETIRE_BO_ENTRIES
            : HK_COVER_RETIRE_BO_BYTES;
      const uint32_t salvage_cap = is_small ? 0 : UINT32_MAX;
      uint32_t freed = 0;
      if (hk_cover_evict_one_locked(mem, true, is_small, true, false, false,
                                    r_why, salvage_cap, &freed, NULL)) {
         usage.n--;
         usage.bytes = usage.bytes > freed ? usage.bytes - freed : 0;
         continue;
      }
      /* Never evict used=1 shadows on any tier. On the small tier, never allow
       * an incoming non-quad/unknown upload to cannibalize retired quad=1
       * shadows when non-quad slots/bytes are exhausted (e.g. by an unretired
       * in-flight burst): return "budget" cleanly into coalescing
       * mem->cover_writes instead. Only evict retired quad=1, used=0 shadows
       * when an incoming known quad=1 reaches the protected quad floor, or
       * when proven quad/used shadows alone completely saturate the full small
       * tier (zero non-quad headroom violated). */
      if (!is_small)
         break;
      const bool can_evict_unused_quad =
         !nonquad_entries_full && !nonquad_bytes_full &&
         (incoming_quad
             ? (usage.quad_n >= HK_COVER_SMALL_QUAD_FLOOR ||
                usage.quad_bytes + payload > HK_COVER_SMALL_QUAD_BYTES)
             : (usage.quad_n >= max_count ||
                usage.quad_bytes + payload > max_bytes));
      if (!can_evict_unused_quad ||
          !hk_cover_evict_one_locked(mem, true, true, true, true, false,
                                     r_why, 0, &freed, NULL))
         break;
      usage.n--;
      usage.bytes = usage.bytes > freed ? usage.bytes - freed : 0;
      if (usage.quad_n)
         usage.quad_n--;
      usage.quad_bytes = usage.quad_bytes > freed ? usage.quad_bytes - freed : 0;
   }
   if (!hk_cover_bo_budget_fits(is_small, incoming_quad, &usage, payload,
                                max_count, max_bytes)) {
      simple_mtx_unlock(&mem->shader_reach.lock);
      return "budget";
   }
   /* Charge before allocating, across all memory objects. Keep dedicated
    * headroom for <= 256 B copies even when larger pools fill the budget. */
   for (;;) {
      const uint32_t used = p_atomic_read(&dev->cover_shadow_bytes);
      if (used > limit - charge) {
         if (mem->cover_private) {
            const uint32_t need = used - (limit - charge);
            if (!is_small) {
               /* Large/medium uploads must never cannibalize <= 256 B static
                * VB shadows, and must not drain mem unless mem can actually
                * satisfy the shortfall. Salvage embedded canonical cover quads
                * only within the leftover budget slack so the incoming copy
                * still fits within limit. If local large shadows cannot cover
                * need, reclaim cold retired unused large shadows on other slabs
                * before giving up with device_budget. */
               const uint32_t evictable =
                  hk_cover_evictable_charge_locked(mem, true, false, true, false,
                                                   false);
               if (evictable >= need &&
                   hk_cover_evict_one_locked(mem, true, false, true, false,
                                             false, HK_COVER_RETIRE_DEV_BUDGET,
                                             evictable - need, NULL, NULL))
                  continue;
               if (!tried_global_large) {
                  tried_global_large = true;
                  simple_mtx_unlock(&mem->shader_reach.lock);
                  if (hk_cover_evict_global(dev, MAX2(need, 256u * 1024u),
                                            true) > 0)
                     goto retry_lock;
                  return "device_budget";
               }
            } else {
               /* Small copies prefer evicting retired unused large shadows on
                * mem (salvaging embedded quads), then cold retired unused large
                * shadows across other slabs (reclaiming 256 KiB batches in one
                * shot so dead mesh uploads never starve active small tiers),
                * then local non-quad small shadows (markers/>64B/non-VB before
                * <=64B VB), and finally modest 16 KiB cross-slab non-quad small
                * reclaim — never evicting quad_candidate or used_by_cover
                * shadows for an unknown incoming upload. */
               const uint32_t evictable_l =
                  hk_cover_evictable_charge_locked(mem, true, false, true, false,
                                                   false);
               if (evictable_l >= need &&
                   hk_cover_evict_one_locked(mem, true, false, true, false,
                                             false, HK_COVER_RETIRE_DEV_BUDGET,
                                             evictable_l - need, NULL, NULL))
                  continue;
               if (!tried_global_large) {
                  tried_global_large = true;
                  simple_mtx_unlock(&mem->shader_reach.lock);
                  (void)hk_cover_evict_global(dev, MAX2(need, 256u * 1024u),
                                              true);
                  goto retry_lock;
               }
               const uint32_t evictable_all =
                  hk_cover_evictable_charge_locked(mem, false, false, true,
                                                   false, false);
               if (evictable_all >= need &&
                   (hk_cover_evict_one_locked(mem, true, false, true, false,
                                              false, HK_COVER_RETIRE_DEV_BUDGET,
                                              evictable_all - need, NULL,
                                              NULL) ||
                    hk_cover_evict_one_locked(mem, true, true, true, false,
                                              false, HK_COVER_RETIRE_DEV_BUDGET,
                                              0, NULL, NULL)))
                  continue;
               if (!tried_global_small) {
                  tried_global_small = true;
                  simple_mtx_unlock(&mem->shader_reach.lock);
                  if (hk_cover_evict_global(dev, MAX2(need, 16u * 1024u),
                                            false) > 0)
                     goto retry_lock;
                  return "device_budget";
               }
            }
         }
         simple_mtx_unlock(&mem->shader_reach.lock);
         return "device_budget";
      }
      if (p_atomic_cmpxchg(&dev->cover_shadow_bytes, used, used + charge) == used)
         break;
   }

   struct hk_cover_shadow *shadow = calloc(1, sizeof(*shadow) + payload);
   struct hk_cover_copy *copy = shadow ?
      util_dynarray_grow(&cmd->cover_copies, struct hk_cover_copy, 1) : NULL;
   if (!copy) {
      p_atomic_add(&dev->cover_shadow_bytes, -(int)charge);
      free(shadow);
      simple_mtx_unlock(&mem->shader_reach.lock);
      return "oom";
   }
   /* pData expires on return from CmdUpdateBuffer. Keep the bytes private
    * until this command reaches its ordinal in a successful submission. */
   shadow->dst_flags = dst_flags;
   if (inline_data && !marker) {
      memcpy(shadow->data, inline_data, to.size);
      if (incoming_quad)
         __atomic_store_n(&shadow->quad_candidate, true, __ATOMIC_RELEASE);
   }
   shadow->marker = marker;
   shadow->invalid = marker;
   shadow->invalid_cause = marker ? (uint8_t)marker_reason : 0;
   shadow->transient = !mem->cover_private;
   if (shadow->transient)
      p_atomic_set(&mem->cover_transient, true);
   shadow->dev = dev;
   shadow->refs = 2; /* One for mem->cover_shadows, one for cmd->cover_copies. */
   shadow->offset = to.offset;
   shadow->size = to.size;
   hk_cover_shadow_link_locked(mem, shadow);
   *copy = (struct hk_cover_copy){from, to, shadow, staging};
   simple_mtx_unlock(&mem->shader_reach.lock);
   return NULL;
}

/* Record the immediate producer while its allocation is still live. */
static inline struct hk_cover_copy_note
hk_cover_copy_failure(struct hk_cmd_buffer *cmd, uint64_t size, const char *why,
                      struct hk_device_memory *src, uint64_t offset)
{
   struct hk_cover_copy_note note = {
      .size = size, .owner = (uintptr_t)cmd, .reason = why,
   };
   if (src && src->cover_notes && !strcmp(why, "gpu_written(copy)")) {
      struct hk_cover_copy_note prev = hk_cover_copy_detail(src, offset, size);
      note.src_copy_size = prev.size;
      note.src_reason = prev.src_reason ? prev.src_reason : prev.reason;
   }
   return note;
}

static inline void
hk_cover_note_copy(struct hk_cmd_buffer *cmd, const struct hk_buffer *src,
                   const struct hk_buffer *dst, const VkBufferCopy2 *r)
{
   const char *why = hk_cover_reserve_copy(cmd, src, dst, r, NULL,
                                           HK_COVER_RETIRE_UNKNOWN);
   if (!why)
      return;
   if (dst->vk.usage & VK_BUFFER_USAGE_TRANSFER_SRC_BIT) {
      enum hk_cover_retire_reason mr = HK_COVER_RETIRE_STAGING_FAIL;
      if (!strcmp(why, "device_budget"))
         mr = HK_COVER_RETIRE_DEV_BUDGET;
      else if (!strcmp(why, "budget"))
         mr = HK_COVER_RETIRE_BO_BYTES;
      else if (!strcmp(why, "overlap"))
         mr = HK_COVER_RETIRE_OVERLAP_COPY;
      if (!hk_cover_reserve_copy(cmd, NULL, dst, r, NULL, mr))
         return;
   }
   if (dst->va_bind_mem && dst->va_bind_mem->cover_notes &&
       dst->va_bind_tracked && r->dstOffset < dst->vk.size) {
      struct hk_cover_copy_note note = hk_cover_copy_failure(
         cmd, r->size, why, src ? src->va_bind_mem : NULL,
         src ? src->va_bind_lo + r->srcOffset : 0);
      hk_cover_note_range_ex(dst->va_bind_mem, dst->va_bind_lo + r->dstOffset,
                             r->size, HK_COVER_WRITE_COPY, note);
   } else {
      hk_cover_buffer_write_range(dst, r->dstOffset, r->size, HK_COVER_WRITE_COPY);
   }
}

static inline void
hk_cover_note_update(struct hk_cmd_buffer *cmd, const struct hk_buffer *dst,
                     uint64_t offset, uint64_t size, const void *data)
{
   const VkBufferCopy2 r = {.dstOffset = offset, .size = size};
   if (hk_cover_reserve_copy(cmd, NULL, dst, &r, data,
                             HK_COVER_RETIRE_UNKNOWN) &&
       hk_cover_reserve_copy(cmd, NULL, dst, &r, NULL, HK_COVER_RETIRE_UPDATE))
      hk_cover_buffer_write_range(dst, offset, size, HK_COVER_WRITE_UPDATE);
}

static inline void
hk_cover_note_fill(struct hk_cmd_buffer *cmd, const struct hk_buffer *dst,
                   uint64_t offset, uint64_t size)
{
   const VkBufferCopy2 r = {.dstOffset = offset, .size = size};
   if (hk_cover_reserve_copy(cmd, NULL, dst, &r, NULL, HK_COVER_RETIRE_FILL))
      hk_cover_buffer_write_range(dst, offset, size, HK_COVER_WRITE_FILL);
}

/* Retire older versions before resolving subsequent readers. Invalidate
 * the entire old upload even on a partial overwrite. Earlier draws in the
 * same submit may lose a proof but cannot see the later version. A replay
 * or unordered writer permanently disqualifies the affected range. */
static inline const char *
hk_cover_claim_copy_ordered(struct hk_cover_copy *copy, struct hk_queue *queue,
                            const struct hk_cover_wait_points *waits,
                            bool *was_claimed_out)
{
   struct hk_device_memory *mem = copy->dst.mem;
   struct hk_cover_shadow *s = copy->shadow;
   const char *why = NULL;
   *was_claimed_out = false;
   simple_mtx_lock(&mem->shader_reach.lock);
   if (s->claimed) {
      *was_claimed_out = true;
      why = "replay";
   } else {
      s->claimed = true;
      s->writer = queue;
      hk_cover_reclaim_list_del(s);
      hk_cover_shadow_update_reclaim_locked(mem, s);
      if (mem->cover_retired_ranges.size &&
          hk_cover_retired_range_overlaps_locked(mem, s->offset, s->size))
         s->rewritten = true;
      /* The tree cannot change under the walk. Unlink in batches. */
      struct hk_cover_shadow *replaced[16];
      unsigned count;
      do {
         count = 0;
         hk_cover_foreach_overlap_locked(old, mem, s->offset,
                                         s->offset + s->size) {
            if (old == s || !old->claimed)
               continue;
            old->invalid = true;
            if (!old->invalid_cause)
               old->invalid_cause = HK_COVER_RETIRE_OVERLAP_COPY;
            hk_cover_shadow_update_reclaim_locked(mem, old);
            s->rewritten = true;
            bool old_ordered =
               old->writer == queue || hk_cover_shadow_writer_retired(old);
            if (!old_ordered && waits &&
                __atomic_load_n(&old->finished, __ATOMIC_ACQUIRE)) {
               const uint64_t old_pt =
                  __atomic_load_n(&old->writer_point, __ATOMIC_ACQUIRE);
               if (hk_cover_wait_points_cover(waits, old->writer, old_pt, true))
                  old_ordered = true;
            }
            if (!old_ordered)
               why = "cross_queue";
            if (old_ordered && s->offset <= old->offset &&
                old->offset + old->size <= s->offset + s->size) {
               replaced[count++] = old;
               if (count == ARRAY_SIZE(replaced))
                  break;
            }
         }
         for (unsigned i = 0; i < count; ++i)
            hk_cover_shadow_unlink_locked(mem, replaced[i]);
      } while (count == ARRAY_SIZE(replaced));
   }
   simple_mtx_unlock(&mem->shader_reach.lock);
   return why;
}

static inline const char *
hk_cover_claim_copy(struct hk_cover_copy *copy, struct hk_queue *queue,
                    bool *was_claimed_out)
{
   return hk_cover_claim_copy_ordered(copy, queue, NULL, was_claimed_out);
}

/* The source need only live until submission completes. Never look it up
 * through an old command buffer after the kernel can signal completion. */
static inline void
hk_cover_prepare_copies_ordered(struct hk_cmd_buffer *cmd, unsigned cmd_index,
                                bool inputs_ready,
                                struct hk_cover_shadow **pending,
                                struct hk_cover_shadow **claimed,
                                struct hk_queue *queue,
                                const struct hk_cover_wait_points *waits)
{
   unsigned ordinal = 0;
   util_dynarray_foreach(&cmd->cover_copies, struct hk_cover_copy, copy) {
      struct hk_cover_shadow *s = copy->shadow;
      unsigned index = ordinal++;
      bool was_claimed = false;
      const char *why =
         hk_cover_claim_copy_ordered(copy, queue, waits, &was_claimed);
      if (!was_claimed) {
         p_atomic_inc(&s->refs);
         s->claim_next = *claimed;
         *claimed = s;
      }
      const bool claim_ok = !why;
      const bool ordered_staging = claim_ok && copy->staging;
      if (!why && s->marker)
         continue;
      if (!why)
         why = !copy->src.mem ? NULL
               : !inputs_ready ? "dependency"
                               : hk_cover_input_miss(copy->src);
      if (!why)
         why = hk_cover_destination_miss(copy->dst);
      if (!why && copy->src.mem) {
         /* Only earlier ordinals are visible. Unlike a draw binding, the
          * source must supply all bytes from one immutable upload. */
         struct hk_cover_order order = {
            .pending = *pending, .queue = queue, .waits = waits,
            .cmd_index = cmd_index, .copy_count = index,
         };
         uint32_t available;
         struct hk_cover_shadow *src_shadow = NULL;
         const uint8_t *map = hk_cover_resolve_ref(copy->src, &available, order,
                                                   &why, true, &src_shadow);
         if (!why && (!map || available < s->size))
            why = "src_range";
         if (!why) {
            memcpy(s->data, map, s->size);
            if (s->size <= HK_COVER_SMALL_COPY_MAX &&
                hk_cover_bytes_is_quad_candidate(s->data, s->size,
                                                 s->dst_flags)) {
               simple_mtx_lock(&copy->dst.mem->shader_reach.lock);
               __atomic_store_n(&s->quad_candidate, true, __ATOMIC_RELEASE);
               hk_cover_shadow_update_quad_locked(copy->dst.mem, s);
               simple_mtx_unlock(&copy->dst.mem->shader_reach.lock);
            }
         }
         if (src_shadow)
            hk_cover_shadow_unref(src_shadow);
      }
      if (why) {
         /* An ordered staging write with unavailable bytes has already
          * retired older versions. Leave this one unpublished, like a
          * marker. Likewise, an ordered small device-local copy that only
          * missed because this submit had an unsignalled external wait
          * leaves the slot unpublished (failing draws closed for this
          * upload) without permanently poisoning dst.mem->cover_writes, so
          * a later clean ordered full-overwrite upload can recover.
          * Replays and unordered cross-queue writers still poison the range. */
         if (ordered_staging) {
            simple_mtx_lock(&copy->dst.mem->shader_reach.lock);
            if (!s->invalid_cause) {
               s->invalid_cause = !strcmp(why, "dependency")
                                     ? HK_COVER_RETIRE_DEPENDENCY
                                     : HK_COVER_RETIRE_STAGING_FAIL;
            }
            simple_mtx_unlock(&copy->dst.mem->shader_reach.lock);
            continue;
         }
         if (claim_ok && copy->dst.mem->cover_private &&
             s->size <= HK_COVER_SMALL_COPY_MAX && !strcmp(why, "dependency") &&
             !hk_cover_destination_miss(copy->dst)) {
            simple_mtx_lock(&copy->dst.mem->shader_reach.lock);
            s->invalid = true;
            if (!s->invalid_cause)
               s->invalid_cause = HK_COVER_RETIRE_DEPENDENCY;
            hk_cover_shadow_update_reclaim_locked(copy->dst.mem, s);
            simple_mtx_unlock(&copy->dst.mem->shader_reach.lock);
            continue;
         }
         struct hk_cover_copy_note note = hk_cover_copy_failure(
            cmd, s->size, why, copy->src.mem, copy->src.offset);
         hk_cover_note_range_ex(copy->dst.mem, s->offset, s->size,
                                HK_COVER_WRITE_COPY, note);
         continue;
      }
      s->cmd_index = cmd_index;
      s->copy_index = index;
      p_atomic_inc(&s->refs);
      s->submit_next = *pending;
      *pending = s;
   }
}

static inline void
hk_cover_prepare_copies(struct hk_cmd_buffer *cmd, unsigned cmd_index,
                        bool inputs_ready, struct hk_cover_shadow **pending,
                        struct hk_cover_shadow **claimed,
                        struct hk_queue *queue)
{
   hk_cover_prepare_copies_ordered(cmd, cmd_index, inputs_ready, pending,
                                   claimed, queue, NULL);
}

static inline void
hk_cover_finish_copies(struct hk_cover_shadow *pending,
                       struct hk_cover_shadow *claimed,
                       bool success, uint64_t submit_point)
{
   /* Publish globally only on success, storing writer_point before ready and
    * marking finished last so reclamation cannot observe a half-published
    * shadow. Never dereference a submitted CB or allocation after the kernel
    * can signal completion. */
   while (pending) {
      struct hk_cover_shadow *s = pending;
      pending = s->submit_next;
      if (success) {
         if (submit_point)
            __atomic_store_n(&s->writer_point, submit_point, __ATOMIC_RELEASE);
         if (!s->transient)
            __atomic_store_n(&s->ready, true, __ATOMIC_RELEASE);
      }
      hk_cover_shadow_unref(s);
   }
   while (claimed) {
      struct hk_cover_shadow *s = claimed;
      claimed = s->claim_next;
      if (success) {
         if (submit_point)
            __atomic_store_n(&s->writer_point, submit_point, __ATOMIC_RELEASE);
         __atomic_store_n(&s->finished, true, __ATOMIC_RELEASE);
      }
      hk_cover_shadow_unref(s);
   }
}

/* For a dynamic descriptor, require the original address and the entire
 * offset-adjusted range to lie in the same live binding. A neighbouring
 * buffer in the same slab must never extend the descriptor's bounds. */
static inline const char *
hk_cover_bind_ex(struct hk_device *dev, struct hk_cover_input *input,
                 struct hk_addr_range range, uint32_t usage, uint64_t original,
                 uint64_t sub_lo, uint64_t sub_size, bool defer_miss)
{
   if (!range.range || range.range > INT32_MAX || original > range.addr ||
       range.addr > UINT64_MAX - range.range)
      return "bounds";

   const char *miss = "memory";
   simple_mtx_lock(&dev->image_va_binds_lock);
   struct rb_node *node = rb_tree_search(&dev->cover_inputs, &original,
                                         hk_cover_input_compare);
   bool rejected = !node;
   if (node) {
      struct hk_device_memory *mem =
         rb_node_data(struct hk_device_memory, node, cover_node);
      const uint64_t base = hk_device_memory_addr(mem);
      const uint64_t offset = range.addr - base;
      rejected = mem->cover_reject != NULL;
      if (!rejected) {
         miss = "bounds";
         uinterval_tree_foreach(struct hk_buffer, buf,
                                hk_va_bind_units(offset, offset + 1),
                                &mem->buffer_va_binds, va_bind_node) {
            if (original - base < buf->va_bind_lo ||
                offset >= buf->va_bind_hi ||
                range.range > buf->va_bind_hi - offset)
               continue;
            if (!(buf->vk.usage & usage)) {
               miss = "usage";
               continue;
            }
            *input = (struct hk_cover_input){mem, offset, range.range};
            if (defer_miss) {
               miss = NULL;
            } else if (sub_size && sub_lo <= range.range &&
                       sub_size <= range.range - sub_lo) {
               struct hk_cover_input sub = {
                  mem, offset + sub_lo, (uint32_t)sub_size,
               };
               miss = hk_cover_input_miss(sub);
            } else {
               miss = hk_cover_input_miss(*input);
            }
            break;
         }
      }
   }
   simple_mtx_unlock(&dev->image_va_binds_lock);
   if (unlikely(rejected && dev->frame_anatomy))
      hk_frame_anatomy_cover_miss(dev, original, usage);
   return miss;
}

static inline const char *
hk_cover_bind(struct hk_device *dev, struct hk_cover_input *input,
              struct hk_addr_range range, uint32_t usage, uint64_t original)
{
   return hk_cover_bind_ex(dev, input, range, usage, original, 0, 0, false);
}

/* A push layout need not survive recording. Keep the offset the shader
 * was compiled to read (+1, reserving zero for an unknown binding). */
static inline uint16_t
hk_cover_push_ubo(const struct hk_descriptor_set_layout *layout, unsigned binding)
{
   if (!(layout->vk.flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR) ||
       binding >= layout->binding_count)
      return 0;
   const struct hk_descriptor_set_binding_layout *b = &layout->binding[binding];
   if (b->type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || b->array_size != 1 ||
       b->flags || b->stride != sizeof(struct hk_buffer_address) ||
       b->offset >= UINT16_MAX)
      return 0;
   return b->offset + 1;
}

static inline const char *
hk_cover_bind_ubo(struct hk_device *dev, struct hk_cover_input *input,
                  const struct hk_descriptor_state *desc,
                  const struct hk_vs_position *position, unsigned ubo,
                  uint32_t first_instance)
{
   const struct hk_position_ubo p = position->ubos[ubo];
   if (first_instance && p.instance_stride &&
       (first_instance > UINT16_MAX || p.instance_stride == UINT32_MAX))
      return "first_instance";
   const uint64_t offset = p.offset + (uint64_t)first_instance * p.instance_stride;
   if (p.set >= HK_MAX_SETS)
      return "ubo_type";
   const uint32_t bit = BITFIELD_BIT(p.set);
   if ((desc->buffer_active | desc->uab_sets_mask) & bit)
      return "ubo_mutable";

   struct hk_buffer_address addr;
   uint64_t original;
   if (desc->push_active & bit) {
      const struct hk_push_descriptor_set *push = desc->push[p.set];
      if (!push || !p.push_ubo || push->size > sizeof(push->data))
         return "ubo_type";
      const uint32_t off = p.push_ubo - 1;
      if (off > push->size || sizeof(addr) > push->size - off)
         return "bounds";
      memcpy(&addr, push->data + off, sizeof(addr));
      original = addr.base_addr;
   } else {
      const struct hk_descriptor_set *set = desc->sets[p.set];
      if (!set || set->update_after_bind || !set->layout ||
          set->layout->has_update_after_bind ||
          p.binding >= set->layout->binding_count)
         return "ubo_type";
      const struct hk_descriptor_set_binding_layout *b =
         &set->layout->binding[p.binding];
      if (b->array_size != 1 || b->flags)
         return "ubo_type";
      if (b->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) {
         /* hk_bind_descriptor_sets already added the dynamic offset, on
          * both the full bind and the offset-only fast path. */
         const unsigned j = b->dynamic_buffer_index;
         const unsigned slot = desc->root.set_dynamic_buffer_start[p.set] + j;
         if (!(desc->dynbuf_valid_mask & bit) ||
             j >= set->layout->vk.dynamic_descriptor_count ||
             slot >= HK_MAX_DYNAMIC_BUFFERS || slot >= desc->dynamic_buffer_end)
            return "bounds";
         addr = desc->root.dynamic_buffers[slot];
         original = set->dynamic_buffers[j].base_addr;
         if (addr.base_addr < original || addr.base_addr - original > UINT32_MAX ||
             addr.size != set->dynamic_buffers[j].size)
            return "bounds";
      } else {
         if (b->type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || !set->mapped_ptr ||
             b->stride != sizeof(addr) || b->offset > set->size ||
             sizeof(addr) > set->size - b->offset)
            return "ubo_type";
         memcpy(&addr, (const uint8_t *)set->mapped_ptr + b->offset, sizeof(addr));
         original = addr.base_addr;
      }
   }
   uint32_t bytes = 0;
   u_foreach_bit64(i, position->program.loads[ubo]) {
      uint32_t offset = position->program.word[i];
      if (offset > UINT32_MAX - 4 || (offset & 3))
         return "bounds";
      bytes = MAX2(bytes, offset + 4);
   }
   if (addr.sparse_map_page || offset > addr.size ||
       addr.size - offset < bytes || ((addr.base_addr | offset) & 3))
      return "bounds";
   const char *miss =
      hk_cover_bind(dev, input, (struct hk_addr_range){addr.base_addr, addr.size},
                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, original);
   if (!miss) {
      input->offset += offset;
      input->size = bytes;
   }
   return miss;
}

/* Shader binaries contain the program, so check every index before using
 * it. In particular, a source may only refer to an earlier instruction. */
static inline bool
hk_cover_register(const struct hk_position_program *p, unsigned reg,
                  unsigned count, unsigned components)
{
   return reg < components || (reg >= 4 && reg < 4 + p->words) ||
          (reg >= HK_POS_FIRST_OP && reg < HK_POS_FIRST_OP + count);
}

static inline bool
hk_cover_program_valid(const struct hk_position_program *p, unsigned components)
{
   if (p->count > HK_POS_OPS || p->words > HK_POS_WORDS ||
       (p->loads[0] & p->loads[1]) ||
       ((p->loads[0] | p->loads[1]) >> p->words))
      return false;
   for (unsigned i = 0; i < p->count; ++i) {
      struct hk_position_instr op = p->ops[i];
      if (!hk_cover_register(p, op.a, i, components) ||
          !hk_cover_register(p, op.b, i, components) ||
          !hk_cover_register(p, op.c, i, components))
         return false;
   }
   for (unsigned i = 0; i < 4; ++i) {
      if (!hk_cover_register(p, p->output[i], p->count, components))
         return false;
   }
   return true;
}

static inline const char *
hk_cover_record(struct hk_cmd_buffer *cmd, struct hk_cover_draw *out,
                const struct hk_vs_position *p, struct agx_draw draw,
                enum hk_vs_cover_shape shape, enum hk_vs_cover_winding required)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const struct vk_vertex_input_state *vi = dyn->vi;
   if (agx_is_indirect(draw.b) || draw.b.count[1] != 1 ||
       draw.restart || p->components < 2 || p->components > 4 ||
       !hk_cover_program_valid(&p->program, p->components) ||
       draw.b.count[0] != (shape == HK_VS_COVER_TRI3 ? 3 :
                           shape == HK_VS_COVER_QUAD6_LIST ? 6 : 4) ||
       !vi || p->attrib >= 32 || !(vi->attributes_valid & BITFIELD_BIT(p->attrib)))
      return "vertex";

   struct vk_vertex_attribute_state a = vi->attributes[p->attrib];
   if (a.binding >= AGX_MAX_VBUFS || !(vi->bindings_valid & BITFIELD_BIT(a.binding)) ||
       vi->bindings[a.binding].input_rate != VK_VERTEX_INPUT_RATE_VERTEX)
      return "vertex";
   unsigned n, elem = 4;
   switch (a.format) {
   case VK_FORMAT_R32G32_SFLOAT: n = 2; break;
   case VK_FORMAT_R32G32B32_SFLOAT: n = 3; break;
   case VK_FORMAT_R32G32B32A32_SFLOAT: n = 4; break;
   case VK_FORMAT_R16G16_SFLOAT: n = 2; elem = 2; break;
   case VK_FORMAT_R16G16B16A16_SFLOAT:
   case VK_FORMAT_R16G16B16A16_SNORM: n = 4; elem = 2; break;
   default: return "attr_fmt";
   }
   uint32_t stride = dyn->vi_binding_strides[a.binding];
   struct hk_addr_range vb = gfx->vb[a.binding];
   if (((vb.addr | a.offset | stride) & (elem - 1)) ||
       a.offset > stride || stride - a.offset < elem * n || a.offset >= vb.range)
      return "vertex";

   struct hk_cover_draw d = {
      .shape = shape, .required = required, .stride = stride, .offset = a.offset,
      .format = a.format, .width = elem * n, .components = MIN2(n, p->components),
      .first_instance = draw.start_instance, .program = p->program,
      .negative_one_to_one = dyn->vp.depth_clip_negative_one_to_one,
      .depth_clip_disabled = !vk_rasterization_state_depth_clip_enable(&dyn->rs),
      .copy_count = util_dynarray_num_elements(&cmd->cover_copies, struct hk_cover_copy),
      .count = draw.b.count[0], .first = draw.start,
   };
   uint64_t v_sub_lo = 0, v_sub_sz = 0;
   if (!draw.indexed) {
      const uint64_t lo = (uint64_t)d.offset + (uint64_t)d.first * d.stride;
      const uint64_t span = (uint64_t)(d.count - 1) * d.stride + d.width;
      if (lo <= vb.range && span <= vb.range - lo && span <= INT32_MAX) {
         v_sub_lo = lo;
         v_sub_sz = span;
      }
   }
   const char *miss = hk_cover_bind_ex(dev, &d.vertex, vb,
                                       VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                       vb.addr, v_sub_lo, v_sub_sz,
                                       draw.indexed);
   if (miss)
      goto done;
   if (draw.indexed) {
      if (dyn->ia.primitive_restart_enable ||
          (draw.index_size != AGX_INDEX_SIZE_U16 &&
           draw.index_size != AGX_INDEX_SIZE_U32))
         return "vertex";
      d.index_size = agx_index_size_to_B(draw.index_size);
      d.bias = (int32_t)draw.index_bias;
      const uint64_t ib_lo = (uint64_t)d.first * d.index_size;
      const uint64_t ib_span = (uint64_t)d.count * d.index_size;
      if ((draw.index_buffer & (d.index_size - 1)) ||
          ib_lo > draw.index_buffer_range_B ||
          ib_span > draw.index_buffer_range_B - ib_lo)
         return "bounds";
      miss = hk_cover_bind_ex(dev, &d.index,
                              (struct hk_addr_range){draw.index_buffer,
                                                     draw.index_buffer_range_B},
                              VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                              draw.index_buffer, ib_lo, ib_span, false);
      if (miss)
         goto done;
   }
   for (unsigned j = 0; j < HK_POS_UBOS && !miss; ++j) {
      if (p->program.loads[j])
         miss = hk_cover_bind_ubo(dev, &d.ubos[j], &gfx->descriptors, p, j,
                                  draw.start_instance);
   }
done:
   /* Retain the failed input range only for copy diagnostics. */
   if (miss && !(dev->cover_notes && !strcmp(miss, "gpu_written(copy)")))
      return miss;
   *out = d;
   return miss;
}

static inline bool
hk_cover_float(float x)
{
   uint32_t bits = fui(x) & 0x7fffffff;
   return !bits || (bits >= fui(FLT_MIN) && bits <= fui(FLT_MAX));
}

/* If the smallest nonzero bit of any term is 2^k, every partial sum
 * with magnitude at most 2^(k+24) fits in binary32. Track that limit
 * alongside the sum of absolute values, including across cancellation.
 * This allows a model-space translation in pixels well outside clip space. */
struct hk_cover_sum {
   float magnitude, limit;
   /* Preserve both factors of a rounded product through zero terms. */
   float a, b;
   bool multiple;
};

static inline struct hk_cover_sum
hk_cover_term(float x)
{
   if (x == 0)
      return (struct hk_cover_sum){.limit = FLT_MAX};
   uint32_t bits = fui(fabsf(x));
   unsigned exp = (bits >> 23) + ffs((bits & 0x7fffff) | 0x800000);
   return (struct hk_cover_sum){
      .magnitude = fabsf(x), .limit = uif(MIN2(exp, 254) << 23),
   };
}

/* Only a terminal Z can vary without changing any of the perimeter,
 * shared-edge, W or winding tests. The other coordinates must still
 * have one proven value, including through shared subexpressions. */
static inline bool
hk_cover_depth_only(const struct hk_position_program *p, unsigned i)
{
   unsigned reg = HK_POS_FIRST_OP + i;
   if (p->output[2] != reg || p->output[0] == reg || p->output[1] == reg ||
       p->output[3] == reg)
      return false;
   for (unsigned j = i + 1; j < p->count; ++j) {
      const struct hk_position_instr op = p->ops[j];
      if (op.a == reg || op.b == reg || op.c == reg)
         return false;
   }
   return true;
}

/* A double holds the exact product of two floats. Keep the grid proof for
 * long sums. For just two nonzero terms we can instead check both possible
 * contractions explicitly. Never infer coverage from a tolerance. */
static inline const char *
hk_cover_transform(float dst[4], float *reg, const struct hk_cover_draw *d,
                   unsigned *instruction)
{
   const struct hk_position_program *p = &d->program;
   float z_min = 0, z_max = 0;
   struct hk_cover_sum sums[HK_POS_FIRST_OP + HK_POS_OPS];
   for (unsigned i = 0; i < p->count; ++i) {
      *instruction = i;
      const struct hk_position_instr op = p->ops[i];
      const float a = reg[op.a], b = reg[op.b], c = reg[op.c];
      double value;
      struct hk_cover_sum sum = {0};
      switch (op.op) {
      case HK_POS_NEG:
         value = -a;
         if (op.a >= HK_POS_FIRST_OP) {
            sum = sums[op.a];
            sum.a = -sum.a;
         }
         break;
      case HK_POS_ABS:
         value = fabsf(a);
         /* A rounded product can still fuse as |a| * |b| + c. */
         if (op.a >= HK_POS_FIRST_OP && sums[op.a].a) {
            sum = sums[op.a];
            sum.a = fabsf(sum.a);
            sum.b = fabsf(sum.b);
         }
         break;
      case HK_POS_SAT: value = CLAMP(a, 0.0f, 1.0f); break;
      case HK_POS_MIN: value = MIN2(a, b); break;
      case HK_POS_MAX: value = MAX2(a, b); break;
      case HK_POS_DIV:
      case HK_POS_RCP: {
         float divisor = op.op == HK_POS_DIV ? b : a;
         if (divisor == 0 || (fui(divisor) & 0x7fffff) || fabsf(divisor) > 0x1p126f)
            return "divisor";
         value = (op.op == HK_POS_DIV ? (double)a : 1.0) / divisor;
         break;
      }
      case HK_POS_MUL:
      case HK_POS_FMA:
      case HK_POS_ADD:
      case HK_POS_SUB: {
         const bool mul = op.op == HK_POS_MUL || op.op == HK_POS_FMA;
         const double product = mul ? (double)a * b : a;
         if (fabs(product) > FLT_MAX || (product && fabs(product) < FLT_MIN))
            return "product_range";
         float x = product;
         struct hk_cover_sum left = mul || op.a < HK_POS_FIRST_OP
                                      ? hk_cover_term(x) : sums[op.a];
         if (product != x) {
            if (fegetround() != FE_TONEAREST)
               return "rounding_mode";
            left.a = a;
            left.b = b;
         }
         if (op.op == HK_POS_MUL) {
            sum = left;
            value = x;
            break;
         }
         const float y = mul ? c : op.op == HK_POS_SUB ? -b : b;
         const unsigned r = mul ? op.c : op.b;
         struct hk_cover_sum right = r < HK_POS_FIRST_OP ? hk_cover_term(y) : sums[r];
         if (op.op == HK_POS_SUB)
            right.a = -right.a;
         value = (double)x + y;
         if (left.magnitude == 0 || right.magnitude == 0) {
            sum = left.magnitude == 0 ? right : left;
            break;
         }
         sum.multiple = true;
         if (left.a || right.a) {
            /* Three or more terms could be reassociated. */
            if (left.multiple || right.multiple || fabs(value) > FLT_MAX)
               return "rounded_chain";
            const float rounded = value;
            /* Even when a*b is exact, c can itself be a rounded
             * product. Either product could fuse with the other term. */
            const float l = left.a ? fmaf(left.a, left.b, y) : rounded;
            const float r = right.a ? fmaf(right.a, right.b, x) : rounded;
            if (l != rounded || r != rounded) {
               if (!hk_cover_depth_only(p, i) || !hk_cover_float(l) ||
                   !hk_cover_float(r))
                  return "contraction";
               z_min = MIN3(rounded, l, r);
               z_max = MAX3(rounded, l, r);
            }
            value = rounded;
            sum.magnitude = FLT_MAX;
            sum.limit = FLT_MIN; /* Reject another nonzero addend. */
            break;
         }
         sum.limit = MIN2(left.limit, right.limit);
         double magnitude = (double)left.magnitude + right.magnitude;
         if (sum.limit < FLT_MIN * 0x1p24f || magnitude > sum.limit)
            return "sum_grid";
         sum.magnitude = magnitude;
         break;
      }
      default: return "opcode";
      }
      if (fabs(value) > FLT_MAX || (double)(float)value != value ||
          !hk_cover_float((float)value))
         return "result_range";
      reg[HK_POS_FIRST_OP + i] = value;
      sums[HK_POS_FIRST_OP + i] = sum.limit ? sum : hk_cover_term(value);
   }
   for (unsigned i = 0; i < 4; ++i)
      dst[i] = reg[p->output[i]];
   if (!(dst[3] > 0))
      return "w<=0";
   /* Pass the offending endpoint through to the usual Z clip test
    * and its diagnostic. Zero is inside both clip conventions. */
   if (!d->depth_clip_disabled) {
      if (z_min < (d->negative_one_to_one ? -dst[3] : 0))
         dst[2] = z_min;
      else if (z_max > dst[3])
         dst[2] = z_max;
   }
   return NULL;
}

static inline const char *
hk_cover_evaluate_ordered(const struct hk_cover_draw *d, struct hk_cover_order order)
{
   order.copy_count = d->copy_count;
   const char *miss = NULL;
   uint32_t vb_size = 0, ib_size = 0;
   struct hk_cover_shadow *vb_shadow = NULL, *ib_shadow = NULL;
   const uint8_t *vb = NULL, *ib = NULL;

   if (d->count != (d->shape == HK_VS_COVER_TRI3 ? 3 :
                    d->shape == HK_VS_COVER_QUAD6_LIST ? 6 : 4)) {
      miss = "bounds";
      goto out;
   }

   int64_t indices[6];
   if (d->index_size) {
      if (!d->index.mem) {
         miss = "unmapped";
         goto out;
      }
      const uint64_t ib_lo = (uint64_t)d->first * d->index_size;
      const uint64_t ib_span = (uint64_t)d->count * d->index_size;
      if (ib_lo > d->index.size || ib_span > d->index.size - ib_lo) {
         miss = "bounds";
         goto out;
      }
      struct hk_cover_input ib_in = {
         d->index.mem, d->index.offset + ib_lo, (uint32_t)ib_span,
      };
      miss = hk_cover_input_miss(ib_in);
      if (miss)
         goto out;
      ib = hk_cover_map(ib_in, &ib_size, order, &ib_shadow);
      if (!ib) {
         miss = d->index.mem->cover_private ? "no_static_copy" : "unmapped";
         goto out;
      }
      if (ib_size < ib_span) {
         miss = "bounds";
         goto out;
      }
      for (unsigned i = 0; i < d->count; ++i) {
         uint32_t raw = 0;
         memcpy(&raw, ib + (size_t)i * d->index_size, d->index_size);
         indices[i] = (int64_t)raw + d->bias;
      }
   } else {
      for (unsigned i = 0; i < d->count; ++i)
         indices[i] = (int64_t)d->first + i;
   }

   /* Narrow the vertex lookup to the exact byte span read by this draw so a
    * small shadow copied into a sub-allocated slice of a shared vertex buffer
    * (firstVertex > 0, attrib offset > 0, or non-zero index/vertexOffset)
    * resolves cleanly without underflowing input.offset - s->offset. */
   uint64_t v_min = UINT64_MAX, v_max = 0;
   uint64_t v_off[6];
   for (unsigned i = 0; i < d->count; ++i) {
      if (indices[i] < 0 || indices[i] > INT32_MAX) {
         miss = "bounds";
         goto out;
      }
      const uint64_t off = (uint64_t)d->offset + (uint64_t)indices[i] * d->stride;
      if (off > d->vertex.size || d->width > d->vertex.size - off) {
         miss = "bounds";
         goto out;
      }
      v_off[i] = off;
      v_min = MIN2(v_min, off);
      v_max = MAX2(v_max, off + d->width);
   }
   struct hk_cover_input vb_in = d->vertex;
   uint64_t vb_base_off = 0;
   if (v_min < v_max && v_max - v_min <= INT32_MAX) {
      vb_in = (struct hk_cover_input){
         d->vertex.mem, d->vertex.offset + v_min, (uint32_t)(v_max - v_min),
      };
      vb_base_off = v_min;
   }
   miss = hk_cover_input_miss(vb_in);
   if (miss)
      goto out;
   vb = hk_cover_map(vb_in, &vb_size, order, &vb_shadow);
   if (!vb) {
      miss = d->vertex.mem->cover_private ? "no_static_copy" : "unmapped";
      goto out;
   }

   /* Fetch each referenced word once, even across shared subexpressions. */
   const struct hk_position_program *p = &d->program;
   float reg[HK_POS_FIRST_OP + HK_POS_OPS];
   for (unsigned j = 0; j < HK_POS_UBOS; ++j) {
      if (!p->loads[j])
         continue;
      struct hk_cover_input input = d->ubos[j];
      miss = hk_cover_input_miss(input);
      if (miss)
         goto out;
      uint32_t size;
      struct hk_cover_shadow *ub_shadow = NULL;
      const uint8_t *ub = hk_cover_map(input, &size, order, &ub_shadow);
      if (!ub) {
         if (ub_shadow)
            hk_cover_shadow_unref(ub_shadow);
         miss = input.mem->cover_private ? "no_static_copy" : "unmapped";
         goto out;
      }
      if (size < input.size) {
         if (ub_shadow)
            hk_cover_shadow_unref(ub_shadow);
         miss = "bounds";
         goto out;
      }
      u_foreach_bit64(i, p->loads[j])
         memcpy(&reg[4 + i], ub + p->word[i], 4);
      if (ub_shadow)
         hk_cover_shadow_unref(ub_shadow);
   }
   for (unsigned i = 0; i < p->words; ++i) {
      if (!((p->loads[0] | p->loads[1]) & BITFIELD64_BIT(i)))
         reg[4 + i] = uif(p->word[i]);
      if (!hk_cover_float(reg[4 + i])) {
         if (order.detail) {
            int slot = p->loads[0] & BITFIELD64_BIT(i) ? 0 :
                       p->loads[1] & BITFIELD64_BIT(i) ? 1 : -1;
            snprintf(order.detail->text, sizeof(order.detail->text),
                     "non_finite_or_denorm word=%u ubo=%d off=%" PRIu64 " bits=%08x",
                     i, slot, slot < 0 ? 0 : d->ubos[slot].offset + p->word[i],
                     fui(reg[4 + i]));
         }
         miss = "transform";
         goto out;
      }
   }

   float pos[6][4];
   for (unsigned i = 0; i < d->count; ++i) {
      const uint64_t off = v_off[i] - vb_base_off;
      if (off > vb_size || d->width > vb_size - off) {
         miss = "bounds";
         goto out;
      }

      /* Vulkan fills absent Z/W with 0/1, including vec4 shader inputs
       * backed by two-component formats. Only admit exact SNORM endpoints. */
      reg[2] = 0;
      reg[3] = 1;
      if (d->format == VK_FORMAT_R16G16_SFLOAT ||
          d->format == VK_FORMAT_R16G16B16A16_SFLOAT ||
          d->format == VK_FORMAT_R16G16B16A16_SNORM) {
         for (unsigned j = 0; j < d->components; ++j) {
            uint16_t bits;
            memcpy(&bits, vb + off + 2 * j, 2);
            if (d->format == VK_FORMAT_R16G16B16A16_SNORM) {
               int16_t v = bits;
               if (v && v > -32767 && v < 32767) {
                  miss = "attr_snorm";
                  goto out;
               }
               reg[j] = v < 0 ? -1 : v > 0;
            } else {
               if ((bits & 0x7fff) && (bits & 0x7fff) < 0x400) {
                  miss = "attr_denorm";
                  goto out;
               }
               reg[j] = _mesa_half_to_float(bits);
            }
         }
      } else {
         memcpy(reg, vb + off, 4 * d->components);
      }
      for (unsigned j = 0; j < d->components; ++j) {
         if (!hk_cover_float(reg[j])) {
            if (order.detail)
               snprintf(order.detail->text, sizeof(order.detail->text),
                        "non_finite_or_denorm v=%u channel=%u bits=%08x",
                        i, j, fui(reg[j]));
            miss = "transform";
            goto out;
         }
      }
      unsigned instruction = 0;
      miss = hk_cover_transform(pos[i], reg, d, &instruction);
      if (miss) {
         if (order.detail) {
            if (!strcmp(miss, "w<=0")) {
               snprintf(order.detail->text, sizeof(order.detail->text),
                        "%s v=%u xyzw=[%.9g,%.9g,%.9g,%.9g]", miss, i,
                        pos[i][0], pos[i][1], pos[i][2], pos[i][3]);
            } else {
               struct hk_position_instr op = p->ops[instruction];
               snprintf(order.detail->text, sizeof(order.detail->text),
                        "%s v=%u op=%u:%u a=%.9g b=%.9g c=%.9g", miss, i,
                        instruction, op.op, reg[op.a], reg[op.b], reg[op.c]);
            }
         }
         miss = "transform";
         goto out;
      }
      /* Only XYW enters the perimeter test. Normalize the accepted depth
       * interval to the standard clip convention for that helper. */
      if (d->depth_clip_disabled ||
          (d->negative_one_to_one && pos[i][2] >= -pos[i][3] && pos[i][2] < 0))
         pos[i][2] = 0;
   }

   enum hk_vs_cover_winding winding;
   const bool covered =
      d->has_clip_rect
         ? hk_vs_buffer_coverage_rect(pos, d->shape, d->clip_rect, &winding)
         : hk_vs_buffer_coverage(pos, d->shape, &winding);
   if (!covered) {
      if (order.detail) {
         float x0 = FLT_MAX, x1 = -FLT_MAX, y0 = FLT_MAX, y1 = -FLT_MAX;
         for (unsigned i = 0; i < d->count; ++i) {
            float w = pos[i][3], z = pos[i][2];
            if (z < 0 || z > w) {
               snprintf(order.detail->text, sizeof(order.detail->text),
                        "z_clip v=%u z=%.9g w=%.9g", i, z, w);
               miss = "coverage";
               goto out;
            }
            float x = pos[i][0] / w, y = pos[i][1] / w;
            x0 = MIN2(x0, x);
            x1 = MAX2(x1, x);
            y0 = MIN2(y0, y);
            y1 = MAX2(y1, y);
         }
         snprintf(order.detail->text, sizeof(order.detail->text),
                  "ndc_bbox=[%.9g,%.9g,%.9g,%.9g] w0=%.9g", x0, x1, y0, y1, pos[0][3]);
      }
      miss = "coverage";
      goto out;
   }
   miss = d->required && d->required != winding ? "winding" : NULL;

out:
   if (ib_shadow)
      hk_cover_shadow_unref(ib_shadow);
   if (vb_shadow)
      hk_cover_shadow_unref(vb_shadow);
   return miss;
}

static inline const char *
hk_cover_evaluate(const struct hk_cover_draw *d)
{
   return hk_cover_evaluate_ordered(d, (struct hk_cover_order){0});
}

static inline bool
hk_cover_cs_pending(const struct hk_cs *cs)
{
   return cs->cover_draw.bg.usc != 0 || cs->cover_draw.depth;
}

static inline bool
hk_cover_cs_applies_ordered(const struct hk_cs *cs, bool inputs_ready,
                            struct hk_cover_order order, const char **miss)
{
   const struct hk_cover_draw *d = &cs->cover_draw;
   if (!hk_cover_cs_pending(cs))
      return false;

   *miss = !inputs_ready ? "dependency"
           : cs->m5_continued_pass ? "continued"
                                   : hk_cover_evaluate_ordered(d, order);
   return !*miss;
}

static inline bool
hk_cover_cs_applies(const struct hk_cs *cs, bool inputs_ready,
                    const char **miss)
{
   return hk_cover_cs_applies_ordered(cs, inputs_ready,
                                      (struct hk_cover_order){0}, miss);
}

static inline const struct hk_bg_eot *
hk_cover_background_ordered(const struct hk_cs *cs, bool inputs_ready,
                            struct hk_cover_order order, const char **miss)
{
   if (unlikely(cs->cover_draw.bg.usc) &&
       hk_cover_cs_applies_ordered(cs, inputs_ready, order, miss))
      return &cs->cover_draw.bg;
   return &cs->cr.bg.main;
}

static inline const struct hk_bg_eot *
hk_cover_background(const struct hk_cs *cs, bool inputs_ready, const char **miss)
{
   return hk_cover_background_ordered(cs, inputs_ready, (struct hk_cover_order){0}, miss);
}
