/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Runtime cache, deferred draw admission, and M5 CDM dispatch for HK_FS2CS.
 */

#include "hk_fs2cs.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_chip.h"
#include "hk_agx3b_compression.h"
#include "hk_agx3b_decompress.h"
#include "hk_agx3b_meta_copy_core.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "hk_sync.h"
#include "util/format/u_format.h"
#include "util/os_misc.h"
#include "util/u_debug.h"
#include "util/u_math.h"
#include "vk_format.h"

static int hk_fs2cs_stats_env_cache = -1;
static int hk_fs2cs_stats_file_init = 0;
static const char *hk_fs2cs_stats_file_cache = NULL;
static uint64_t hk_fs2cs_stats_ticks = 0;

static const char *
hk_fs2cs_stats_file(void)
{
   if (unlikely(!p_atomic_read_relaxed(&hk_fs2cs_stats_file_init))) {
      const char *path = getenv("HK_FS2CS_STATS_FILE");
      hk_fs2cs_stats_file_cache = (path && path[0]) ? path : NULL;
      p_atomic_set(&hk_fs2cs_stats_file_init, 1);
   }
   return hk_fs2cs_stats_file_cache;
}

static void
hk_fs2cs_dump_stats(const struct hk_fs2cs_stats *st, const char *tag)
{
   static const char *const names[HK_FS2CS_REFUSE_COUNT] = {
      [HK_FS2CS_REFUSE_DISABLED] = "disabled",
      [HK_FS2CS_REFUSE_NOT_FIRST_DRAW] = "not_first_draw",
      [HK_FS2CS_REFUSE_PASS_SHAPE] = "pass_shape",
      [HK_FS2CS_REFUSE_RT_COUNT] = "rt_count",
      [HK_FS2CS_REFUSE_DEPTH_STENCIL] = "depth_stencil",
      [HK_FS2CS_REFUSE_ATTACHMENT] = "attachment",
      [HK_FS2CS_REFUSE_DRAW_SHAPE] = "draw_shape",
      [HK_FS2CS_REFUSE_MAX_PIXELS] = "max_pixels",
      [HK_FS2CS_REFUSE_DYNAMIC_STATE] = "dynamic_state",
      [HK_FS2CS_REFUSE_BLEND] = "blend",
      [HK_FS2CS_REFUSE_WRITEMASK] = "writemask",
      [HK_FS2CS_REFUSE_SHADERS] = "shaders",
      [HK_FS2CS_REFUSE_VBO] = "vbo",
      [HK_FS2CS_REFUSE_PBE] = "pbe",
      [HK_FS2CS_REFUSE_COMPILE] = "compile",
      [HK_FS2CS_REFUSE_TXD] = "txd",
      [HK_FS2CS_REFUSE_DISPATCH] = "dispatch",
      [HK_FS2CS_REFUSE_FLUSHED_MIDPASS] = "flushed_midpass",
      [HK_FS2CS_REFUSE_MERGED] = "merged",
   };
   const char *path = hk_fs2cs_stats_file();
   FILE *fp = NULL;
   if (path)
      fp = fopen(path, "a");
   FILE *out = fp ? fp : stderr;
   fprintf(out,
           "[HK_FS2CS%s] hits=%" PRIu64 " coalesced=%" PRIu64
           " compiled=%" PRIu64 " cache_hits=%" PRIu64,
           tag, st->hits, st->coalesced, st->compiled, st->cache_hits);
   for (unsigned i = 0; i < HK_FS2CS_REFUSE_COUNT; ++i) {
      if (st->refusals[i])
         fprintf(out, " %s=%" PRIu64, names[i], st->refusals[i]);
   }
   fprintf(out, "\n");
   fflush(out);
   if (fp)
      fclose(fp);
}

static inline void
fs2cs_maybe_periodic_dump(struct hk_device *dev)
{
   if (unlikely(hk_fs2cs_stats_enabled()) && hk_fs2cs_stats_file()) {
      uint64_t t = p_atomic_inc_return(&hk_fs2cs_stats_ticks);
      if ((t & 16383u) == 0)
         hk_fs2cs_dump_stats(&dev->fs2cs.stats, " periodic");
   }
}

bool
hk_fs2cs_stats_enabled(void)
{
   int v = p_atomic_read_relaxed(&hk_fs2cs_stats_env_cache);
   if (unlikely(v < 0)) {
      v = debug_get_bool_option("HK_FS2CS_STATS", false) ? 1 : 0;
      p_atomic_set(&hk_fs2cs_stats_env_cache, v);
   }
   return v != 0;
}

/* HK_FS2CS_TINY_QUADS=1 dispatches the draws that
 * hk_fs2cs_tiny_blend_quad_prefers_render() keeps in renders, to compare both
 * with one build and to test the dispatches on small targets. */
static bool
fs2cs_dispatches_tiny_quads(void)
{
   static int cache = -1;
   int v = p_atomic_read_relaxed(&cache);
   if (unlikely(v < 0)) {
      v = debug_get_bool_option("HK_FS2CS_TINY_QUADS", false) ? 1 : 0;
      p_atomic_set(&cache, v);
   }
   return v != 0;
}
static inline void
fs2cs_stat_refuse(struct hk_device *dev, enum hk_fs2cs_refusal r)
{
   if (unlikely(hk_fs2cs_stats_enabled())) {
      p_atomic_inc(&dev->fs2cs.stats.refusals[r]);
      /* A program with refusals only has to show them too, before it ends. */
      fs2cs_maybe_periodic_dump(dev);
   }
}

struct hk_fs2cs_entry {
   struct hk_fs2cs_key key;
   struct hk_shader *cs;
   struct hk_fs2cs_entry *evict_next;
   bool failed;
   bool uses_txd;
};

static uint32_t
fs2cs_key_hash(const void *key)
{
   return _mesa_hash_data(key, sizeof(struct hk_fs2cs_key));
}

static bool
fs2cs_key_equal(const void *a, const void *b)
{
   return memcmp(a, b, sizeof(struct hk_fs2cs_key)) == 0;
}

static void *
fs2cs_ht_lookup(void *ctx, uint32_t hash, const void *key)
{
   struct hash_entry *he = _mesa_hash_table_search_pre_hashed(ctx, hash, key);
   return he ? he->data : NULL;
}

void
hk_fs2cs_cache_init(struct hk_device *dev)
{
   dev->fs2cs.ht = NULL;
   p_atomic_set(&dev->fs2cs.next_shader_id, 0);
   memset(&dev->fs2cs.stats, 0, sizeof(dev->fs2cs.stats));
   if (!agx_inflight_cache_sync_init(&dev->fs2cs.sync))
      return;
   dev->fs2cs.ht = _mesa_hash_table_create(NULL, fs2cs_key_hash, fs2cs_key_equal);
}

void
hk_fs2cs_cache_finish(struct hk_device *dev)
{
   if (hk_fs2cs_stats_enabled())
      hk_fs2cs_dump_stats(&dev->fs2cs.stats, "");

   if (dev->fs2cs.sync.initialized) {
      agx_inflight_cache_wrlock(&dev->fs2cs.sync);
      struct hash_table *ht = dev->fs2cs.ht;
      dev->fs2cs.ht = NULL;
      agx_inflight_cache_wrunlock(&dev->fs2cs.sync);

      if (ht) {
         hash_table_foreach(ht, he) {
            struct hk_fs2cs_entry *e = he->data;
            if (e->cs)
               hk_fs2cs_destroy_shader(dev, e->cs);
            free(e);
         }
         _mesa_hash_table_destroy(ht, NULL);
      }
      agx_inflight_cache_sync_fini(&dev->fs2cs.sync);
   } else if (dev->fs2cs.ht) {
      _mesa_hash_table_destroy(dev->fs2cs.ht, NULL);
      dev->fs2cs.ht = NULL;
   }
}

void
hk_fs2cs_cache_evict_shader(struct hk_device *dev, uint64_t shader_id)
{
   if (!shader_id || !dev->fs2cs.ht || !dev->fs2cs.sync.initialized)
      return;

   /* Unlink matching entries under the writer lock, then destroy their GPU BOs
    * completely unlocked so hot readers never stall on shader teardown. */
   struct hk_fs2cs_entry *evicted = NULL;
   agx_inflight_cache_wrlock(&dev->fs2cs.sync);
   if (dev->fs2cs.ht) {
      hash_table_foreach(dev->fs2cs.ht, he) {
         struct hk_fs2cs_entry *e = he->data;
         if (e->key.vs_id == shader_id || e->key.fs_id == shader_id) {
            _mesa_hash_table_remove(dev->fs2cs.ht, he);
            e->evict_next = evicted;
            evicted = e;
         }
      }
   }
   agx_inflight_cache_wrunlock(&dev->fs2cs.sync);

   while (evicted) {
      struct hk_fs2cs_entry *next = evicted->evict_next;
      if (evicted->cs)
         hk_fs2cs_destroy_shader(dev, evicted->cs);
      free(evicted);
      evicted = next;
   }
}

struct hk_shader *
hk_fs2cs_get_or_compile(struct hk_device *dev, const struct hk_shader *vs,
                        const struct hk_shader *fs,
                        const struct hk_fs2cs_key *key, bool *uses_txd_out)
{
   if (uses_txd_out)
      *uses_txd_out = false;
   if (!dev->fs2cs.ht || !dev->fs2cs.sync.initialized)
      return NULL;

   const uint32_t hash = fs2cs_key_hash(key);
   struct agx_inflight_claim claim = {0};
   struct hk_fs2cs_entry *hit = agx_inflight_cache_lookup_or_claim(
      &dev->fs2cs.sync, hash, key, fs2cs_key_equal, fs2cs_ht_lookup,
      dev->fs2cs.ht, &claim);
   if (hit) {
      struct hk_shader *cs = hit->failed ? NULL : hit->cs;
      if (uses_txd_out)
         *uses_txd_out = hit->uses_txd;
      if (cs && unlikely(hk_fs2cs_stats_enabled()))
         p_atomic_inc(&dev->fs2cs.stats.cache_hits);
      return cs;
   }

   /* Fast warm-disk path: look up directly by canonicalized (vs_nir, fs_nir,
    * key) BEFORE deserializing VS/FS NIR or running hk_nir_build_fs2cs(). */
   cache_key pre_disk_key;
   bool pre_cacheable = false;
   bool uses_txd = false;
   struct hk_shader *compiled = hk_fs2cs_prefusion_disk_load(
      dev, vs, fs, key, &uses_txd, pre_disk_key, &pre_cacheable);

   if (!compiled) {
      /* Deserialize VS and FS NIR, fuse, and compile completely unlocked. */
      nir_shader *vs_nir = hk_deserialize_nested_nir(
         NULL, vs->fs2cs_nir, vs->fs2cs_nir_size, MESA_SHADER_VERTEX);
      nir_shader *fs_nir = hk_deserialize_nested_nir(
         NULL, fs->fs2cs_nir, fs->fs2cs_nir_size, MESA_SHADER_FRAGMENT);

      if (vs_nir && fs_nir) {
         STATIC_ASSERT(AGX_ROBUSTNESS_D3D <= 3);
         struct agx_robustness vbo_rs = {
            .soft_fault = agx_has_soft_fault(&dev->dev),
            .level = (enum agx_robustness_level)key->vbo_robustness,
         };
         nir_shader *cs_nir =
            hk_nir_build_fs2cs(vs_nir, fs_nir, key, vbo_rs, &uses_txd);
         if (cs_nir) {
            compiled =
               hk_fs2cs_compile_shader_direct(dev, cs_nir, key->pbe_set + 1);
         }
      }
      ralloc_free(vs_nir);
      ralloc_free(fs_nir);

      if (compiled && pre_cacheable)
         hk_fs2cs_prefusion_disk_store(dev, compiled, uses_txd, pre_disk_key);
   }

   struct hk_fs2cs_entry *entry = calloc(1, sizeof(*entry));
   if (!entry) {
      if (compiled)
         hk_fs2cs_destroy_shader(dev, compiled);
      agx_inflight_cache_release_claim(&dev->fs2cs.sync, &claim);
      return NULL;
   }
   entry->key = *key;
   entry->cs = compiled;
   entry->failed = compiled == NULL;
   entry->uses_txd = uses_txd;

   struct hk_shader *result = compiled;
   bool inserted = false;
   agx_inflight_cache_wrlock(&dev->fs2cs.sync);
   struct hash_entry *he =
      _mesa_hash_table_search_pre_hashed(dev->fs2cs.ht, hash, key);
   if (he) {
      /* Defensive race fallback: preserve the already-published entry. */
      struct hk_fs2cs_entry *existing = he->data;
      result = existing->failed ? NULL : existing->cs;
      uses_txd = existing->uses_txd;
      agx_inflight_cache_wrunlock(&dev->fs2cs.sync);
      if (compiled)
         hk_fs2cs_destroy_shader(dev, compiled);
      free(entry);
   } else if (_mesa_hash_table_insert_pre_hashed(dev->fs2cs.ht, hash,
                                                 &entry->key, entry)) {
      inserted = true;
      agx_inflight_cache_wrunlock(&dev->fs2cs.sync);
   } else {
      agx_inflight_cache_wrunlock(&dev->fs2cs.sync);
      if (compiled)
         hk_fs2cs_destroy_shader(dev, compiled);
      free(entry);
      result = NULL;
      uses_txd = false;
   }

   agx_inflight_cache_release_claim(&dev->fs2cs.sync, &claim);

   if (uses_txd_out)
      *uses_txd_out = uses_txd;
   if (inserted && result && unlikely(hk_fs2cs_stats_enabled()))
      p_atomic_inc(&dev->fs2cs.stats.compiled);

   return result;
}

static inline enum hk_fs2cs_rt_clamp
format_clamp_mode(enum pipe_format fmt)
{
   if (util_format_is_unorm(fmt) || util_format_is_srgb(fmt))
      return HK_FS2CS_CLAMP_UNORM;
   if (util_format_is_snorm(fmt))
      return HK_FS2CS_CLAMP_SNORM;
   return HK_FS2CS_CLAMP_NONE;
}

static inline enum hk_fs2cs_float_rtz
format_float_rtz_mode(enum pipe_format fmt, bool d3d_clamp_float_rt)
{
   if (!d3d_clamp_float_rt)
      return HK_FS2CS_FLOAT_RTZ_NONE;
   switch (fmt) {
   case PIPE_FORMAT_R16_FLOAT:
   case PIPE_FORMAT_R16G16_FLOAT:
   case PIPE_FORMAT_R16G16B16_FLOAT:
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
   case PIPE_FORMAT_R16G16B16X16_FLOAT:
      return HK_FS2CS_FLOAT_RTZ_F16;
   case PIPE_FORMAT_R11G11B10_FLOAT:
      return HK_FS2CS_FLOAT_RTZ_R11G11B10F;
   default:
      return HK_FS2CS_FLOAT_RTZ_NONE;
   }
}

static inline bool
fs2cs_blend_state_ok(const struct vk_color_blend_attachment_state *cb,
                     enum pipe_format rt_fmt)
{
   if (!cb->blend_enable)
      return true;
   if (util_format_is_pure_integer(rt_fmt))
      return false;
   if (cb->color_blend_op > VK_BLEND_OP_MAX ||
       cb->alpha_blend_op > VK_BLEND_OP_MAX)
      return false;
   if (cb->src_color_blend_factor > VK_BLEND_FACTOR_SRC_ALPHA_SATURATE ||
       cb->dst_color_blend_factor > VK_BLEND_FACTOR_SRC_ALPHA_SATURATE ||
       cb->src_alpha_blend_factor > VK_BLEND_FACTOR_SRC_ALPHA_SATURATE ||
       cb->dst_alpha_blend_factor > VK_BLEND_FACTOR_SRC_ALPHA_SATURATE)
      return false;
   return true;
}

static inline uint8_t
format_channel_mask(enum pipe_format fmt)
{
   const struct util_format_description *desc = util_format_description(fmt);
   uint8_t mask = 0;
   for (unsigned c = 0; c < 4; ++c) {
      if (desc->swizzle[c] <= PIPE_SWIZZLE_W)
         mask |= BITFIELD_BIT(c);
   }
   return mask;
}

bool
hk_fs2cs_attachment_layout_ok(VkImageLayout layout,
                              VkImageUsageFlags image_usage,
                              bool att_feedback_loop,
                              VkImageAspectFlags feedback_loops)
{
   if (layout == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT)
      return false;
   if (layout == VK_IMAGE_LAYOUT_GENERAL &&
       (feedback_loops & VK_IMAGE_ASPECT_COLOR_BIT) &&
       (att_feedback_loop ||
        (image_usage & VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT)))
      return false;
   return true;
}

void
hk_fs2cs_normalize_clear_color(enum pipe_format fmt, const uint32_t in[4],
                               uint32_t out[4])
{
   const struct util_format_description *desc = util_format_description(fmt);
   const bool pure_int = util_format_is_pure_integer(fmt);
   const uint32_t one = pure_int ? 1u : fui(1.0f);
   const bool unorm_or_srgb =
      util_format_is_unorm(fmt) || util_format_is_srgb(fmt);
   const bool snorm = util_format_is_snorm(fmt);
   const bool ufloat =
      fmt == PIPE_FORMAT_R11G11B10_FLOAT || fmt == PIPE_FORMAT_R9G9B9E5_FLOAT;

   for (unsigned c = 0; c < 4; ++c) {
      if (desc->swizzle[c] == PIPE_SWIZZLE_0) {
         out[c] = 0u;
      } else if (desc->swizzle[c] == PIPE_SWIZZLE_1) {
         out[c] = one;
      } else if (pure_int) {
         out[c] = in[c];
      } else {
         float f = uif(in[c]);
         if (unorm_or_srgb) {
            f = isnan(f) ? 0.0f : CLAMP(f, 0.0f, 1.0f);
         } else if (snorm) {
            f = isnan(f) ? 0.0f : CLAMP(f, -1.0f, 1.0f);
         } else if (ufloat) {
            if (isnan(f) || f < 0.0f)
               f = 0.0f;
         }
         out[c] = fui(f);
      }
   }
}

struct hk_fs2cs_desc_snap {
   struct hk_root_descriptor_table root;
   uint8_t dynamic_buffer_end;
   uint32_t set_sizes[HK_MAX_SETS];
   struct hk_descriptor_set *sets[HK_MAX_SETS];
   uint32_t set_update_seq[HK_MAX_SETS];
   uint16_t bound_sets_mask;
   uint16_t uab_sets_mask;
   uint16_t dynbuf_valid_mask;
   uint16_t minmax_sets_mask;
   uint16_t border_sets_mask;
   uint16_t deferred_rgba4_sets_mask;
   uint16_t embedded_samplers_mask;
   uint32_t push_active;
   uint32_t buffer_active;
};

struct hk_fs2cs_draw_snap {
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

   /* Lazily captured on the first state mutation after this draw (or when a
    * subsequent draw is deferred). When !state_captured, live cmd->state.gfx
    * holds this draw's shaders, descriptors, VBs, and index buffer. */
   bool state_captured;
   struct hk_api_shader *vs_api;
   struct hk_api_shader *fs_api;
   struct hk_fs2cs_desc_snap desc;
   struct hk_addr_range vb[AGX_MAX_VBUFS];
   uint32_t bound_vb_mask;
   struct hk_index_buffer_state index;
};

struct hk_fs2cs_multidraw {
   struct hk_fs2cs_draw_snap draws[HK_FS2CS_MAX_DRAWS];
};

static void
fs2cs_save_desc_snap(const struct hk_descriptor_state *d,
                     struct hk_fs2cs_desc_snap *s)
{
   s->root = d->root;
   s->dynamic_buffer_end = d->dynamic_buffer_end;
   memcpy(s->set_sizes, d->set_sizes, sizeof(s->set_sizes));
   memcpy(s->sets, d->sets, sizeof(s->sets));
   memcpy(s->set_update_seq, d->set_update_seq, sizeof(s->set_update_seq));
   s->bound_sets_mask = d->bound_sets_mask;
   s->uab_sets_mask = d->uab_sets_mask;
   s->dynbuf_valid_mask = d->dynbuf_valid_mask;
   s->minmax_sets_mask = d->minmax_sets_mask;
   s->border_sets_mask = d->border_sets_mask;
   s->deferred_rgba4_sets_mask = d->deferred_rgba4_sets_mask;
   s->embedded_samplers_mask = d->embedded_samplers_mask;
   s->push_active = d->push_active;
   s->buffer_active = d->buffer_active;
}

static void
fs2cs_load_desc_snap(struct hk_descriptor_state *d,
                     const struct hk_fs2cs_desc_snap *s, bool mark_dirty)
{
   d->root = s->root;
   d->dynamic_buffer_end = s->dynamic_buffer_end;
   memcpy(d->set_sizes, s->set_sizes, sizeof(d->set_sizes));
   memcpy(d->sets, s->sets, sizeof(d->sets));
   memcpy(d->set_update_seq, s->set_update_seq, sizeof(d->set_update_seq));
   d->bound_sets_mask = s->bound_sets_mask;
   d->uab_sets_mask = s->uab_sets_mask;
   d->dynbuf_valid_mask = s->dynbuf_valid_mask;
   d->minmax_sets_mask = s->minmax_sets_mask;
   d->border_sets_mask = s->border_sets_mask;
   d->deferred_rgba4_sets_mask = s->deferred_rgba4_sets_mask;
   d->embedded_samplers_mask = s->embedded_samplers_mask;
   d->push_active = s->push_active;
   d->buffer_active = s->buffer_active;
   if (mark_dirty) {
      d->sets_dirty = UINT32_MAX;
      d->fast_sets_dirty = UINT16_MAX;
      d->generation++;
      d->non_push_generation++;
      d->non_dynbuf_generation++;
      hk_root_mark_dirty(d);
   }
}

static void
fs2cs_restore_gfx_desc_snap(struct hk_graphics_state *gfx,
                            const struct hk_fs2cs_desc_snap *s)
{
   fs2cs_load_desc_snap(&gfx->descriptors, s, true);
   /* Snapshots taken while draws are deferred predate hk_flush_shaders(), so
    * root.draw.{vs,fs}_constant_data_addr and root.draw.uvs_index[] can hold
    * stale values from an earlier pipeline. Force hk_flush_shaders() to
    * repopulate them even when the same VS/FS remain bound. */
   gfx->shaders_dirty |=
      BITFIELD_BIT(MESA_SHADER_VERTEX) | BITFIELD_BIT(MESA_SHADER_FRAGMENT);
   gfx->linked_varyings_vs = NULL;
   gfx->uvs_index_root_synced = false;
}

static bool
fs2cs_draw_shape_ok(VkPrimitiveTopology vk_topo, uint32_t count,
                    uint32_t instance_count, uint8_t *topo_out,
                    uint32_t *prims_per_inst_out, uint32_t *num_tris_out)
{
   if (instance_count < 1 || instance_count > HK_FS2CS_MAX_TRIS || count < 3)
      return false;

   uint32_t prims_per_inst = 0;
   uint8_t topo = 0;
   switch (vk_topo) {
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
      prims_per_inst = count / 3u;
      topo = HK_FS2CS_TOPO_TRI_LIST;
      break;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
      prims_per_inst = count - 2u;
      topo = HK_FS2CS_TOPO_TRI_STRIP;
      break;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
      prims_per_inst = count - 2u;
      topo = HK_FS2CS_TOPO_TRI_FAN;
      break;
   default:
      return false;
   }

   if (prims_per_inst < 1 || prims_per_inst > HK_FS2CS_MAX_TRIS)
      return false;

   const uint64_t total_tris =
      (uint64_t)prims_per_inst * (uint64_t)instance_count;
   if (total_tris < 1 || total_tris > HK_FS2CS_MAX_TRIS)
      return false;

   if (topo_out)
      *topo_out = topo;
   if (prims_per_inst_out)
      *prims_per_inst_out = prims_per_inst;
   if (num_tris_out)
      *num_tris_out = (uint32_t)total_tris;
   return true;
}

static bool
fs2cs_needs_multi_tri(uint8_t topo, uint32_t count, uint32_t instance_count,
                      uint32_t num_tris, bool block_no_cprog_rmw)
{
   if (instance_count > 1 || num_tris > 2)
      return true;
   if (block_no_cprog_rmw)
      return true;
   if (topo == HK_FS2CS_TOPO_TRI_LIST && count != 3 && count != 6)
      return true;
   if ((topo == HK_FS2CS_TOPO_TRI_STRIP || topo == HK_FS2CS_TOPO_TRI_FAN) &&
       count != 3 && count != 4)
      return true;
   return false;
}

static inline bool
fs2cs_shader_has_late_lazy_source(const struct hk_api_shader *api)
{
   return api && api->late_desc_lazy_twin &&
          (api->border_source || api->minmax_source || api->min_lod_source ||
           api->lod_bias_source ||
           (api->long_texel_source &&
            (api->long_texel_trigger_mask & HK_LONG_TEXEL_INTEGER)) ||
           api->store_window_source);
}

unsigned
hk_fs2cs_pbe_set(const struct hk_shader *vs, const struct hk_shader *fs)
{
   /* hk_compile_nir() resets fs->info.set_count to 0 after
    * agx_nir_lower_g17p_combined_sampler() collapses a single set-0 sampler,
    * but fs->fs2cs_nir was serialized before that lowering and still reads
    * descriptor set 0. Keep pbe_set past set 0 so root_copy.sets[pbe_set]
    * never clobbers the application's sampled texture set. */
   const unsigned fs_sets =
      MAX2((unsigned)fs->info.set_count,
           fs->info.agx3_combined_sampler_valid ? 1u : 0u);
   return MAX2((unsigned)vs->info.set_count, fs_sets);
}

static bool
hk_fs2cs_resolve_bound_shaders(struct hk_cmd_buffer *cmd,
                               struct hk_api_shader **vs_api_out,
                               struct hk_api_shader **fs_api_out,
                               struct hk_shader **vs_out,
                               struct hk_shader **fs_out)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_api_shader *vs_api = gfx->shaders[MESA_SHADER_VERTEX];
   struct hk_api_shader *fs_api = gfx->shaders[MESA_SHADER_FRAGMENT];
   if (!vs_api || !fs_api)
      return false;
   if (gfx->shaders[MESA_SHADER_TESS_CTRL] ||
       gfx->shaders[MESA_SHADER_TESS_EVAL] ||
       gfx->shaders[MESA_SHADER_GEOMETRY] ||
       gfx->shaders[MESA_SHADER_TASK] || gfx->shaders[MESA_SHADER_MESH])
      return false;

   /* If an emulation flag activated after vkCmdBindPipeline(), promote the
    * bound VS/FS twin directly here (matching hk_flush_gfx_state()) instead of
    * refusing FS2CS. Inspect the bound/restored shaders' own *_source pointers
    * and masks rather than gfx->*_free_stages / gfx->*_mask, because
    * fs2cs_prepare_draw() restores a deferred draw's shaders and descriptors
    * without restoring those cached stage/trigger masks after a later
    * pipeline bind. */
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_physical_device *pdev = hk_device_physical(dev);
   if (unlikely(!vs_api->fast_bind_only || !fs_api->fast_bind_only)) {
      struct hk_api_shader *vs_orig =
         vs_api->tier0_origin ? vs_api->tier0_origin : vs_api;
      struct hk_api_shader *fs_orig =
         fs_api->tier0_origin ? fs_api->tier0_origin : fs_api;
      const uint16_t border_sets =
         (unlikely(vs_orig->border_source != NULL ||
                   fs_orig->border_source != NULL) &&
          p_atomic_read_relaxed(&pdev->border_emulation))
            ? hk_descriptor_state_border_mask(pdev, &gfx->descriptors)
            : 0;
      const bool vs_need_border =
         vs_orig->border_source != NULL &&
         (vs_orig->border_set_mask & border_sets) != 0;
      const bool fs_need_border =
         fs_orig->border_source != NULL &&
         (fs_orig->border_set_mask & border_sets) != 0;
      const uint16_t minmax_sets =
         (unlikely(vs_orig->minmax_source != NULL ||
                   fs_orig->minmax_source != NULL) &&
          p_atomic_read_relaxed(&pdev->minmax_emulation))
            ? hk_descriptor_state_minmax_mask(pdev, &gfx->descriptors)
            : 0;
      const bool vs_need_minmax =
         vs_orig->minmax_source != NULL &&
         (vs_orig->minmax_set_mask & minmax_sets) != 0;
      const bool fs_need_minmax =
         fs_orig->minmax_source != NULL &&
         (fs_orig->minmax_set_mask & minmax_sets) != 0;
      bool needs_promote =
         (unlikely(vs_orig->sparse_bda_source != NULL ||
                   fs_orig->sparse_bda_source != NULL) &&
          p_atomic_read_relaxed(&pdev->sparse_bda_residency)) ||
         (unlikely(vs_orig->lod_bias_source != NULL ||
                   fs_orig->lod_bias_source != NULL) &&
          (hk_api_shader_needs_lod_bias_twin_relaxed(pdev, vs_orig) ||
           hk_api_shader_needs_lod_bias_twin_relaxed(pdev, fs_orig))) ||
         (unlikely(vs_orig->long_texel_source != NULL ||
                   fs_orig->long_texel_source != NULL) &&
          (hk_api_shader_needs_long_texel_twin_relaxed(pdev, vs_orig) ||
           hk_api_shader_needs_long_texel_twin_relaxed(pdev, fs_orig))) ||
         (unlikely(vs_orig->store_window_source != NULL ||
                   fs_orig->store_window_source != NULL) &&
          (hk_api_shader_needs_store_window_twin_relaxed(pdev, vs_orig) ||
           hk_api_shader_needs_store_window_twin_relaxed(pdev, fs_orig))) ||
         vs_need_minmax || fs_need_minmax || vs_need_border || fs_need_border;
      if (!needs_promote &&
          unlikely(vs_orig->min_lod_source != NULL ||
                   fs_orig->min_lod_source != NULL)) {
         needs_promote =
            hk_api_shader_needs_min_lod_twin_relaxed(pdev, vs_orig) ||
            hk_api_shader_needs_min_lod_twin_relaxed(pdev, fs_orig);
      }
      if (unlikely(needs_promote)) {
         struct hk_api_shader *vs_twin =
            hk_resolve_emulation_twin_ex(dev, vs_orig, false, vs_need_border,
                                         vs_need_minmax);
         struct hk_api_shader *fs_twin =
            vs_twin ? hk_resolve_emulation_twin_ex(dev, fs_orig, false,
                                                   fs_need_border,
                                                   fs_need_minmax)
                    : NULL;
         if (!vs_twin || !fs_twin)
            return false;
         if (!cmd->state.fs2cs.pending) {
            if (vs_twin != vs_api)
               hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_VERTEX, vs_twin);
            if (fs_twin != fs_api)
               hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, fs_twin);
            vs_api = gfx->shaders[MESA_SHADER_VERTEX];
            fs_api = gfx->shaders[MESA_SHADER_FRAGMENT];
         } else {
            vs_api = vs_twin;
            fs_api = fs_twin;
         }
      }
   }

   /* Late-descriptor lazy-twin VS/FS shaders with unpromoted emulation sources
    * are admitted and recorded as HK_LAZY_TWIN_SITE_FS2CS sites in
    * hk_fs2cs_execute_pending() so submit-time patching upgrades the fused
    * CDM dispatch if emulation activates after vkEndCommandBuffer(). */
   if (unlikely((fs2cs_shader_has_late_lazy_source(vs_api) &&
                 !vs_api->lazy_twin_ref) ||
                (fs2cs_shader_has_late_lazy_source(fs_api) &&
                 !fs_api->lazy_twin_ref)))
      return false;

   struct hk_shader *vs = &vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = hk_fs_variant(fs_api, 1);
   if (!vs || !fs || !vs->fs2cs_nir || !fs->fs2cs_nir)
      return false;

   /* AGX3B lazy storage-image decompression runs in hk_cmd_draw.c via
    * hk_g17p_storage_flush_dirty_gfx(), which hk_fs2cs_try_defer_draw()
    * bypasses. Refuse FS2CS when either shader uses storage images so the
    * draw takes the normal graphics path and flushes any dirty compressed
    * COLOR_ATTACHMENT | STORAGE targets before imageLoad. */
   if (dev->g17p_storage_decomp.enabled &&
       (hk_shader_uses_storage_images(vs) || hk_shader_uses_storage_images(fs)))
      return false;

   unsigned pbe_set = hk_fs2cs_pbe_set(vs, fs);
   if (pbe_set >= HK_MAX_SETS)
      return false;

   if (vs_api_out)
      *vs_api_out = vs_api;
   if (fs_api_out)
      *fs_api_out = fs_api;
   *vs_out = vs;
   *fs_out = fs;
   return true;
}

bool
hk_fs2cs_get_bound_shaders(struct hk_cmd_buffer *cmd, struct hk_shader **vs_out,
                           struct hk_shader **fs_out)
{
   return hk_fs2cs_resolve_bound_shaders(cmd, NULL, NULL, vs_out, fs_out);
}

/* Whether the pass being recorded has an attachment that the shaders of an
 * earlier pass of the stream may read, with nothing in the stream that orders
 * the two. unordered_transition tells whether an attachment may have changed
 * its layout since the read without an ordering record or a flush. */
static bool
fs2cs_pass_writes_read_image(const struct hk_sync_state *st,
                             const struct hk_fs2cs_reads *reads,
                             bool unordered_transition)
{
   if (!reads->bloom)
      return false;
   if (!st->pass_fp_exact)
      return true;

   const bool unknown = reads->bloom == UINT64_MAX;
   for (unsigned i = 0; i < st->pass_fp_count; ++i) {
      const struct hk_sync_footprint *fp = &st->pass_fp[i];
      if (fp->is_zs)
         continue;

      if (unordered_transition) {
         /* An image without a usage for shader reads is in no descriptor, and
          * an exact footprint shares its memory with no other image. One can
          * still be bound there after recording, for descriptors that are
          * written that late. */
         if (!fp->war_eligible && !unknown)
            continue;
      } else if (!fp->war_eligible || !fp->shader_read_layout) {
         /* No shader reads an image in this layout. An earlier pass read it
          * before a transition, and that is ordered in the stream. So is the
          * transition of an image that takes over the memory of another. */
         continue;
      }

      if (unknown)
         return true;
      if (!(hk_sync_image_bloom(fp->va_start) & reads->bloom))
         continue;
      if (reads->count > ARRAY_SIZE(reads->images))
         return true;
      for (unsigned j = 0; j < reads->count; ++j) {
         if (reads->images[j] == fp->image)
            return true;
      }
   }
   return false;
}

/* Order a pass that joins the open compute stream after the stream's earlier
 * work: flush where the pass writes attachment memory an earlier pass of the
 * stream wrote, where an attachment dependency that emitted no record orders
 * its writes after an earlier pass's shader reads of the same image, or where
 * it waits for the stream through another dependency that came without a
 * flush. Returns whether the stream holds a deferred attachment
 * dependency (hk_cdm_defer_att_barrier()) that this pass does not depend on;
 * the caller then sets pending_att_flush again after the launch, unless the
 * launch flushed the stream. */
bool
hk_fs2cs_order_in_stream_bloom(struct hk_cmd_buffer *cmd,
                               const struct hk_cs *vdm_cs,
                               struct hk_cs *open_cs, bool overlaps_open_cs,
                               uint64_t read_bloom, uint64_t write_bloom)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool agx2 = agx_chip_command_stream_generation(dev->dev.chip) ==
                     AGX_CS_GENERATION_AGX2;
   const bool alias_scope = hk_cmd_alias_scope(cmd);
   /* The cut a deferred attachment dependency left names the whole stream,
    * but orders only passes that share attachment memory or write what an
    * earlier one reads. */
   const bool att_deferred = open_cs->pending_att_flush &&
                             !open_cs->unflushed_cut && !alias_scope;
   const bool unbarriered_dep =
      (vdm_cs->sync.dep[HK_SYNC_CDM].cut == open_cs ||
       vdm_cs->sync.dep_ta[HK_SYNC_CDM].cut == open_cs) &&
      open_cs->app_dispatch_end == open_cs->current && !att_deferred;
   /* A transition by an image barrier keeps the ordering record of the last
    * launch or flushes, except on M1 and M2 (pending_att_read_order). One that
    * comes with the pass itself has only the dependency before it. */
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   bool unordered_transition = open_cs->pending_att_read_order;
   for (unsigned i = 0; i < render->color_att_count; ++i)
      unordered_transition |= render->color_att[i].initial_transition;
   const bool writes_read_image =
      (open_cs->pending_att_flush || open_cs->pending_att_read_order) &&
      fs2cs_pass_writes_read_image(&cmd->sync, &open_cs->fs2cs_reads,
                                   unordered_transition);

   const bool war_weak_order =
      writes_read_image && !overlaps_open_cs && !unbarriered_dep &&
      att_deferred && cmd->sync.pass_fp_exact && !agx2 &&
      agx_chip_is_agx3_single_die(dev->dev.chip) &&
      !agx_cdm_ordering_memory_scope(&dev->dev) &&
      !HK_PERF(dev, FULLCDMBARRIER) && !open_cs->pending_indirect.size &&
      !open_cs->has_unflushed_sparse_xfer_dst &&
      open_cs->current == open_cs->weak_barrier_end;
   if (war_weak_order) {
      /* Pure WAR (earlier shader texture read -> this pass's disjoint PBE
       * attachment write): on single-die AGX3, keeping the preceding launch's
       * weak ordering record (0x60000160) drains those reads before this pass
       * launches without emitting a strong cache flush, matching
       * hk_CmdPipelineBarrier2()'s reads_only rule. Preserve pending_att_flush
       * (via att_deferred) and fs2cs_dirty_att_bloom for earlier unflushed
       * attachment writes on other targets, while clearing fs2cs_reads since
       * those reads have now completed behind the ordering record. */
      open_cs->app_dispatch_end = NULL;
      open_cs->overlap_precomp_end = NULL;
      open_cs->fs2cs_reads.bloom = 0;
      open_cs->fs2cs_reads.count = 0;
      open_cs->pending_att_read_order = false;
      hk_cdm_note_alias_site(cmd, open_cs);
      open_cs->pending_att_flush = false;
      return att_deferred;
   }

   const uint64_t eff_pending_bloom =
      open_cs->pending_img_flush_bloom ? open_cs->pending_img_flush_bloom
                                       : UINT64_MAX;
   const uint64_t pass_access_bloom =
      read_bloom | (write_bloom ? write_bloom : UINT64_MAX);
   const bool pending_bloom_overlaps =
      alias_scope || open_cs->pending_gfx_visibility_alias ||
      open_cs->has_unflushed_sparse_xfer_dst || open_cs->unflushed_avail ||
      (eff_pending_bloom & pass_access_bloom) != 0;
   const bool gfx_vis_needs_flush =
      open_cs->pending_gfx_visibility_flush &&
      (!open_cs->pending_gfx_vis_images_only || pending_bloom_overlaps);
   const bool img_write_needs_flush =
      open_cs->pending_image_write_flush && pending_bloom_overlaps;

   if (overlaps_open_cs || unbarriered_dep || writes_read_image ||
       gfx_vis_needs_flush || img_write_needs_flush ||
       (open_cs->pending_xfer_visibility_flush &&
        open_cs->has_unflushed_sparse_xfer_dst) ||
       (open_cs->pending_att_flush && !att_deferred)) {
      const bool opt_img_writes = hk_cs_has_opt_img_alias_writes(cmd, open_cs);
      const bool flush_mem =
         alias_scope || open_cs->pending_gfx_visibility_alias ||
         open_cs->has_unflushed_sparse_xfer_dst ||
         (hk_cdm_opt_img_alias_active(dev) && opt_img_writes);
      if (unlikely(open_cs->pending_indirect.size))
         hk_flush_pending_indirect(cmd, open_cs);
      if (hk_cdm_visibility_flush_needed(dev, open_cs, flush_mem)) {
         hk_ensure_cs_has_space(cmd, open_cs,
                                agx2 ? AGX_CDM_BARRIER_LENGTH
                                     : AGX3_CDM_BARRIER_SIZE);
         hk_cdm_visibility_flush(dev, open_cs, flush_mem);
      } else {
         open_cs->app_dispatch_end = NULL;
         open_cs->overlap_precomp_end = NULL;
      }
      if (!agx2 && !flush_mem)
         hk_cdm_note_alias_site_flags(
            cmd, open_cs, opt_img_writes ? HK_ALIAS_SITE_OPT_IMG : 0);
      open_cs->pending_att_flush = false;
      open_cs->pending_gfx_visibility_flush = false;
      open_cs->pending_gfx_vis_images_only = false;
      open_cs->pending_gfx_visibility_alias = false;
      open_cs->pending_image_write_flush = false;
      open_cs->pending_img_flush_bloom = 0;
      return false;
   }

   open_cs->pending_att_flush = false;
   return att_deferred;
}

bool
hk_fs2cs_order_in_stream(struct hk_cmd_buffer *cmd, const struct hk_cs *vdm_cs,
                         struct hk_cs *open_cs, bool overlaps_open_cs)
{
   return hk_fs2cs_order_in_stream_bloom(cmd, vdm_cs, open_cs, overlaps_open_cs,
                                         UINT64_MAX, UINT64_MAX);
}

static bool
fs2cs_capture_last_draw_state(struct hk_cmd_buffer *cmd)
{
   if (cmd->state.fs2cs.last_draw_captured)
      return true;

   assert(cmd->state.fs2cs.pending && cmd->state.fs2cs.draw_count > 0 &&
          cmd->state.fs2cs.draw_count <= HK_FS2CS_MAX_DRAWS);

   struct hk_graphics_state *gfx = &cmd->state.gfx;
   if (gfx->descriptors.push_active)
      return false;

   if (!cmd->state.fs2cs.multidraw) {
      cmd->state.fs2cs.multidraw = calloc(1, sizeof(*cmd->state.fs2cs.multidraw));
      if (!cmd->state.fs2cs.multidraw)
         return false;
   }

   const uint32_t idx = cmd->state.fs2cs.draw_count - 1u;
   struct hk_fs2cs_draw_snap *snap = &cmd->state.fs2cs.multidraw->draws[idx];
   if (idx == 0) {
      snap->indexed = cmd->state.fs2cs.indexed;
      snap->count = cmd->state.fs2cs.count;
      snap->instance_count = cmd->state.fs2cs.instance_count;
      snap->first = cmd->state.fs2cs.first;
      snap->vertex_offset = cmd->state.fs2cs.vertex_offset;
      snap->first_instance = cmd->state.fs2cs.first_instance;
      snap->saved_dyn_gen = cmd->state.fs2cs.saved_dyn_gen;
      snap->saved_dyn = cmd->state.fs2cs.saved_dyn;
      snap->has_saved_vi = cmd->state.fs2cs.has_saved_vi;
      if (snap->has_saved_vi) {
         snap->saved_vi = cmd->state.fs2cs.saved_vi;
         snap->saved_dyn.vi = &snap->saved_vi;
      }
   }

   snap->vs_api = gfx->shaders[MESA_SHADER_VERTEX];
   snap->fs_api = gfx->shaders[MESA_SHADER_FRAGMENT];
   fs2cs_save_desc_snap(&gfx->descriptors, &snap->desc);
   memcpy(snap->vb, gfx->vb, sizeof(snap->vb));
   snap->bound_vb_mask = gfx->bound_vb_mask;
   snap->index = gfx->index;
   snap->state_captured = true;
   cmd->state.fs2cs.last_draw_captured = true;
   return true;
}

bool
hk_fs2cs_pbe_force_uncompressed(enum agx_chip chip,
                                const struct ail_layout *layout,
                                unsigned level,
                                bool g17p_uncompressed_eot)
{
   if (hk_chip_supports_compressed_storage_pbe(chip))
      return false;

   return agx_chip_is_agx2(chip) || g17p_uncompressed_eot ||
          !ail_is_level_logically_compressed(layout, level);
}

/* Non-Gen10 PBE per-pixel image_write cannot safely merge into compressed
 * tiles or initialize arbitrary/zeroed compression metadata. Only admit
 * full-level discarding passes (CLEAR / DONT_CARE) on GPU-tiled bound images
 * where metadata is reset to uncompressed. */
static bool
fs2cs_agx2_compressed_rt_ok(const struct hk_attachment *att,
                            const struct hk_image *image,
                            const struct ail_layout *layout)
{
   return att->load_op != VK_ATTACHMENT_LOAD_OP_LOAD &&
          layout->tiling == AIL_TILING_GPU &&
          hk_image_base_address(image, 0) != 0;
}

static bool
fs2cs_agx2_compressed_area_ok(const struct hk_rendering_state *render,
                              const bool rt_agx2_compressed[HK_FS2CS_MAX_RTS],
                              unsigned rt_count, int32_t ra_x0, int32_t ra_y0,
                              int32_t ra_x1, int32_t ra_y1)
{
   for (unsigned i = 0; i < rt_count; ++i) {
      if (!rt_agx2_compressed[i])
         continue;
      const struct hk_image_view *iv = render->color_att[i].iview;
      const struct hk_image *img =
         container_of(iv->vk.image, struct hk_image, vk);
      const int32_t img_w =
         (int32_t)u_minify(img->vk.extent.width, iv->vk.base_mip_level);
      const int32_t img_h =
         (int32_t)u_minify(img->vk.extent.height, iv->vk.base_mip_level);
      if (ra_x0 != 0 || ra_y0 != 0 || ra_x1 != img_w || ra_y1 != img_h)
         return false;
   }
   return true;
}

static bool
fs2cs_views_may_alias(const struct hk_image_view *va,
                      const struct hk_image_view *vb);

static bool
hk_fs2cs_stencil_view_ok(const struct hk_image_view *sview,
                         uint32_t *w_out, uint32_t *h_out)
{
   if (!sview || !sview->vk.image ||
       sview->vk.image->image_type != VK_IMAGE_TYPE_2D ||
       sview->vk.image->samples != 1 ||
       !(sview->vk.aspects & VK_IMAGE_ASPECT_STENCIL_BIT))
      return false;

   const struct hk_image *simg =
      container_of(sview->vk.image, struct hk_image, vk);
   if (simg->vk.create_flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                VK_IMAGE_CREATE_SPARSE_ALIASED_BIT))
      return false;
   if (sview->vk.format != VK_FORMAT_S8_UINT &&
       !hk_split_depth_stencil(sview->vk.format))
      return false;
   if (simg->vk.format != VK_FORMAT_S8_UINT &&
       !hk_split_depth_stencil(simg->vk.format))
      return false;

   const uint8_t splane =
      hk_image_aspects_to_plane(simg, VK_IMAGE_ASPECT_STENCIL_BIT);
   if (splane >= simg->plane_count ||
       simg->planes[splane].layout.format != PIPE_FORMAT_S8_UINT)
      return false;

   if (w_out)
      *w_out = u_minify(simg->vk.extent.width, sview->vk.base_mip_level);
   if (h_out)
      *h_out = u_minify(simg->vk.extent.height, sview->vk.base_mip_level);
   return true;
}

static bool
hk_fs2cs_render_ds_ok(const struct hk_rendering_state *render,
                      const struct vk_dynamic_graphics_state *dyn,
                      bool *uses_stencil_out, uint32_t *stencil_w_out,
                      uint32_t *stencil_h_out)
{
   if (uses_stencil_out)
      *uses_stencil_out = false;
   if (stencil_w_out)
      *stencil_w_out = 0;
   if (stencil_h_out)
      *stencil_h_out = 0;

   const bool has_z = hk_render_has_active_depth(render);
   const bool has_s = hk_render_has_active_stencil(render);
   if (!has_z && !has_s)
      return true;

   if (has_z) {
      const VkImageUsageFlags z_usage =
         render->depth_att.iview->vk.image
            ? render->depth_att.iview->vk.image->usage
            : 0;
      if (!hk_fs2cs_ds_attachment_untouched_ok(render->depth_att.load_op,
                                               render->depth_att.store_op,
                                               render->depth_att.resolve_mode) ||
          !hk_fs2cs_ds_layout_ok(render->depth_att.layout, z_usage,
                                 render->depth_att.feedback_loop,
                                 dyn->feedback_loops,
                                 VK_IMAGE_ASPECT_DEPTH_BIT))
         return false;
   }
   if (has_s) {
      const VkImageUsageFlags s_usage =
         render->stencil_att.iview->vk.image
            ? render->stencil_att.iview->vk.image->usage
            : 0;
      if (!hk_fs2cs_ds_attachment_untouched_ok(
             render->stencil_att.load_op, render->stencil_att.store_op,
             render->stencil_att.resolve_mode) ||
          !hk_fs2cs_ds_layout_ok(render->stencil_att.layout, s_usage,
                                 render->stencil_att.feedback_loop,
                                 dyn->feedback_loops,
                                 VK_IMAGE_ASPECT_STENCIL_BIT))
         return false;
   }

   bool uses_stencil = false;
   if (!hk_fs2cs_ds_state_ok(has_z, has_s, dyn, &uses_stencil))
      return false;

   if (uses_stencil) {
      const struct hk_image_view *sview = render->stencil_att.iview;
      if (!hk_fs2cs_stencil_view_ok(sview, stencil_w_out, stencil_h_out))
         return false;
      const unsigned rt_count =
         MIN2(render->color_att_count, (unsigned)HK_FS2CS_MAX_RTS);
      for (unsigned i = 0; i < rt_count; ++i) {
         if (render->color_att[i].iview &&
             fs2cs_views_may_alias(sview, render->color_att[i].iview))
            return false;
      }
      if (uses_stencil_out)
         *uses_stencil_out = true;
   }

   return true;
}

static bool
fs2cs_views_may_alias(const struct hk_image_view *va,
                      const struct hk_image_view *vb)
{
   if (va->vk.image == vb->vk.image) {
      return va->vk.base_mip_level != vb->vk.base_mip_level ||
             va->vk.base_array_layer == vb->vk.base_array_layer;
   }
   const struct hk_image *a = container_of(va->vk.image, struct hk_image, vk);
   const struct hk_image *b = container_of(vb->vk.image, struct hk_image, vk);
   uint64_t a_lo, a_hi, b_lo, b_hi;
   hk_image_va_range(a, &a_lo, &a_hi);
   hk_image_va_range(b, &b_lo, &b_hi);
   if (a_lo >= a_hi || b_lo >= b_hi)
      return true;
   return a_lo < b_hi && b_lo < a_hi;
}

#define FS2CS_BLOCK_REJECT_TXD_LARGE (UINT64_C(1) << 39)

static inline uint64_t
fs2cs_block_reject_sig(uint64_t vs_id, unsigned rt_count,
                       const enum hk_fs2cs_block_fmt fmts[HK_FS2CS_MAX_RTS],
                       uint8_t dst_mask, uint8_t blend_mask, bool multi_tri,
                       bool uses_stencil, bool subrect_clear,
                       bool primitive_restart)
{
   return (UINT64_C(1) << 63) |
          ((uint64_t)(multi_tri ? 1u : 0u) << 62) |
          ((uint64_t)(rt_count & 3u) << 60) |
          ((uint64_t)(dst_mask & 3u) << 58) |
          ((uint64_t)(blend_mask & 3u) << 56) |
          ((uint64_t)(fmts[0] & 0xffu) << 48) |
          ((uint64_t)((rt_count > 1 ? fmts[1] : HK_FS2CS_BLOCK_NONE) & 0xffu)
           << 40) |
          ((uint64_t)(uses_stencil ? 1u : 0u) << 38) |
          ((uint64_t)(subrect_clear ? 1u : 0u) << 37) |
          ((uint64_t)(primitive_restart ? 1u : 0u) << 36) |
          (vs_id & 0xffffffffu);
}

static inline bool
fs2cs_block_reject_hit(struct hk_shader *fs, uint64_t sig)
{
   return p_atomic_read(&fs->fs2cs_block_reject_sig[0]) == sig ||
          p_atomic_read(&fs->fs2cs_block_reject_sig[1]) == sig;
}

static inline void
fs2cs_block_reject_note(struct hk_shader *fs, uint64_t sig)
{
   const uint64_t s0 = p_atomic_read(&fs->fs2cs_block_reject_sig[0]);
   if (s0 == sig)
      return;
   if (s0 == 0 && p_atomic_cmpxchg(&fs->fs2cs_block_reject_sig[0], 0, sig) == 0)
      return;
   if (p_atomic_read(&fs->fs2cs_block_reject_sig[1]) == sig)
      return;
   p_atomic_cmpxchg(&fs->fs2cs_block_reject_sig[1], 0, sig);
}

static inline bool
fs2cs_block_roll_hit(struct hk_shader *fs, uint64_t sig)
{
   return p_atomic_read(&fs->fs2cs_block_roll_sig[0]) == sig ||
          p_atomic_read(&fs->fs2cs_block_roll_sig[1]) == sig;
}

static inline void
fs2cs_block_roll_note(struct hk_shader *fs, uint64_t sig)
{
   const uint64_t s0 = p_atomic_read(&fs->fs2cs_block_roll_sig[0]);
   if (s0 == sig)
      return;
   if (s0 == 0 && p_atomic_cmpxchg(&fs->fs2cs_block_roll_sig[0], 0, sig) == 0)
      return;
   if (p_atomic_read(&fs->fs2cs_block_roll_sig[1]) == sig)
      return;
   p_atomic_cmpxchg(&fs->fs2cs_block_roll_sig[1], 0, sig);
}

static bool
fs2cs_block_fmts_fit(unsigned rt_count,
                     const enum hk_fs2cs_block_fmt fmts[HK_FS2CS_MAX_RTS])
{
   if (rt_count < 1 || rt_count > HK_FS2CS_BLOCK_STORE_MAX_RTS)
      return false;
   struct hk_fs2cs_key tmp = {
      .rt_count = (uint8_t)rt_count,
      .block_fmt = (uint8_t)fmts[0],
      .block_fmt1 = (uint8_t)(rt_count > 1 ? fmts[1] : HK_FS2CS_BLOCK_NONE),
   };
   return hk_fs2cs_block_layout(&tmp, NULL, NULL);
}

static bool
fs2cs_try_defer_clear_ex(struct hk_cmd_buffer *cmd, uint32_t attachment_count,
                         const VkClearAttachment *attachments,
                         uint32_t rect_count, const VkClearRect *rects,
                         bool from_begin_rendering)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!hk_fs2cs_supported_chip(dev->dev.chip))
      return false;

   if (cmd->state.fs2cs.pending || cmd->state.fs2cs.pending_clear ||
       cmd->state.fs2cs.in_secondary_exec)
      return false;

   if (attachment_count != 1 || rect_count != 1)
      return false;

   const VkClearAttachment *ca = &attachments[0];
   const VkClearRect *cr = &rects[0];
   if (ca->aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
       ca->colorAttachment != 0 || cr->baseArrayLayer != 0 ||
       cr->layerCount != 1)
      return false;

   struct hk_cs *vdm_cs = cmd->current_cs.gfx;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   if (!cmd->sync.in_pass || cmd->in_meta || cmd->in_begin_rendering_clear ||
       cmd->state.coalescing_clear_vdm ||
       cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY || !vdm_cs ||
       vdm_cs != cmd->sync.pass_vdm || vdm_cs->stats.cmds != 0 ||
       !vdm_cs->g17p_pass_begins || vdm_cs->m5_continued_pass ||
       cmd->current_cs.pre_gfx || cmd->current_cs.post_gfx)
      return false;

   if (cmd->state.oq_pending_render ||
       gfx->occlusion.mode != AGX_VISIBILITY_MODE_NONE ||
       gfx->occlusion.active_count != 0 ||
       gfx->descriptors.root.draw.pipeline_stats_flags != 0 ||
       gfx->prims_generated_query[0] != 0 ||
       cmd->state.conditional.active ||
       cmd->sync.in_pass_marker_cs ||
       cmd->sync.pending_start_ts.handle ||
       vdm_cs->timestamp.end.handle ||
       vdm_cs->timestamp.vtx_end.handle)
      return false;

   const struct hk_rendering_state *render = &gfx->render;
   if ((render->flags &
        (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)) ||
       render->view_mask != 0 || render->layer_count != 1 ||
       render->no_attachments || render->tilebuffer.nr_samples != 1 ||
       render->color_att_count != 1 || render->color_written != 0 ||
       render->color_tib_touched || render->tilebuffer.spilled[0])
      return false;

   if (hk_render_has_active_depth(render) &&
       !hk_fs2cs_ds_attachment_untouched_ok(render->depth_att.load_op,
                                            render->depth_att.store_op,
                                            render->depth_att.resolve_mode))
      return false;
   if (hk_render_has_active_stencil(render) &&
       !hk_fs2cs_ds_attachment_untouched_ok(render->stencil_att.load_op,
                                            render->stencil_att.store_op,
                                            render->stencil_att.resolve_mode))
      return false;

   const struct hk_attachment *att = &render->color_att[0];
   const bool load_op_ok =
      from_begin_rendering
         ? (att->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR)
         : (att->load_op == VK_ATTACHMENT_LOAD_OP_LOAD ||
            att->load_op == VK_ATTACHMENT_LOAD_OP_DONT_CARE);
   if (!att->iview || att->resolve_mode != VK_RESOLVE_MODE_NONE ||
       att->store_op != VK_ATTACHMENT_STORE_OP_STORE || !load_op_ok)
      return false;

   const struct hk_image_view *iview = att->iview;
   const struct hk_image *image =
      container_of(iview->vk.image, struct hk_image, vk);
   if (image->vk.image_type != VK_IMAGE_TYPE_2D || image->vk.samples != 1 ||
       image->plane_count != 1 || iview->plane_count != 1 ||
       (image->vk.create_flags &
        (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
         VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)))
      return false;

   const enum pipe_format rt_fmt = vk_format_to_pipe_format(iview->vk.format);
   if (rt_fmt == PIPE_FORMAT_NONE)
      return false;

   const struct ail_layout *layout = &image->planes[0].layout;
   if (agx_chip_native_agx3(dev->dev.chip)) {
      if (ail_is_level_logically_compressed(layout,
                                            iview->vk.base_mip_level) &&
          !att->g17p_uncompressed_eot) {
         if (!iview->planes[0].eot_pbe_valid ||
             layout->tiling != AIL_TILING_GPU ||
             layout->policy == AIL_LAYOUT_POLICY_M5 ||
             hk_fs2cs_block_fmt_for_pipe(rt_fmt) == HK_FS2CS_BLOCK_NONE)
            return false;
      }
   } else if (!hk_chip_supports_compressed_storage_pbe(dev->dev.chip) &&
              ail_is_level_logically_compressed(layout,
                                                iview->vk.base_mip_level)) {
      return false;
   }

   const uint32_t rt_w =
      u_minify(image->vk.extent.width, iview->vk.base_mip_level);
   const uint32_t rt_h =
      u_minify(image->vk.extent.height, iview->vk.base_mip_level);
   const int32_t ra_x0 = CLAMP(render->area.offset.x, 0, (int32_t)rt_w);
   const int32_t ra_y0 = CLAMP(render->area.offset.y, 0, (int32_t)rt_h);
   const int32_t ra_x1 =
      CLAMP((int64_t)render->area.offset.x + render->area.extent.width, ra_x0,
            (int64_t)rt_w);
   const int32_t ra_y1 =
      CLAMP((int64_t)render->area.offset.y + render->area.extent.height, ra_y0,
            (int64_t)rt_h);

   const int32_t cx0 = CLAMP(cr->rect.offset.x, ra_x0, ra_x1);
   const int32_t cy0 = CLAMP(cr->rect.offset.y, ra_y0, ra_y1);
   const int32_t cx1 =
      CLAMP((int64_t)cr->rect.offset.x + cr->rect.extent.width, cx0,
            (int64_t)ra_x1);
   const int32_t cy1 =
      CLAMP((int64_t)cr->rect.offset.y + cr->rect.extent.height, cy0,
            (int64_t)ra_y1);
   if (cx1 <= cx0 || cy1 <= cy0)
      return false;

   const uint64_t clear_px = (uint64_t)(cx1 - cx0) * (uint64_t)(cy1 - cy0);
   if (clear_px > hk_fs2cs_max_pixels(dev->dev.chip))
      return false;

   cmd->state.fs2cs.pending_clear = true;
   cmd->state.fs2cs.pending_clear_from_begin_rendering = from_begin_rendering;
   cmd->state.fs2cs.pending_clear_att = *ca;
   cmd->state.fs2cs.pending_clear_rect = *cr;
   cmd->state.fs2cs.pending_clear_x0 = cx0;
   cmd->state.fs2cs.pending_clear_y0 = cy0;
   cmd->state.fs2cs.pending_clear_x1 = cx1;
   cmd->state.fs2cs.pending_clear_y1 = cy1;
   return true;
}

bool
hk_fs2cs_try_defer_clear(struct hk_cmd_buffer *cmd, uint32_t attachment_count,
                         const VkClearAttachment *attachments,
                         uint32_t rect_count, const VkClearRect *rects)
{
   return fs2cs_try_defer_clear_ex(cmd, attachment_count, attachments,
                                   rect_count, rects, false);
}

bool
hk_fs2cs_try_defer_begin_clear(struct hk_cmd_buffer *cmd,
                               const VkClearAttachment *att,
                               const VkClearRect *rect)
{
   return fs2cs_try_defer_clear_ex(cmd, 1, att, 1, rect, true);
}

struct hk_cs *
hk_fs2cs_prev_mergeable_cdm(struct hk_cmd_buffer *cmd,
                            const struct hk_cs *vdm_cs, uint32_t draw_count,
                            bool uses_stencil)
{
   if (!cmd || !vdm_cs || !draw_count ||
       draw_count > HK_FS2CS_MAX_COALESCED_BATCH ||
       !cmd->control_streams.prev || !vdm_cs->node.prev ||
       cmd->control_streams.prev != &vdm_cs->node ||
       vdm_cs->node.prev == &cmd->control_streams)
      return NULL;

   /* hk_cmd_buffer_get_cs(cmd, true) flushes pending lead timestamps and stamp
    * copies as carrier CDM streams before creating the replacement CDM stream,
    * breaking adjacency with prev. */
   if (cmd->sync.lead_ts.handle || cmd->sync.stamp_copy_count ||
       cmd->sync.lead_ts_vdm == vdm_cs || cmd->sync.pending_start_ts.handle)
      return NULL;

   struct hk_cs *prev = list_entry(vdm_cs->node.prev, struct hk_cs, node);
   if (prev->type != HK_CS_CDM || prev->stats.cmds == 0 ||
       prev->stats.cmds > HK_FS2CS_MAX_COALESCED_BATCH - draw_count)
      return NULL;

   const uint16_t allowed_kinds =
      HK_SYNC_GFX | HK_SYNC_GFX_MEM | HK_SYNC_COMPUTE | HK_SYNC_GFX_INDIRECT;
   const bool kind_ok =
      prev->sync.brl_transition ||
      ((prev->sync.kind & (HK_SYNC_GFX | HK_SYNC_COMPUTE)) &&
       !(prev->sync.kind & ~allowed_kinds));
   if (!kind_ok)
      return NULL;

   if (prev->cdm_barrier_split || prev->g17p_storage_no_merge ||
       prev->g18_dispatch_sealed || prev->as_build || prev->m5_native_rq ||
       prev->gen1_native_rq || prev->imm_writes.size ||
       prev->query_reset_pending || prev->query_access ||
       prev->stats.query_copy_dispatches || prev->host_qcopies.size ||
       prev->rt_global_stack_bo || prev->rt_stack_replay ||
       prev->visible_completion || prev->has_host_flush ||
       prev->sync.heap_slot || prev->timestamp.end.handle ||
       prev->timestamp.vtx_end.handle || prev->timestamp.end.event ||
       (prev->timestamp.start.handle && vdm_cs->timestamp.start.handle))
      return NULL;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (agx_chip_is_agx3d(dev->dev.chip) &&
       (prev->stream_linked || draw_count > HK_AGX3D_BATCH_LAUNCHES ||
        prev->stats.cmds > HK_AGX3D_BATCH_LAUNCHES - draw_count))
      return NULL;

   const uint32_t att_limit = hk_compute_attachment_limit(dev);
   if (att_limit) {
      if (prev->compute_attachments.overflowed)
         return NULL;

      const struct hk_rendering_state *render = &cmd->state.gfx.render;
      struct drm_asahi_attachment att_spans[HK_FS2CS_MAX_RTS + 1];
      uint32_t span_count = 0;
      uint32_t unknown_count = 0;
      const uint32_t rt_count =
         MIN2(render->color_att_count, (uint32_t)HK_FS2CS_MAX_RTS);
      for (uint32_t i = 0; i < rt_count; ++i) {
         const struct hk_image_view *iv = render->color_att[i].iview;
         const struct hk_image *img =
            iv && iv->vk.image
               ? container_of(iv->vk.image, struct hk_image, vk)
               : NULL;
         const uint64_t addr = img ? hk_image_base_address(img, 0) : 0;
         const uint64_t size = img ? img->planes[0].layout.size_B : 0;
         if (addr && size) {
            att_spans[span_count++] = (struct drm_asahi_attachment){
               .pointer = addr,
               .size = size,
            };
         } else {
            unknown_count++;
         }
      }
      if (uses_stencil) {
         const struct hk_image_view *iv = render->stencil_att.iview;
         const struct hk_image *img =
            iv && iv->vk.image
               ? container_of(iv->vk.image, struct hk_image, vk)
               : NULL;
         uint64_t addr = 0;
         uint64_t size = 0;
         if (img) {
            const uint8_t sp =
               hk_image_aspects_to_plane(img, VK_IMAGE_ASPECT_STENCIL_BIT);
            addr = hk_image_base_address(img, sp);
            size = img->planes[sp].layout.size_B;
         }
         if (addr && size) {
            att_spans[span_count++] = (struct drm_asahi_attachment){
               .pointer = addr,
               .size = size,
            };
         } else {
            unknown_count++;
         }
      }
      if (unknown_count > att_limit ||
          !hk_drm_attachment_set_can_add(&prev->compute_attachments,
                                         span_count ? att_spans : NULL,
                                         span_count,
                                         att_limit - unknown_count))
         return NULL;
   }

   return prev;
}

static bool
fs2cs_open_cs_has_capacity(const struct hk_device *dev,
                           const struct hk_cs *open_cs, uint32_t draw_count)
{
   if (!hk_fs2cs_cs_coalesceable(open_cs) || !draw_count ||
       draw_count > HK_FS2CS_MAX_COALESCED_BATCH ||
       open_cs->stats.cmds > HK_FS2CS_MAX_COALESCED_BATCH - draw_count)
      return false;

   if (agx_chip_is_agx3d(dev->dev.chip) &&
       (draw_count > HK_AGX3D_BATCH_LAUNCHES ||
        open_cs->stats.cmds > HK_AGX3D_BATCH_LAUNCHES - draw_count))
      return false;

   return true;
}

static bool
fs2cs_prev_cdm_has_capacity(struct hk_cmd_buffer *cmd,
                            const struct hk_device *dev,
                            const struct hk_cs *vdm_cs, uint32_t draw_count,
                            bool uses_stencil)
{
   struct hk_cs *open_cs = cmd->current_cs.cs;
   if (open_cs) {
      return vdm_cs && cmd->control_streams.prev == &vdm_cs->node &&
             vdm_cs->node.prev == &open_cs->node &&
             fs2cs_open_cs_has_capacity(dev, open_cs, draw_count);
   }

   return hk_fs2cs_prev_mergeable_cdm(cmd, vdm_cs, draw_count, uses_stencil) !=
          NULL;
}

bool
hk_fs2cs_try_defer_draw(struct hk_cmd_buffer *cmd, bool indexed, uint32_t count,
                        uint32_t instance_count, uint32_t first,
                        int32_t vertex_offset, uint32_t first_instance)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!hk_fs2cs_supported_chip(dev->dev.chip))
      return false;

   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const uint32_t draw_idx =
      cmd->state.fs2cs.pending ? cmd->state.fs2cs.draw_count : 0u;
   if (cmd->state.fs2cs.pending) {
      if (!cmd->state.fs2cs.multidraw_eligible ||
          cmd->state.fs2cs.holds_secondary_state || draw_idx == 0 ||
          draw_idx >= HK_FS2CS_MAX_DRAWS || gfx->descriptors.push_active)
         return false;
   }

   /* Only primary, non-meta, first physical stream with zero prior draws. */
   struct hk_cs *vdm_cs = cmd->current_cs.gfx;
   if (!cmd->sync.in_pass || cmd->in_meta || cmd->in_begin_rendering_clear ||
       cmd->state.coalescing_clear_vdm ||
       cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY || !vdm_cs ||
       vdm_cs != cmd->sync.pass_vdm || vdm_cs->stats.cmds != 0 ||
       !vdm_cs->g17p_pass_begins || vdm_cs->m5_continued_pass ||
       vdm_cs->bg_clear_rect ||
       cmd->current_cs.pre_gfx || cmd->current_cs.post_gfx) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_NOT_FIRST_DRAW);
      return false;
   }

   /* Refuse when queries, end/vertex timestamps, markers, or conditional
    * rendering are active. A TOP_OF_PIPE start timestamp on vdm_cs is
    * transferred onto the replacement CDM stream in hk_sync_replace_render(). */
   if (cmd->state.oq_pending_render ||
       gfx->occlusion.mode != AGX_VISIBILITY_MODE_NONE ||
       gfx->occlusion.active_count != 0 ||
       gfx->descriptors.root.draw.pipeline_stats_flags != 0 ||
       gfx->prims_generated_query[0] != 0 ||
       cmd->state.conditional.active ||
       cmd->sync.in_pass_marker_cs ||
       cmd->sync.pending_start_ts.handle ||
       vdm_cs->timestamp.end.handle ||
       vdm_cs->timestamp.vtx_end.handle) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_PASS_SHAPE);
      return false;
   }

   /* Secondaries replay into the primary, so a draw from one is a draw like
    * any other here. hk_CmdExecuteCommands() decides whether it may stay
    * deferred after the replay. */
   const struct hk_rendering_state *render = &gfx->render;
   if ((render->flags &
        (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)) ||
       render->view_mask != 0 || render->layer_count != 1 ||
       render->no_attachments || render->tilebuffer.nr_samples != 1) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_PASS_SHAPE);
      return false;
   }
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   bool uses_stencil = false;
   uint32_t stencil_w = 0, stencil_h = 0;
   if (!hk_fs2cs_render_ds_ok(render, dyn, &uses_stencil, &stencil_w,
                              &stencil_h)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DEPTH_STENCIL);
      return false;
   }
   if (render->color_att_count < 1 || render->color_att_count > HK_FS2CS_MAX_RTS) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_RT_COUNT);
      return false;
   }
   if (draw_idx > 0 && render->color_att_count != 1)
      return false;
   /* Refuse multi-draw whenever any draw uses read-only stencil so sparse
    * multi-draw passes stay on HW 3D (early-Z/S + tile-resident draws instead
    * of repeated CDM stencil fetches, visibility flushes, and tile RMW). */
   if (draw_idx > 0 && uses_stencil) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DEPTH_STENCIL);
      return false;
   }

   if (dyn->rs.rasterizer_discard_enable ||
       dyn->rs.polygon_mode != VK_POLYGON_MODE_FILL ||
       dyn->rs.conservative_mode !=
          VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT ||
       dyn->vp.viewport_count < 1 || dyn->vp.scissor_count < 1 ||
       dyn->cb.logic_op_enable || hk_discard_rect_count(dyn) ||
       dyn->ms.alpha_to_coverage_enable || dyn->ms.alpha_to_one_enable ||
       dyn->ms.rasterization_samples != VK_SAMPLE_COUNT_1_BIT ||
       dyn->ms.sample_locations_enable ||
       (dyn->ms.sample_mask & 1) == 0) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DYNAMIC_STATE);
      return false;
   }

   const bool supports_compressed_pbe =
      hk_chip_supports_compressed_storage_pbe(dev->dev.chip);
   bool any_load_clear = false;
   bool any_agx2_compressed = false;
   bool rt_agx2_compressed[HK_FS2CS_MAX_RTS] = {false};
   bool any_compressed = false;
   bool rt_compressed[HK_FS2CS_MAX_RTS] = {false};
   enum hk_fs2cs_block_fmt rt_block_fmts[HK_FS2CS_MAX_RTS] = {
      HK_FS2CS_BLOCK_NONE,
   };
   uint32_t rt_w = UINT32_MAX, rt_h = UINT32_MAX;
   uint32_t rt_ws[HK_FS2CS_MAX_RTS] = {0};
   uint32_t rt_hs[HK_FS2CS_MAX_RTS] = {0};
   enum pipe_format rt_fmts[HK_FS2CS_MAX_RTS] = {PIPE_FORMAT_NONE};
   for (unsigned i = 0; i < render->color_att_count; ++i) {
      if (!(dyn->cb.color_write_enables & BITFIELD_BIT(i))) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_WRITEMASK);
         return false;
      }
      if (dyn->cal.color_map[i] >= HK_FS2CS_MAX_RTS) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DYNAMIC_STATE);
         return false;
      }

      const struct hk_attachment *att = &render->color_att[i];
      if (!att->iview || att->resolve_mode != VK_RESOLVE_MODE_NONE ||
          att->store_op != VK_ATTACHMENT_STORE_OP_STORE ||
          !hk_fs2cs_attachment_layout_ok(att->layout,
                                         att->iview->vk.image->usage,
                                         att->feedback_loop,
                                         dyn->feedback_loops) ||
          (att->load_op != VK_ATTACHMENT_LOAD_OP_DONT_CARE &&
           att->load_op != VK_ATTACHMENT_LOAD_OP_CLEAR &&
           att->load_op != VK_ATTACHMENT_LOAD_OP_LOAD)) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_ATTACHMENT);
         return false;
      }
      if (draw_idx == 0 && att->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR)
         any_load_clear = true;

      const struct hk_image_view *iview = att->iview;
      const struct hk_image *image =
         container_of(iview->vk.image, struct hk_image, vk);
      for (unsigned j = 0; j < i; ++j) {
         const struct hk_image_view *prev = render->color_att[j].iview;
         if (iview->vk.image == prev->vk.image &&
             iview->vk.base_mip_level == prev->vk.base_mip_level &&
             iview->vk.base_array_layer == prev->vk.base_array_layer) {
            fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_ATTACHMENT);
            return false;
         }
      }
      if (image->vk.image_type != VK_IMAGE_TYPE_2D || image->vk.samples != 1 ||
          image->plane_count != 1 || iview->plane_count != 1 ||
          (image->vk.create_flags &
           (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
            VK_IMAGE_CREATE_SPARSE_ALIASED_BIT))) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_ATTACHMENT);
         return false;
      }

      rt_ws[i] = u_minify(image->vk.extent.width, iview->vk.base_mip_level);
      rt_hs[i] = u_minify(image->vk.extent.height, iview->vk.base_mip_level);
      rt_w = MIN2(rt_w, rt_ws[i]);
      rt_h = MIN2(rt_h, rt_hs[i]);

      const enum pipe_format rt_fmt = vk_format_to_pipe_format(iview->vk.format);
      if (rt_fmt == PIPE_FORMAT_NONE) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_ATTACHMENT);
         return false;
      }
      const struct ail_layout *layout = &image->planes[0].layout;
      if (agx_chip_native_agx3(dev->dev.chip)) {
         if (ail_is_level_logically_compressed(layout,
                                               iview->vk.base_mip_level) &&
             !att->g17p_uncompressed_eot) {
            const enum hk_fs2cs_block_fmt bfmt =
               hk_fs2cs_block_fmt_for_pipe(rt_fmt);
            if (render->color_att_count >
                   hk_fs2cs_block_store_max_rts(&dev->dev) ||
                !iview->planes[0].eot_pbe_valid ||
                layout->tiling != AIL_TILING_GPU ||
                layout->policy == AIL_LAYOUT_POLICY_M5 ||
                bfmt == HK_FS2CS_BLOCK_NONE) {
               fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_PBE);
               return false;
            }
            rt_compressed[i] = true;
            rt_block_fmts[i] = bfmt;
            any_compressed = true;
         }
      } else if (!supports_compressed_pbe &&
                 ail_is_level_logically_compressed(layout,
                                                   iview->vk.base_mip_level)) {
         if (!fs2cs_agx2_compressed_rt_ok(att, image, layout)) {
            fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_ATTACHMENT);
            return false;
         }
         rt_agx2_compressed[i] = true;
         any_agx2_compressed = true;
      }
      rt_fmts[i] = rt_fmt;
   }

   /* Draw shape: up to HK_FS2CS_MAX_TRIS total triangles across instances. */
   uint8_t topo = 0;
   uint32_t num_tris = 0;
   if (!fs2cs_draw_shape_ok(dyn->ia.primitive_topology, count, instance_count,
                            &topo, NULL, &num_tris)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DRAW_SHAPE);
      return false;
   }
   const bool primitive_restart = indexed && dyn->ia.primitive_restart_enable;

   struct hk_shader *vs = NULL, *fs = NULL;
   if (!hk_fs2cs_get_bound_shaders(cmd, &vs, &fs)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_SHADERS);
      return false;
   }

   /* The dispatch computes gl_FragCoord.z without the depth bias. Nothing else
    * shows the bias in a pass that leaves depth alone. */
   if (dyn->rs.depth_bias.enable && fs->b.info.varyings.fs.reads_z) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DYNAMIC_STATE);
      return false;
   }

   /* Evaluate per-RT blend and write-mask state against the bound FS outputs.
    * Attachments whose mapped output location is not written by the FS must
    * stay untouched (or take LOAD_OP_CLEAR only), so treat them as write_mask 0
    * with no blending or dst RMW. */
   bool any_blend_or_mask = false;
   bool any_block_store = false;
   bool rt_block_store[HK_FS2CS_MAX_RTS] = {false};
   uint8_t rt_dst_mask = 0;
   uint8_t rt_blend_mask = 0;
   for (unsigned i = 0; i < render->color_att_count; ++i) {
      const bool rt_written =
         hk_fs2cs_rt_written(&fs->info.fs.epilog_key, dyn->cal.color_map[i]);
      const struct vk_color_blend_attachment_state *cb = &dyn->cb.attachments[i];
      if (rt_written && !fs2cs_blend_state_ok(cb, rt_fmts[i])) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_BLEND);
         return false;
      }
      const uint8_t req_mask = format_channel_mask(rt_fmts[i]);
      const uint8_t eff_mask = rt_written ? (cb->write_mask & req_mask) : 0;
      const bool partial_mask = eff_mask != req_mask;
      const bool rt_blend = rt_written && cb->blend_enable && eff_mask != 0;
      if (rt_blend)
         rt_blend_mask |= BITFIELD_BIT(i);
      if (eff_mask != 0 && (rt_blend || partial_mask)) {
         any_blend_or_mask = true;
         rt_dst_mask |= BITFIELD_BIT(i);
      }

      if (rt_compressed[i]) {
         if (render->color_att_count == 2 && eff_mask == 0 &&
             render->color_att[i].load_op == VK_ATTACHMENT_LOAD_OP_LOAD) {
            rt_block_fmts[i] = HK_FS2CS_BLOCK_NONE;
         } else {
            rt_block_store[i] = true;
            any_block_store = true;
         }
      }
   }
   if (any_compressed && render->color_att_count == 2 &&
       fs2cs_views_may_alias(render->color_att[0].iview,
                             render->color_att[1].iview)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_ATTACHMENT);
      return false;
   }
   if (any_block_store) {
      if (render->color_att_count == 2 &&
          (rt_ws[0] != rt_ws[1] || rt_hs[0] != rt_hs[1])) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_ATTACHMENT);
         return false;
      }
      if (!fs2cs_block_fmts_fit(render->color_att_count, rt_block_fmts)) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_PBE);
         return false;
      }
   }
   /* Early pixel-budget check before copying saved_dyn so oversized passes
    * fall straight through to the normal VDM path without mid-pass flush cost.
    * hk_fs2cs_execute_pending() knows what is around the pass, and applies the
    * lower limit of a pass on its own. */
   const int32_t ra_x0 = CLAMP(render->area.offset.x, 0, (int32_t)rt_w);
   const int32_t ra_y0 = CLAMP(render->area.offset.y, 0, (int32_t)rt_h);
   const int32_t ra_x1 =
      CLAMP((int64_t)render->area.offset.x + render->area.extent.width,
            ra_x0, (int64_t)rt_w);
   const int32_t ra_y1 =
      CLAMP((int64_t)render->area.offset.y + render->area.extent.height,
            ra_y0, (int64_t)rt_h);

   if (uses_stencil &&
       (stencil_w < (uint32_t)ra_x1 || stencil_h < (uint32_t)ra_y1)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DEPTH_STENCIL);
      return false;
   }

   if (any_agx2_compressed &&
       !fs2cs_agx2_compressed_area_ok(render, rt_agx2_compressed,
                                      render->color_att_count, ra_x0, ra_y0,
                                      ra_x1, ra_y1)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_PASS_SHAPE);
      return false;
   }

   /* Keep 1-draw non-blended 4-vert strip/fan and 3-vert indexed AGX3B
    * compressed block-store RMW passes on HW 3D so passes stay bit-exact
    * with compressed siblings (issue #3426). Blended / partial-mask RMW,
    * >2-tri draws, instanced draws, and multi-draw passes execute through
    * the ordered multi-triangle loop. */
   uint64_t block_reject_sig = 0;
   if (any_block_store) {
      const bool ra_aligned = hk_g17p_block_upload_region_aligned(
         rt_w, rt_h, ra_x0, ra_y0, (uint32_t)(ra_x1 - ra_x0),
         (uint32_t)(ra_y1 - ra_y0));
      bool any_block_load = false;
      for (unsigned i = 0; i < render->color_att_count; ++i) {
         if (!rt_block_store[i])
            continue;
         const bool att_load =
            draw_idx > 0 ||
            render->color_att[i].load_op == VK_ATTACHMENT_LOAD_OP_LOAD;
         if (att_load || !ra_aligned) {
            any_block_load = true;
            rt_dst_mask |= BITFIELD_BIT(i);
         }
      }
      if (draw_idx == 0 && any_block_load && !any_blend_or_mask &&
          instance_count == 1 &&
          ((num_tris == 2 && !indexed && count == 4) ||
           (indexed && count == 3))) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DRAW_SHAPE);
         return false;
      }
   }
   const bool pass_has_pending_clear =
      cmd->state.fs2cs.pending_clear &&
      !cmd->state.fs2cs.pending_clear_from_begin_rendering;
   const bool has_pending_clear = draw_idx == 0 && pass_has_pending_clear;
   const bool any_dst_read = rt_dst_mask != 0 || any_blend_or_mask;
   const bool block_no_cprog_rmw =
      any_block_store && !agx_dev_native_compute_preamble(&dev->dev) &&
      any_dst_read && (indexed || num_tris > 1 || count != 3);
   const bool multi_tri = fs2cs_needs_multi_tri(
      topo, count, instance_count, num_tris, block_no_cprog_rmw);
   if (any_block_store) {
      const bool fs_ok =
         render->color_att_count == 1
            ? hk_fs2cs_block_store_fs_ok_for_dev(&dev->dev,
                                                 fs->b.info.nr_gprs,
                                                 multi_tri)
            : hk_fs2cs_block_store_2mrt_fs_ok(fs->b.info.nr_gprs);
      if (!fs_ok) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_COMPILE);
         return false;
      }
      block_reject_sig = fs2cs_block_reject_sig(
         vs->fs2cs_id, render->color_att_count, rt_block_fmts, rt_dst_mask,
         rt_blend_mask, multi_tri, uses_stencil, has_pending_clear,
         primitive_restart);
      if (fs2cs_block_reject_hit(fs, block_reject_sig)) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_COMPILE);
         return false;
      }
   }
   int32_t disp_x0, disp_y0, disp_x1, disp_y1;
   if (any_load_clear) {
      disp_x0 = ra_x0;
      disp_y0 = ra_y0;
      disp_x1 = ra_x1;
      disp_y1 = ra_y1;
   } else {
      const VkRect2D sc = dyn->vp.scissors[0];
      const int32_t sc_x0 = CLAMP(sc.offset.x, ra_x0, ra_x1);
      const int32_t sc_y0 = CLAMP(sc.offset.y, ra_y0, ra_y1);
      const int32_t sc_x1 =
         CLAMP((int64_t)sc.offset.x + sc.extent.width, sc_x0, (int64_t)ra_x1);
      const int32_t sc_y1 =
         CLAMP((int64_t)sc.offset.y + sc.extent.height, sc_y0, (int64_t)ra_y1);
      const VkViewport vp = dyn->vp.viewports[0];
      unsigned vpx0, vpy0, vpx1, vpy1;
      hk_fs2cs_viewport_pixel_range(vp.x, vp.width, ra_x1, &vpx0, &vpx1);
      hk_fs2cs_viewport_pixel_range(vp.y, vp.height, ra_y1, &vpy0, &vpy1);
      disp_x0 = CLAMP((int32_t)vpx0, sc_x0, sc_x1);
      disp_y0 = CLAMP((int32_t)vpy0, sc_y0, sc_y1);
      disp_x1 = CLAMP((int32_t)vpx1, disp_x0, sc_x1);
      disp_y1 = CLAMP((int32_t)vpy1, disp_y0, sc_y1);
      if (has_pending_clear) {
         const int32_t cx0 = cmd->state.fs2cs.pending_clear_x0;
         const int32_t cy0 = cmd->state.fs2cs.pending_clear_y0;
         const int32_t cx1 = cmd->state.fs2cs.pending_clear_x1;
         const int32_t cy1 = cmd->state.fs2cs.pending_clear_y1;
         if (disp_x1 > disp_x0 && disp_y1 > disp_y0) {
            disp_x0 = MIN2(disp_x0, cx0);
            disp_y0 = MIN2(disp_y0, cy0);
            disp_x1 = MAX2(disp_x1, cx1);
            disp_y1 = MAX2(disp_y1, cy1);
         } else {
            disp_x0 = cx0;
            disp_y0 = cy0;
            disp_x1 = cx1;
            disp_y1 = cy1;
         }
      }
   }
   const uint32_t disp_w = (uint32_t)MAX2(disp_x1 - disp_x0, 0);
   const uint32_t disp_h = (uint32_t)MAX2(disp_y1 - disp_y0, 0);
   if (disp_w == 0 || disp_h == 0) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DRAW_SHAPE);
      return false;
   }
   const uint64_t pixels = (uint64_t)disp_w * (uint64_t)disp_h;
   if (any_block_store && pixels > 65536u &&
       fs2cs_block_reject_hit(fs, block_reject_sig |
                                     FS2CS_BLOCK_REJECT_TXD_LARGE)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_TXD);
      return false;
   }
   const uint32_t next_draw_count = draw_idx + 1u;
   const uint64_t defer_max_px =
      draw_idx > 0
         ? (uint64_t)HK_FS2CS_MULTIDRAW_MAX_PIXELS
         : (uses_stencil ? MIN2(hk_fs2cs_max_pixels(dev->dev.chip),
                                (uint64_t)HK_FS2CS_STENCIL_MAX_PIXELS)
                         : hk_fs2cs_max_pixels(dev->dev.chip));
   if (pixels > defer_max_px) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_MAX_PIXELS);
      return false;
   }
   /* With one triangle, the loop has nothing to repeat. */
   if (multi_tri && num_tris > 1 &&
       pixels * num_tris > HK_FS2CS_MULTI_TRI_MAX_PIXEL_TRIS) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_MAX_PIXELS);
      return false;
   }
   const bool pass_tiny_blend_quad =
      draw_idx == 0
         ? (hk_fs2cs_tiny_blend_quad_prefers_render(dev->dev.chip, num_tris,
                                                    any_blend_or_mask,
                                                    pixels) &&
            !fs2cs_dispatches_tiny_quads())
         : cmd->state.fs2cs.tiny_blend_quad;
   if (pass_tiny_blend_quad) {
      const bool prev_cdm_ok = fs2cs_prev_cdm_has_capacity(
         cmd, dev, vdm_cs, next_draw_count, uses_stencil);
      if (pass_has_pending_clear || !prev_cdm_ok) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_BLEND);
         return false;
      }
   }

   if (draw_idx > 0) {
      if (!fs2cs_capture_last_draw_state(cmd))
         return false;

      struct hk_fs2cs_draw_snap *snap =
         &cmd->state.fs2cs.multidraw->draws[draw_idx];
      snap->indexed = indexed;
      snap->count = count;
      snap->instance_count = instance_count;
      snap->first = first;
      snap->vertex_offset = vertex_offset;
      snap->first_instance = first_instance;
      snap->saved_dyn_gen = dyn->generation;
      snap->saved_dyn = *dyn;
      if (dyn->vi) {
         snap->saved_vi = *dyn->vi;
         snap->saved_dyn.vi = &snap->saved_vi;
         snap->has_saved_vi = true;
      } else {
         snap->has_saved_vi = false;
      }
      snap->state_captured = false;
      cmd->state.fs2cs.draw_count = (uint8_t)next_draw_count;
      cmd->state.fs2cs.last_draw_captured = false;
      return true;
   }

   /* Snapshot dynamic graphics state and defer draw until EndRendering. */
   cmd->state.fs2cs.pending = true;
   cmd->state.fs2cs.merge_follows = false;
   cmd->state.fs2cs.stream_follows = false;
   cmd->state.fs2cs.compute_follows = false;
   cmd->state.fs2cs.tiny_blend_quad = pass_tiny_blend_quad;
   cmd->state.fs2cs.indexed = indexed;
   cmd->state.fs2cs.count = count;
   cmd->state.fs2cs.instance_count = instance_count;
   cmd->state.fs2cs.first = first;
   cmd->state.fs2cs.vertex_offset = vertex_offset;
   cmd->state.fs2cs.first_instance = first_instance;
   cmd->state.fs2cs.draw_count = 1;
   cmd->state.fs2cs.last_draw_captured = false;
   cmd->state.fs2cs.multidraw_eligible =
      !cmd->state.fs2cs.in_secondary_exec &&
      render->color_att_count == 1 && !any_agx2_compressed &&
      !uses_stencil &&
      pixels <= HK_FS2CS_MULTIDRAW_MAX_PIXELS &&
      !gfx->descriptors.push_active;
   cmd->state.fs2cs.saved_dyn_gen = dyn->generation;
   cmd->state.fs2cs.saved_dyn = *dyn;
   if (dyn->vi) {
      cmd->state.fs2cs.saved_vi = *dyn->vi;
      cmd->state.fs2cs.saved_dyn.vi = &cmd->state.fs2cs.saved_vi;
      cmd->state.fs2cs.has_saved_vi = true;
   } else {
      cmd->state.fs2cs.has_saved_vi = false;
   }

   return true;
}

void
hk_fs2cs_before_state_change_slow(struct hk_cmd_buffer *cmd)
{
   if (!cmd->state.fs2cs.pending)
      return;

   if (!cmd->state.fs2cs.multidraw_eligible ||
       cmd->state.fs2cs.holds_secondary_state ||
       cmd->state.fs2cs.draw_count == 0 ||
       cmd->state.fs2cs.draw_count > HK_FS2CS_MAX_DRAWS) {
      hk_fs2cs_flush_pending_slow(cmd);
      return;
   }

   if (!cmd->state.fs2cs.last_draw_captured &&
       !fs2cs_capture_last_draw_state(cmd)) {
      hk_fs2cs_flush_pending_slow(cmd);
   }
}

/* The deferred draw is recorded: do the invalidation that
 * hk_CmdExecuteCommands() left for later. */
static void
fs2cs_release_secondary_state(struct hk_cmd_buffer *cmd)
{
   assert(!cmd->state.fs2cs.pending);
   if (likely(!cmd->state.fs2cs.holds_secondary_state))
      return;

   cmd->state.fs2cs.holds_secondary_state = false;
   hk_cmd_invalidate_graphics_state(cmd);
}

static inline void
fs2cs_emit_deferred_clear(struct hk_cmd_buffer *cmd,
                          const VkClearAttachment *att,
                          const VkClearRect *rect, bool from_begin_rendering)
{
   if (from_begin_rendering) {
      cmd->in_begin_rendering_clear = true;
      hk_cmd_clear_attachments_emit(cmd, 1, att, 1, rect);
      cmd->in_begin_rendering_clear = false;
   } else {
      hk_cmd_clear_attachments_emit(cmd, 1, att, 1, rect);
   }
}

void
hk_fs2cs_fold_pending_clear(struct hk_cmd_buffer *cmd)
{
   struct hk_fs2cs_pending *p = &cmd->state.fs2cs;
   if (p->pending || !p->pending_clear ||
       p->pending_clear_from_begin_rendering)
      return;

   if (hk_try_fold_clear_rect(cmd, &p->pending_clear_att,
                              &p->pending_clear_rect))
      p->pending_clear = false;
}

void
hk_fs2cs_flush_pending_slow(struct hk_cmd_buffer *cmd)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const bool had_draw = cmd->state.fs2cs.pending;
   const bool had_clear = cmd->state.fs2cs.pending_clear;
   if (!had_draw && !had_clear)
      return;

   const bool clear_from_begin =
      cmd->state.fs2cs.pending_clear_from_begin_rendering;
   const VkClearAttachment clear_att = cmd->state.fs2cs.pending_clear_att;
   const VkClearRect clear_rect = cmd->state.fs2cs.pending_clear_rect;
   cmd->state.fs2cs.pending_clear = false;
   cmd->state.fs2cs.pending_clear_from_begin_rendering = false;

   if (!had_draw) {
      fs2cs_emit_deferred_clear(cmd, &clear_att, &clear_rect, clear_from_begin);
      return;
   }

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_FLUSHED_MIDPASS);

   const uint32_t draw_count = cmd->state.fs2cs.draw_count;
   const bool has_captured =
      cmd->state.fs2cs.last_draw_captured || draw_count > 1;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   if (!has_captured || !cmd->state.fs2cs.multidraw) {
      /* Take local copies before clearing pending so replaying cannot recurse. */
      const bool indexed = cmd->state.fs2cs.indexed;
      const uint32_t count = cmd->state.fs2cs.count;
      const uint32_t instance_count = cmd->state.fs2cs.instance_count;
      const uint32_t first = cmd->state.fs2cs.first;
      const int32_t vertex_offset = cmd->state.fs2cs.vertex_offset;
      const uint32_t first_instance = cmd->state.fs2cs.first_instance;
      const uint64_t saved_gen = cmd->state.fs2cs.saved_dyn_gen;
      const bool dyn_changed = dyn->generation != saved_gen;
      cmd->state.fs2cs.pending = false;
      cmd->state.fs2cs.tiny_blend_quad = false;
      cmd->state.fs2cs.draw_count = 0;
      cmd->state.fs2cs.multidraw_eligible = false;
      cmd->state.fs2cs.last_draw_captured = false;

      if (had_clear &&
          (clear_from_begin ||
           !hk_try_fold_clear_rect(cmd, &clear_att, &clear_rect)))
         fs2cs_emit_deferred_clear(cmd, &clear_att, &clear_rect,
                                   clear_from_begin);

      struct vk_dynamic_graphics_state cur_dyn;
      struct vk_vertex_input_state cur_vi;
      bool cur_has_vi = false;

      if (unlikely(dyn_changed)) {
         cur_dyn = *dyn;
         if (dyn->vi) {
            cur_vi = *dyn->vi;
            cur_has_vi = true;
         }
         *dyn = cmd->state.fs2cs.saved_dyn;
         if (cmd->state.fs2cs.has_saved_vi) {
            gfx->_dynamic_vi = cmd->state.fs2cs.saved_vi;
            dyn->vi = &gfx->_dynamic_vi;
         }
         vk_dynamic_graphics_state_dirty_all(dyn);
         dyn->generation++;
      }

      if (instance_count <= 1) {
         hk_fs2cs_replay_draw(cmd, indexed, count, first, vertex_offset,
                              first_instance);
      } else {
         hk_fs2cs_replay_draw_instanced(cmd, indexed, count, instance_count,
                                        first, vertex_offset, first_instance);
      }

      if (unlikely(dyn_changed)) {
         *dyn = cur_dyn;
         if (cur_has_vi) {
            gfx->_dynamic_vi = cur_vi;
            dyn->vi = &gfx->_dynamic_vi;
         }
         vk_dynamic_graphics_state_dirty_all(dyn);
         dyn->generation++;
      }

      fs2cs_release_secondary_state(cmd);
      return;
   }

   /* Multi-draw or post-draw state-captured fallback replay: save live
    * graphics state, replay any deferred clear and draws 0..draw_count-1 in
    * order with their exact captured state, then restore live graphics state. */
   struct hk_fs2cs_multidraw *md = cmd->state.fs2cs.multidraw;
   struct hk_api_shader *live_vs = gfx->shaders[MESA_SHADER_VERTEX];
   struct hk_api_shader *live_fs = gfx->shaders[MESA_SHADER_FRAGMENT];
   struct hk_fs2cs_desc_snap live_desc;
   fs2cs_save_desc_snap(&gfx->descriptors, &live_desc);
   struct hk_addr_range live_vb[AGX_MAX_VBUFS];
   memcpy(live_vb, gfx->vb, sizeof(live_vb));
   const uint32_t live_bound_vb_mask = gfx->bound_vb_mask;
   const struct hk_index_buffer_state live_index = gfx->index;
   struct vk_dynamic_graphics_state live_dyn = *dyn;
   struct vk_vertex_input_state live_vi;
   bool live_has_vi = false;
   if (dyn->vi) {
      live_vi = *dyn->vi;
      live_has_vi = true;
   }

   cmd->state.fs2cs.pending = false;
   cmd->state.fs2cs.tiny_blend_quad = false;
   cmd->state.fs2cs.draw_count = 0;
   cmd->state.fs2cs.multidraw_eligible = false;
   cmd->state.fs2cs.last_draw_captured = false;

   if (had_clear &&
       (clear_from_begin ||
        !hk_try_fold_clear_rect(cmd, &clear_att, &clear_rect)))
      fs2cs_emit_deferred_clear(cmd, &clear_att, &clear_rect, clear_from_begin);

   for (uint32_t d = 0; d < draw_count; ++d) {
      const struct hk_fs2cs_draw_snap *snap = &md->draws[d];
      if (snap->state_captured) {
         hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_VERTEX, snap->vs_api);
         hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, snap->fs_api);
         fs2cs_restore_gfx_desc_snap(gfx, &snap->desc);
         memcpy(gfx->vb, snap->vb, sizeof(gfx->vb));
         gfx->bound_vb_mask = snap->bound_vb_mask;
         gfx->dirty |= HK_DIRTY_VB;
         gfx->vertex_buffer_generation++;
         gfx->index = snap->index;
      } else {
         hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_VERTEX, live_vs);
         hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, live_fs);
         fs2cs_restore_gfx_desc_snap(gfx, &live_desc);
         memcpy(gfx->vb, live_vb, sizeof(gfx->vb));
         gfx->bound_vb_mask = live_bound_vb_mask;
         gfx->dirty |= HK_DIRTY_VB;
         gfx->vertex_buffer_generation++;
         gfx->index = live_index;
      }

      *dyn = snap->saved_dyn;
      if (snap->has_saved_vi) {
         gfx->_dynamic_vi = snap->saved_vi;
         dyn->vi = &gfx->_dynamic_vi;
      }
      vk_dynamic_graphics_state_dirty_all(dyn);
      dyn->generation++;

      if (snap->instance_count <= 1) {
         hk_fs2cs_replay_draw(cmd, snap->indexed, snap->count, snap->first,
                              snap->vertex_offset, snap->first_instance);
      } else {
         hk_fs2cs_replay_draw_instanced(cmd, snap->indexed, snap->count,
                                        snap->instance_count, snap->first,
                                        snap->vertex_offset,
                                        snap->first_instance);
      }
   }

   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_VERTEX, live_vs);
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, live_fs);
   fs2cs_restore_gfx_desc_snap(gfx, &live_desc);
   memcpy(gfx->vb, live_vb, sizeof(gfx->vb));
   gfx->bound_vb_mask = live_bound_vb_mask;
   gfx->dirty |= HK_DIRTY_VB;
   gfx->vertex_buffer_generation++;
   gfx->index = live_index;
   *dyn = live_dyn;
   if (live_has_vi) {
      gfx->_dynamic_vi = live_vi;
      dyn->vi = &gfx->_dynamic_vi;
   }
   vk_dynamic_graphics_state_dirty_all(dyn);
   dyn->generation++;

   fs2cs_release_secondary_state(cmd);
}

/*
 * Whether a pass should run as a dispatch depends on what comes after it:
 *
 *  - If the next pass continues its tile pass (hk_m5_pass_merge_begin()), the two
 *    are one render. As dispatches, both store the target, and the second waits
 *    for the first. A pass that ran as a dispatch leaves nothing to continue.
 *  - If other work follows in the same compute stream, a dispatch saves more
 *    time than on its own (hk_fs2cs_max_pixels_for_stream()).
 *
 * So the driver holds the end of a pass with a deferred draw until it knows.
 * Until then, the pass stays open for the driver, vkCmdPipelineBarrier2() and
 * the commands that set state wait in vk.cmd_queue, and any other command first
 * ends the pass and records those that wait. All of them are recorded in the
 * order of the application, so nothing else has to know of this.
 */

/* Whether the next pass looks like it can run as a dispatch, too. Its draws are
 * not known yet. Keep depth/stencil-bound followers excluded here: a following
 * depth-LOAD geometry pass would otherwise falsely raise the previous pass's
 * standalone pixel cap on AGX3D without coalescing. */
static bool
fs2cs_may_follow(const struct hk_device *dev, const VkRenderingInfo *next)
{
   if ((next->flags &
        (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)) ||
       next->viewMask != 0 || next->layerCount != 1 ||
       next->colorAttachmentCount < 1 ||
       next->colorAttachmentCount > HK_FS2CS_MAX_RTS ||
       (next->pDepthAttachment && next->pDepthAttachment->imageView) ||
       (next->pStencilAttachment && next->pStencilAttachment->imageView))
      return false;

   for (uint32_t i = 0; i < next->colorAttachmentCount; ++i) {
      const VkRenderingAttachmentInfo *att = &next->pColorAttachments[i];
      VK_FROM_HANDLE(hk_image_view, iview, att->imageView);
      if (!iview || iview->vk.image->samples != 1 ||
          att->resolveMode != VK_RESOLVE_MODE_NONE ||
          att->storeOp != VK_ATTACHMENT_STORE_OP_STORE)
         return false;
   }

   const VkExtent2D extent = next->renderArea.extent;
   return (uint64_t)extent.width * extent.height <=
          hk_fs2cs_max_pixels(dev->dev.chip);
}

/* vk_command_buffer::defer_cmd while the end of a pass is held. */
static bool
fs2cs_defer_cmd(struct vk_command_buffer *vk_cmd, enum vk_cmd_type type)
{
   struct hk_cmd_buffer *cmd = container_of(vk_cmd, struct hk_cmd_buffer, vk);

   switch (type) {
   case VK_CMD_BIND_PIPELINE:
   case VK_CMD_BIND_SHADERS_EXT:
   case VK_CMD_BIND_DESCRIPTOR_SETS:
   case VK_CMD_BIND_DESCRIPTOR_SETS2:
   case VK_CMD_BIND_DESCRIPTOR_BUFFERS_EXT:
   case VK_CMD_BIND_DESCRIPTOR_BUFFER_EMBEDDED_SAMPLERS_EXT:
   case VK_CMD_BIND_DESCRIPTOR_BUFFER_EMBEDDED_SAMPLERS2_EXT:
   case VK_CMD_SET_DESCRIPTOR_BUFFER_OFFSETS_EXT:
   case VK_CMD_SET_DESCRIPTOR_BUFFER_OFFSETS2_EXT:
   case VK_CMD_PUSH_DESCRIPTOR_SET:
   case VK_CMD_PUSH_DESCRIPTOR_SET2:
   case VK_CMD_PUSH_DESCRIPTOR_SET_WITH_TEMPLATE:
   case VK_CMD_PUSH_DESCRIPTOR_SET_WITH_TEMPLATE2:
   case VK_CMD_PUSH_CONSTANTS:
   case VK_CMD_PUSH_CONSTANTS2:
   case VK_CMD_BIND_INDEX_BUFFER:
   case VK_CMD_BIND_INDEX_BUFFER2:
   case VK_CMD_BIND_VERTEX_BUFFERS:
   case VK_CMD_BIND_VERTEX_BUFFERS2:
   case VK_CMD_SET_VERTEX_INPUT_EXT:
   case VK_CMD_SET_PRIMITIVE_TOPOLOGY:
   case VK_CMD_SET_PRIMITIVE_RESTART_ENABLE:
   case VK_CMD_SET_PRIMITIVE_RESTART_INDEX_EXT:
   case VK_CMD_SET_PATCH_CONTROL_POINTS_EXT:
   case VK_CMD_SET_TESSELLATION_DOMAIN_ORIGIN_EXT:
   case VK_CMD_SET_VIEWPORT:
   case VK_CMD_SET_VIEWPORT_WITH_COUNT:
   case VK_CMD_SET_SCISSOR:
   case VK_CMD_SET_SCISSOR_WITH_COUNT:
   case VK_CMD_SET_DEPTH_CLIP_ENABLE_EXT:
   case VK_CMD_SET_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT:
   case VK_CMD_SET_DEPTH_CLAMP_ENABLE_EXT:
   case VK_CMD_SET_DEPTH_CLAMP_RANGE_EXT:
   case VK_CMD_SET_RASTERIZER_DISCARD_ENABLE:
   case VK_CMD_SET_RASTERIZATION_STREAM_EXT:
   case VK_CMD_SET_POLYGON_MODE_EXT:
   case VK_CMD_SET_CULL_MODE:
   case VK_CMD_SET_FRONT_FACE:
   case VK_CMD_SET_CONSERVATIVE_RASTERIZATION_MODE_EXT:
   case VK_CMD_SET_EXTRA_PRIMITIVE_OVERESTIMATION_SIZE_EXT:
   case VK_CMD_SET_PROVOKING_VERTEX_MODE_EXT:
   case VK_CMD_SET_LINE_WIDTH:
   case VK_CMD_SET_LINE_RASTERIZATION_MODE_EXT:
   case VK_CMD_SET_LINE_STIPPLE:
   case VK_CMD_SET_LINE_STIPPLE_ENABLE_EXT:
   case VK_CMD_SET_DEPTH_BIAS:
   case VK_CMD_SET_DEPTH_BIAS2_EXT:
   case VK_CMD_SET_DEPTH_BIAS_ENABLE:
   case VK_CMD_SET_RASTERIZATION_SAMPLES_EXT:
   case VK_CMD_SET_SAMPLE_MASK_EXT:
   case VK_CMD_SET_SAMPLE_LOCATIONS_EXT:
   case VK_CMD_SET_SAMPLE_LOCATIONS_ENABLE_EXT:
   case VK_CMD_SET_ALPHA_TO_COVERAGE_ENABLE_EXT:
   case VK_CMD_SET_ALPHA_TO_ONE_ENABLE_EXT:
   case VK_CMD_SET_FRAGMENT_SHADING_RATE_KHR:
   case VK_CMD_SET_DEPTH_TEST_ENABLE:
   case VK_CMD_SET_DEPTH_WRITE_ENABLE:
   case VK_CMD_SET_DEPTH_COMPARE_OP:
   case VK_CMD_SET_DEPTH_BOUNDS:
   case VK_CMD_SET_DEPTH_BOUNDS_TEST_ENABLE:
   case VK_CMD_SET_STENCIL_TEST_ENABLE:
   case VK_CMD_SET_STENCIL_OP:
   case VK_CMD_SET_STENCIL_COMPARE_MASK:
   case VK_CMD_SET_STENCIL_WRITE_MASK:
   case VK_CMD_SET_STENCIL_REFERENCE:
   case VK_CMD_SET_LOGIC_OP_EXT:
   case VK_CMD_SET_LOGIC_OP_ENABLE_EXT:
   case VK_CMD_SET_COLOR_BLEND_ENABLE_EXT:
   case VK_CMD_SET_COLOR_BLEND_EQUATION_EXT:
   case VK_CMD_SET_COLOR_BLEND_ADVANCED_EXT:
   case VK_CMD_SET_COLOR_WRITE_MASK_EXT:
   case VK_CMD_SET_COLOR_WRITE_ENABLE_EXT:
   case VK_CMD_SET_BLEND_CONSTANTS:
   case VK_CMD_SET_ATTACHMENT_FEEDBACK_LOOP_ENABLE_EXT:
   case VK_CMD_BEGIN_DEBUG_UTILS_LABEL_EXT:
   case VK_CMD_END_DEBUG_UTILS_LABEL_EXT:
   case VK_CMD_INSERT_DEBUG_UTILS_LABEL_EXT:
      return true;

   /* These get here again as vkCmdPipelineBarrier2() and vkCmdBeginRendering(),
    * which see to the held end themselves (hk_fs2cs_hold_barrier(),
    * hk_CmdBeginRendering()). */
   case VK_CMD_PIPELINE_BARRIER:
   case VK_CMD_PIPELINE_BARRIER2:
   case VK_CMD_BEGIN_RENDER_PASS:
   case VK_CMD_BEGIN_RENDER_PASS2:
   case VK_CMD_BEGIN_RENDERING:
      return false;

   case VK_CMD_DISPATCH:
   case VK_CMD_DISPATCH_BASE:
   case VK_CMD_DISPATCH_INDIRECT:
   case VK_CMD_DISPATCH_INDIRECT2_KHR:
      hk_fs2cs_release_end_slow(cmd, NULL, true);
      return false;

   default:
      hk_fs2cs_release_end_slow(cmd, NULL, false);
      return false;
   }
}

/* Returns whether the end of the pass waits. */
bool
hk_fs2cs_hold_end(struct hk_cmd_buffer *cmd)
{
   struct hk_fs2cs_pending *p = &cmd->state.fs2cs;
   assert((p->pending || p->pending_clear) && !p->end_held);
   assert(cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   if (vk_command_buffer_has_error(&cmd->vk))
      return false;

   if (!cmd->vk.cmd_queue.ctx) {
      vk_cmd_queue_init(&cmd->vk.cmd_queue);
      if (!cmd->vk.cmd_queue.ctx)
         return false;
   }
   assert(list_is_empty(&cmd->vk.cmd_queue.cmds));

   p->end_held = true;
   p->held_render_pass = cmd->vk.render_pass;
   p->held_subpass_idx = cmd->vk.subpass_idx;
   p->held_barriers = 0;
   p->held_rp_barriers = 0;
   cmd->vk.defer_cmd = fs2cs_defer_cmd;
   return true;
}

/* Returns whether the barrier waits. If not, the pass has ended, and the caller
 * records the barrier. */
bool
hk_fs2cs_hold_barrier(struct hk_cmd_buffer *cmd, const VkDependencyInfo *info)
{
   struct hk_fs2cs_pending *p = &cmd->state.fs2cs;
   assert(p->end_held);
   if (info->pNext || p->held_barriers == 8 * sizeof(p->held_rp_barriers)) {
      hk_fs2cs_release_end_slow(cmd, NULL, false);
      return false;
   }

   if (!vk_enqueue_cmd_pipeline_barrier2(&cmd->vk.cmd_queue, info)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return true;
   }
   if (cmd->vk.runtime_rp_barrier)
      p->held_rp_barriers |= BITFIELD_BIT(p->held_barriers);
   p->held_barriers++;
   return true;
}

/* Records the commands that waited for the end of the pass. */
static void
fs2cs_record_held(struct hk_cmd_buffer *cmd)
{
   struct vk_cmd_queue *queue = &cmd->vk.cmd_queue;
   if (list_is_empty(&queue->cmds))
      return;

   const struct vk_device_dispatch_table *disp =
      cmd->vk.base.device->command_dispatch_table;
   const uint32_t rp_barriers = cmd->state.fs2cs.held_rp_barriers;
   const bool runtime_rp_barrier = cmd->vk.runtime_rp_barrier;
   uint32_t barrier = 0;
   list_for_each_entry_safe(struct vk_cmd_queue_entry, entry, &queue->cmds,
                            cmd_link) {
      struct vk_cmd_queue one;
      list_inithead(&one.cmds);
      list_del(&entry->cmd_link);
      list_addtail(&entry->cmd_link, &one.cmds);
      cmd->vk.runtime_rp_barrier = entry->type == VK_CMD_PIPELINE_BARRIER2 &&
                                   (rp_barriers & BITFIELD_BIT(barrier++));
      vk_cmd_queue_execute(&one, hk_cmd_buffer_to_handle(cmd), disp);
   }
   cmd->vk.runtime_rp_barrier = runtime_rp_barrier;
   vk_cmd_queue_reset(queue);
}

/* Whether a held empty clear-only pass (Pass A) may retire its unused VDM and
 * carry its deferred clear directly into the immediately following LOAD_OP_LOAD
 * pass (Pass B) on the exact same single color attachment. */
static bool
fs2cs_can_carry_pending_clear(struct hk_cmd_buffer *cmd,
                              const VkRenderingInfo *next)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct hk_fs2cs_pending *p = &cmd->state.fs2cs;
   if (!next || !dev || !hk_fs2cs_supported_chip(dev->dev.chip))
      return false;
   if (p->pending || !p->pending_clear || p->in_secondary_exec)
      return false;
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY || cmd->in_meta ||
       cmd->state.coalescing_clear_vdm || !cmd->sync.in_pass ||
       vk_command_buffer_has_error(&cmd->vk))
      return false;
   if (cmd->state.deferred_clear_count || cmd->undef_contents.count)
      return false;

   struct hk_cs *vdm_cs = cmd->current_cs.gfx;
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   if (!vdm_cs || vdm_cs != cmd->sync.pass_vdm || vdm_cs->stats.cmds != 0 ||
       !vdm_cs->g17p_pass_begins || vdm_cs->m5_continued_pass ||
       cmd->current_cs.pre_gfx || cmd->current_cs.post_gfx ||
       cmd->sync.lead_ts_vdm == vdm_cs ||
       cmd->state.oq_pending_render ||
       gfx->occlusion.mode != AGX_VISIBILITY_MODE_NONE ||
       gfx->occlusion.active_count != 0 ||
       gfx->descriptors.root.draw.pipeline_stats_flags != 0 ||
       gfx->prims_generated_query[0] != 0 ||
       cmd->state.conditional.active ||
       cmd->sync.in_pass_marker_cs ||
       cmd->sync.pending_start_ts.handle ||
       vdm_cs->timestamp.start.handle || vdm_cs->timestamp.start.event ||
       vdm_cs->timestamp.end.handle || vdm_cs->timestamp.end.event ||
       vdm_cs->timestamp.vtx_end.handle || vdm_cs->timestamp.vtx_end.event)
      return false;

   const struct hk_rendering_state *render = &gfx->render;
   if ((render->flags &
        (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)) ||
       render->view_mask != 0 || render->layer_count != 1 ||
       render->no_attachments || render->tilebuffer.nr_samples != 1 ||
       render->color_att_count != 1 || render->color_written != 0 ||
       render->color_tib_touched || render->tilebuffer.spilled[0] ||
       render->color_att[0].initial_transition ||
       render->color_att[0].resolve_mode != VK_RESOLVE_MODE_NONE ||
       render->color_att[0].store_op != VK_ATTACHMENT_STORE_OP_STORE ||
       !render->color_att[0].iview)
      return false;

   if (hk_render_has_active_depth(render) &&
       !hk_fs2cs_ds_attachment_untouched_ok(render->depth_att.load_op,
                                            render->depth_att.store_op,
                                            render->depth_att.resolve_mode))
      return false;
   if (hk_render_has_active_stencil(render) &&
       !hk_fs2cs_ds_attachment_untouched_ok(render->stencil_att.load_op,
                                            render->stencil_att.store_op,
                                            render->stencil_att.resolve_mode))
      return false;

   if ((next->flags &
        (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)) ||
       next->viewMask != 0 || next->layerCount != 1 ||
       next->colorAttachmentCount != 1)
      return false;

   const VkRenderingAttachmentInfo *next_att = &next->pColorAttachments[0];
   if (next_att->imageView == VK_NULL_HANDLE ||
       next_att->loadOp != VK_ATTACHMENT_LOAD_OP_LOAD ||
       next_att->storeOp != VK_ATTACHMENT_STORE_OP_STORE ||
       next_att->resolveMode != VK_RESOLVE_MODE_NONE)
      return false;

   VK_FROM_HANDLE(hk_image_view, next_iview, next_att->imageView);
   const struct hk_image_view *prev_iview = render->color_att[0].iview;
   if (next_iview != prev_iview)
      return false;

   const struct hk_image *img =
      container_of(prev_iview->vk.image, struct hk_image, vk);
   const VkAttachmentFeedbackLoopInfoEXT *loop = vk_find_struct_const(
      next_att->pNext, ATTACHMENT_FEEDBACK_LOOP_INFO_EXT);
   const bool next_fbl = loop && loop->feedbackLoopEnable;
   if (!hk_fs2cs_attachment_layout_ok(next_att->imageLayout, img->vk.usage,
                                      next_fbl, 0))
      return false;

   const uint32_t rt_w =
      u_minify(img->vk.extent.width, prev_iview->vk.base_mip_level);
   const uint32_t rt_h =
      u_minify(img->vk.extent.height, prev_iview->vk.base_mip_level);
   const int32_t n_x0 = CLAMP(next->renderArea.offset.x, 0, (int32_t)rt_w);
   const int32_t n_y0 = CLAMP(next->renderArea.offset.y, 0, (int32_t)rt_h);
   const int32_t n_x1 = CLAMP(
      (int64_t)next->renderArea.offset.x + next->renderArea.extent.width,
      n_x0, (int64_t)rt_w);
   const int32_t n_y1 = CLAMP(
      (int64_t)next->renderArea.offset.y + next->renderArea.extent.height,
      n_y0, (int64_t)rt_h);
   if (p->pending_clear_x0 < n_x0 || p->pending_clear_y0 < n_y0 ||
       p->pending_clear_x1 > n_x1 || p->pending_clear_y1 > n_y1)
      return false;

   /* Verify no intervening barrier between Pass A and Pass B transitions our
    * color target or makes its writes visible to a non-color-attachment
    * consumer. Barriers on disjoint images or color->color attachment barriers
    * leave the carried clear semantics unchanged. */
   uint64_t img_lo = 0, img_hi = 0;
   hk_image_va_range(img, &img_lo, &img_hi);
   const bool img_linear = img->planes[0].layout.tiling == AIL_TILING_LINEAR;
   const VkPipelineStageFlags2 allowed_color_stages =
      VK_PIPELINE_STAGE_2_NONE |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   const VkAccessFlags2 allowed_color_access =
      VK_ACCESS_2_NONE | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
   const VkAccessFlags2 color_write_src =
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

   list_for_each_entry(struct vk_cmd_queue_entry, entry,
                       &cmd->vk.cmd_queue.cmds, cmd_link) {
      if (entry->type != VK_CMD_PIPELINE_BARRIER2)
         continue;
      const VkDependencyInfo *dep = entry->u.pipeline_barrier2.dependency_info;
      if (!dep)
         continue;
      if (dep->bufferMemoryBarrierCount > 0 && img_linear)
         return false;

      for (uint32_t i = 0; i < dep->memoryBarrierCount; ++i) {
         const VkMemoryBarrier2 *mb = &dep->pMemoryBarriers[i];
         if (mb->dstStageMask & VK_PIPELINE_STAGE_2_HOST_BIT)
            return false;
         if ((mb->srcAccessMask & color_write_src) &&
             (mb->dstAccessMask & ~allowed_color_access))
            return false;
         if ((mb->srcStageMask &
              (VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
               VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
               VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)) &&
             (mb->dstAccessMask & ~allowed_color_access))
            return false;
      }

      for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; ++i) {
         const VkImageMemoryBarrier2 *ib = &dep->pImageMemoryBarriers[i];
         VK_FROM_HANDLE(hk_image, bimg, ib->image);
         if (!bimg)
            return false;
         bool overlaps = (bimg == img);
         if (!overlaps) {
            uint64_t b_lo = 0, b_hi = 0;
            hk_image_va_range(bimg, &b_lo, &b_hi);
            overlaps = (img_lo >= img_hi || b_lo >= b_hi ||
                        (img_lo < b_hi && b_lo < img_hi));
         }
         if (!overlaps)
            continue;
         if (ib->oldLayout != ib->newLayout)
            return false;
         if (ib->dstStageMask & ~allowed_color_stages)
            return false;
         if (ib->dstAccessMask & ~allowed_color_access)
            return false;
      }
   }

   return true;
}

/* The command that ends the wait begins the pass `next`, or is a dispatch if
 * `compute_follows`. */
void
hk_fs2cs_release_end_slow(struct hk_cmd_buffer *cmd,
                          const VkRenderingInfo *next, bool compute_follows)
{
   struct hk_fs2cs_pending *p = &cmd->state.fs2cs;
   assert(p->end_held);
   p->end_held = false;
   cmd->vk.defer_cmd = NULL;

   const bool carry_clear =
      !p->pending && p->pending_clear &&
      fs2cs_can_carry_pending_clear(cmd, next);
   if (carry_clear) {
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      struct hk_cs *vdm_cs = cmd->current_cs.gfx;
      p->carried_clear = true;
      p->carried_clear_iview = gfx->render.color_att[0].iview;
      p->carried_clear_att = p->pending_clear_att;
      p->carried_clear_rect = p->pending_clear_rect;
      p->carried_clear_rect.rect = (VkRect2D){
         .offset = {p->pending_clear_x0, p->pending_clear_y0},
         .extent = {
            (uint32_t)(p->pending_clear_x1 - p->pending_clear_x0),
            (uint32_t)(p->pending_clear_y1 - p->pending_clear_y0),
         },
      };
      p->carried_clear_x0 = p->pending_clear_x0;
      p->carried_clear_y0 = p->pending_clear_y0;
      p->carried_clear_x1 = p->pending_clear_x1;
      p->carried_clear_y1 = p->pending_clear_y1;
      p->pending_clear = false;
      p->pending_clear_from_begin_rendering = false;

      if (gfx->render.zls_first_cs == vdm_cs)
         gfx->render.zls_first_cs = NULL;
      if (gfx->render.carry_pending_z_cs == vdm_cs)
         gfx->render.carry_pending_z_cs = NULL;
      if (cmd->m5_superset.cs == vdm_cs)
         hk_m5_superset_clear(cmd);
      hk_sync_forget_stream(cmd, vdm_cs);
      list_del(&vdm_cs->node);
      hk_cs_recycle_for_cmd(cmd, vdm_cs);
      cmd->current_cs.gfx = NULL;
   }

   p->merge_follows =
      !carry_clear && next &&
      hk_pass_merge_expected(cmd, &cmd->vk.cmd_queue, next);
   p->compute_follows = compute_follows;
   p->stream_follows =
      compute_follows ||
      (next && fs2cs_may_follow(hk_cmd_buffer_device(cmd), next));

   /* The next render pass object may have begun, but the draw is one of the
    * subpass that ended. */
   struct vk_render_pass *const render_pass = cmd->vk.render_pass;
   const uint32_t subpass_idx = cmd->vk.subpass_idx;
   cmd->vk.render_pass = p->held_render_pass;
   cmd->vk.subpass_idx = p->held_subpass_idx;
   hk_end_rendering(cmd);
   cmd->vk.render_pass = render_pass;
   cmd->vk.subpass_idx = subpass_idx;

   fs2cs_record_held(cmd);
}

static bool
fs2cs_build_vbo_key(const struct hk_addr_range vb_arr[AGX_MAX_VBUFS],
                    const struct hk_shader *vs,
                    const struct vk_dynamic_graphics_state *dyn,
                    struct hk_fs2cs_key *key)
{
   key->attribs_read = vs->info.vs.attribs_read;
   if (!key->attribs_read) {
      key->dynamic_strides = 0;
      return true;
   }

   if (!dyn->vi)
      return false;

   bool any_unaligned = false;
   unsigned slot = 0;
   u_foreach_bit(a, key->attribs_read) {
      if (slot >= AGX_MAX_ATTRIBS)
         return false;
      if (!(dyn->vi->attributes_valid & BITFIELD_BIT(a)))
         return false;

      const struct vk_vertex_attribute_state attr = dyn->vi->attributes[a];
      const enum pipe_format fmt = hk_format_to_pipe_format(attr.format);
      if (fmt == PIPE_FORMAT_NONE || !agx_vbo_supports_format(fmt))
         return false;

      const enum pipe_format ifmt = agx_vbo_internal_format(fmt);
      if (ifmt == PIPE_FORMAT_NONE)
         return false;

      const unsigned ialign = util_format_get_blocksize(ifmt);
      const uint32_t stride = dyn->vi_binding_strides[attr.binding];
      const struct hk_addr_range vb = vb_arr[attr.binding];
      const bool unaligned =
         (stride % ialign) != 0 || ((vb.addr + attr.offset) % ialign) != 0;
      if (unaligned) {
         if (stride > UINT16_MAX)
            return false;
         any_unaligned = true;
      }

      const struct vk_vertex_binding_state bstate =
         dyn->vi->bindings[attr.binding];
      key->attribs[slot] = (struct agx_velem_key){
         .format = fmt,
         .instanced = bstate.input_rate == VK_VERTEX_INPUT_RATE_INSTANCE,
         .divisor = bstate.input_rate == VK_VERTEX_INPUT_RATE_INSTANCE
                       ? bstate.divisor
                       : 0,
         .unaligned = unaligned,
         .has_binding = false,
         .binding = 0,
         .stride = 0,
      };
      ++slot;
   }

   /* Either all attributes use dynamic strides (normal aligned case -> shared
    * across all strides), or all attributes bake their static strides when any
    * attribute is unaligned (agx_nir_lower_vbo requirement). */
   if (any_unaligned) {
      key->dynamic_strides = 0;
      slot = 0;
      u_foreach_bit(a, key->attribs_read) {
         const struct vk_vertex_attribute_state attr = dyn->vi->attributes[a];
         const uint32_t stride = dyn->vi_binding_strides[attr.binding];
         if (stride > UINT16_MAX)
            return false;
         key->attribs[slot].stride = (uint16_t)stride;
         ++slot;
      }
   } else {
      key->dynamic_strides = 1;
   }

   return true;
}

static void
fs2cs_fill_vbo_root(struct hk_root_descriptor_table *root,
                    const struct hk_addr_range vb_arr[AGX_MAX_VBUFS],
                    const struct hk_shader *vs,
                    const struct vk_dynamic_graphics_state *dyn)
{
   unsigned slot = 0;
   u_foreach_bit(a, vs->info.vs.attribs_read) {
      uint64_t base;
      uint32_t clamp;
      uint32_t stride;
      if (dyn->vi && (dyn->vi->attributes_valid & BITFIELD_BIT(a))) {
         const struct vk_vertex_attribute_state attr = dyn->vi->attributes[a];
         const struct hk_addr_range vb = vb_arr[attr.binding];
         const enum pipe_format fmt = hk_format_to_pipe_format(attr.format);
         const unsigned ialign =
            util_format_get_blocksize(agx_vbo_internal_format(fmt));
         clamp = agx_calculate_vbo_clamp(
            vb.addr, fmt, vb.range, dyn->vi_binding_strides[attr.binding],
            attr.offset, &base);
         stride = dyn->vi_binding_strides[attr.binding] / ialign;
      } else {
         base = AGX_ZERO_PAGE_ADDRESS;
         clamp = 0;
         stride = 0;
      }
      root->draw.attrib_base[slot] = base;
      root->draw.attrib_clamps[slot] = clamp;
      root->draw.attrib_strides[slot] = stride;
      ++slot;
   }
}

static bool
hk_fs2cs_reset_agx2_compressed_meta(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                    const struct hk_rendering_state *render,
                                    const bool rt_agx2_compressed[HK_FS2CS_MAX_RTS],
                                    unsigned rt_count)
{
   for (unsigned i = 0; i < rt_count; ++i) {
      if (!rt_agx2_compressed[i])
         continue;

      const struct hk_image_view *iview = render->color_att[i].iview;
      struct hk_image *image =
         container_of(iview->vk.image, struct hk_image, vk);
      struct ail_layout *layout = &image->planes[0].layout;
      const unsigned level = iview->vk.base_mip_level;
      const unsigned layer = iview->vk.base_array_layer;
      const uint16_t width_tl = ail_metadata_width_tl(layout, level);
      const uint16_t height_tl = ail_metadata_height_tl(layout, level);
      const uint64_t metadata =
         hk_image_base_address(image, 0) + layout->metadata_offset_B +
         layout->level_offsets_compressed_B[level] +
         ((uint64_t)layer * layout->compression_layer_stride_B);
      const struct libagx_reset_compression_metadata_args args = {
         .metadata = metadata,
         .tile_uncompressed = ail_tile_mode_uncompressed(layout->format),
         .metadata_layer_stride_tl = layout->compression_layer_stride_B / 8,
         .metadata_width_tl = width_tl,
         .metadata_height_tl = height_tl,
         .tile_x_off = 0,
         .tile_y_off = 0,
         .rect_width_tl = width_tl,
         .rect_height_tl = height_tl,
      };
      if (!hk_fs2cs_dispatch_precomp_agx2(
             cmd, cs, width_tl, height_tl, 1,
             LIBAGX_RESET_COMPRESSION_METADATA(
                hk_compression_metadata_is_dense(width_tl, height_tl)),
             &args, sizeof(args)))
         return false;
   }
   return true;
}

void
hk_fs2cs_read_img_scope(const struct hk_cmd_buffer *cmd,
                        const struct hk_shader *vs, const struct hk_shader *fs,
                        uint64_t *read_bloom_out, uint8_t *cdm_ro_stages_out)
{
   const bool vs_reads =
      vs && (vs->info.reads_images || vs->info.reads_texel_buffers);
   const bool fs_reads =
      fs && (fs->info.reads_images || fs->info.reads_texel_buffers);
   const uint8_t stages =
      (vs_reads ? HK_SYNC_CDM_RO_STAGE_VTX : 0) |
      (fs_reads ? HK_SYNC_CDM_RO_STAGE_FRAG : 0);
   *cdm_ro_stages_out = stages;
   if (!stages) {
      *read_bloom_out = 0;
      return;
   }

   const struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   if (unlikely(!hk_sync_image_class(cmd) || cmd->in_meta ||
                desc->buffer_active)) {
      *read_bloom_out = UINT64_MAX;
      return;
   }

   uint64_t gfx_bloom = 0;
   const struct hk_device *dev =
      hk_cmd_buffer_device((struct hk_cmd_buffer *)cmd);
   uint32_t active_sets = desc->bound_sets_mask | desc->push_active;
   u_foreach_bit(s, active_sets) {
      if (desc->push_active & BITFIELD_BIT(s)) {
         const struct hk_push_descriptor_set *push = desc->push[s];
         if (!push) {
            gfx_bloom = UINT64_MAX;
            break;
         }
         if (push->gfx_img_unsafe) {
            const uint64_t alias_state = push->gfx_img_alias_state;
            if (push->gfx_img_alias_unsafe ||
                alias_state == HK_VS_IMG_ALIAS_NONE ||
                alias_state == HK_VS_IMG_ALIAS_UNSAFE || !dev ||
                (alias_state - 1) !=
                   __atomic_load_n(&dev->image_va_alias_gen,
                                   __ATOMIC_ACQUIRE)) {
               gfx_bloom = UINT64_MAX;
               break;
            }
            hk_sync_note_alias_att_bloom((struct hk_cmd_buffer *)cmd,
                                         alias_state - 1);
            gfx_bloom |= push->gfx_img_alias_bloom;
         }
         gfx_bloom |= push->gfx_img_bloom;
      } else {
         const struct hk_descriptor_set *set = desc->sets[s];
         if (!set || !set->layout || set->layout->has_uab_gfx_images) {
            gfx_bloom = UINT64_MAX;
            break;
         }
         if (__atomic_load_n(&set->gfx_img_unsafe, __ATOMIC_RELAXED)) {
            const uint64_t alias_state =
               __atomic_load_n(&set->gfx_img_alias_state, __ATOMIC_ACQUIRE);
            if (__atomic_load_n(&set->gfx_img_alias_unsafe,
                                __ATOMIC_RELAXED) ||
                alias_state == HK_VS_IMG_ALIAS_NONE ||
                alias_state == HK_VS_IMG_ALIAS_UNSAFE || !dev ||
                (alias_state - 1) !=
                   __atomic_load_n(&dev->image_va_alias_gen,
                                   __ATOMIC_ACQUIRE)) {
               gfx_bloom = UINT64_MAX;
               break;
            }
            hk_sync_note_alias_att_bloom((struct hk_cmd_buffer *)cmd,
                                         alias_state - 1);
            gfx_bloom |=
               __atomic_load_n(&set->gfx_img_alias_bloom, __ATOMIC_RELAXED);
         }
         gfx_bloom |= __atomic_load_n(&set->gfx_img_bloom, __ATOMIC_RELAXED);
      }
   }
   *read_bloom_out = gfx_bloom;
}

static void
fs2cs_reads_add(struct hk_fs2cs_reads *reads, uint64_t bloom,
                const struct vk_image *const *images, uint8_t count,
                uint8_t max_count)
{
   reads->bloom |= bloom;
   if (count > max_count)
      reads->count = ARRAY_SIZE(reads->images) + 1;

   for (uint8_t i = 0;
        i < count && reads->count <= ARRAY_SIZE(reads->images); ++i) {
      bool found = false;
      for (uint8_t j = 0; j < reads->count && !found; ++j)
         found = reads->images[j] == images[i];
      if (found)
         continue;
      if (reads->count < ARRAY_SIZE(reads->images))
         reads->images[reads->count] = images[i];
      reads->count++;
   }
}

void
hk_fs2cs_note_reads(const struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                    const struct hk_shader *vs, const struct hk_shader *fs)
{
   cs->fs2cs_flushed = false;

   /* A texel buffer or other buffer that shares memory with an attachment
    * makes the footprint of that attachment inexact (hk_image::has_va_alias),
    * and the pass that writes it flushes for that. */
   if (!(vs && vs->info.reads_images) && !(fs && fs->info.reads_images))
      return;

   struct hk_fs2cs_reads *reads = &cs->fs2cs_reads;
   const struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   if (unlikely(cmd->in_meta || desc->buffer_active)) {
      reads->bloom = UINT64_MAX;
      return;
   }

   u_foreach_bit(s, desc->bound_sets_mask | desc->push_active) {
      if (desc->push_active & BITFIELD_BIT(s)) {
         const struct hk_push_descriptor_set *push = desc->push[s];
         if (!push || push->gfx_img_view_unsafe) {
            reads->bloom = UINT64_MAX;
            return;
         }
         fs2cs_reads_add(reads, push->gfx_img_view_bloom, push->gfx_att_imgs,
                         push->gfx_att_img_count,
                         ARRAY_SIZE(push->gfx_att_imgs));
      } else {
         const struct hk_descriptor_set *set = desc->sets[s];
         if (!set || !set->layout || set->layout->has_uab_gfx_images ||
             __atomic_load_n(&set->gfx_img_view_unsafe, __ATOMIC_RELAXED)) {
            reads->bloom = UINT64_MAX;
            return;
         }
         const uint8_t count =
            __atomic_load_n(&set->gfx_att_img_count, __ATOMIC_ACQUIRE);
         fs2cs_reads_add(
            reads, __atomic_load_n(&set->gfx_img_view_bloom, __ATOMIC_RELAXED),
            set->gfx_att_imgs, count, ARRAY_SIZE(set->gfx_att_imgs));
      }
   }
}

struct fs2cs_prepared_draw {
   struct hk_api_shader *vs_api;
   struct hk_api_shader *fs_api;
   struct hk_shader *vs;
   struct hk_shader *fs;
   struct hk_shader *fs2cs_cs;
   struct hk_fs2cs_key key;
   struct hk_root_descriptor_table root_copy;
   struct agx_ptr root_alloc;
   size_t root_size;
   uint32_t tiles_x;
   uint32_t tiles_y;
   uint32_t wg_sz;
   bool needs_lazy_site;
   struct hk_lazy_twin_ref *vs_ref;
   struct hk_lazy_twin_ref *fs_ref;
   bool state_captured;
   bool rolled_heavy;
   bool any_agx2_compressed;
   bool rt_agx2_compressed[HK_FS2CS_MAX_RTS];
   bool uses_stencil;
   uint64_t read_bloom;
   uint8_t cdm_ro_stages;
   uint64_t disp_px;
};

static void
fs2cs_note_stencil_read(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        const struct hk_image_view *stencil_iview)
{
   if (!stencil_iview || !stencil_iview->vk.image)
      return;
   const struct vk_image *img = stencil_iview->vk.image;
   const uint64_t bloom = hk_image_att_bloom_cmd(cmd, img);
   fs2cs_reads_add(&cs->fs2cs_reads, bloom, &img, 1, 1);
   cs->sync.read_img_bloom |= bloom;
}

static bool
fs2cs_prepare_draw(struct hk_cmd_buffer *cmd, uint32_t draw_idx,
                   uint32_t draw_count, struct hk_api_shader *live_vs,
                   struct hk_api_shader *live_fs,
                   const struct hk_fs2cs_desc_snap *live_desc,
                   struct fs2cs_prepared_draw *p)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_rendering_state *render = &gfx->render;
   const unsigned rt_count = render->color_att_count;
   memset(p, 0, sizeof(*p));

   bool indexed;
   uint32_t count, instance_count, first, first_instance;
   int32_t vertex_offset;
   const struct vk_dynamic_graphics_state *dyn;
   const struct hk_addr_range *vb_arr;
   const struct hk_index_buffer_state *idx_state;
   const struct hk_fs2cs_draw_snap *snap = NULL;
   bool state_captured = false;

   if (draw_idx == 0 && draw_count == 1 && !cmd->state.fs2cs.last_draw_captured) {
      indexed = cmd->state.fs2cs.indexed;
      count = cmd->state.fs2cs.count;
      instance_count = MAX2(cmd->state.fs2cs.instance_count, 1u);
      first = cmd->state.fs2cs.first;
      vertex_offset = cmd->state.fs2cs.vertex_offset;
      first_instance = cmd->state.fs2cs.first_instance;
      dyn = &cmd->state.fs2cs.saved_dyn;
      vb_arr = gfx->vb;
      idx_state = &gfx->index;
   } else {
      assert(cmd->state.fs2cs.multidraw != NULL);
      snap = &cmd->state.fs2cs.multidraw->draws[draw_idx];
      indexed = snap->indexed;
      count = snap->count;
      instance_count = MAX2(snap->instance_count, 1u);
      first = snap->first;
      vertex_offset = snap->vertex_offset;
      first_instance = snap->first_instance;
      dyn = &snap->saved_dyn;
      state_captured = snap->state_captured;
      vb_arr = state_captured ? snap->vb : gfx->vb;
      idx_state = state_captured ? &snap->index : &gfx->index;
   }
   p->state_captured = state_captured;

   if (state_captured) {
      gfx->shaders[MESA_SHADER_VERTEX] = snap->vs_api;
      gfx->shaders[MESA_SHADER_FRAGMENT] = snap->fs_api;
      fs2cs_load_desc_snap(&gfx->descriptors, &snap->desc, false);
   }

   bool ok = false;

   if (indexed && idx_state->reads_ro_shadow) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DRAW_SHAPE);
      goto out;
   }

   if (!hk_fs2cs_resolve_bound_shaders(cmd, &p->vs_api, &p->fs_api, &p->vs,
                                       &p->fs)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_SHADERS);
      goto out;
   }

   bool uses_stencil = false;
   uint32_t stencil_w = 0, stencil_h = 0;
   if (!hk_fs2cs_render_ds_ok(render, dyn, &uses_stencil, &stencil_w,
                              &stencil_h)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DEPTH_STENCIL);
      goto out;
   }

   uint8_t topo = 0;
   uint32_t prims_per_inst = 0, num_tris = 0;
   if (!fs2cs_draw_shape_ok(dyn->ia.primitive_topology, count, instance_count,
                            &topo, &prims_per_inst, &num_tris)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DRAW_SHAPE);
      goto out;
   }

   const bool primitive_restart = indexed && dyn->ia.primitive_restart_enable;

   /* Build per-RT compile keys and pack 2D PBE (and dst texture) descriptors. */
   struct hk_fs2cs_key key = {0};
   key.vs_id = p->vs->fs2cs_id;
   key.fs_id = p->fs->fs2cs_id;
   key.topology = topo;
   key.indexed = indexed ? 1 : 0;
   key.primitive_restart = primitive_restart ? 1 : 0;
   key.rt_count = (uint8_t)rt_count;
   key.pbe_set = (uint8_t)hk_fs2cs_pbe_set(p->vs, p->fs);

   const bool agx2 = agx_chip_is_agx2(dev->dev.chip);
   const bool d3d_clamp_float_rt =
      hk_physical_device_instance(hk_device_physical(dev))
         ->drirc.misc.d3d_clamp_float_rt;
   const bool supports_compressed_pbe =
      hk_chip_supports_compressed_storage_pbe(dev->dev.chip);
   uint32_t mip_w = UINT32_MAX, mip_h = UINT32_MAX;
   uint32_t rt_ws[HK_FS2CS_MAX_RTS] = {0};
   uint32_t rt_hs[HK_FS2CS_MAX_RTS] = {0};
   uint32_t load_clear_mask = 0;
   const bool has_pending_clear =
      draw_idx == 0 && cmd->state.fs2cs.pending_clear &&
      !cmd->state.fs2cs.pending_clear_from_begin_rendering;
   bool any_att_load_clear = false;
   bool any_dst_read = false;
   bool any_blend_or_mask = false;
   bool any_agx2_compressed = false;
   bool any_agx3_compressed = false;
   bool rt_needs_dst[HK_FS2CS_MAX_RTS] = {false};
   bool rt_agx2_compressed[HK_FS2CS_MAX_RTS] = {false};
   bool rt_block_store[HK_FS2CS_MAX_RTS] = {false};
   bool rt_compressed_noop[HK_FS2CS_MAX_RTS] = {false};
   enum hk_fs2cs_block_fmt rt_block_fmts[HK_FS2CS_MAX_RTS] = {
      HK_FS2CS_BLOCK_NONE,
   };
   enum pipe_format rt_fmts[HK_FS2CS_MAX_RTS] = {PIPE_FORMAT_NONE};
   bool use_block_store = false;

   for (unsigned i = 0; i < rt_count; ++i) {
      if (dyn->cal.color_map[i] >= HK_FS2CS_MAX_RTS) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DYNAMIC_STATE);
         goto out;
      }
      const struct hk_attachment *att = &render->color_att[i];
      if (!att->iview) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_ATTACHMENT);
         goto out;
      }
      const struct hk_image_view *iview = att->iview;
      const struct hk_image *image =
         container_of(iview->vk.image, struct hk_image, vk);
      const enum pipe_format rt_fmt = vk_format_to_pipe_format(iview->vk.format);
      if (rt_fmt == PIPE_FORMAT_NONE) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_ATTACHMENT);
         goto out;
      }

      rt_fmts[i] = rt_fmt;
      const uint8_t req_mask = format_channel_mask(rt_fmt);
      const struct vk_color_blend_attachment_state cb = dyn->cb.attachments[i];

      rt_ws[i] = u_minify(image->vk.extent.width, iview->vk.base_mip_level);
      rt_hs[i] = u_minify(image->vk.extent.height, iview->vk.base_mip_level);
      mip_w = MIN2(mip_w, rt_ws[i]);
      mip_h = MIN2(mip_h, rt_hs[i]);
      if (draw_idx == 0 && att->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         load_clear_mask |= BITFIELD_BIT(i);
         any_att_load_clear = true;
      }

      const bool rt_written =
         hk_fs2cs_rt_written(&p->fs->info.fs.epilog_key, dyn->cal.color_map[i]);
      const uint8_t eff_mask = rt_written ? (cb.write_mask & req_mask) : 0;
      const bool partial_mask = eff_mask != req_mask;
      const bool rt_blend = rt_written && cb.blend_enable && eff_mask != 0;
      rt_needs_dst[i] = eff_mask != 0 && (rt_blend || partial_mask);
      if (rt_needs_dst[i]) {
         any_dst_read = true;
         any_blend_or_mask = true;
      }

      const struct ail_layout *layout = &image->planes[0].layout;
      if (agx_chip_native_agx3(dev->dev.chip)) {
         if (ail_is_level_logically_compressed(layout,
                                               iview->vk.base_mip_level) &&
             !att->g17p_uncompressed_eot) {
            if (rt_count > hk_fs2cs_block_store_max_rts(&dev->dev) ||
                !iview->planes[0].eot_pbe_valid ||
                layout->tiling != AIL_TILING_GPU ||
                layout->policy == AIL_LAYOUT_POLICY_M5) {
               fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_PBE);
               goto out;
            }
            const enum hk_fs2cs_block_fmt bfmt =
               hk_fs2cs_block_fmt_for_pipe(rt_fmt);
            if (bfmt == HK_FS2CS_BLOCK_NONE) {
               fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_PBE);
               goto out;
            }
            any_agx3_compressed = true;
            if (rt_count == 2 && eff_mask == 0 &&
                att->load_op == VK_ATTACHMENT_LOAD_OP_LOAD) {
               rt_compressed_noop[i] = true;
            } else {
               rt_block_store[i] = true;
               rt_block_fmts[i] = bfmt;
               use_block_store = true;
            }
         }
      } else if (!supports_compressed_pbe &&
                 ail_is_level_logically_compressed(layout,
                                                   iview->vk.base_mip_level)) {
         if (draw_idx > 0 || !fs2cs_agx2_compressed_rt_ok(att, image, layout)) {
            fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_ATTACHMENT);
            goto out;
         }
         rt_agx2_compressed[i] = true;
         any_agx2_compressed = true;
      }

      key.rts[i] = (struct hk_fs2cs_rt_key){
         .base_type = util_format_is_pure_uint(rt_fmt)   ? HK_FS2CS_RT_UINT
                      : util_format_is_pure_sint(rt_fmt) ? HK_FS2CS_RT_SINT
                                                         : HK_FS2CS_RT_FLOAT,
         .clamp_mode = (uint8_t)format_clamp_mode(rt_fmt),
         .write_mask = eff_mask == req_mask ? 0xf : eff_mask,
         .fs_loc = (uint8_t)dyn->cal.color_map[i],
         .blend_enable = rt_blend ? 1 : 0,
         .float_rtz = (uint8_t)format_float_rtz_mode(rt_fmt, d3d_clamp_float_rt),
         .color_op = rt_blend ? (uint8_t)cb.color_blend_op : 0,
         .alpha_op = rt_blend ? (uint8_t)cb.alpha_blend_op : 0,
         .src_color = rt_blend ? (uint8_t)cb.src_color_blend_factor : 0,
         .dst_color = rt_blend ? (uint8_t)cb.dst_color_blend_factor : 0,
         .src_alpha = rt_blend ? (uint8_t)cb.src_alpha_blend_factor : 0,
         .dst_alpha = rt_blend ? (uint8_t)cb.dst_alpha_blend_factor : 0,
      };
   }
   if (any_agx3_compressed && rt_count == 2) {
      if (fs2cs_views_may_alias(render->color_att[0].iview,
                                render->color_att[1].iview)) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_ATTACHMENT);
         goto out;
      }
   }
   if (use_block_store) {
      if (rt_count == 2 && (rt_ws[0] != rt_ws[1] || rt_hs[0] != rt_hs[1])) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_ATTACHMENT);
         goto out;
      }
      key.block_fmt = (uint8_t)rt_block_fmts[0];
      key.block_fmt1 =
         (uint8_t)(rt_count > 1 ? rt_block_fmts[1] : HK_FS2CS_BLOCK_NONE);
      key.no_compute_cprog =
         !agx_dev_native_compute_preamble(&dev->dev) ? 1 : 0;
      if (!hk_fs2cs_block_layout(&key, NULL, NULL)) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_PBE);
         goto out;
      }
   }
   /* Compute render area, scissor, viewport, and dispatch grid BEFORE packing
    * descriptors or compiling so oversized passes skip all work and AGX3B
    * compressed block-store knows whether 32x32 tiles straddle renderArea. */
   const int32_t ra_x0 = CLAMP(render->area.offset.x, 0, (int32_t)mip_w);
   const int32_t ra_y0 = CLAMP(render->area.offset.y, 0, (int32_t)mip_h);
   const int32_t ra_x1 =
      CLAMP((int64_t)render->area.offset.x + render->area.extent.width, ra_x0,
            (int64_t)mip_w);
   const int32_t ra_y1 =
      CLAMP((int64_t)render->area.offset.y + render->area.extent.height, ra_y0,
            (int64_t)mip_h);

   if (uses_stencil &&
       (stencil_w < (uint32_t)ra_x1 || stencil_h < (uint32_t)ra_y1)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DEPTH_STENCIL);
      goto out;
   }

   if (any_agx2_compressed &&
       !fs2cs_agx2_compressed_area_ok(render, rt_agx2_compressed, rt_count,
                                      ra_x0, ra_y0, ra_x1, ra_y1)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_PASS_SHAPE);
      goto out;
   }

   const VkRect2D sc = dyn->vp.scissors[0];
   const int32_t sc_x0 = CLAMP(sc.offset.x, ra_x0, ra_x1);
   const int32_t sc_y0 = CLAMP(sc.offset.y, ra_y0, ra_y1);
   const int32_t sc_x1 =
      CLAMP((int64_t)sc.offset.x + sc.extent.width, sc_x0, (int64_t)ra_x1);
   const int32_t sc_y1 =
      CLAMP((int64_t)sc.offset.y + sc.extent.height, sc_y0, (int64_t)ra_y1);

   const VkViewport vp = dyn->vp.viewports[0];
   unsigned vpx0, vpy0, vpx1, vpy1;
   hk_fs2cs_viewport_pixel_range(vp.x, vp.width, ra_x1, &vpx0, &vpx1);
   hk_fs2cs_viewport_pixel_range(vp.y, vp.height, ra_y1, &vpy0, &vpy1);

   if (has_pending_clear) {
      assert(!any_att_load_clear && rt_count == 1);
      load_clear_mask |= BITFIELD_BIT(0);
   }

   const int32_t clear_x0 =
      has_pending_clear ? cmd->state.fs2cs.pending_clear_x0 : ra_x0;
   const int32_t clear_y0 =
      has_pending_clear ? cmd->state.fs2cs.pending_clear_y0 : ra_y0;
   const int32_t clear_x1 =
      has_pending_clear ? cmd->state.fs2cs.pending_clear_x1 : ra_x1;
   const int32_t clear_y1 =
      has_pending_clear ? cmd->state.fs2cs.pending_clear_y1 : ra_y1;

   int32_t disp_x0, disp_y0, disp_x1, disp_y1;
   if (any_att_load_clear) {
      disp_x0 = ra_x0;
      disp_y0 = ra_y0;
      disp_x1 = ra_x1;
      disp_y1 = ra_y1;
   } else {
      disp_x0 = CLAMP((int32_t)vpx0, sc_x0, sc_x1);
      disp_y0 = CLAMP((int32_t)vpy0, sc_y0, sc_y1);
      disp_x1 = CLAMP((int32_t)vpx1, disp_x0, sc_x1);
      disp_y1 = CLAMP((int32_t)vpy1, disp_y0, sc_y1);
      if (has_pending_clear) {
         if (disp_x1 > disp_x0 && disp_y1 > disp_y0) {
            disp_x0 = MIN2(disp_x0, clear_x0);
            disp_y0 = MIN2(disp_y0, clear_y0);
            disp_x1 = MAX2(disp_x1, clear_x1);
            disp_y1 = MAX2(disp_y1, clear_y1);
         } else {
            disp_x0 = clear_x0;
            disp_y0 = clear_y0;
            disp_x1 = clear_x1;
            disp_y1 = clear_y1;
         }
      }
   }

   const uint32_t disp_w = (uint32_t)MAX2(disp_x1 - disp_x0, 0);
   const uint32_t disp_h = (uint32_t)MAX2(disp_y1 - disp_y0, 0);
   if (disp_w == 0 || disp_h == 0) {
      /* Completely clipped/empty pass: fall back to normal path cleanly. */
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DRAW_SHAPE);
      goto out;
   }
   const uint64_t disp_px = (uint64_t)disp_w * (uint64_t)disp_h;

   /* For AGX3B compressed block-store, each 16x16 WG writes a full 32x32 tile
    * through IMGWBLK (clipped at mip_w/mip_h by PBE). Preserve untouched
    * pixels via dst texture reads whenever loadOp == LOAD, draw_idx > 0, or
    * renderArea does not align to 32x32 tiles. */
   if (use_block_store) {
      const bool ra_aligned = hk_g17p_block_upload_region_aligned(
         mip_w, mip_h, ra_x0, ra_y0, (uint32_t)(ra_x1 - ra_x0),
         (uint32_t)(ra_y1 - ra_y0));
      bool any_block_load = false;
      for (unsigned i = 0; i < rt_count; ++i) {
         if (!rt_block_store[i])
            continue;
         const bool att_load =
            draw_idx > 0 ||
            render->color_att[i].load_op == VK_ATTACHMENT_LOAD_OP_LOAD;
         if (att_load || !ra_aligned) {
            any_block_load = true;
            rt_needs_dst[i] = true;
            any_dst_read = true;
            if (rt_count > 1)
               key.rts[i].block_dst_read = 1;
         }
      }
      if (draw_idx == 0 && any_block_load && !any_blend_or_mask &&
          instance_count == 1 &&
          ((num_tris == 2 && !indexed && count == 4) ||
           (indexed && count == 3))) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DRAW_SHAPE);
         goto out;
      }
   }

   const bool block_no_cprog_rmw =
      use_block_store && !agx_dev_native_compute_preamble(&dev->dev) &&
      any_dst_read && (indexed || num_tris > 1 || count != 3);
   const bool multi_tri = fs2cs_needs_multi_tri(
      topo, count, instance_count, num_tris, block_no_cprog_rmw);
   const bool can_roll_fallback =
      use_block_store && rt_count == 1 && !multi_tri &&
      agx_chip_native_agx3(dev->dev.chip) &&
      agx_dev_native_compute_preamble(&dev->dev);
   uint64_t block_reject_sig = 0;
   if (use_block_store) {
      const bool fs_ok =
         rt_count == 1
            ? hk_fs2cs_block_store_fs_ok_for_dev(
                 &dev->dev, p->fs->b.info.nr_gprs, multi_tri)
            : hk_fs2cs_block_store_2mrt_fs_ok(p->fs->b.info.nr_gprs);
      if (!fs_ok) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_COMPILE);
         goto out;
      }
      uint8_t dst_mask = 0, blend_mask = 0;
      for (unsigned i = 0; i < rt_count; ++i) {
         if (rt_needs_dst[i])
            dst_mask |= BITFIELD_BIT(i);
         if (key.rts[i].blend_enable)
            blend_mask |= BITFIELD_BIT(i);
      }
      block_reject_sig = fs2cs_block_reject_sig(
         p->vs->fs2cs_id, rt_count, rt_block_fmts, dst_mask, blend_mask,
         multi_tri, uses_stencil, has_pending_clear, primitive_restart);
      key.roll_block_fast_loop =
         (hk_fs2cs_block_store_roll_fast_loop(&dev->dev, rt_count, multi_tri,
                                              p->fs->b.info.nr_gprs) ||
          (can_roll_fallback && fs2cs_block_roll_hit(p->fs, block_reject_sig)))
            ? 1
            : 0;
   }
   key.subrect_clear = has_pending_clear ? 1 : 0;

   /* Compute read-image scope before compiling so rolled-heavy >65536-px draws
    * run the exact stream-reuse check and refuse before compiling or uploading
    * when they cannot coalesce into open_cs and no compute dispatch follows. */
   hk_fs2cs_read_img_scope(cmd, p->vs, p->fs, &p->read_bloom,
                           &p->cdm_ro_stages);
   if (uses_stencil && render->stencil_att.iview &&
       render->stencil_att.iview->vk.image) {
      p->read_bloom |=
         hk_image_att_bloom_cmd(cmd, render->stencil_att.iview->vk.image);
      p->cdm_ro_stages |= HK_SYNC_CDM_RO_STAGE_FRAG;
   }
   const bool may_share_stream =
      hk_fs2cs_cs_coalesceable(cmd->current_cs.cs) ||
      cmd->state.fs2cs.stream_follows;
   const bool rolled_heavy = key.roll_block_fast_loop != 0;
   bool rolled_shares_stream = cmd->state.fs2cs.compute_follows;
   if (rolled_heavy && draw_count == 1 && !rolled_shares_stream &&
       hk_fs2cs_cs_coalesceable(cmd->current_cs.cs)) {
      struct hk_cs *vdm_cs = cmd->current_cs.gfx;
      uint64_t rb = p->read_bloom;
      if (p->cdm_ro_stages && vdm_cs)
         rb |= vdm_cs->sync.read_img_bloom;
      rolled_shares_stream = hk_sync_can_reuse_fs2cs_cs_bloom_ex(
         cmd, vdm_cs, cmd->current_cs.cs, rb, p->cdm_ro_stages, uses_stencil,
         NULL);
   }
   const uint64_t chip_max_px = hk_fs2cs_block_store_max_pixels(
      dev->dev.chip, rolled_heavy ? rolled_shares_stream : may_share_stream,
      rolled_heavy);
   uint64_t max_px = draw_count > 1
                        ? MIN2(HK_FS2CS_MULTIDRAW_MAX_PIXELS, chip_max_px)
                        : chip_max_px;
   if (uses_stencil) {
      if (draw_count > 1) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DEPTH_STENCIL);
         goto out;
      }
      max_px = MIN2(max_px, (uint64_t)HK_FS2CS_STENCIL_MAX_PIXELS);
   }
   if (disp_px > max_px) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_MAX_PIXELS);
      goto out;
   }
   p->disp_px = disp_px;
   p->rolled_heavy = rolled_heavy;

   key.num_verts = multi_tri ? HK_FS2CS_NUM_VERTS_MULTI_TRI : (uint8_t)count;
   key.needs_dst_read = any_dst_read ? 1 : 0;
   key.stencil_test = uses_stencil ? 1 : 0;
   key.raw_tex_desc = (agx2 && (any_dst_read || uses_stencil)) ? 1 : 0;
   key.legacy_vbo = !hk_chip_raw_vbo_fetch(dev->dev.chip) ? 1 : 0;
   key.no_tex_extent_spare =
      !agx_chip_texture_descriptor_spare_word(dev->dev.chip) ? 1 : 0;
   key.vbo_robustness =
      p->vs->info.vs.attribs_read
         ? (uint8_t)hk_vertex_robustness_level(dev, p->vs,
                                               dyn->vertex_input_robustness)
         : (uint8_t)AGX_ROBUSTNESS_DISABLED;

   /* Pack PBE descriptors into descs.pbe[0..rt_count-1]. For RTs that read
    * dst, pack raw texture descriptors into descs.tex[i] on AGX2, or populate
    * sampled_images heap indices into descs.tex_heap[i].index (read at
    * HK_FS2CS_TEX_DESC_OFF(i) + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET by
    * indexed sampler/read lowering). */
   struct hk_fs2cs_desc_table descs = {0};
   for (unsigned i = 0; i < rt_count; ++i) {
      struct hk_image_view *iview = render->color_att[i].iview;
      if (rt_block_store[i] || rt_compressed_noop[i]) {
         descs.pbe[i] = iview->planes[0].eot;
      } else {
         const struct hk_image *image =
            container_of(iview->vk.image, struct hk_image, vk);
         const struct ail_layout *layout = &image->planes[0].layout;
         const bool force_uncomp = hk_fs2cs_pbe_force_uncompressed(
            dev->dev.chip, layout, iview->vk.base_mip_level,
            render->color_att[i].g17p_uncompressed_eot);
         if (!hk_image_view_pack_fs2cs_pbe_ex(dev, iview, force_uncomp,
                                              &descs.pbe[i])) {
            fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_PBE);
            goto out;
         }
      }
      if (rt_needs_dst[i]) {
         const bool tex_ok = agx2
            ? hk_image_view_pack_fs2cs_tex(dev, iview, &descs.tex[i])
            : hk_image_view_get_fs2cs_tex_heap_index(
                 dev, iview, &descs.tex_heap[i].index);
         if (!tex_ok) {
            fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_PBE);
            goto out;
         }
      }
   }
   if (uses_stencil) {
      struct hk_image_view *sview = render->stencil_att.iview;
      const bool stex_ok = agx2
         ? hk_image_view_pack_fs2cs_stencil_tex(
              dev, sview, &descs.tex[HK_FS2CS_STENCIL_TEX_SLOT])
         : hk_image_view_get_fs2cs_stencil_tex_heap_index(
              dev, sview, &descs.tex_heap[HK_FS2CS_STENCIL_TEX_SLOT].index);
      if (!stex_ok) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DEPTH_STENCIL);
         goto out;
      }
   }

   if (!fs2cs_build_vbo_key(vb_arr, p->vs, dyn, &key)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_VBO);
      goto out;
   }

   bool uses_txd = false;
   struct hk_shader *fs2cs_cs =
      hk_fs2cs_get_or_compile(dev, p->vs, p->fs, &key, &uses_txd);
   bool block_cs_failed =
      fs2cs_cs && fs2cs_cs->only_linked && fs2cs_cs->data_size == 0 &&
      use_block_store &&
      !hk_fs2cs_block_store_cs_ok(fs2cs_cs->b.info.nr_gprs,
                                  fs2cs_cs->b.info.scratch_size,
                                  fs2cs_cs->b.info.stats.spills,
                                  fs2cs_cs->b.info.stats.fills);
   /* A <=48-GPR fragment shader with multi-set descriptors or VBOs can still
    * cross 104 GPRs when its 4-quadrant block-store loop is unrolled 4x. On
    * compute-CProg AGX3B chips, retry once with roll_block_fast_loop = 1 (using
    * the rolled-heavy pixel budget) and remember the signature so subsequent
    * passes go straight to the rolled kernel instead of blacklisting. */
   if (block_cs_failed && !key.roll_block_fast_loop && can_roll_fallback) {
      bool retry_shares_stream = cmd->state.fs2cs.compute_follows;
      if (draw_count == 1 && !retry_shares_stream &&
          hk_fs2cs_cs_coalesceable(cmd->current_cs.cs)) {
         struct hk_cs *vdm_cs = cmd->current_cs.gfx;
         uint64_t rb = p->read_bloom;
         if (p->cdm_ro_stages && vdm_cs)
            rb |= vdm_cs->sync.read_img_bloom;
         retry_shares_stream = hk_sync_can_reuse_fs2cs_cs_bloom_ex(
            cmd, vdm_cs, cmd->current_cs.cs, rb, p->cdm_ro_stages, uses_stencil,
            NULL);
      }
      const uint64_t rolled_chip_max_px = hk_fs2cs_block_store_max_pixels(
         dev->dev.chip, retry_shares_stream, true);
      uint64_t rolled_max_px =
         draw_count > 1
            ? MIN2(HK_FS2CS_MULTIDRAW_MAX_PIXELS, rolled_chip_max_px)
            : rolled_chip_max_px;
      if (uses_stencil)
         rolled_max_px =
            MIN2(rolled_max_px, (uint64_t)HK_FS2CS_STENCIL_MAX_PIXELS);
      if (disp_px > rolled_max_px) {
         fs2cs_block_roll_note(p->fs, block_reject_sig);
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_MAX_PIXELS);
         goto out;
      }
      key.roll_block_fast_loop = 1;
      uses_txd = false;
      fs2cs_cs = hk_fs2cs_get_or_compile(dev, p->vs, p->fs, &key, &uses_txd);
      block_cs_failed =
         fs2cs_cs && fs2cs_cs->only_linked && fs2cs_cs->data_size == 0 &&
         !hk_fs2cs_block_store_cs_ok(fs2cs_cs->b.info.nr_gprs,
                                     fs2cs_cs->b.info.scratch_size,
                                     fs2cs_cs->b.info.stats.spills,
                                     fs2cs_cs->b.info.stats.fills);
      if (fs2cs_cs && fs2cs_cs->only_linked && fs2cs_cs->data_size == 0 &&
          !block_cs_failed) {
         fs2cs_block_roll_note(p->fs, block_reject_sig);
         p->rolled_heavy = true;
      }
   }
   if (!fs2cs_cs || !fs2cs_cs->only_linked || fs2cs_cs->data_size != 0 ||
       (!agx2 && (any_dst_read || uses_stencil) &&
        !fs2cs_cs->info.agx3_indexed_sampler_valid) ||
       block_cs_failed) {
      if (use_block_store && fs2cs_cs)
         fs2cs_block_reject_note(p->fs, block_reject_sig);
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_COMPILE);
      goto out;
   }
   /* Shaders whose fast branch fell back to 1/4-rate txd/quad-shuffle only beat
    * hardware 3D on small targets (<= 256x256); refuse them on large targets. */
   if (uses_txd && disp_px > 65536u) {
      if (use_block_store)
         fs2cs_block_reject_note(p->fs,
                                 block_reject_sig | FS2CS_BLOCK_REJECT_TXD_LARGE);
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_TXD);
      goto out;
   }

   const uint32_t wg_sz = (use_block_store || any_dst_read) ? 16u : 8u;
   const uint32_t tile_px = use_block_store ? 32u : wg_sz;
   const int32_t orig_x = use_block_store ? (disp_x0 & ~31)
                        : any_dst_read    ? (disp_x0 & ~15)
                                          : disp_x0;
   const int32_t orig_y = use_block_store ? (disp_y0 & ~31)
                        : any_dst_read    ? (disp_y0 & ~15)
                                          : disp_y0;
   const uint32_t tiles_x = DIV_ROUND_UP((uint32_t)(disp_x1 - orig_x), tile_px);
   const uint32_t tiles_y = DIV_ROUND_UP((uint32_t)(disp_y1 - orig_y), tile_px);

   /* Flush graphics push descriptors, VBO root entries, and VS/FS constants. */
   if (!state_captured) {
      if (gfx->descriptors.push_dirty)
         hk_cmd_buffer_flush_push_descriptors(cmd, &gfx->descriptors);
      if (p->vs->info.vs.attribs_read)
         hk_fs2cs_refresh_vbo_root(cmd, p->vs, dyn);
   }

   const uint64_t vs_const =
      p->vs->data_size ? hk_cmd_upload_constants(cmd, p->vs, MESA_SHADER_VERTEX)
                       : 0;
   const uint64_t fs_const =
      p->fs->data_size
         ? hk_cmd_upload_constants(cmd, p->fs, MESA_SHADER_FRAGMENT)
         : 0;
   if ((p->vs->data_size && !vs_const) || (p->fs->data_size && !fs_const)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DISPATCH);
      goto out;
   }

   const bool z_neg1_to_1 = dyn->vp.depth_clip_negative_one_to_one;
   const float vp_scale_x = vp.width * 0.5f;
   const float vp_scale_y = vp.height * 0.5f;
   const float vp_trans_x = vp.x + vp_scale_x;
   const float vp_trans_y = vp.y + vp_scale_y;
   const float vp_z_scale =
      z_neg1_to_1 ? 0.5f * (vp.maxDepth - vp.minDepth)
                  : (vp.maxDepth - vp.minDepth);
   const float vp_z_bias =
      z_neg1_to_1 ? 0.5f * (vp.maxDepth + vp.minDepth) : vp.minDepth;
   const float vp_min_z = MIN2(vp.minDepth, vp.maxDepth);
   const float vp_max_z = MAX2(vp.minDepth, vp.maxDepth);

   uint32_t pflags = 0;
   if (dyn->rs.cull_mode & VK_CULL_MODE_FRONT_BIT)
      pflags |= HK_FS2CS_FLAG_CULL_FRONT;
   if (dyn->rs.cull_mode & VK_CULL_MODE_BACK_BIT)
      pflags |= HK_FS2CS_FLAG_CULL_BACK;
   if (dyn->rs.front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE)
      pflags |= HK_FS2CS_FLAG_FRONT_CCW;
   if (dyn->rs.depth_clamp_enable)
      pflags |= HK_FS2CS_FLAG_DEPTH_CLAMP;
   if (!vk_rasterization_state_depth_clip_enable(&dyn->rs))
      pflags |= HK_FS2CS_FLAG_DEPTH_CLIP_DISABLE;
   if (z_neg1_to_1)
      pflags |= HK_FS2CS_FLAG_Z_NEG1_TO_1;
   if (dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT)
      pflags |= HK_FS2CS_FLAG_PROVOKING_LAST;

   uint64_t ib_addr = 0;
   uint32_t ib_range = 0;
   uint32_t ib_size_B = 4;
   if (indexed) {
      ib_size_B = agx_index_size_to_B(idx_state->size);
      ib_addr = idx_state->buffer.addr;
      ib_range = (uint32_t)MIN2(idx_state->buffer.range, (uint64_t)UINT32_MAX);
   }

   struct hk_fs2cs_params params = {
      .vp_scale_x = vp_scale_x,
      .vp_scale_y = vp_scale_y,
      .vp_trans_x = vp_trans_x,
      .vp_trans_y = vp_trans_y,
      .vp_z_scale = vp_z_scale,
      .vp_z_bias = vp_z_bias,
      .vp_min_z = vp_min_z,
      .vp_max_z = vp_max_z,
      .vp_min_x = vpx0,
      .vp_max_x = vpx1,
      .vp_min_y = vpy0,
      .vp_max_y = vpy1,
      .origin_x = orig_x,
      .origin_y = orig_y,
      .disp_x0 = disp_x0,
      .disp_y0 = disp_y0,
      .disp_x1 = disp_x1,
      .disp_y1 = disp_y1,
      .ra_x0 = ra_x0,
      .ra_y0 = ra_y0,
      .ra_x1 = ra_x1,
      .ra_y1 = ra_y1,
      .clear_x0 = clear_x0,
      .clear_y0 = clear_y0,
      .clear_x1 = clear_x1,
      .clear_y1 = clear_y1,
      .sc_x0 = sc_x0,
      .sc_y0 = sc_y0,
      .sc_x1 = sc_x1,
      .sc_y1 = sc_y1,
      .blend_constants = {
         dyn->cb.blend_constants[0],
         dyn->cb.blend_constants[1],
         dyn->cb.blend_constants[2],
         dyn->cb.blend_constants[3],
      },
      .first_vertex = first,
      .vertex_offset = vertex_offset,
      .first_instance = first_instance,
      .flags = pflags,
      .load_clear_mask = load_clear_mask,
      .num_tris = num_tris,
      .prims_per_inst = prims_per_inst,
      .index_count = count,
      .index_buffer_addr = ib_addr,
      .index_buffer_range_B = ib_range,
      .index_size_B = ib_size_B,
      .mip_w = (int32_t)mip_w,
      .mip_h = (int32_t)mip_h,
      .stencil_front =
         uses_stencil ? hk_fs2cs_pack_stencil_face(&dyn->ds.stencil.front) : 0u,
      .stencil_back =
         uses_stencil ? hk_fs2cs_pack_stencil_face(&dyn->ds.stencil.back) : 0u,
      .restart_index =
         primitive_restart ? dyn->ia.primitive_restart_index : 0u,
      .instance_count = instance_count,
   };
   for (unsigned i = 0; i < rt_count; ++i) {
      const uint32_t *clear_src =
         (i == 0 && has_pending_clear)
            ? cmd->state.fs2cs.pending_clear_att.clearValue.color.uint32
            : render->color_att[i].clear_colour;
      hk_fs2cs_normalize_clear_color(rt_fmts[i], clear_src,
                                     params.clear_color[i]);
   }

   const size_t pbe_upload_B =
      uses_stencil
         ? (agx2 ? offsetof(struct hk_fs2cs_desc_table,
                            tex[HK_FS2CS_STENCIL_TEX_SLOT + 1])
                 : offsetof(struct hk_fs2cs_desc_table,
                            tex_heap[HK_FS2CS_STENCIL_TEX_SLOT + 1]))
         : (!any_dst_read ? rt_count * sizeof(descs.pbe[0])
            : agx2        ? offsetof(struct hk_fs2cs_desc_table, tex[rt_count])
                          : offsetof(struct hk_fs2cs_desc_table,
                                     tex_heap[rt_count]));
   uint64_t pbe_gpu = hk_pool_upload(cmd, &descs, pbe_upload_B, 32);
   uint64_t params_gpu = hk_pool_upload(cmd, &params, sizeof(params), 16);
   if (!pbe_gpu || !params_gpu) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DISPATCH);
      goto out;
   }

   /* Upload an immutable graphics root snapshot augmented with pbe_set and
    * geometry_params without mutating cmd->state.gfx.descriptors.root. When
    * either bound shader carries an unpromoted late-descriptor lazy-twin
    * source, snapshot the full root table so submit-time patching can rebuild
    * constants and uniform DMA ranges for the promoted twin. */
   const bool needs_lazy_site =
      fs2cs_shader_has_late_lazy_source(p->vs_api) ||
      fs2cs_shader_has_late_lazy_source(p->fs_api);
   struct hk_lazy_twin_ref *vs_ref = NULL, *fs_ref = NULL;
   if (unlikely(needs_lazy_site)) {
      vs_ref = hk_api_shader_get_lazy_twin_ref(p->vs_api);
      fs_ref = hk_api_shader_get_lazy_twin_ref(p->fs_api);
      if (!vs_ref || !fs_ref) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_SHADERS);
         goto out;
      }
   }

   const size_t root_size =
      unlikely(needs_lazy_site) ? sizeof(struct hk_root_descriptor_table)
                                : hk_shader_root_size(fs2cs_cs);
   struct agx_ptr root_alloc = hk_pool_alloc(cmd, root_size, 64);
   if (!root_alloc.gpu) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DISPATCH);
      goto out;
   }

   p->root_copy = state_captured ? snap->desc.root : gfx->descriptors.root;
   if (state_captured && p->vs->info.vs.attribs_read)
      fs2cs_fill_vbo_root(&p->root_copy, vb_arr, p->vs, dyn);
   p->root_copy.root_desc_addr = root_alloc.gpu;
   p->root_copy.sets[key.pbe_set] = pbe_gpu;
   p->root_copy.draw.geometry_params = params_gpu;
   p->root_copy.draw.vs_constant_data_addr = vs_const;
   p->root_copy.draw.fs_constant_data_addr = fs_const;
   hk_root_set_device_constants(&p->root_copy, dev);
   memcpy(root_alloc.cpu, &p->root_copy, root_size);

   p->fs2cs_cs = fs2cs_cs;
   p->key = key;
   p->root_alloc = root_alloc;
   p->root_size = root_size;
   p->tiles_x = tiles_x;
   p->tiles_y = tiles_y;
   p->wg_sz = wg_sz;
   p->needs_lazy_site = needs_lazy_site;
   p->vs_ref = vs_ref;
   p->fs_ref = fs_ref;
   p->any_agx2_compressed = any_agx2_compressed;
   memcpy(p->rt_agx2_compressed, rt_agx2_compressed,
          sizeof(rt_agx2_compressed));
   p->uses_stencil = uses_stencil;
   ok = true;

out:
   if (state_captured) {
      gfx->shaders[MESA_SHADER_VERTEX] = live_vs;
      gfx->shaders[MESA_SHADER_FRAGMENT] = live_fs;
      fs2cs_load_desc_snap(&gfx->descriptors, live_desc, false);
   }
   return ok;
}

static void
fs2cs_record_lazy_twin_site(struct hk_cmd_buffer *cmd, struct hk_cs *target_cs,
                            const struct fs2cs_prepared_draw *p,
                            void *dispatch_record)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_api_shader *vs_api = p->vs_api;
   const struct hk_api_shader *fs_api = p->fs_api;
   const uint32_t vs_min_lod =
      (vs_api->late_desc_lazy_twin && vs_api->min_lod_source)
         ? (vs_api->min_lod_candidate_mask & ~vs_api->min_lod_emulated_mask)
         : 0;
   const uint32_t fs_min_lod =
      (fs_api->late_desc_lazy_twin && fs_api->min_lod_source)
         ? (fs_api->min_lod_candidate_mask & ~fs_api->min_lod_emulated_mask)
         : 0;
   const uint8_t vs_lod_bias =
      (vs_api->late_desc_lazy_twin && vs_api->lod_bias_source)
         ? vs_api->lod_bias_trigger_mask
         : 0;
   const uint8_t fs_lod_bias =
      (fs_api->late_desc_lazy_twin && fs_api->lod_bias_source)
         ? fs_api->lod_bias_trigger_mask
         : 0;
   const uint8_t vs_long_texel =
      (vs_api->late_desc_lazy_twin && vs_api->long_texel_source &&
       (vs_api->long_texel_trigger_mask & HK_LONG_TEXEL_INTEGER))
         ? vs_api->long_texel_trigger_mask
         : 0;
   const uint8_t fs_long_texel =
      (fs_api->late_desc_lazy_twin && fs_api->long_texel_source &&
       (fs_api->long_texel_trigger_mask & HK_LONG_TEXEL_INTEGER))
         ? fs_api->long_texel_trigger_mask
         : 0;
   const uint8_t vs_store_window =
      vs_api->late_desc_lazy_twin
         ? hk_api_shader_store_window_unemulated_mask(vs_api)
         : 0;
   const uint8_t fs_store_window =
      fs_api->late_desc_lazy_twin
         ? hk_api_shader_store_window_unemulated_mask(fs_api)
         : 0;
   struct hk_lazy_twin_site site = {
      .kind = HK_LAZY_TWIN_SITE_FS2CS,
      .cs = target_cs,
      .record = dispatch_record,
      .needs_border =
         (vs_api->late_desc_lazy_twin && vs_api->border_source != NULL) ||
         (fs_api->late_desc_lazy_twin && fs_api->border_source != NULL),
      .needs_minmax =
         (vs_api->late_desc_lazy_twin && vs_api->minmax_source != NULL) ||
         (fs_api->late_desc_lazy_twin && fs_api->minmax_source != NULL),
      .lod_bias_trigger_mask = vs_lod_bias | fs_lod_bias,
      .long_texel_trigger_mask = vs_long_texel | fs_long_texel,
      .store_window_unemulated_mask =
         vs_store_window | fs_store_window,
      .min_lod_unemulated_mask = vs_min_lod | fs_min_lod,
      .root_gpu = p->root_alloc.gpu,
      .root_cpu = p->root_alloc.cpu,
      .root_size = (uint32_t)p->root_size,
      .fs2cs = {
         .vs_ref = p->vs_ref,
         .fs_ref = p->fs_ref,
         .key = p->key,
         .global_size = {p->tiles_x * p->wg_sz, p->tiles_y * p->wg_sz, 1u},
         .local_size = {(uint16_t)p->wg_sz, (uint16_t)p->wg_sz, 1u},
         .vs_lod_bias_trigger_mask = vs_lod_bias,
         .fs_lod_bias_trigger_mask = fs_lod_bias,
         .vs_long_texel_trigger_mask = vs_long_texel,
         .fs_long_texel_trigger_mask = fs_long_texel,
      },
   };
   const uint16_t fs2cs_border_mask =
      (vs_api->late_desc_lazy_twin && vs_api->border_source
          ? vs_api->border_set_mask
          : 0) |
      (fs_api->late_desc_lazy_twin && fs_api->border_source
          ? fs_api->border_set_mask
          : 0);
   hk_cmd_lazy_twin_site_init_border(cmd, &site, &gfx->descriptors,
                                     fs2cs_border_mask);
   const uint16_t fs2cs_minmax_mask =
      (vs_api->late_desc_lazy_twin && vs_api->minmax_source
          ? vs_api->minmax_set_mask
          : 0) |
      (fs_api->late_desc_lazy_twin && fs_api->minmax_source
          ? fs_api->minmax_set_mask
          : 0);
   hk_cmd_lazy_twin_site_init_minmax(cmd, &site, &gfx->descriptors,
                                     fs2cs_minmax_mask);
   hk_cmd_buffer_note_lazy_twin_site(cmd, &site);
}

static bool
fs2cs_dispatch_prepared(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        const struct fs2cs_prepared_draw *p,
                        const struct hk_rendering_state *render,
                        unsigned rt_count, void **dispatch_record_out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool agx2 = agx_chip_is_agx2(dev->dev.chip);
   bool reset_ok = true;
   if (agx2 && p->any_agx2_compressed && p->fs2cs_cs->info.set_count + 1 <= 16)
      reset_ok = hk_fs2cs_reset_agx2_compressed_meta(
         cmd, cs, render, p->rt_agx2_compressed, rt_count);
   if (!reset_ok)
      return false;

   uint64_t dispatch_read_bloom = p->read_bloom;
   if (p->uses_stencil || (p->cdm_ro_stages && dispatch_read_bloom == 0) ||
       p->fs2cs_cs->info.reads_texel_buffers ||
       p->fs2cs_cs->info.writes_texel_buffers ||
       cmd->state.gfx.descriptors.buffer_active != 0)
      dispatch_read_bloom = UINT64_MAX;
   cmd->state.fs2cs.dispatch_read_bloom = dispatch_read_bloom;
   cmd->state.fs2cs.has_dispatch_read_bloom = true;

   bool ok;
   if (agx2) {
      ok = hk_fs2cs_dispatch_agx2(cmd, cs, p->fs2cs_cs, p->root_alloc.gpu,
                                  p->tiles_x, p->tiles_y, p->wg_sz,
                                  dispatch_record_out);
   } else if (agx_chip_hal300_path(dev->dev.chip)) {
      ok = hk_fs2cs_dispatch_m5(cmd, cs, p->fs2cs_cs, &p->root_copy,
                                p->root_alloc.gpu, p->tiles_x, p->tiles_y,
                                p->wg_sz, dispatch_record_out);
   } else {
      ok = hk_fs2cs_dispatch_g17p(cmd, cs, p->fs2cs_cs, &p->root_copy,
                                  p->root_alloc.gpu, p->tiles_x, p->tiles_y,
                                  p->wg_sz, dispatch_record_out);
   }
   cmd->state.fs2cs.has_dispatch_read_bloom = false;
   cmd->state.fs2cs.dispatch_read_bloom = 0;
   return ok;
}

bool
hk_fs2cs_execute_pending(struct hk_cmd_buffer *cmd)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   if (!cmd->state.fs2cs.pending)
      return false;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (cmd->state.fs2cs.merge_follows) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_MERGED);
      return false;
   }
   if (cmd->state.fs2cs.tiny_blend_quad && !cmd->state.fs2cs.compute_follows) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_BLEND);
      return false;
   }

   struct hk_cs *vdm_cs = cmd->current_cs.gfx;
   const struct hk_rendering_state *render = &gfx->render;
   const unsigned rt_count = render->color_att_count;
   if (!vdm_cs || vdm_cs != cmd->sync.pass_vdm || vdm_cs->stats.cmds != 0 ||
       vdm_cs->m5_continued_pass ||
       cmd->current_cs.pre_gfx || cmd->current_cs.post_gfx ||
       rt_count < 1 || rt_count > HK_FS2CS_MAX_RTS) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_PASS_SHAPE);
      return false;
   }

   const uint32_t draw_count =
      cmd->state.fs2cs.draw_count ? cmd->state.fs2cs.draw_count : 1u;
   const bool any_captured =
      draw_count > 1 || cmd->state.fs2cs.last_draw_captured;
   if (draw_count > HK_FS2CS_MAX_DRAWS ||
       (any_captured && !cmd->state.fs2cs.multidraw)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_PASS_SHAPE);
      return false;
   }

   struct hk_api_shader *live_vs = gfx->shaders[MESA_SHADER_VERTEX];
   struct hk_api_shader *live_fs = gfx->shaders[MESA_SHADER_FRAGMENT];
   struct hk_fs2cs_desc_snap live_desc;
   if (any_captured)
      fs2cs_save_desc_snap(&gfx->descriptors, &live_desc);

   struct fs2cs_prepared_draw prep[HK_FS2CS_MAX_DRAWS];
   uint64_t read_bloom = 0;
   uint8_t cdm_ro_stages = 0;
   bool any_uses_stencil = false;
   for (uint32_t d = 0; d < draw_count; ++d) {
      if (!fs2cs_prepare_draw(cmd, d, draw_count, live_vs, live_fs, &live_desc,
                              &prep[d]))
         return false;
      read_bloom |= prep[d].read_bloom;
      cdm_ro_stages |= prep[d].cdm_ro_stages;
      any_uses_stencil |= prep[d].uses_stencil;
   }
   if (cdm_ro_stages)
      read_bloom |= vdm_cs->sync.read_img_bloom;

   /* Determine whether we can coalesce into the open FS2CS CDM stream or must
    * open a fresh CDM stream for this render pass replacement. */
   const bool agx2 = agx_chip_is_agx2(dev->dev.chip);
   const bool alias_scope = hk_cmd_alias_scope(cmd);
   const bool needs_gfx_mem = render->m5_attachments_reach_memory;
   const uint16_t stream_kinds =
      HK_SYNC_GFX | (needs_gfx_mem ? HK_SYNC_GFX_MEM : 0);

   struct hk_cs *open_cs = cmd->current_cs.cs;
   bool overlaps_open_cs = false;
   const bool can_coalesce =
      fs2cs_open_cs_has_capacity(dev, open_cs, draw_count) &&
      hk_sync_can_reuse_fs2cs_cs_bloom_ex(cmd, vdm_cs, open_cs, read_bloom,
                                          cdm_ro_stages, any_uses_stencil,
                                          &overlaps_open_cs);

   if (cmd->state.fs2cs.tiny_blend_quad && !can_coalesce) {
      struct hk_cs *prev_cdm =
         !open_cs ? hk_fs2cs_prev_mergeable_cdm(cmd, vdm_cs, draw_count,
                                                any_uses_stencil)
                  : NULL;
      const bool can_merge_prev_cdm =
         prev_cdm &&
         hk_sync_can_merge_fs2cs_prev_cdm_ex(cmd, vdm_cs, prev_cdm,
                                             stream_kinds, read_bloom,
                                             cdm_ro_stages, any_uses_stencil);
      if (!can_merge_prev_cdm) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_BLEND);
         return false;
      }
   }
   if (any_uses_stencil && draw_count > 1) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DEPTH_STENCIL);
      return false;
   }
   /* The dispatch saves more time in a stream with other work, so it may cover
    * more pixels there. Rolled heavy block-store passes require proven
    * coalescing or a following compute dispatch (never speculative
    * fs2cs_may_follow()) to exceed their 256x256 standalone budget. */
   const bool shares_stream = can_coalesce || cmd->state.fs2cs.stream_follows;
   const bool heavy_shares_stream =
      can_coalesce || cmd->state.fs2cs.compute_follows;
   for (uint32_t d = 0; d < draw_count; ++d) {
      const uint64_t chip_stream_max_px = hk_fs2cs_block_store_max_pixels(
         dev->dev.chip,
         prep[d].rolled_heavy ? heavy_shares_stream : shares_stream,
         prep[d].rolled_heavy);
      uint64_t stream_max_px =
         draw_count > 1 ? MIN2(HK_FS2CS_MULTIDRAW_MAX_PIXELS, chip_stream_max_px)
                        : chip_stream_max_px;
      if (prep[d].uses_stencil)
         stream_max_px =
            MIN2(stream_max_px, (uint64_t)HK_FS2CS_STENCIL_MAX_PIXELS);
      if (prep[d].disp_px > stream_max_px) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_MAX_PIXELS);
         return false;
      }
   }
   struct hk_cs *target_cs = NULL;
   struct hk_fs2cs_multidraw *md = cmd->state.fs2cs.multidraw;
   void *dispatch_records[HK_FS2CS_MAX_DRAWS] = {NULL};

   if (can_coalesce) {
      /* hk_CmdPipelineBarrier2() already emitted the required CDM visibility
       * flush for any RAW/WAW barrier on open_cs (and kept the weak ordering
       * barrier for pure WAR/execution-only or disjoint attachment-only
       * barriers), while hk_agx3_prepare_cdm_dispatch_ex() materializes any
       * deferred SSBO/transfer flush. Only emit a visibility flush here when
       * this pass overlaps an attachment already written by open_cs, or when
       * an internal hk_sync_barrier() cut on open_cs bypassed
       * hk_CmdPipelineBarrier2() (leaving app_dispatch_end armed). */
      uint64_t pass_read_bloom =
         (any_uses_stencil || (cdm_ro_stages && read_bloom == 0) ||
          gfx->descriptors.buffer_active != 0)
            ? UINT64_MAX
            : read_bloom;
      uint64_t pass_write_bloom = hk_fs2cs_color_att_write_bloom(cmd);
      for (uint32_t d = 0; d < draw_count; ++d) {
         if ((prep[d].cdm_ro_stages && prep[d].read_bloom == 0) ||
             prep[d].fs2cs_cs->info.reads_texel_buffers ||
             prep[d].fs2cs_cs->info.writes_texel_buffers) {
            pass_read_bloom = UINT64_MAX;
            if (prep[d].fs2cs_cs->info.writes_texel_buffers)
               pass_write_bloom = UINT64_MAX;
         }
      }
      const bool att_deferred = hk_fs2cs_order_in_stream_bloom(
         cmd, vdm_cs, open_cs, overlaps_open_cs, pass_read_bloom,
         pass_write_bloom);
      const void *const last_flush = open_cs->strong_flush_end;

      bool dispatched = true;
      uint32_t emitted = 0;
      for (uint32_t d = 0; d < draw_count; ++d) {
         if (d > 0) {
            if (hk_cdm_visibility_flush_needed(dev, open_cs, alias_scope)) {
               hk_ensure_cs_has_space(cmd, open_cs,
                                      agx2 ? AGX_CDM_BARRIER_LENGTH
                                           : AGX3_CDM_BARRIER_SIZE);
               hk_cdm_visibility_flush(dev, open_cs, alias_scope);
            }
            open_cs->app_dispatch_end = NULL;
            open_cs->overlap_precomp_end = NULL;
            if (!agx2 && !alias_scope)
               hk_cdm_note_alias_site(cmd, open_cs);
         }
         if (prep[d].state_captured)
            fs2cs_load_desc_snap(&gfx->descriptors, &md->draws[d].desc, false);
         const bool d_ok = fs2cs_dispatch_prepared(
            cmd, open_cs, &prep[d], render, rt_count, &dispatch_records[d]);
         if (d_ok) {
            emitted++;
            hk_fs2cs_note_reads(cmd, open_cs, prep[d].vs, prep[d].fs);
            if (prep[d].uses_stencil)
               fs2cs_note_stencil_read(cmd, open_cs, render->stencil_att.iview);
         }
         if (prep[d].state_captured)
            fs2cs_load_desc_snap(&gfx->descriptors, &live_desc, false);
         if (!d_ok) {
            dispatched = false;
            if (emitted > 0)
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_OUT_OF_DEVICE_MEMORY);
            break;
         }
      }
      /* The deferred dependency still covers the passes before this one.
       * On G18G, hk_fs2cs_dispatch_m5() always appends an inline flags=5
       * strong tail after the new pass (advancing strong_flush_end even when
       * it elided the preceding launch's barrier and overlapped the passes),
       * so re-arm pending_att_flush whenever att_deferred stayed active. */
      if (att_deferred && (open_cs->strong_flush_end == last_flush ||
                           agx_chip_is_agx3d(dev->dev.chip)))
         open_cs->pending_att_flush = true;
      if (!dispatched && emitted == 0) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DISPATCH);
         return false;
      }

      target_cs = open_cs;
      open_cs->fs2cs_flushed = false;
      open_cs->compute_attachments.complete = false;
      open_cs->dead_clear_cdm_unknown = true;
      if (vdm_cs->sync.alias_image_render)
         open_cs->sync.alias_image_render = true;
      uint64_t color_att_bloom = 0;
      for (unsigned i = 0; i < rt_count; ++i) {
         const struct hk_image_view *iv = render->color_att[i].iview;
         const uint32_t l0 = iv->vk.base_array_layer;
         hk_sync_pass_fill(cmd, iv->vk.image, iv->vk.base_mip_level, l0, l0 + 1);
         const uint64_t rt_bloom = hk_image_att_bloom_cmd(cmd, iv->vk.image);
         color_att_bloom |= rt_bloom;
         open_cs->fs2cs_dirty_att_bloom |= rt_bloom;
      }
      /* The replacement CDM dispatch writes only the color attachments; keep
       * any read-only stencil footprint through hk_sync_replace_render_into_cs_ex()
       * for RAW wait calculation, then prune all Z/S footprints before
       * hk_sync_end_rendering() commits written pass records. */
      vdm_cs->sync.att_bloom = color_att_bloom;
      open_cs->sync.reads_images = true;
      open_cs->sync.writes_images = true;
      hk_sync_pass_prune_zs_footprints_ex(cmd, any_uses_stencil);
      hk_sync_replace_render_into_cs_ex(cmd, vdm_cs, open_cs, stream_kinds,
                                        read_bloom, cdm_ro_stages);
      if (any_uses_stencil)
         hk_sync_pass_prune_zs_footprints(cmd);
      if (unlikely(hk_fs2cs_stats_enabled()))
         p_atomic_inc(&dev->fs2cs.stats.coalesced);
   } else {
      hk_cmd_buffer_end_compute(cmd);
      const struct list_head *before_fills = cmd->control_streams.prev;
      cmd->sync.kind_override = stream_kinds;

      struct hk_cs *cdm_cs = hk_cmd_buffer_get_cs(cmd, true /* compute */);
      if (cdm_cs) {
         cdm_cs->sync.reads_images = true;
         cdm_cs->sync.writes_images = true;
      }
      bool dispatched = cdm_cs != NULL;
      uint32_t emitted = 0;
      for (uint32_t d = 0; d < draw_count && dispatched; ++d) {
         if (d > 0) {
            if (hk_cdm_visibility_flush_needed(dev, cdm_cs, alias_scope)) {
               hk_ensure_cs_has_space(cmd, cdm_cs,
                                      agx2 ? AGX_CDM_BARRIER_LENGTH
                                           : AGX3_CDM_BARRIER_SIZE);
               hk_cdm_visibility_flush(dev, cdm_cs, alias_scope);
            }
            cdm_cs->app_dispatch_end = NULL;
            cdm_cs->overlap_precomp_end = NULL;
            if (!agx2 && !alias_scope)
               hk_cdm_note_alias_site(cmd, cdm_cs);
         }
         if (prep[d].state_captured)
            fs2cs_load_desc_snap(&gfx->descriptors, &md->draws[d].desc, false);
         const bool d_ok = fs2cs_dispatch_prepared(
            cmd, cdm_cs, &prep[d], render, rt_count, &dispatch_records[d]);
         if (d_ok) {
            emitted++;
            hk_fs2cs_note_reads(cmd, cdm_cs, prep[d].vs, prep[d].fs);
            if (prep[d].uses_stencil)
               fs2cs_note_stencil_read(cmd, cdm_cs, render->stencil_att.iview);
         }
         if (prep[d].state_captured)
            fs2cs_load_desc_snap(&gfx->descriptors, &live_desc, false);
         if (!d_ok) {
            dispatched = false;
            if (emitted > 0)
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_OUT_OF_DEVICE_MEMORY);
         }
      }
      if (!dispatched && emitted == 0) {
         cmd->sync.kind_override = 0;
         if (cdm_cs && cdm_cs->stats.cmds == 0) {
            hk_sync_forget_stream(cmd, cdm_cs);
            list_del(&cdm_cs->node);
            hk_cs_recycle_for_cmd(cmd, cdm_cs);
            cmd->current_cs.cs = NULL;
         } else {
            hk_cmd_buffer_end_compute(cmd);
         }
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DISPATCH);
         return false;
      }

      target_cs = cdm_cs;
      cdm_cs->fs2cs_flushed = false;
      cdm_cs->compute_attachments.complete = false;
      cdm_cs->dead_clear_cdm_unknown = true;
      cmd->sync.kind_override = 0;
      if (vdm_cs->sync.alias_image_render)
         cdm_cs->sync.alias_image_render = true;
      uint64_t color_att_bloom = 0;
      for (unsigned i = 0; i < rt_count; ++i) {
         const struct hk_image_view *iv = render->color_att[i].iview;
         const uint32_t l0 = iv->vk.base_array_layer;
         hk_sync_pass_fill(cmd, iv->vk.image, iv->vk.base_mip_level, l0, l0 + 1);
         const uint64_t rt_bloom = hk_image_att_bloom_cmd(cmd, iv->vk.image);
         color_att_bloom |= rt_bloom;
         cdm_cs->fs2cs_dirty_att_bloom |= rt_bloom;
      }
      vdm_cs->sync.att_bloom = color_att_bloom;
      hk_sync_pass_prune_zs_footprints_ex(cmd, any_uses_stencil);
      hk_sync_replace_render_ex(cmd, vdm_cs, before_fills, read_bloom,
                                cdm_ro_stages);
      if (any_uses_stencil)
         hk_sync_pass_prune_zs_footprints(cmd);
   }

   /* FS2CS accesses attachments that are still in attachment-only layouts from
    * a CDM stream. Record non-attachment uses for every touched color/stencil
    * image so submit-time dead-clear VDM stripping cancels any prior clear on
    * those planes across both AGX2 and AGX3. */
   for (unsigned i = 0; i < rt_count; ++i) {
      const struct hk_image_view *iv = render->color_att[i].iview;
      if (iv && iv->vk.image) {
         hk_cclear_note_image_non_att_use(
            cmd, container_of(iv->vk.image, struct hk_image, vk));
      }
   }
   if (any_uses_stencil && render->stencil_att.iview &&
       render->stencil_att.iview->vk.image) {
      hk_cclear_note_image_non_att_use(
         cmd, container_of(render->stencil_att.iview->vk.image,
                           struct hk_image, vk));
   }
   if (target_cs && target_cs->node.next == &cmd->control_streams) {
      target_cs->att_only_expose_mark =
         MAX2(target_cs->att_only_expose_mark, cmd->cclear.att_only_expose_count);
      target_cs->att_only_expose_gen = MAX2(target_cs->att_only_expose_gen,
                                            cmd->cclear.att_only_expose_all_gen);
   }

   for (uint32_t d = 0; d < draw_count; ++d) {
      if (unlikely(!cmd->in_meta &&
                   (!prep[d].vs_api->no_physical_access ||
                    !prep[d].fs_api->no_physical_access))) {
         hk_cs_note_bda_access(cmd, target_cs,
                               !prep[d].vs_api->cover_no_physical_writes ||
                                  !prep[d].fs_api->cover_no_physical_writes);
      }
      if (unlikely(prep[d].needs_lazy_site && dispatch_records[d])) {
         if (prep[d].state_captured)
            fs2cs_load_desc_snap(&gfx->descriptors, &md->draws[d].desc, false);
         fs2cs_record_lazy_twin_site(cmd, target_cs, &prep[d],
                                     dispatch_records[d]);
         if (prep[d].state_captured)
            fs2cs_load_desc_snap(&gfx->descriptors, &live_desc, false);
      }
   }

   /* Retire the unused VDM stream; leave cmd->current_cs.cs open so the next
    * consecutive FS2CS pass can coalesce into it across an in-stream barrier. */
   if (gfx->render.zls_first_cs == vdm_cs)
      gfx->render.zls_first_cs = NULL;
   if (gfx->render.carry_pending_z_cs == vdm_cs)
      gfx->render.carry_pending_z_cs = NULL;
   if (cmd->m5_superset.cs == vdm_cs)
      hk_m5_superset_clear(cmd);
   hk_sync_forget_stream(cmd, vdm_cs);
   list_del(&vdm_cs->node);
   hk_cs_recycle_for_cmd(cmd, vdm_cs);
   cmd->current_cs.gfx = NULL;
   cmd->state.fs2cs.pending = false;
   cmd->state.fs2cs.tiny_blend_quad = false;
   cmd->state.fs2cs.pending_clear = false;
   cmd->state.fs2cs.pending_clear_from_begin_rendering = false;
   cmd->state.fs2cs.draw_count = 0;
   cmd->state.fs2cs.multidraw_eligible = false;
   cmd->state.fs2cs.last_draw_captured = false;
   fs2cs_release_secondary_state(cmd);

   if (unlikely(hk_fs2cs_stats_enabled())) {
      p_atomic_inc(&dev->fs2cs.stats.hits);
      fs2cs_maybe_periodic_dump(dev);
   }

   return true;
}
