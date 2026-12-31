/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_cmd_buffer.h"
#include "hk_sync_dag.h"
#include "hk_compute_pair.h"
#include "hk_identity_copy4.h"
#include "hk_nir_vertex_preamble.h"
#include "util/format/u_format.h"
#include "hk_frame_anatomy.h"
#include "hk_pass_merge.h"
#include "hk_ppp_state.h"
#include "hk_sampler_index.h"
#include "aurora/compiler/agx3_graphics_program.h"
#include "hk_agx3b_compression.h"
#include "hk_ioto_patch.h"
#include "hk_agx3b_varyings.h"

#include "agx_abi.h"
#include "agx_bo.h"
#include "agx_device.h"
#include "aurora/lib/agx_device_aurora.h"
#include "agx_linker.h"
#include "agx_tilebuffer.h"
#include "agx_usc.h"
#include "decode.h"
#include "hk_agx3_ioto_program_core.h"
#include "aurora/compiler/agx3_compute_program.h"
#include "aurora/compiler/agx3_transcode.h"
#include "aurora/lib/agx3_compute_program_core.h"
#include "aurora/lib/agx3_cdm_direct_launch_semantic_core.h"
#include "aurora/compiler/agx_debug.h"
#include "hk_agx3_vdm_decode.h"
#include "aurora/lib/agx_ioto_load_core.h"
#include "aurora/lib/agx_chip.h"
#include "hk_buffer.h"
#include "hk_acceleration_structure.h"
#include "hk_cmd_pool.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_draw_coverage.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_nir_lower_mesh.h"
#include "hk_physical_device.h"
#include "hk_query_pool.h"
#include "hk_queue.h"
#include "hk_shader.h"
#include "libagx_shaders.h"

#include "c11/threads.h"
#include "util/cache_ops.h"
#include "util/os_misc.h"
#include "util/u_atomic.h"
#include <inttypes.h>
#include <stdio.h>
#include <unistd.h>
#include "util/log.h"
#include "util/u_debug.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_debug.h"
#include "util/os_time.h"

#include <inttypes.h>
#include <stdio.h>

#include "aurora/genxml/agx3_cmdstream.h"
#include "aurora/lib/agx_ppp_hal300_depth_stencil_core.h"
#include "aurora/lib/agx_ppp_w_clamp_cull2_core.h"
#include "aurora/lib/agx_vdm_barrier_core.h"
#include "aurora/lib/agx_vdm_stream_link_core.h"
#include "aurora/lib/agx3c_va.h"
#include "aurora/lib/agx_vdm_stream_terminate_core.h"
#include "aurora/lib/agx_va_runtime_hole.h"
#include "libagx_dgc.h"
#include "aurora/libagx/generated_commands.h"
#include "pool.h"
#include "shader_enums.h"
#include "vk_pipeline_layout.h"
#include "vk_common_entrypoints.h"
#include "vk_synchronization.h"

#include "util/list.h"
#include "util/macros.h"
#include "util/u_dynarray.h"
#include "vulkan/vulkan_core.h"

static inline void
hk_g17p_vdm_cache_insert_alloc(struct hk_cmd_buffer *cmd,
                               struct hk_vdm_allocation *alloc)
{
   if (cmd->g17p_vdm_last_allocation == alloc)
      return;
   if (cmd->g17p_vdm_recent_allocations[0] == alloc) {
      cmd->g17p_vdm_recent_allocations[0] = cmd->g17p_vdm_last_allocation;
   } else if (cmd->g17p_vdm_recent_allocations[1] == alloc) {
      cmd->g17p_vdm_recent_allocations[1] = cmd->g17p_vdm_recent_allocations[0];
      cmd->g17p_vdm_recent_allocations[0] = cmd->g17p_vdm_last_allocation;
   } else {
      cmd->g17p_vdm_recent_allocations[2] = cmd->g17p_vdm_recent_allocations[1];
      cmd->g17p_vdm_recent_allocations[1] = cmd->g17p_vdm_recent_allocations[0];
      cmd->g17p_vdm_recent_allocations[0] = cmd->g17p_vdm_last_allocation;
   }
   cmd->g17p_vdm_last_allocation = alloc;
}

static inline void
hk_g17p_vdm_cache_insert_bo(struct hk_cmd_buffer *cmd, struct hk_cmd_bo *bo)
{
   if (cmd->g17p_vdm_recent_bos[0] == bo)
      return;
   if (cmd->g17p_vdm_recent_bos[1] == bo) {
      cmd->g17p_vdm_recent_bos[1] = cmd->g17p_vdm_recent_bos[0];
   } else if (cmd->g17p_vdm_recent_bos[2] == bo) {
      cmd->g17p_vdm_recent_bos[2] = cmd->g17p_vdm_recent_bos[1];
      cmd->g17p_vdm_recent_bos[1] = cmd->g17p_vdm_recent_bos[0];
   } else {
      cmd->g17p_vdm_recent_bos[3] = cmd->g17p_vdm_recent_bos[2];
      cmd->g17p_vdm_recent_bos[2] = cmd->g17p_vdm_recent_bos[1];
      cmd->g17p_vdm_recent_bos[1] = cmd->g17p_vdm_recent_bos[0];
   }
   cmd->g17p_vdm_recent_bos[0] = bo;
}

static inline bool
hk_g17p_vdm_lookup_alloc(const struct hk_vdm_allocation *alloc,
                         uint64_t primary, uint32_t *compact)
{
   if (!alloc || !alloc->alias || primary < alloc->addr ||
       primary - alloc->addr >= alloc->size)
      return false;
   return agx_g17p_vdm_alias_compact_inline(
      alloc->alias + (primary - alloc->addr), compact);
}

__attribute__((cold, noinline)) static uint64_t
hk_g17p_vdm_lookup_bo_alias_slow(struct hk_cmd_buffer *cmd,
                                 struct hk_cmd_bo *bo, uint64_t primary,
                                 bool bind)
{
   if (!bo->span) {
      if (bind) {
         const VkResult result =
            hk_cmd_bo_ensure_vdm_alias(hk_cmd_buffer_pool(cmd), bo);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return 0;
         }
      }

      const uint64_t alias = bo->g17p_vdm_alias + (primary - bo->addr);
      uint32_t compact = 0;
      if (agx_g17p_vdm_alias_compact_inline(alias, &compact))
         return compact;
   }

   mesa_loge("G17P VDM address %#" PRIx64 " has no low command-BO alias",
             primary);
   return 0;
}

static inline bool
hk_g17p_vdm_lookup_bo(struct hk_cmd_buffer *cmd, struct hk_cmd_bo *bo,
                      uint64_t primary, bool has_direct, uint64_t direct,
                      bool bind, bool can_cache, uint64_t *out)
{
   if (!bo || primary < bo->addr || primary - bo->addr >= bo->size)
      return false;

   if (can_cache && cmd->g17p_vdm_recent_bos[0] != bo)
      hk_g17p_vdm_cache_insert_bo(cmd, bo);

   if (likely(has_direct)) {
      *out = direct;
      return true;
   }

   *out = hk_g17p_vdm_lookup_bo_alias_slow(cmd, bo, primary, bind);
   return true;
}

static uint64_t
hk_g17p_vdm_lookup(struct hk_cmd_buffer *cmd, uint64_t primary, bool bind)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!hk_g17p_vdm_low_window_enabled(&dev->dev))
      return primary;

   uint64_t direct = 0;
   const bool has_direct =
      agx_g17p_vdm_payload_compact_inline(primary, &direct);

   /* When no VDM alias slabs are leased on this command buffer, any address
    * inside the lower-root compact VDM aperture names its primary mapping
    * directly without touching the VDM or BO caches. */
   if (likely(has_direct && list_is_empty(&cmd->vdm_allocations)))
      return direct;

   /* Recording owns the command buffer, and non-SIMULTANEOUS_USE submission is
    * externally synchronized to one queue at a time. Keep SIMULTANEOUS_USE
    * submission strictly read-only so concurrent queue submits never race. */
   const bool can_cache =
      bind ||
      !(cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT);

   uint32_t compact = 0;
   if (hk_g17p_vdm_lookup_alloc(cmd->g17p_vdm_last_allocation, primary,
                                &compact))
      return compact;

   for (unsigned i = 0; i < ARRAY_SIZE(cmd->g17p_vdm_recent_allocations); ++i) {
      struct hk_vdm_allocation *alloc = cmd->g17p_vdm_recent_allocations[i];
      if (hk_g17p_vdm_lookup_alloc(alloc, primary, &compact)) {
         if (can_cache)
            hk_g17p_vdm_cache_insert_alloc(cmd, alloc);
         return compact;
      }
   }

   /* Main/stream BOs are distinct agx_bo allocations from VDM slabs, so an
    * address inside one cannot match cmd->vdm_allocations. Check the MRU BO
    * and active stream BO before walking the full VDM allocation list. */
   uint64_t bo_compact = 0;
   struct hk_cmd_bo *const recent0 = cmd->g17p_vdm_recent_bos[0];
   if (hk_g17p_vdm_lookup_bo(cmd, recent0, primary, has_direct, direct, bind,
                             false, &bo_compact))
      return bo_compact;
   if (cmd->uploader.streams.current_bo != recent0 &&
       hk_g17p_vdm_lookup_bo(cmd, cmd->uploader.streams.current_bo, primary,
                             has_direct, direct, bind, can_cache, &bo_compact))
      return bo_compact;

   for (unsigned i = 1; i < ARRAY_SIZE(cmd->g17p_vdm_recent_bos); ++i) {
      if (hk_g17p_vdm_lookup_bo(cmd, cmd->g17p_vdm_recent_bos[i], primary,
                                has_direct, direct, bind, can_cache,
                                &bo_compact))
         return bo_compact;
   }
   if (cmd->uploader.main.current_bo != recent0 &&
       cmd->uploader.main.current_bo != cmd->uploader.streams.current_bo &&
       hk_g17p_vdm_lookup_bo(cmd, cmd->uploader.main.current_bo, primary,
                             has_direct, direct, bind, can_cache, &bo_compact))
      return bo_compact;

   /* Allocations never overlap, so the search order cannot change the
    * answer. New control streams live in the most recent allocation: search
    * from the tail so the lookup at each stream start stays constant time
    * instead of growing with every render pass recorded. */
   list_for_each_entry_rev(struct hk_vdm_allocation, allocation,
                           &cmd->vdm_allocations, link) {
      if (hk_g17p_vdm_lookup_alloc(allocation, primary, &compact)) {
         if (can_cache)
            hk_g17p_vdm_cache_insert_alloc(cmd, allocation);
         return compact;
      }
   }

   /* The constrained G17P main heap is wholly inside the lower-root compact
    * VDM aperture. Control-stream roots and links can therefore name their
    * primary mapping directly. Keep the scarce +8..+32 MiB aliases above for
    * draw-state payloads whose independent HAL200 fields are narrower. */
   if (has_direct) {
      if (can_cache && cmd->uploader.main.bos.next) {
         list_for_each_entry(struct hk_cmd_bo, bo, &cmd->uploader.main.bos,
                             link) {
            if (primary >= bo->addr && primary - bo->addr < bo->size) {
               hk_g17p_vdm_cache_insert_bo(cmd, bo);
               break;
            }
         }
      }
      return direct;
   }

   if (cmd->uploader.main.bos.next) {
      list_for_each_entry(struct hk_cmd_bo, bo, &cmd->uploader.main.bos, link) {
         const uint64_t start = bo->addr;
         if (bo->span || primary < start || primary - start >= bo->size)
            continue;

         if (bind) {
            const VkResult result =
               hk_cmd_bo_ensure_vdm_alias(hk_cmd_buffer_pool(cmd), bo);
            if (result != VK_SUCCESS) {
               vk_command_buffer_set_error(&cmd->vk, result);
               return 0;
            }
         }

         const uint64_t alias = bo->g17p_vdm_alias + (primary - start);
         if (agx_g17p_vdm_alias_compact_inline(alias, &compact)) {
            if (can_cache)
               hk_g17p_vdm_cache_insert_bo(cmd, bo);
            return compact;
         }
         break;
      }
   }

   mesa_loge("G17P VDM address %#" PRIx64 " has no low command-BO alias",
             primary);
   return 0;
}

uint64_t
hk_g17p_vdm_compact(struct hk_cmd_buffer *cmd, uint64_t primary)
{
   return hk_g17p_vdm_lookup(cmd, primary, true);
}

uint64_t
hk_g17p_vdm_alias(struct hk_cmd_buffer *cmd, uint64_t primary)
{
   /* Submission may read a simultaneous-use CB from multiple queues. All
    * VDM roots/links were mapped during recording; never mutate them here. */
   const uint64_t compact = hk_g17p_vdm_lookup(cmd, primary, false);
   return compact ? AGX_G17P_VDM_USER_BASE + compact : 0;
}

static void
hk_descriptor_state_fini(struct hk_cmd_buffer *cmd,
                         struct hk_descriptor_state *desc)
{
   struct hk_cmd_pool *pool = hk_cmd_buffer_pool(cmd);

   for (unsigned i = 0; i < HK_MAX_SETS; i++) {
      if (!desc->push[i])
         continue;
      if (pool->num_free_push_sets < HK_CMD_POOL_PUSH_SET_CACHE_MAX)
         pool->free_push_sets[pool->num_free_push_sets++] = desc->push[i];
      else
         vk_free(&pool->vk.alloc, desc->push[i]);
      desc->push[i] = NULL;
   }
}

/* Writes the stream words of the patch sites. Store whole words (the GPU may
 * read the stream meanwhile when the alias count leaves 0), clean each patched
 * cache line when command memory is CPU-cached, and fence before the
 * submission or host signal that lets the GPU run them. */
void
hk_cmd_buffer_patch_alias_sites(struct hk_cmd_buffer *cmd)
{
   if (p_atomic_read(&cmd->alias_patched) || !cmd->alias_sites.size)
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool cached = hk_g17p_cached_cmd_memory(&dev->dev);
   util_dynarray_foreach(&cmd->alias_sites, struct hk_alias_site, site) {
      __atomic_store_n(site->word, site->value, __ATOMIC_RELAXED);
      if (cached)
         util_flush_inval_range_no_fence(site->word, sizeof(*site->word));
   }

   __sync_synchronize();
   if (util_has_cache_ops())
      util_post_flush_fence();
   p_atomic_set(&cmd->alias_patched, 1);
   p_atomic_set(&cmd->ro_shadow_patched, 1);
   p_atomic_set(&cmd->opt_img_alias_patched, 1);
   if (p_atomic_read(&cmd->pack_gen))
      p_atomic_set(&cmd->pack_gen, p_atomic_inc_return(&dev->next_pack_gen));
}

/* Writes only the HK_ALIAS_SITE_OPT_IMG patch sites (barriers/stream ends
 * following writes that may target a VK_IMAGE_TILING_OPTIMAL sparse image),
 * leaving pure-SSBO and non-sparse image barriers untouched and keeping cmd
 * registered so a later device-wide alias transition still upgrades them. */
static void
hk_cmd_buffer_patch_opt_img_alias_sites(struct hk_cmd_buffer *cmd)
{
   if (p_atomic_read(&cmd->alias_patched) ||
       p_atomic_read(&cmd->opt_img_alias_patched) ||
       !cmd->has_opt_img_alias_sites || !cmd->alias_sites.size)
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool cached = hk_g17p_cached_cmd_memory(&dev->dev);
   bool wrote = false;
   util_dynarray_foreach(&cmd->alias_sites, struct hk_alias_site, site) {
      if (!(site->flags & HK_ALIAS_SITE_OPT_IMG))
         continue;
      __atomic_store_n(site->word, site->value, __ATOMIC_RELAXED);
      if (cached)
         util_flush_inval_range_no_fence(site->word, sizeof(*site->word));
      wrote = true;
   }

   if (wrote) {
      __sync_synchronize();
      if (util_has_cache_ops())
         util_post_flush_fence();
   }
   p_atomic_set(&cmd->opt_img_alias_patched, 1);
   if (wrote && p_atomic_read(&cmd->pack_gen))
      p_atomic_set(&cmd->pack_gen, p_atomic_inc_return(&dev->next_pack_gen));
}

/* Writes only the HK_ALIAS_SITE_RO_SHADOW patch sites (SetEvent2 and G18G CDM
 * stream ends), leaving mid-stream compute barriers untouched and keeping cmd
 * registered so a later device-wide alias transition still upgrades them. */
static void
hk_cmd_buffer_patch_ro_shadow_sites(struct hk_cmd_buffer *cmd)
{
   if (p_atomic_read(&cmd->alias_patched) ||
       p_atomic_read(&cmd->ro_shadow_patched) ||
       !cmd->has_ro_shadow_sites || !cmd->alias_sites.size)
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool cached = hk_g17p_cached_cmd_memory(&dev->dev);
   bool wrote = false;
   util_dynarray_foreach(&cmd->alias_sites, struct hk_alias_site, site) {
      if (!(site->flags & HK_ALIAS_SITE_RO_SHADOW))
         continue;
      __atomic_store_n(site->word, site->value, __ATOMIC_RELAXED);
      if (cached)
         util_flush_inval_range_no_fence(site->word, sizeof(*site->word));
      wrote = true;
   }

   if (wrote) {
      __sync_synchronize();
      if (util_has_cache_ops())
         util_post_flush_fence();
   }
   p_atomic_set(&cmd->ro_shadow_patched, 1);
   if (wrote && p_atomic_read(&cmd->pack_gen))
      p_atomic_set(&cmd->pack_gen, p_atomic_inc_return(&dev->next_pack_gen));
}

void
hk_cmd_buffer_move_sparse_sites(struct hk_cmd_buffer *cmd, const void *from,
                                const void *from_end, uint8_t *to, size_t skip)
{
   util_dynarray_foreach(&cmd->sparse_sites, struct hk_sparse_site, site) {
      const uint8_t *word = (const uint8_t *)site->word;
      if (word < (const uint8_t *)from || word >= (const uint8_t *)from_end)
         continue;

      /* As the alias sites: a site in the folded leading record moves to
       * the trailing record that absorbed it. */
      const size_t offset = word - (const uint8_t *)from;
      site->word = (uint32_t *)(offset < skip ? to - AGX3_CDM_BARRIER_SIZE
                                             : to + offset - skip);
   }
}

void
hk_cmd_note_alias_fd_dep(struct hk_cmd_buffer *cmd, const VkDependencyInfo *dep)
{
   if (unlikely(cmd->state.touches_alias_fd) || !dep)
      return;
   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; ++i) {
      VK_FROM_HANDLE(hk_buffer, buf, dep->pBufferMemoryBarriers[i].buffer);
      if (unlikely(buf && buf->alias_fd)) {
         cmd->state.touches_alias_fd = true;
         return;
      }
   }
   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; ++i) {
      VK_FROM_HANDLE(hk_image, img, dep->pImageMemoryBarriers[i].image);
      if (unlikely(img && img->alias_fd)) {
         cmd->state.touches_alias_fd = true;
         return;
      }
   }
}

/* At vkEndCommandBuffer, once nothing moves the streams any more: a command
 * buffer that waits for a host-set event gets memory scope throughout
 * (hk_cmd_alias_scope()), one recorded while a resource may alias by now is
 * written at once, and any other waits in host_alias.cmd_buffers for
 * hk_device_patch_alias_sites(), besides the check at submission. */
static void
hk_cmd_buffer_end_alias_sites(struct hk_cmd_buffer *cmd)
{
   if (!cmd->alias_sites.size)
      return;

   if (cmd->state.alias_host_wait || cmd->state.touches_alias_fd) {
      hk_cmd_buffer_patch_alias_sites(cmd);
      return;
   }

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   simple_mtx_lock(&dev->host_alias.cmd_lock);
   const bool scope = hk_cdm_alias_scope(dev) ||
                      (cmd->linear_img_deferred_ro_tex &&
                       p_atomic_read(&dev->live_linear_image_buffer_aliases) > 0);
   if (!scope) {
      if (cmd->has_ro_shadow_sites &&
          p_atomic_read(&dev->ro_shadow_writable_live) != 0)
         hk_cmd_buffer_patch_ro_shadow_sites(cmd);
      if (cmd->has_opt_img_alias_sites &&
          p_atomic_read(&dev->opt_img_alias_live) != 0)
         hk_cmd_buffer_patch_opt_img_alias_sites(cmd);
      list_addtail(&cmd->alias_link, &dev->host_alias.cmd_buffers);
      p_atomic_set(&cmd->alias_registered, 1);
   }
   simple_mtx_unlock(&dev->host_alias.cmd_lock);

   if (scope)
      hk_cmd_buffer_patch_alias_sites(cmd);
}

/* Before the recording's command memory is released. */
static void
hk_cmd_buffer_reset_alias_sites(struct hk_cmd_buffer *cmd)
{
   if (p_atomic_read(&cmd->alias_registered)) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      simple_mtx_lock(&dev->host_alias.cmd_lock);
      if (cmd->alias_registered) {
         list_del(&cmd->alias_link);
         p_atomic_set(&cmd->alias_registered, 0);
      }
      simple_mtx_unlock(&dev->host_alias.cmd_lock);
   }

   util_dynarray_clear(&cmd->alias_sites);
   p_atomic_set(&cmd->alias_patched, 0);
   p_atomic_set(&cmd->ro_shadow_patched, 0);
   p_atomic_set(&cmd->opt_img_alias_patched, 0);
   cmd->has_ro_shadow_sites = false;
   cmd->has_opt_img_alias_sites = false;
   cmd->linear_img_deferred_ro_tex = false;
}

/* A command buffer's sites are written once, under host_alias.patch_lock
 * held exclusively unless nothing can read its streams yet
 * (hk_cmd_buffer_end_alias_sites()): submit packing copies a submitted
 * command buffer's streams under the shared lock, and could otherwise copy a
 * word half written. Each word is stored whole, so the GPU itself reads
 * either record. */
unsigned
hk_device_patch_alias_sites(struct hk_device *dev)
{
   unsigned patched = 0;
   simple_mtx_lock(&dev->host_alias.cmd_lock);
   if (!list_is_empty(&dev->host_alias.cmd_buffers)) {
      u_rwlock_wrlock(&dev->host_alias.patch_lock);
      list_for_each_entry_safe(struct hk_cmd_buffer, cmd,
                               &dev->host_alias.cmd_buffers, alias_link) {
         hk_cmd_buffer_patch_alias_sites(cmd);
         list_del(&cmd->alias_link);
         /* After the words: a reset that sees 0 may release them. */
         p_atomic_set(&cmd->alias_registered, 0);
         patched++;
      }
      u_rwlock_wrunlock(&dev->host_alias.patch_lock);
   }
   simple_mtx_unlock(&dev->host_alias.cmd_lock);
   return patched;
}

unsigned
hk_device_patch_linear_image_sites(struct hk_device *dev)
{
   unsigned patched = 0;
   simple_mtx_lock(&dev->host_alias.cmd_lock);
   if (!list_is_empty(&dev->host_alias.cmd_buffers)) {
      u_rwlock_wrlock(&dev->host_alias.patch_lock);
      list_for_each_entry_safe(struct hk_cmd_buffer, cmd,
                               &dev->host_alias.cmd_buffers, alias_link) {
         if (!cmd->linear_img_deferred_ro_tex)
            continue;
         hk_cmd_buffer_patch_alias_sites(cmd);
         list_del(&cmd->alias_link);
         /* After the words: a reset that sees 0 may release them. */
         p_atomic_set(&cmd->alias_registered, 0);
         patched++;
      }
      u_rwlock_wrunlock(&dev->host_alias.patch_lock);
   }
   simple_mtx_unlock(&dev->host_alias.cmd_lock);
   return patched;
}

unsigned
hk_device_patch_ro_shadow_sites(struct hk_device *dev)
{
   unsigned patched = 0;
   simple_mtx_lock(&dev->host_alias.cmd_lock);
   if (!list_is_empty(&dev->host_alias.cmd_buffers)) {
      u_rwlock_wrlock(&dev->host_alias.patch_lock);
      list_for_each_entry(struct hk_cmd_buffer, cmd,
                          &dev->host_alias.cmd_buffers, alias_link) {
         if (!cmd->has_ro_shadow_sites ||
             p_atomic_read(&cmd->alias_patched) ||
             p_atomic_read(&cmd->ro_shadow_patched))
            continue;
         hk_cmd_buffer_patch_ro_shadow_sites(cmd);
         patched++;
      }
      u_rwlock_wrunlock(&dev->host_alias.patch_lock);
   }
   simple_mtx_unlock(&dev->host_alias.cmd_lock);
   return patched;
}

void
hk_device_ro_shadow_began(struct hk_device *dev)
{
   const unsigned patched = hk_device_patch_ro_shadow_sites(dev);
   if (dev->host_alias.trace) {
      fprintf(stderr, "M5_HOST_ALIAS ro-shadow-began patched=%u\n", patched);
   }
}

unsigned
hk_device_patch_opt_img_alias_sites(struct hk_device *dev)
{
   unsigned patched = 0;
   simple_mtx_lock(&dev->host_alias.cmd_lock);
   if (!list_is_empty(&dev->host_alias.cmd_buffers)) {
      u_rwlock_wrlock(&dev->host_alias.patch_lock);
      list_for_each_entry(struct hk_cmd_buffer, cmd,
                          &dev->host_alias.cmd_buffers, alias_link) {
         if (!cmd->has_opt_img_alias_sites ||
             p_atomic_read(&cmd->alias_patched) ||
             p_atomic_read(&cmd->opt_img_alias_patched))
            continue;
         hk_cmd_buffer_patch_opt_img_alias_sites(cmd);
         patched++;
      }
      u_rwlock_wrunlock(&dev->host_alias.patch_lock);
   }
   simple_mtx_unlock(&dev->host_alias.cmd_lock);
   return patched;
}

void
hk_device_opt_img_alias_began(struct hk_device *dev)
{
   const unsigned patched = hk_device_patch_opt_img_alias_sites(dev);
   if (dev->host_alias.trace) {
      fprintf(stderr, "M5_HOST_ALIAS opt-img-alias-began patched=%u\n", patched);
   }
}

void
hk_device_alias_began(struct hk_device *dev, enum hk_alias_cause cause)
{
   const unsigned patched = hk_device_patch_alias_sites(dev);
   if (dev->host_alias.trace) {
      static const char *const names[] = {
         [HK_ALIAS_CAUSE_IMPORT] = "import",
         [HK_ALIAS_CAUSE_SPARSE] = "sparse",
         [HK_ALIAS_CAUSE_CAPTURE_REPLAY] = "capture-replay",
         [HK_ALIAS_CAUSE_FD] = "fd",
      };
      fprintf(stderr, "M5_HOST_ALIAS began cause=%s patched=%u\n",
              names[cause], patched);
   }
}

void
hk_submit_patch_alias_sites(struct hk_device *dev,
                            struct vk_command_buffer *const *cmds,
                            unsigned count)
{
   bool unpatched = false;
   for (unsigned i = 0; i < count && !unpatched; ++i) {
      const struct hk_cmd_buffer *cmd = (const void *)cmds[i];
      unpatched = cmd->alias_sites.size && !p_atomic_read(&cmd->alias_patched);
   }
   if (!unpatched)
      return;

   u_rwlock_wrlock(&dev->host_alias.patch_lock);
   for (unsigned i = 0; i < count; ++i)
      hk_cmd_buffer_patch_alias_sites((struct hk_cmd_buffer *)cmds[i]);
   u_rwlock_wrunlock(&dev->host_alias.patch_lock);
}

void
hk_submit_patch_linear_image_sites(struct hk_device *dev,
                                   struct vk_command_buffer *const *cmds,
                                   unsigned count)
{
   bool unpatched = false;
   for (unsigned i = 0; i < count && !unpatched; ++i) {
      const struct hk_cmd_buffer *cmd = (const void *)cmds[i];
      unpatched = cmd->linear_img_deferred_ro_tex &&
                  cmd->alias_sites.size &&
                  !p_atomic_read(&cmd->alias_patched);
   }
   if (!unpatched)
      return;

   u_rwlock_wrlock(&dev->host_alias.patch_lock);
   for (unsigned i = 0; i < count; ++i) {
      struct hk_cmd_buffer *cmd = (void *)cmds[i];
      if (cmd->linear_img_deferred_ro_tex)
         hk_cmd_buffer_patch_alias_sites(cmd);
   }
   u_rwlock_wrunlock(&dev->host_alias.patch_lock);
}

void
hk_submit_patch_ro_shadow_sites(struct hk_device *dev,
                                struct vk_command_buffer *const *cmds,
                                unsigned count)
{
   bool unpatched = false;
   for (unsigned i = 0; i < count && !unpatched; ++i) {
      const struct hk_cmd_buffer *cmd = (const void *)cmds[i];
      unpatched = cmd->has_ro_shadow_sites && cmd->alias_sites.size &&
                  !p_atomic_read(&cmd->alias_patched) &&
                  !p_atomic_read(&cmd->ro_shadow_patched);
   }
   if (!unpatched)
      return;

   u_rwlock_wrlock(&dev->host_alias.patch_lock);
   for (unsigned i = 0; i < count; ++i) {
      struct hk_cmd_buffer *cmd = (void *)cmds[i];
      if (cmd->has_ro_shadow_sites)
         hk_cmd_buffer_patch_ro_shadow_sites(cmd);
   }
   u_rwlock_wrunlock(&dev->host_alias.patch_lock);
}

void
hk_submit_patch_opt_img_alias_sites(struct hk_device *dev,
                                    struct vk_command_buffer *const *cmds,
                                    unsigned count)
{
   bool unpatched = false;
   for (unsigned i = 0; i < count && !unpatched; ++i) {
      const struct hk_cmd_buffer *cmd = (const void *)cmds[i];
      unpatched = cmd->has_opt_img_alias_sites && cmd->alias_sites.size &&
                  !p_atomic_read(&cmd->alias_patched) &&
                  !p_atomic_read(&cmd->opt_img_alias_patched);
   }
   if (!unpatched)
      return;

   u_rwlock_wrlock(&dev->host_alias.patch_lock);
   for (unsigned i = 0; i < count; ++i) {
      struct hk_cmd_buffer *cmd = (void *)cmds[i];
      if (cmd->has_opt_img_alias_sites)
         hk_cmd_buffer_patch_opt_img_alias_sites(cmd);
   }
   u_rwlock_wrunlock(&dev->host_alias.patch_lock);
}

void
hk_cdm_note_sparse_site(struct hk_cs *cs, uint32_t *word)
{
   struct hk_sparse_site *site =
      util_dynarray_grow(&cs->cmd->sparse_sites, struct hk_sparse_site, 1);
   if (site) {
      *site = (struct hk_sparse_site){
         .word = word,
         .value = AGX_CDM_BARRIER_FULL_WORD |
                  (AGX_CDM_BLOCK_TYPE_BARRIER << 29),
      };
      cs->sparse_sites++;
   }
}

/* Writes the stream words of the AGX2 reduced-word patch sites, once. Same
 * store discipline as the alias sites: the words are stored whole, then made
 * visible before the submission that lets the GPU run them. */
static void
hk_cmd_buffer_patch_sparse_sites(struct hk_cmd_buffer *cmd)
{
   if (__atomic_load_n(&cmd->sparse_patched, __ATOMIC_ACQUIRE) ||
       !cmd->sparse_sites.size)
      return;

   const bool cpu_cached =
      hk_g17p_cached_cmd_memory(&hk_cmd_buffer_device(cmd)->dev);
   util_dynarray_foreach(&cmd->sparse_sites, struct hk_sparse_site, site) {
      __atomic_store_n(site->word, site->value, __ATOMIC_RELAXED);
      if (cpu_cached)
         util_flush_inval_range_no_fence(site->word, sizeof(*site->word));
   }

   __sync_synchronize();
   if (cpu_cached || util_has_cache_ops())
      util_post_flush_fence();
   if (p_atomic_read(&cmd->pack_gen)) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      p_atomic_set(&cmd->pack_gen, p_atomic_inc_return(&dev->next_pack_gen));
   }
   /* Publish after stream words and pack_gen so a reader that observes
    * sparse_patched == 1 sees both without taking host_alias.patch_lock. */
   __atomic_store_n(&cmd->sparse_patched, 1, __ATOMIC_RELEASE);
}

/* At the end of a recording: upgrade AGX2 reduced-word patch sites at once if
 * a host-set event wait can let an aliasing resource be created after
 * submission, or if aliasing became active while this recording ran. */
static void
hk_cmd_buffer_end_sparse_sites(struct hk_cmd_buffer *cmd)
{
   if (!cmd->sparse_sites.size ||
       __atomic_load_n(&cmd->sparse_patched, __ATOMIC_ACQUIRE))
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (hk_agx2_cdm_alias_active(dev) ||
       (cmd->state.alias_host_wait && dev->may_alias_memory))
      hk_cmd_buffer_patch_sparse_sites(cmd);
}

void
hk_submit_patch_sparse_sites(struct hk_device *dev,
                             struct vk_command_buffer *const *cmds,
                             unsigned count)
{
   bool unpatched = false;
   for (unsigned i = 0; i < count && !unpatched; ++i) {
      const struct hk_cmd_buffer *cmd = (const void *)cmds[i];
      unpatched = cmd->sparse_sites.size != 0 &&
                  !__atomic_load_n(&cmd->sparse_patched, __ATOMIC_ACQUIRE);
   }
   if (!unpatched)
      return;

   u_rwlock_wrlock(&dev->host_alias.patch_lock);
   for (unsigned i = 0; i < count; ++i)
      hk_cmd_buffer_patch_sparse_sites((struct hk_cmd_buffer *)cmds[i]);
   u_rwlock_wrunlock(&dev->host_alias.patch_lock);
}

struct agx_ptr
hk_lazy_twin_patch_alloc_bytes(struct hk_lazy_twin_patch_alloc *alloc,
                               uint32_t size, uint32_t alignment)
{
   if (!size)
      return (struct agx_ptr){0};
   alignment = MAX2(alignment, 4u);
   uint32_t off = align(alloc->offset, alignment);
   if (!alloc->bo || off > alloc->capacity || size > alloc->capacity - off) {
      const uint32_t bo_size = MAX2(HK_CMD_BO_SIZE, ALIGN_POT(size, 4096u));
      const enum agx_bo_flags flags =
         AGX_BO_LOW_VA | (alloc->cached ? AGX_BO_WRITEBACK : 0);
      struct agx_bo *bo =
         agx_bo_create(&alloc->dev->dev, bo_size, 0, flags,
                       "Lazy twin patch USC");
      if (!bo)
         return (struct agx_ptr){0};
      void *map = agx_bo_map(bo);
      if (!map || !bo->va) {
         agx_bo_unreference(&alloc->dev->dev, bo);
         return (struct agx_ptr){0};
      }
      if (alloc->bo && alloc->cached && alloc->offset)
         util_flush_inval_range_no_fence(alloc->map, alloc->offset);
      util_dynarray_append(&alloc->cmd->lazy_twin_bos, bo);
      alloc->bo = bo;
      alloc->map = map;
      alloc->base = bo->va->addr;
      alloc->offset = 0;
      alloc->capacity = bo->size;
      off = 0;
   }
   alloc->offset = off + size;
   return (struct agx_ptr){
      .cpu = alloc->map + off,
      .gpu = alloc->base + off,
   };
}

void
hk_lazy_twin_patch_retain_bo(struct hk_lazy_twin_patch_alloc *alloc,
                             struct agx_bo *bo)
{
   if (!bo)
      return;
   util_dynarray_foreach(&alloc->cmd->lazy_twin_bos, struct agx_bo *, it) {
      if (*it == bo)
         return;
   }
   agx_bo_reference(bo);
   util_dynarray_append(&alloc->cmd->lazy_twin_bos, bo);
}

uint64_t
hk_lazy_twin_patch_build_root(
   struct hk_lazy_twin_patch_alloc *alloc, const struct hk_lazy_twin_site *site,
   const struct hk_shader *twin_s, mesa_shader_stage stage,
   const struct hk_root_descriptor_table **root_cpu_out)
{
   bool need_copy = twin_s->data_size != 0 ||
                    (uint32_t)hk_shader_root_size(twin_s) > site->root_size;
   if (stage == MESA_SHADER_COMPUTE) {
      need_copy |= site->comp.push_size_B != 0;
   } else if (stage == MESA_SHADER_VERTEX) {
      need_copy |= site->vs.vb_base_B != 0 || site->vs.vb_clamp_B != 0 ||
                   site->vs.push_size_B != 0;
   } else if (stage == MESA_SHADER_FRAGMENT) {
      need_copy |= site->fs.blend_cpu != NULL || site->fs.push_size_B != 0;
   }

   if (!need_copy) {
      if (root_cpu_out)
         *root_cpu_out = (const struct hk_root_descriptor_table *)site->root_cpu;
      return site->root_gpu;
   }

   if (!site->root_cpu || !site->root_size)
      return 0;

   struct hk_root_descriptor_table copy;
   memset(&copy, 0, sizeof(copy));
   const uint32_t copy_size =
      MIN2(site->root_size, (uint32_t)sizeof(copy));
   memcpy(&copy, site->root_cpu, copy_size);
   /* The recorded root can end before these, and the twin can read them: the
    * min/max emulation loads the sampler state from the sampler heap. */
   hk_root_set_device_constants(&copy, alloc->dev);

   uint64_t const_va = 0;
   if (twin_s->data_size) {
      struct agx_ptr c = hk_lazy_twin_patch_alloc_bytes(
         alloc, twin_s->data_size, HK_MIN_UBO_ALIGNMENT);
      if (!c.cpu)
         return 0;
      memcpy(c.cpu, twin_s->data_ptr, twin_s->data_size);
      const_va = c.gpu;
   }

   if (stage == MESA_SHADER_COMPUTE) {
      if (site->comp.push_size_B && site->comp.push_cpu &&
          (uint32_t)site->comp.push_min_B + site->comp.push_size_B <=
             sizeof(copy.push)) {
         memcpy(copy.push + site->comp.push_min_B, site->comp.push_cpu,
                site->comp.push_size_B);
      }
      if (const_va)
         copy.cs.constant_data_addr = const_va;
   } else if (stage == MESA_SHADER_VERTEX) {
      if (site->vs.vb_base_B && site->vs.vb_base_cpu &&
          site->vs.vb_base_B <= sizeof(copy.draw.attrib_base))
         memcpy(copy.draw.attrib_base, site->vs.vb_base_cpu, site->vs.vb_base_B);
      if (site->vs.vb_clamp_B && site->vs.vb_clamp_cpu &&
          site->vs.vb_clamp_B <= sizeof(copy.draw.attrib_clamps))
         memcpy(copy.draw.attrib_clamps, site->vs.vb_clamp_cpu,
                site->vs.vb_clamp_B);
      if (site->vs.push_size_B && site->vs.push_cpu &&
          (uint32_t)site->vs.push_min_B + site->vs.push_size_B <=
             sizeof(copy.push)) {
         memcpy(copy.push + site->vs.push_min_B, site->vs.push_cpu,
                site->vs.push_size_B);
      }
      if (const_va)
         copy.draw.vs_constant_data_addr = const_va;
   } else if (stage == MESA_SHADER_MESH) {
      if (const_va)
         copy.draw.vs_constant_data_addr = const_va;
   } else if (stage == MESA_SHADER_FRAGMENT) {
      if (site->fs.blend_cpu)
         memcpy(copy.draw.blend_constant, site->fs.blend_cpu,
                sizeof(copy.draw.blend_constant));
      if (site->fs.push_size_B && site->fs.push_cpu &&
          (uint32_t)site->fs.push_min_B + site->fs.push_size_B <=
             sizeof(copy.push)) {
         memcpy(copy.push + site->fs.push_min_B, site->fs.push_cpu,
                site->fs.push_size_B);
      }
      if (const_va)
         copy.draw.fs_constant_data_addr = const_va;
   }

   const uint32_t upload_size =
      MAX2(copy_size, (uint32_t)hk_shader_root_size(twin_s));
   const uint32_t clamped_size = MIN2(upload_size, (uint32_t)sizeof(copy));
   struct agx_ptr dst = hk_lazy_twin_patch_alloc_bytes(alloc, clamped_size, 8);
   if (!dst.cpu)
      return 0;
   copy.root_desc_addr = dst.gpu;
   memcpy(dst.cpu, &copy, clamped_size);
   if (site->generated_root) {
      site->generated_root->address = dst.gpu;
      site->generated_root->size_B = clamped_size;
      if (alloc->cached) {
         util_flush_range_no_fence(site->generated_root,
                                   sizeof(*site->generated_root));
      }
   }
   if (root_cpu_out)
      *root_cpu_out = (const struct hk_root_descriptor_table *)dst.cpu;
   return dst.gpu;
}

bool
hk_lazy_twin_dma_ranges_ex(const struct hk_root_descriptor_table *root_cpu,
                           const uint32_t *set_sizes,
                           const struct hk_shader *s, uint64_t root_ptr,
                           struct agx3_ioto_uniform_range *ranges,
                           size_t max_ranges, size_t *count_io,
                           uint8_t *sources)
{
   const unsigned root_uniform = s->info.agx3_root_uniform;
   for (unsigned i = 0; i < s->b.info.agx3_uniform_dma_count; ++i) {
      const struct agx3_uniform_dma_span *span =
         &s->b.info.agx3_uniform_dma[i];
      const unsigned pointer = span->pointer;
      const int set = pointer == root_uniform ? -1
                      : pointer >= root_uniform + 4 &&
                            (pointer - root_uniform - 4) % 4 == 0 &&
                            (pointer - root_uniform - 4) / 4 < HK_MAX_SETS
                         ? (int)(pointer - root_uniform - 4) / 4
                         : -2;
      if (*count_io >= max_ranges || set == -2 ||
          (span->dest & 1) || (span->halfs & 1) || (span->offset_B & 3))
         return false;

      if (span->source == AGX3_UNIFORM_DMA_BUFFER) {
         if (set >= 0 || !root_cpu ||
             span->descriptor_B >
                sizeof(*root_cpu) - sizeof(struct hk_buffer_address))
            return false;
         struct hk_buffer_address buffer;
         memcpy(&buffer, (const uint8_t *)root_cpu + span->descriptor_B,
                sizeof(buffer));
         const uint64_t size_B = ALIGN_POT((uint64_t)buffer.size, 4);
         const unsigned buffer_halfs =
            size_B > span->offset_B
               ? MIN2(span->halfs, (size_B - span->offset_B) / 2)
               : 0;
         if (buffer_halfs) {
            const uint64_t address = buffer.base_addr + span->offset_B;
            if (address & 3)
               return false;
            if (sources) {
               sources[*count_io] = buffer_halfs == span->halfs
                                       ? HK_IOTO_RANGE_SOURCE_BUFFER
                                       : HK_IOTO_RANGE_SOURCE_BUFFER_PREFIX;
            }
            ranges[(*count_io)++] = (struct agx3_ioto_uniform_range){
               .start_halfs = span->dest,
               .size_halfs = buffer_halfs,
               .address = address,
            };
         }
         if (buffer_halfs < span->halfs) {
            if (*count_io >= max_ranges)
               return false;
            if (sources) {
               sources[*count_io] = buffer_halfs
                                       ? HK_IOTO_RANGE_SOURCE_CONSTANT
                                       : HK_IOTO_RANGE_SOURCE_BUFFER_ZERO;
            }
            ranges[(*count_io)++] = (struct agx3_ioto_uniform_range){
               .start_halfs = span->dest + buffer_halfs,
               .size_halfs = span->halfs - buffer_halfs,
               .address = AGX_ZERO_PAGE_ADDRESS,
            };
         }
         continue;
      }

      if (span->source == AGX3_UNIFORM_DMA_INDEXED) {
         if (set < 0 || !root_cpu || !set_sizes ||
             !hk_g17p_dma_indexed_valid(span))
            return false;
         const uint64_t address = hk_g17p_dma_indexed_address(
            span, root_cpu->sets[set], set_sizes[set], root_cpu->push);
         if (address & 3)
            return false;
         if (sources)
            sources[*count_io] = HK_IOTO_RANGE_SOURCE_INDEXED;
         ranges[(*count_io)++] = (struct agx3_ioto_uniform_range){
            .start_halfs = span->dest,
            .size_halfs = span->halfs,
            .address = address,
         };
         continue;
      }

      if (span->source != AGX3_UNIFORM_DMA_POINTER)
         return false;

      uint64_t base;
      if (set < 0) {
         if (!root_ptr)
            return false;
         base = root_ptr;
      } else {
         if (!root_cpu)
            return false;
         base = root_cpu->sets[set];
      }
      const uint64_t address =
         base ? base + span->offset_B : AGX_ZERO_PAGE_ADDRESS;
      if (address & 3)
         return false;
      if (sources) {
         if (set < 0) {
            const size_t push_lo = hk_root_descriptor_offset(push);
            const size_t push_hi = push_lo + HK_MAX_PUSH_SIZE;
            const bool in_push =
               span->offset_B >= push_lo && span->offset_B <= push_hi &&
               2u * span->halfs <= push_hi - span->offset_B;
            sources[*count_io] = in_push ? HK_IOTO_RANGE_SOURCE_PUSH
                                         : HK_IOTO_RANGE_SOURCE_ROOT;
         } else {
            sources[*count_io] = HK_IOTO_RANGE_SOURCE_SET;
         }
      }
      ranges[(*count_io)++] = (struct agx3_ioto_uniform_range){
         .start_halfs = span->dest,
         .size_halfs = span->halfs,
         .address = address,
      };
   }
   return true;
}

bool
hk_lazy_twin_dma_ranges(const struct hk_root_descriptor_table *root_cpu,
                        const uint32_t *set_sizes,
                        const struct hk_shader *s, uint64_t root_ptr,
                        struct agx3_ioto_uniform_range *ranges,
                        size_t max_ranges, size_t *count_io)
{
   return hk_lazy_twin_dma_ranges_ex(root_cpu, set_sizes, s, root_ptr, ranges,
                                     max_ranges, count_io, NULL);
}

void
hk_cmd_lazy_twin_site_init_border(struct hk_cmd_buffer *cmd,
                                  struct hk_lazy_twin_site *site,
                                  const struct hk_descriptor_state *desc,
                                  uint16_t border_set_mask)
{
   site->border_scoped = true;
   site->border_desc_buf = false;
   site->border_deferred_rgba4 = false;
   site->patched_border = false;
   site->border_uab_count = 0;
   site->border_uab_first = 0;

   if (!site->needs_border || !border_set_mask) {
      site->needs_border = false;
      return;
   }

   const uint16_t non_embedded_buf =
      ((uint16_t)desc->buffer_active & (uint16_t)~desc->embedded_samplers_mask) &
      border_set_mask;
   site->border_desc_buf = non_embedded_buf != 0;
   site->border_deferred_rgba4 =
      (desc->deferred_rgba4_sets_mask & border_set_mask) != 0;

   const uint16_t uab_mask = desc->uab_sets_mask & border_set_mask;
   if (unlikely(uab_mask)) {
      const uint32_t first = util_dynarray_num_elements(
         &cmd->lazy_twin_border_uab_sets, const struct hk_descriptor_set *);
      uint8_t count = 0;
      u_foreach_bit(s, uab_mask) {
         const struct hk_descriptor_set *set = desc->sets[s];
         if (!set)
            continue;
         const struct hk_descriptor_set **slot = util_dynarray_grow(
            &cmd->lazy_twin_border_uab_sets, const struct hk_descriptor_set *, 1);
         if (!slot) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            break;
         }
         *slot = set;
         count++;
      }
      site->border_uab_first = first;
      site->border_uab_count = count;
   }

   if (!site->border_desc_buf && !site->border_deferred_rgba4 &&
       !site->border_uab_count)
      site->needs_border = false;
}

void
hk_cmd_lazy_twin_site_init_minmax(struct hk_cmd_buffer *cmd,
                                  struct hk_lazy_twin_site *site,
                                  const struct hk_descriptor_state *desc,
                                  uint16_t minmax_set_mask)
{
   site->minmax_scoped = true;
   site->minmax_desc_buf = false;
   site->patched_minmax = false;
   site->minmax_uab_count = 0;
   site->minmax_uab_first = 0;

   if (!site->needs_minmax || !minmax_set_mask) {
      site->needs_minmax = false;
      return;
   }

   const uint16_t non_embedded_buf =
      ((uint16_t)desc->buffer_active & (uint16_t)~desc->embedded_samplers_mask) &
      minmax_set_mask;
   site->minmax_desc_buf = non_embedded_buf != 0;

   const uint16_t uab_mask = desc->uab_sets_mask & minmax_set_mask;
   if (unlikely(uab_mask)) {
      const uint32_t first = util_dynarray_num_elements(
         &cmd->lazy_twin_minmax_uab_sets, const struct hk_descriptor_set *);
      uint8_t count = 0;
      u_foreach_bit(s, uab_mask) {
         const struct hk_descriptor_set *set = desc->sets[s];
         if (!set)
            continue;
         const struct hk_descriptor_set **slot = util_dynarray_grow(
            &cmd->lazy_twin_minmax_uab_sets, const struct hk_descriptor_set *, 1);
         if (!slot) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            break;
         }
         *slot = set;
         count++;
      }
      site->minmax_uab_first = first;
      site->minmax_uab_count = count;
   }

   if (!site->minmax_desc_buf && !site->minmax_uab_count)
      site->needs_minmax = false;
}

/* Keep ref alive until hk_cmd_buffer_reset_lazy_twin_sites(). */
static bool
hk_cmd_buffer_hold_lazy_twin_ref(struct hk_cmd_buffer *cmd,
                                 struct hk_lazy_twin_ref *ref)
{
   static_assert(ARRAY_SIZE(cmd->lazy_twin_held) == 32, "5-bit index");
   const unsigned index =
      ((uint64_t)(uintptr_t)ref * UINT64_C(0x9e3779b97f4a7c15)) >> 59;
   if (likely(cmd->lazy_twin_held[index] == ref))
      return true;
   struct hk_lazy_twin_ref **held =
      util_dynarray_grow(&cmd->lazy_twin_refs, struct hk_lazy_twin_ref *, 1);
   if (!held)
      return false;
   *held = hk_lazy_twin_ref_ref(ref);
   cmd->lazy_twin_held[index] = ref;
   return true;
}

static struct hk_lazy_twin_site *
hk_lazy_twin_site_alloc_slot(struct hk_cmd_buffer *cmd)
{
   struct hk_lazy_twin_site_store *store = &cmd->lazy_twin_sites;
   const uint32_t idx = store->count;
   const uint32_t chunk_idx = idx >> HK_LAZY_TWIN_CHUNK_SHIFT;
   if (unlikely(chunk_idx >= store->chunk_count)) {
      if (chunk_idx >= store->chunk_cap) {
         const uint32_t new_cap = store->chunk_cap ? store->chunk_cap * 2u : 8u;
         struct hk_lazy_twin_site **new_chunks =
            realloc(store->chunks, new_cap * sizeof(*new_chunks));
         if (!new_chunks)
            return NULL;
         store->chunks = new_chunks;
         store->chunk_cap = new_cap;
      }
      struct hk_cmd_pool *pool =
         cmd->vk.pool ? hk_cmd_buffer_pool(cmd) : NULL;
      struct hk_lazy_twin_site *chunk = NULL;
      if (pool && pool->num_free_lazy_twin_chunks > 0) {
         chunk =
            pool->free_lazy_twin_chunks[--pool->num_free_lazy_twin_chunks];
         pool->free_lazy_twin_chunks[pool->num_free_lazy_twin_chunks] = NULL;
      } else {
         chunk = malloc(HK_LAZY_TWIN_CHUNK_SITES * sizeof(*chunk));
         if (!chunk)
            return NULL;
      }
      store->chunks[store->chunk_count++] = chunk;
   }
   store->count = idx + 1u;
   return &store->chunks[chunk_idx][idx & HK_LAZY_TWIN_CHUNK_MASK];
}

static inline void
hk_lazy_twin_site_pop_last(struct hk_cmd_buffer *cmd)
{
   assert(cmd->lazy_twin_sites.count > 0);
   cmd->lazy_twin_sites.count--;
}

struct hk_lazy_twin_site *
hk_cmd_buffer_begin_lazy_twin_site(struct hk_cmd_buffer *cmd)
{
   struct hk_lazy_twin_site *dst = hk_lazy_twin_site_alloc_slot(cmd);
   if (!dst) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return NULL;
   }
   memset(dst, 0, sizeof(*dst));
   return dst;
}

uint32_t
hk_cmd_buffer_commit_lazy_twin_site(struct hk_cmd_buffer *cmd,
                                    struct hk_lazy_twin_site *dst)
{
   if (!dst)
      return 0;
   assert(cmd->lazy_twin_sites.count > 0 &&
          dst == hk_lazy_twin_site_at(&cmd->lazy_twin_sites,
                                      cmd->lazy_twin_sites.count - 1u));
   if (!dst->record ||
       (!dst->needs_border && !dst->needs_minmax &&
        !dst->lod_bias_trigger_mask && !dst->long_texel_trigger_mask &&
        !dst->store_window_unemulated_mask && !dst->min_lod_unemulated_mask)) {
      hk_lazy_twin_site_pop_last(cmd);
      return 0;
   }
   bool held;
   if (dst->kind == HK_LAZY_TWIN_SITE_FS2CS) {
      if (!dst->fs2cs.vs_ref || !dst->fs2cs.fs_ref) {
         hk_lazy_twin_site_pop_last(cmd);
         return 0;
      }
      held = hk_cmd_buffer_hold_lazy_twin_ref(cmd, dst->fs2cs.vs_ref) &&
             hk_cmd_buffer_hold_lazy_twin_ref(cmd, dst->fs2cs.fs_ref);
   } else {
      if (!dst->ref) {
         hk_lazy_twin_site_pop_last(cmd);
         return 0;
      }
      held = hk_cmd_buffer_hold_lazy_twin_ref(cmd, dst->ref);
   }
   if (!held) {
      hk_lazy_twin_site_pop_last(cmd);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return 0;
   }
   if (unlikely(cmd->state.generated.active) && !cmd->state.generated.gpu_build &&
       !cmd->in_meta) {
      dst->generated_root = hk_cmd_reserve_generated_root(cmd);
      if (!dst->generated_root) {
         hk_lazy_twin_site_pop_last(cmd);
         return 0;
      }
   }
   if (dst->needs_border)
      cmd->lazy_twin_needs_border = true;
   if (dst->needs_minmax)
      cmd->lazy_twin_needs_minmax = true;
   cmd->lazy_twin_lod_bias_mask |= dst->lod_bias_trigger_mask;
   cmd->lazy_twin_long_texel_mask |=
      dst->long_texel_trigger_mask & HK_LONG_TEXEL_MASK;
   cmd->lazy_twin_store_window_mask |=
      dst->store_window_unemulated_mask & HK_STORE_WINDOW_MASK;
   cmd->lazy_twin_min_lod_mask |= dst->min_lod_unemulated_mask;
   const uint32_t index = cmd->lazy_twin_sites.count;
   if (dst->cs && hk_lazy_twin_site_is_cdm(dst->kind)) {
      dst->next_cdm_site = dst->cs->lazy_twin_sites ? dst->cs->lazy_twin_head : 0;
      dst->cs->lazy_twin_head = index;
      dst->cs->lazy_twin_sites++;
   }
   return index;
}

uint32_t
hk_cmd_buffer_add_lazy_twin_site(struct hk_cmd_buffer *cmd,
                                 const struct hk_lazy_twin_site *site)
{
   if (!site->needs_border && !site->needs_minmax &&
       !site->lod_bias_trigger_mask && !site->long_texel_trigger_mask &&
       !site->store_window_unemulated_mask && !site->min_lod_unemulated_mask)
      return 0;
   bool held;
   if (site->kind == HK_LAZY_TWIN_SITE_FS2CS) {
      if (!site->fs2cs.vs_ref || !site->fs2cs.fs_ref)
         return 0;
      held = hk_cmd_buffer_hold_lazy_twin_ref(cmd, site->fs2cs.vs_ref) &&
             hk_cmd_buffer_hold_lazy_twin_ref(cmd, site->fs2cs.fs_ref);
   } else {
      if (!site->ref)
         return 0;
      held = hk_cmd_buffer_hold_lazy_twin_ref(cmd, site->ref);
   }
   struct hk_lazy_twin_site *dst =
      held ? hk_lazy_twin_site_alloc_slot(cmd) : NULL;
   if (!dst) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return 0;
   }
   *dst = *site;
   if (unlikely(cmd->state.generated.active) && !cmd->state.generated.gpu_build &&
       !cmd->in_meta) {
      dst->generated_root = hk_cmd_reserve_generated_root(cmd);
      if (!dst->generated_root) {
         hk_lazy_twin_site_pop_last(cmd);
         return 0;
      }
   }
   if (dst->needs_border)
      cmd->lazy_twin_needs_border = true;
   if (dst->needs_minmax)
      cmd->lazy_twin_needs_minmax = true;
   cmd->lazy_twin_lod_bias_mask |= dst->lod_bias_trigger_mask;
   cmd->lazy_twin_long_texel_mask |=
      dst->long_texel_trigger_mask & HK_LONG_TEXEL_MASK;
   cmd->lazy_twin_store_window_mask |=
      dst->store_window_unemulated_mask & HK_STORE_WINDOW_MASK;
   cmd->lazy_twin_min_lod_mask |= dst->min_lod_unemulated_mask;
   const uint32_t index = cmd->lazy_twin_sites.count;
   if (dst->cs && hk_lazy_twin_site_is_cdm(dst->kind)) {
      dst->next_cdm_site = dst->cs->lazy_twin_sites ? dst->cs->lazy_twin_head : 0;
      dst->cs->lazy_twin_head = index;
      dst->cs->lazy_twin_sites++;
   }
   return index;
}

void
hk_cmd_buffer_note_lazy_twin_site(struct hk_cmd_buffer *cmd,
                                  const struct hk_lazy_twin_site *site)
{
   if (site && site->record)
      hk_cmd_buffer_add_lazy_twin_site(cmd, site);
}

#define HK_LAZY_TWIN_AUX_TRIM_BYTES (64u * 1024u)

static inline void
hk_dynarray_clear_or_trim(struct util_dynarray *arr, unsigned max_cap_B)
{
   if (arr->capacity > max_cap_B)
      util_dynarray_fini(arr);
   else
      util_dynarray_clear(arr);
}

void
hk_cmd_buffer_reset_lazy_twin_sites(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_cmd_pool *pool = cmd->vk.pool ? hk_cmd_buffer_pool(cmd) : NULL;
   struct hk_lazy_twin_site_store *store = &cmd->lazy_twin_sites;
   for (uint32_t i = 0; i < store->chunk_count; ++i) {
      struct hk_lazy_twin_site *chunk = store->chunks[i];
      store->chunks[i] = NULL;
      if (pool && pool->num_free_lazy_twin_chunks < HK_LAZY_TWIN_POOL_FREE_MAX) {
         pool->free_lazy_twin_chunks[pool->num_free_lazy_twin_chunks++] = chunk;
      } else {
         free(chunk);
      }
   }
   store->count = 0;
   store->chunk_count = 0;
   if (store->chunk_cap > 16u) {
      free(store->chunks);
      store->chunks = NULL;
      store->chunk_cap = 0;
   }
   if (cmd->lazy_twin_refs.size) {
      util_dynarray_foreach(&cmd->lazy_twin_refs, struct hk_lazy_twin_ref *, ref)
         hk_lazy_twin_ref_unref(*ref);
      memset(cmd->lazy_twin_held, 0, sizeof(cmd->lazy_twin_held));
   }
   hk_dynarray_clear_or_trim(&cmd->lazy_twin_refs,
                             HK_LAZY_TWIN_AUX_TRIM_BYTES);
   hk_dynarray_clear_or_trim(&cmd->lazy_twin_border_uab_sets,
                             HK_LAZY_TWIN_AUX_TRIM_BYTES);
   hk_dynarray_clear_or_trim(&cmd->lazy_twin_minmax_uab_sets,
                             HK_LAZY_TWIN_AUX_TRIM_BYTES);
   util_dynarray_foreach(&cmd->lazy_twin_bos, struct agx_bo *, bo)
      agx_bo_unreference(&dev->dev, *bo);
   hk_dynarray_clear_or_trim(&cmd->lazy_twin_bos,
                             HK_LAZY_TWIN_AUX_TRIM_BYTES);
   cmd->lazy_twin_needs_border = false;
   cmd->lazy_twin_needs_minmax = false;
   cmd->lazy_twin_lod_bias_mask = 0;
   cmd->lazy_twin_long_texel_mask = 0;
   cmd->lazy_twin_store_window_mask = 0;
   cmd->lazy_twin_min_lod_mask = 0;
   p_atomic_set(&cmd->lazy_twin_patched_border, 0);
   p_atomic_set(&cmd->lazy_twin_border_checked_gen, 0);
   p_atomic_set(&cmd->lazy_twin_patched_minmax, 0);
   p_atomic_set(&cmd->lazy_twin_minmax_checked_gen, 0);
   p_atomic_set(&cmd->lazy_twin_patched_lod_bias_mask, 0);
   p_atomic_set(&cmd->lazy_twin_patched_long_texel_mask, 0);
   p_atomic_set(&cmd->lazy_twin_patched_store_window_mask, 0);
   p_atomic_set(&cmd->lazy_twin_patched_min_lod_mask, 0);
}

static bool
hk_lazy_twin_site_border_triggered(const struct hk_physical_device *pdev,
                                   const struct hk_cmd_buffer *cmd,
                                   const struct hk_lazy_twin_site *site,
                                   bool force_full)
{
   if (!site->needs_border ||
       __atomic_load_n(&site->patched_border, __ATOMIC_ACQUIRE))
      return false;
   if (force_full)
      return true;
   if (!site->border_scoped)
      return p_atomic_read(&pdev->border_emulation) != 0;
   if (p_atomic_read(&pdev->border_emulation) == 0)
      return false;
   const bool rgba4 = p_atomic_read(&pdev->has_rgba4_image) != 0;
   const uint8_t active_flags =
      HK_BORDER_SAMPLER_CUSTOM |
      (rgba4 ? HK_BORDER_SAMPLER_DEFERRED_RGBA4 : 0u);
   if (site->border_deferred_rgba4 && rgba4)
      return true;
   if (site->border_desc_buf &&
       (p_atomic_read(&pdev->border_desc_buffer_used) & active_flags) != 0)
      return true;
   if (site->border_uab_count) {
      const struct hk_descriptor_set *const *sets =
         (const struct hk_descriptor_set *const *)
            cmd->lazy_twin_border_uab_sets.data;
      for (uint32_t i = 0; i < site->border_uab_count; ++i) {
         const struct hk_descriptor_set *set =
            sets[site->border_uab_first + i];
         if (set &&
             (__atomic_load_n(&set->border_sampler_flags, __ATOMIC_ACQUIRE) &
              active_flags) != 0)
            return true;
      }
   }
   return false;
}

static bool
hk_lazy_twin_site_minmax_triggered(const struct hk_physical_device *pdev,
                                   const struct hk_cmd_buffer *cmd,
                                   const struct hk_lazy_twin_site *site,
                                   bool force_full)
{
   if (!site->needs_minmax ||
       __atomic_load_n(&site->patched_minmax, __ATOMIC_ACQUIRE))
      return false;
   if (force_full)
      return true;
   if (!site->minmax_scoped)
      return p_atomic_read(&pdev->minmax_emulation) != 0;
   if (p_atomic_read(&pdev->minmax_emulation) == 0)
      return false;
   if (site->minmax_desc_buf &&
       p_atomic_read(&pdev->minmax_desc_buffer_used) != 0)
      return true;
   if (site->minmax_uab_count) {
      const struct hk_descriptor_set *const *sets =
         (const struct hk_descriptor_set *const *)
            cmd->lazy_twin_minmax_uab_sets.data;
      for (uint32_t i = 0; i < site->minmax_uab_count; ++i) {
         const struct hk_descriptor_set *set =
            sets[site->minmax_uab_first + i];
         if (set &&
             __atomic_load_n(&set->has_minmax_sampler, __ATOMIC_ACQUIRE))
            return true;
      }
   }
   return false;
}

static bool
hk_cmd_buffer_needs_lazy_twin_patch(const struct hk_device *dev,
                                    struct hk_cmd_buffer *cmd,
                                    bool force_full, bool *need_border_out,
                                    bool *need_minmax_out,
                                    bool *need_lod_bias_out,
                                    bool *need_long_texel_out,
                                    uint8_t *target_store_window_out,
                                    uint32_t *target_min_lod_out)
{
   if (!hk_lazy_twin_site_count(&cmd->lazy_twin_sites))
      return false;
   const struct hk_physical_device *pdev =
      container_of(dev->vk.physical, struct hk_physical_device, vk);
   bool need_border = false;
   if (cmd->lazy_twin_needs_border &&
       !p_atomic_read(&cmd->lazy_twin_patched_border) &&
       (force_full || p_atomic_read_relaxed(&pdev->border_emulation) != 0)) {
      if (force_full) {
         need_border = true;
      } else {
         uint32_t gen_token =
            __atomic_load_n(&pdev->border_desc_update_gen, __ATOMIC_ACQUIRE) +
            1u;
         if (!gen_token)
            gen_token = 1u;
         if (__atomic_load_n(&cmd->lazy_twin_border_checked_gen,
                             __ATOMIC_ACQUIRE) != gen_token) {
            hk_lazy_twin_sites_foreach(&cmd->lazy_twin_sites, site) {
               if (hk_lazy_twin_site_border_triggered(pdev, cmd, site, false)) {
                  need_border = true;
                  break;
               }
            }
            if (!need_border) {
               __atomic_store_n(&cmd->lazy_twin_border_checked_gen, gen_token,
                                __ATOMIC_RELEASE);
            }
         }
      }
   }
   bool need_minmax = false;
   if (cmd->lazy_twin_needs_minmax &&
       !p_atomic_read(&cmd->lazy_twin_patched_minmax) &&
       (force_full || p_atomic_read_relaxed(&pdev->minmax_emulation) != 0)) {
      if (force_full) {
         need_minmax = true;
      } else {
         uint32_t gen_token =
            __atomic_load_n(&pdev->minmax_desc_update_gen, __ATOMIC_ACQUIRE) +
            1u;
         if (!gen_token)
            gen_token = 1u;
         if (__atomic_load_n(&cmd->lazy_twin_minmax_checked_gen,
                             __ATOMIC_ACQUIRE) != gen_token) {
            hk_lazy_twin_sites_foreach(&cmd->lazy_twin_sites, site) {
               if (hk_lazy_twin_site_minmax_triggered(pdev, cmd, site, false)) {
                  need_minmax = true;
                  break;
               }
            }
            if (!need_minmax) {
               __atomic_store_n(&cmd->lazy_twin_minmax_checked_gen, gen_token,
                                __ATOMIC_RELEASE);
            }
         }
      }
   }
   const uint8_t target_lod_bias =
      cmd->lazy_twin_lod_bias_mask
         ? (force_full
               ? cmd->lazy_twin_lod_bias_mask
               : (hk_physical_device_lod_bias_mask_relaxed(pdev) &
                  cmd->lazy_twin_lod_bias_mask))
         : 0;
   const uint32_t patched_lod_bias =
      target_lod_bias ? p_atomic_read(&cmd->lazy_twin_patched_lod_bias_mask) : 0;
   const bool need_lod_bias = (target_lod_bias & ~patched_lod_bias) != 0;
   const uint8_t target_long_texel =
      cmd->lazy_twin_long_texel_mask
         ? (force_full
               ? cmd->lazy_twin_long_texel_mask
               : (hk_physical_device_long_texel_mask_relaxed(pdev) &
                  cmd->lazy_twin_long_texel_mask))
         : 0;
   const uint32_t patched_long_texel =
      target_long_texel
         ? p_atomic_read(&cmd->lazy_twin_patched_long_texel_mask)
         : 0;
   const bool need_long_texel =
      (target_long_texel & ~patched_long_texel) != 0;
   const uint8_t target_store_window =
      cmd->lazy_twin_store_window_mask
         ? (force_full
               ? cmd->lazy_twin_store_window_mask
               : (hk_store_window_effective_mask(
                     hk_physical_device_store_window_mask_relaxed(pdev)) &
                  cmd->lazy_twin_store_window_mask))
         : 0;
   const uint32_t patched_store_window =
      target_store_window
         ? p_atomic_read(&cmd->lazy_twin_patched_store_window_mask)
         : 0;
   const bool need_store_window =
      (target_store_window & ~patched_store_window) != 0;
   const uint32_t target_min_lod =
      cmd->lazy_twin_min_lod_mask
         ? (force_full
               ? cmd->lazy_twin_min_lod_mask
               : (hk_physical_device_min_lod_mask_relaxed(pdev) &
                  cmd->lazy_twin_min_lod_mask))
         : 0;
   const uint32_t patched_min_lod =
      target_min_lod ? p_atomic_read(&cmd->lazy_twin_patched_min_lod_mask) : 0;
   const bool need_min_lod = (target_min_lod & ~patched_min_lod) != 0;
   if (need_border_out)
      *need_border_out = need_border;
   if (need_minmax_out)
      *need_minmax_out = need_minmax;
   if (need_lod_bias_out)
      *need_lod_bias_out = need_lod_bias;
   if (need_long_texel_out)
      *need_long_texel_out = need_long_texel;
   if (target_store_window_out)
      *target_store_window_out = target_store_window;
   if (target_min_lod_out)
      *target_min_lod_out = target_min_lod;
   return need_border || need_minmax || need_lod_bias || need_long_texel ||
          need_store_window || need_min_lod;
}

static void
hk_atomic_store_patch_span(uint8_t *dst, const uint8_t *src, size_t size,
                           bool cached)
{
   assert(((uintptr_t)dst & 3u) == 0 && (size & 3u) == 0);
   if (size == 8 && ((uintptr_t)dst & 7u) == 0) {
      uint64_t val64;
      memcpy(&val64, src, sizeof(val64));
      __atomic_store_n((uint64_t *)dst, val64, __ATOMIC_RELAXED);
   } else {
      uint32_t *w = (uint32_t *)dst;
      for (size_t off = 0; off < size; off += 4) {
         uint32_t val;
         memcpy(&val, src + off, sizeof(val));
         __atomic_store_n(w + (off / 4), val, __ATOMIC_RELAXED);
      }
   }
   if (cached)
      util_flush_inval_range_no_fence(dst, size);
}

static inline bool
hk_lazy_twin_mask_newly_triggered(uint8_t trigger_mask, uint8_t target,
                                  uint8_t prev_patched)
{
   return (target & trigger_mask) != 0 &&
          (prev_patched & trigger_mask) == 0;
}

static inline bool
hk_lazy_twin_site_needs_lod_bias(const struct hk_lazy_twin_site *site,
                                 uint8_t target_lod_bias,
                                 uint8_t prev_patched_lod_bias)
{
   if (site->kind == HK_LAZY_TWIN_SITE_FS2CS &&
       (site->fs2cs.vs_lod_bias_trigger_mask |
        site->fs2cs.fs_lod_bias_trigger_mask) != 0) {
      return hk_lazy_twin_mask_newly_triggered(
                site->fs2cs.vs_lod_bias_trigger_mask, target_lod_bias,
                prev_patched_lod_bias) ||
             hk_lazy_twin_mask_newly_triggered(
                site->fs2cs.fs_lod_bias_trigger_mask, target_lod_bias,
                prev_patched_lod_bias);
   }
   return hk_lazy_twin_mask_newly_triggered(
      site->lod_bias_trigger_mask, target_lod_bias, prev_patched_lod_bias);
}

static inline bool
hk_lazy_twin_site_needs_long_texel(const struct hk_lazy_twin_site *site,
                                   uint8_t target_long_texel,
                                   uint8_t prev_patched_long_texel)
{
   if (site->kind == HK_LAZY_TWIN_SITE_FS2CS &&
       (site->fs2cs.vs_long_texel_trigger_mask |
        site->fs2cs.fs_long_texel_trigger_mask) != 0) {
      return hk_lazy_twin_mask_newly_triggered(
                site->fs2cs.vs_long_texel_trigger_mask, target_long_texel,
                prev_patched_long_texel) ||
             hk_lazy_twin_mask_newly_triggered(
                site->fs2cs.fs_long_texel_trigger_mask, target_long_texel,
                prev_patched_long_texel);
   }
   return hk_lazy_twin_mask_newly_triggered(
      site->long_texel_trigger_mask, target_long_texel,
      prev_patched_long_texel);
}

VkResult
hk_cmd_buffer_patch_lazy_twin_sites(struct hk_cmd_buffer *cmd, bool force_full)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!hk_cmd_buffer_needs_lazy_twin_patch(dev, cmd, force_full, NULL, NULL,
                                            NULL, NULL, NULL, NULL))
      return VK_SUCCESS;

   simple_mtx_lock(&dev->lazy_twin_patch_lock);

   bool need_border = false;
   bool need_minmax = false;
   bool need_lod_bias = false;
   bool need_long_texel = false;
   uint8_t target_store_window = 0;
   uint32_t target_min_lod = 0;
   if (!hk_cmd_buffer_needs_lazy_twin_patch(dev, cmd, force_full, &need_border,
                                            &need_minmax, &need_lod_bias,
                                            &need_long_texel,
                                            &target_store_window,
                                            &target_min_lod)) {
      simple_mtx_unlock(&dev->lazy_twin_patch_lock);
      return VK_SUCCESS;
   }

   const struct hk_physical_device *pdev = hk_device_physical(dev);
   const uint32_t prev_patched_lod_bias =
      p_atomic_read(&cmd->lazy_twin_patched_lod_bias_mask);
   const uint32_t prev_patched_long_texel =
      p_atomic_read(&cmd->lazy_twin_patched_long_texel_mask);
   const uint32_t prev_patched_store_window =
      p_atomic_read(&cmd->lazy_twin_patched_store_window_mask);
   const uint32_t prev_patched_min_lod =
      p_atomic_read(&cmd->lazy_twin_patched_min_lod_mask);
   const uint8_t target_lod_bias =
      cmd->lazy_twin_lod_bias_mask
         ? (force_full
               ? cmd->lazy_twin_lod_bias_mask
               : (hk_physical_device_lod_bias_mask(pdev) &
                  cmd->lazy_twin_lod_bias_mask))
         : 0;
   const uint8_t target_long_texel =
      cmd->lazy_twin_long_texel_mask
         ? (force_full
               ? cmd->lazy_twin_long_texel_mask
               : (hk_physical_device_long_texel_mask(pdev) &
                  cmd->lazy_twin_long_texel_mask))
         : 0;
   target_store_window =
      cmd->lazy_twin_store_window_mask
         ? (force_full
               ? cmd->lazy_twin_store_window_mask
               : (hk_store_window_effective_mask(
                     hk_physical_device_store_window_mask(pdev)) &
                  cmd->lazy_twin_store_window_mask))
         : 0;

   const unsigned site_count = hk_lazy_twin_site_count(&cmd->lazy_twin_sites);
   struct hk_lazy_twin_staged_patch *staged =
      calloc(site_count, sizeof(*staged));
   struct hk_lazy_twin_site **staged_border_sites =
      calloc(site_count, sizeof(*staged_border_sites));
   struct hk_lazy_twin_site **staged_minmax_sites =
      calloc(site_count, sizeof(*staged_minmax_sites));
   if (!staged || !staged_border_sites || !staged_minmax_sites) {
      free(staged);
      free(staged_border_sites);
      free(staged_minmax_sites);
      simple_mtx_unlock(&dev->lazy_twin_patch_lock);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   struct hk_lazy_twin_patch_alloc alloc = {
      .dev = dev,
      .cmd = cmd,
      .cached = hk_g17p_cached_cmd_memory(&dev->dev),
   };

   unsigned staged_count = 0;
   unsigned staged_border_count = 0;
   unsigned staged_minmax_count = 0;
   VkResult res = VK_SUCCESS;

   hk_lazy_twin_sites_foreach(&cmd->lazy_twin_sites, site) {
      /* Recording failed before the batch that holds this launch was emitted.
       * The command buffer never runs, and there is nothing to patch. */
      if (unlikely(!site->record)) {
         assert(vk_command_buffer_has_error(&cmd->vk));
         continue;
      }
      const bool site_need_border =
         hk_lazy_twin_site_border_triggered(pdev, cmd, site, force_full);
      const bool site_use_border =
         site_need_border ||
         __atomic_load_n(&site->patched_border, __ATOMIC_ACQUIRE);
      const bool site_need_minmax =
         hk_lazy_twin_site_minmax_triggered(pdev, cmd, site, force_full);
      const bool site_use_minmax =
         site_need_minmax ||
         __atomic_load_n(&site->patched_minmax, __ATOMIC_ACQUIRE);
      const bool site_need_lod_bias =
         hk_lazy_twin_site_needs_lod_bias(site, target_lod_bias,
                                          prev_patched_lod_bias);
      const bool site_need_long_texel =
         hk_lazy_twin_site_needs_long_texel(site, target_long_texel,
                                            prev_patched_long_texel);
      const uint8_t site_target_store_window =
         target_store_window & site->store_window_unemulated_mask;
      const bool site_need_store_window =
         (site_target_store_window & ~prev_patched_store_window) != 0;
      const uint32_t site_target_min_lod =
         target_min_lod & site->min_lod_unemulated_mask;
      const bool site_need_min_lod =
         (site_target_min_lod & ~prev_patched_min_lod) != 0;
      if (!site_need_border && !site_need_minmax && !site_need_lod_bias &&
          !site_need_long_texel && !site_need_store_window &&
          !site_need_min_lod)
         continue;

      struct hk_lazy_twin_staged_patch *p = &staged[staged_count];
      bool ok;
      if (site->kind == HK_LAZY_TWIN_SITE_FS2CS) {
         struct hk_lazy_twin_ref *vs_ref = site->fs2cs.vs_ref;
         struct hk_lazy_twin_ref *fs_ref = site->fs2cs.fs_ref;
         if (vs_ref == fs_ref) {
            simple_mtx_lock(&vs_ref->lock);
         } else if ((uintptr_t)vs_ref < (uintptr_t)fs_ref) {
            simple_mtx_lock(&vs_ref->lock);
            simple_mtx_lock(&fs_ref->lock);
         } else {
            simple_mtx_lock(&fs_ref->lock);
            simple_mtx_lock(&vs_ref->lock);
         }
         struct hk_api_shader *vs_orig = vs_ref->shader;
         struct hk_api_shader *fs_orig = fs_ref->shader;
         if (!vs_orig || !fs_orig) {
            if (vs_ref == fs_ref) {
               simple_mtx_unlock(&vs_ref->lock);
            } else if ((uintptr_t)vs_ref < (uintptr_t)fs_ref) {
               simple_mtx_unlock(&fs_ref->lock);
               simple_mtx_unlock(&vs_ref->lock);
            } else {
               simple_mtx_unlock(&vs_ref->lock);
               simple_mtx_unlock(&fs_ref->lock);
            }
            continue;
         }
         struct hk_api_shader *vs_twin = hk_resolve_emulation_twin_ex(
            dev, vs_orig, force_full, site_use_border, site_use_minmax);
         struct hk_api_shader *fs_twin =
            vs_twin ? hk_resolve_emulation_twin_ex(dev, fs_orig, force_full,
                                                   site_use_border,
                                                   site_use_minmax)
                    : NULL;
         if (!vs_twin || !fs_twin) {
            if (vs_ref == fs_ref) {
               simple_mtx_unlock(&vs_ref->lock);
            } else if ((uintptr_t)vs_ref < (uintptr_t)fs_ref) {
               simple_mtx_unlock(&fs_ref->lock);
               simple_mtx_unlock(&vs_ref->lock);
            } else {
               simple_mtx_unlock(&vs_ref->lock);
               simple_mtx_unlock(&fs_ref->lock);
            }
            res = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
            break;
         }
         ok = hk_patch_fs2cs_lazy_twin_site(dev, &alloc, site, vs_twin, fs_twin,
                                            p);
         if (vs_ref == fs_ref) {
            simple_mtx_unlock(&vs_ref->lock);
         } else if ((uintptr_t)vs_ref < (uintptr_t)fs_ref) {
            simple_mtx_unlock(&fs_ref->lock);
            simple_mtx_unlock(&vs_ref->lock);
         } else {
            simple_mtx_unlock(&vs_ref->lock);
            simple_mtx_unlock(&fs_ref->lock);
         }
      } else {
         simple_mtx_lock(&site->ref->lock);
         struct hk_api_shader *orig = site->ref->shader;
         if (!orig) {
            simple_mtx_unlock(&site->ref->lock);
            continue;
         }

         struct hk_api_shader *twin = hk_resolve_emulation_twin_ex(
            dev, orig, force_full, site_use_border, site_use_minmax);
         if (!twin) {
            simple_mtx_unlock(&site->ref->lock);
            res = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
            break;
         }

         if (site->kind == HK_LAZY_TWIN_SITE_AGX3_CDM_DIRECT ||
             site->kind == HK_LAZY_TWIN_SITE_AGX3_CDM_INDIRECT ||
             site->kind == HK_LAZY_TWIN_SITE_AGX2_CDM) {
            ok = hk_patch_compute_lazy_twin_site(dev, &alloc, site, twin, p);
         } else {
            ok = hk_patch_graphics_lazy_twin_site(dev, &alloc, site, twin, p);
         }
         simple_mtx_unlock(&site->ref->lock);
      }

      if (!ok) {
         res = vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         break;
      }
      if (!agx_chip_agx3_path(dev->dev.chip) && p->max_scratch_size &&
          !hk_device_alloc_scratch(dev, p->hw_stage, p->max_scratch_size)) {
         res = vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         break;
      }
      if (site_need_border)
         staged_border_sites[staged_border_count++] = site;
      if (site_need_minmax)
         staged_minmax_sites[staged_minmax_count++] = site;
      staged_count++;
   }

   if (res == VK_SUCCESS && alloc.bo && alloc.cached && alloc.offset)
      util_flush_inval_range_no_fence(alloc.map, alloc.offset);

   if (res == VK_SUCCESS && staged_count) {
      u_rwlock_wrlock(&dev->host_alias.patch_lock);
      for (unsigned i = 0; i < staged_count; ++i) {
         const struct hk_lazy_twin_staged_patch *p = &staged[i];
         hk_atomic_store_patch_span((uint8_t *)p->dst + p->offset, p->bytes,
                                    p->size, alloc.cached);
         if (p->extra_size) {
            hk_atomic_store_patch_span((uint8_t *)p->dst + p->extra_offset,
                                       p->extra_bytes, p->extra_size,
                                       alloc.cached);
         }
         if (p->cs) {
            if (!agx_chip_agx3_path(dev->dev.chip)) {
               p->cs->uses_sampler_heap |= p->uses_sampler_heap;
               if (p->has_scratch || p->has_preamble_scratch) {
                  const unsigned pre = p->has_preamble_scratch ? 1u : 0u;
                  switch (p->hw_stage) {
                  case MESA_SHADER_FRAGMENT:
                     p->cs->scratch.fs.main = true;
                     p->cs->scratch.fs.preamble =
                        MAX2(p->cs->scratch.fs.preamble, pre);
                     break;
                  case MESA_SHADER_VERTEX:
                     p->cs->scratch.vs.main = true;
                     p->cs->scratch.vs.preamble =
                        MAX2(p->cs->scratch.vs.preamble, pre);
                     break;
                  default:
                     p->cs->scratch.cs.main = true;
                     p->cs->scratch.cs.preamble =
                        MAX2(p->cs->scratch.cs.preamble, pre);
                     break;
                  }
               }
            }
            if (p->has_m5_compute_res) {
               hk_m5_compute_resources(p->cs, p->m5_scratch_B, 0,
                                       p->m5_shared_B, p->m5_threads);
            }
            if (p->m5_vertex_tps)
               p->cs->m5_vertex_tps = true;
            if (p->has_m5_render_res) {
               hk_m5_note_render_stage_resource(
                  dev, p->cs, p->hw_stage == MESA_SHADER_FRAGMENT,
                  p->m5_render_primary_B, p->m5_render_secondary_B);
            }
            if (p->has_m5_mesh_program)
               hk_m5_note_render_program(dev, p->cs, &p->m5_mesh_program);
            if (p->has_g18_compute_res) {
               hk_g18_merge_compute_resources(&p->cs->g18_compute_resources,
                                              &p->g18_compute_res);
            }
            if (p->has_g18_render_res) {
               hk_g18_note_render_stage_resources(
                  &p->cs->g18_render_resources,
                  p->hw_stage == MESA_SHADER_FRAGMENT, p->g18_render_nr_gprs,
                  p->g18_render_scratch_B, p->g18_render_staging_halfs);
            }
         }
      }
      __sync_synchronize();
      if (alloc.cached || util_has_cache_ops())
         util_post_flush_fence();
      if (p_atomic_read(&cmd->pack_gen))
         p_atomic_set(&cmd->pack_gen, p_atomic_inc_return(&dev->next_pack_gen));
      u_rwlock_wrunlock(&dev->host_alias.patch_lock);
   }

   if (res == VK_SUCCESS) {
      for (unsigned i = 0; i < staged_border_count; ++i) {
         __atomic_store_n(&staged_border_sites[i]->patched_border, true,
                          __ATOMIC_RELEASE);
      }
      for (unsigned i = 0; i < staged_minmax_count; ++i) {
         __atomic_store_n(&staged_minmax_sites[i]->patched_minmax, true,
                          __ATOMIC_RELEASE);
      }
      if (cmd->lazy_twin_needs_border) {
         bool any_unpatched_border = false;
         hk_lazy_twin_sites_foreach(&cmd->lazy_twin_sites, site) {
            if (site->needs_border &&
                !__atomic_load_n(&site->patched_border, __ATOMIC_ACQUIRE)) {
               any_unpatched_border = true;
               break;
            }
         }
         if (!any_unpatched_border) {
            __atomic_store_n(&cmd->lazy_twin_patched_border, 1u,
                             __ATOMIC_RELEASE);
         }
      }
      if (cmd->lazy_twin_needs_minmax) {
         bool any_unpatched_minmax = false;
         hk_lazy_twin_sites_foreach(&cmd->lazy_twin_sites, site) {
            if (site->needs_minmax &&
                !__atomic_load_n(&site->patched_minmax, __ATOMIC_ACQUIRE)) {
               any_unpatched_minmax = true;
               break;
            }
         }
         if (!any_unpatched_minmax) {
            __atomic_store_n(&cmd->lazy_twin_patched_minmax, 1u,
                             __ATOMIC_RELEASE);
         }
      }
      if (target_lod_bias) {
         __atomic_store_n(&cmd->lazy_twin_patched_lod_bias_mask,
                          prev_patched_lod_bias | target_lod_bias,
                          __ATOMIC_RELEASE);
      }
      if (target_long_texel) {
         __atomic_store_n(&cmd->lazy_twin_patched_long_texel_mask,
                          prev_patched_long_texel | target_long_texel,
                          __ATOMIC_RELEASE);
      }
      if (target_store_window) {
         __atomic_store_n(&cmd->lazy_twin_patched_store_window_mask,
                          prev_patched_store_window | target_store_window,
                          __ATOMIC_RELEASE);
      }
      if (target_min_lod) {
         __atomic_store_n(&cmd->lazy_twin_patched_min_lod_mask,
                          prev_patched_min_lod | target_min_lod,
                          __ATOMIC_RELEASE);
      }
   }

   free(staged_border_sites);
   free(staged_minmax_sites);
   free(staged);
   simple_mtx_unlock(&dev->lazy_twin_patch_lock);
   return res;
}

VkResult
hk_submit_patch_lazy_twin_sites(struct hk_device *dev,
                                struct vk_command_buffer *const *cmds,
                                unsigned count, bool force_full)
{
   for (unsigned i = 0; i < count; ++i) {
      struct hk_cmd_buffer *cmd = (struct hk_cmd_buffer *)cmds[i];
      if (!hk_cmd_buffer_needs_lazy_twin_patch(dev, cmd, force_full, NULL,
                                               NULL, NULL, NULL, NULL, NULL))
         continue;
      VkResult res = hk_cmd_buffer_patch_lazy_twin_sites(cmd, force_full);
      if (res != VK_SUCCESS)
         return res;
   }
   return VK_SUCCESS;
}

static void
hk_free_resettable_cmd_buffer(struct hk_cmd_buffer *cmd, bool already_reaped)
{
   struct hk_cmd_pool *pool = hk_cmd_buffer_pool(cmd);
   struct hk_device *dev = hk_cmd_pool_device(pool);
   p_atomic_set(&cmd->pack_gen, 0);
   cmd->has_fused_copy = false;
   cmd->submit_flags = 0;
   cmd->submit_summary = (struct hk_cmd_submit_summary){0};
   hk_cmd_buffer_reset_alias_sites(cmd);
   util_dynarray_clear(&cmd->sparse_sites);
   p_atomic_set(&cmd->sparse_patched, 0);
   hk_cover_clear_cmd_copies(cmd);
   if (!already_reaped)
      hk_cmd_pending_reap(dev);
   hk_cmd_pending_retain_lost(dev, cmd);
   cmd->recorded_while_lost = false;
   hk_cmd_buffer_reset_lazy_twin_sites(cmd);
   hk_cmd_release_heap_slots(cmd);

   /* The cached spans/BOs are only valid while this recording owns its leases. */
   cmd->g17p_vdm_last_allocation = NULL;
   memset(cmd->g17p_vdm_recent_allocations, 0,
          sizeof(cmd->g17p_vdm_recent_allocations));
   memset(cmd->g17p_vdm_recent_bos, 0, sizeof(cmd->g17p_vdm_recent_bos));
   memset(cmd->gpu_chunks, 0, sizeof(cmd->gpu_chunks));

   if (cmd->used_gfx)
      hk_descriptor_state_fini(cmd, &cmd->state.gfx.descriptors);
   if (cmd->used_cs)
      hk_descriptor_state_fini(cmd, &cmd->state.cs.descriptors);
   if (unlikely(cmd->used_rt))
      hk_descriptor_state_fini(cmd, &cmd->rt.descriptors);

   hk_cmd_pool_free_bo_list(pool, HK_CMD_BO_MAIN, &cmd->uploader.main.bos);
   hk_cmd_pool_free_bo_list(pool, HK_CMD_BO_USC, &cmd->uploader.usc.bos);
   hk_cmd_pool_free_bo_list(pool, HK_CMD_BO_ROOT, &cmd->uploader.root.bos);
   hk_cmd_pool_free_large_bos(pool, &cmd->pool_large_bos);
   hk_cmd_pool_free_vdm_span_list(pool, &cmd->vdm_allocations);

   list_for_each_entry_safe(struct hk_cs, it, &cmd->control_streams, node) {
      list_del(&it->node);
      hk_cs_recycle(pool, it);
   }
   hk_tess_batch_reset(cmd);

   hk_ioto_arena_finish(cmd);
   hk_compute_pair_arena_reset(&cmd->compute_pair_arena, false);
   hk_cmd_buffer_release_bos(cmd, &dev->dev);
   util_dynarray_clear(&cmd->meta_push_saves);
   hk_as_build_pending_clear(&cmd->as_build_pending);
   cmd->rt_stack_replay_size = 0;
   cmd->has_rt_stack_replay = false;
   hk_video_free_cmd_payloads(cmd);
   util_dynarray_clear(&cmd->video_ops);
   memset(&cmd->video, 0, sizeof(cmd->video));
}

static void
hk_destroy_cmd_buffer(struct vk_command_buffer *vk_cmd_buffer)
{
   struct hk_cmd_buffer *cmd =
      container_of(vk_cmd_buffer, struct hk_cmd_buffer, vk);
   struct hk_cmd_pool *pool = hk_cmd_buffer_pool(cmd);

   if (list_is_linked(&cmd->dirty_link))
      list_del(&cmd->dirty_link);
   if (!pool->submissions_quiesced)
      hk_device_quiesce_cmd_buffer_submissions(hk_cmd_pool_device(pool),
                                               &cmd->vk);
   hk_free_resettable_cmd_buffer(cmd, false);
   hk_compute_pair_arena_reset(&cmd->compute_pair_arena, true);
   util_dynarray_fini(&cmd->alias_sites);
   util_dynarray_fini(&cmd->sparse_sites);
   util_dynarray_fini(&cmd->cover_copies);
   free(cmd->lazy_twin_sites.chunks);
   cmd->lazy_twin_sites = (struct hk_lazy_twin_site_store){0};
   util_dynarray_fini(&cmd->lazy_twin_refs);
   util_dynarray_fini(&cmd->lazy_twin_bos);
   util_dynarray_fini(&cmd->lazy_twin_border_uab_sets);
   util_dynarray_fini(&cmd->lazy_twin_minmax_uab_sets);
   util_dynarray_fini(&cmd->large_bos);
   util_dynarray_fini(&cmd->pool_large_bos);
   util_dynarray_fini(&cmd->meta_push_saves);
   free(cmd->retained_set);
   free(cmd->copy_regions);
   free(cmd->state.fs2cs.multidraw);
   hk_gfx_free_caches(&cmd->state.gfx);
   hk_g17p_cs_cache_free(cmd);
   free(cmd->tiled_upload_regions);
   free(cmd->tiled_upload_attach);
   hk_as_build_pending_fini(&cmd->as_build_pending);
   if (cmd->m5_pushed_images)
      _mesa_set_destroy(cmd->m5_pushed_images, NULL);
   util_dynarray_fini(&cmd->sync_pass_records);
   util_dynarray_fini(&cmd->render_pack_undef_alias_va);
   util_dynarray_fini(&cmd->render_pack_undef_alias_images);
   hk_cclear_reset(cmd);
   util_dynarray_fini(&cmd->oq_ends);
   util_dynarray_fini(&cmd->event_cmds);
   hk_release_oq_segments(cmd);
   util_dynarray_fini(&cmd->oq_segments);
   util_dynarray_fini(&cmd->oq_merges);
   util_dynarray_fini(&cmd->oq_merged_available);
   hk_video_free_cmd_payloads(cmd);
   util_dynarray_fini(&cmd->video_ops);
   hk_g17p_storage_cmd_fini(&cmd->g17p_storage);
   vk_command_buffer_finish(&cmd->vk);
   vk_free(&pool->vk.alloc, cmd);
}

static VkResult
hk_create_cmd_buffer(struct vk_command_pool *vk_pool,
                     VkCommandBufferLevel level,
                     struct vk_command_buffer **cmd_buffer_out)
{
   struct hk_cmd_pool *pool = container_of(vk_pool, struct hk_cmd_pool, vk);
   struct hk_device *dev = hk_cmd_pool_device(pool);
   struct hk_cmd_buffer *cmd;
   VkResult result;

   cmd = vk_zalloc(&pool->vk.alloc, sizeof(*cmd), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (cmd == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = vk_command_buffer_init_with_params(&cmd->vk,
                                               &(struct vk_command_buffer_init_params) {
                                                  .pool = &pool->vk,
                                                  .ops = &hk_cmd_buffer_ops,
                                                  .level = level,
                                                  .needs_cmd_queue = level == VK_COMMAND_BUFFER_LEVEL_SECONDARY,
                                               });
   if (result != VK_SUCCESS) {
      vk_free(&pool->vk.alloc, cmd);
      return result;
   }

   cmd->large_bos = UTIL_DYNARRAY_INIT;
   cmd->pool_large_bos = UTIL_DYNARRAY_INIT;
   cmd->alias_sites = UTIL_DYNARRAY_INIT;
   cmd->sparse_sites = UTIL_DYNARRAY_INIT;
   cmd->cover_copies = UTIL_DYNARRAY_INIT;
   cmd->lazy_twin_sites = (struct hk_lazy_twin_site_store){0};
   cmd->lazy_twin_refs = UTIL_DYNARRAY_INIT;
   cmd->lazy_twin_bos = UTIL_DYNARRAY_INIT;
   cmd->lazy_twin_border_uab_sets = UTIL_DYNARRAY_INIT;
   cmd->lazy_twin_minmax_uab_sets = UTIL_DYNARRAY_INIT;
   cmd->meta_push_saves = UTIL_DYNARRAY_INIT;
   cmd->render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd->render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   cmd->video_ops = UTIL_DYNARRAY_INIT;
   hk_as_build_pending_init(&cmd->as_build_pending);
   hk_g17p_storage_cmd_init(&cmd->g17p_storage);
   list_inithead(&cmd->alias_link);

   cmd->vk.dynamic_graphics_state.vi = &cmd->state.gfx._dynamic_vi;
   cmd->vk.dynamic_graphics_state.ms.sample_locations =
      &cmd->state.gfx._dynamic_sl;

   list_inithead(&cmd->uploader.main.bos);
   list_inithead(&cmd->uploader.usc.bos);
   list_inithead(&cmd->uploader.root.bos);
   list_inithead(&cmd->vdm_allocations);
   list_inithead(&cmd->control_streams);
   /* Freshly zalloc'd command buffers already match post-reset state. */
   cmd->g17p_pristine = true;
   cmd->sync_pass_records_monotonic = true;

   *cmd_buffer_out = &cmd->vk;

   return VK_SUCCESS;
}

void
hk_reset_cmd_buffer_quiesced(struct hk_cmd_buffer *cmd,
                             VkCommandBufferResetFlags flags,
                             bool already_reaped)
{
   if (cmd->g17p_pristine &&
       cmd->vk.state == MESA_VK_COMMAND_BUFFER_STATE_INITIAL &&
       !(flags & VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT)) {
      assert(!list_is_linked(&cmd->dirty_link));
      return;
   }

   if (list_is_linked(&cmd->dirty_link))
      list_del(&cmd->dirty_link);

   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY) {
      assert(!cmd->used_gfx && !cmd->used_cs && !cmd->used_rt);
      assert(list_is_empty(&cmd->control_streams));
      assert(list_is_empty(&cmd->uploader.main.bos));
      assert(list_is_empty(&cmd->uploader.usc.bos));
      assert(list_is_empty(&cmd->uploader.root.bos));
      assert(list_is_empty(&cmd->vdm_allocations));
      vk_command_buffer_reset(&cmd->vk);
      if (flags & VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT) {
         util_dynarray_fini(&cmd->vk.cmd_queue.pipeline_layouts);
         util_dynarray_fini(&cmd->vk.cmd_queue.update_templates);
         util_dynarray_fini(&cmd->vk.cmd_queue.set_layouts);
         util_dynarray_init(&cmd->vk.cmd_queue.pipeline_layouts, NULL);
         util_dynarray_init(&cmd->vk.cmd_queue.update_templates, NULL);
         util_dynarray_init(&cmd->vk.cmd_queue.set_layouts, NULL);
      }
      cmd->usage_flags = 0;
      cmd->state.conditional = (struct hk_conditional_render_state){ 0 };
      cmd->g17p_pristine = true;
      return;
   }

   vk_command_buffer_reset(&cmd->vk);
   hk_free_resettable_cmd_buffer(cmd, already_reaped);
   if (flags & VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT) {
      hk_compute_pair_arena_reset(&cmd->compute_pair_arena, true);
      hk_as_build_pending_fini(&cmd->as_build_pending);
      if (cmd->vk.cmd_queue.ctx) {
         vk_cmd_queue_finish(&cmd->vk.cmd_queue);
         memset(&cmd->vk.cmd_queue, 0, sizeof(cmd->vk.cmd_queue));
      }
   }
   memset(&cmd->copy_pending, 0, sizeof(cmd->copy_pending));
   memset(&cmd->marker_pending, 0, sizeof(cmd->marker_pending));
   memset(&cmd->xfer_overlap, 0, sizeof(cmd->xfer_overlap));
   memset(&cmd->tiled_upload_pending, 0, sizeof(cmd->tiled_upload_pending));

   cmd->uploader.main.current_bo = NULL;
   cmd->uploader.main.map = NULL;
   cmd->uploader.main.base = 0;
   cmd->uploader.main.offset = 0;
   cmd->uploader.main.capacity = 0;
   cmd->uploader.main.cpu_cached = false;
   cmd->uploader.usc.current_bo = NULL;
   cmd->uploader.usc.map = NULL;
   cmd->uploader.usc.base = 0;
   cmd->uploader.usc.offset = 0;
   cmd->uploader.usc.capacity = 0;
   cmd->uploader.usc.cpu_cached = false;
   cmd->uploader.root.current_bo = NULL;
   cmd->uploader.root.map = NULL;
   cmd->uploader.root.base = 0;
   cmd->uploader.root.offset = 0;
   cmd->uploader.root.capacity = 0;
   cmd->uploader.root.cpu_cached = false;
   cmd->uploader.vdm.current_vdm = NULL;
   cmd->uploader.vdm.map = NULL;
   cmd->uploader.vdm.base = 0;
   cmd->uploader.vdm.offset = 0;
   cmd->uploader.vdm.capacity = 0;
   cmd->uploader.vdm.vdm_alias = 0;
   cmd->uploader.vdm.cpu_cached = false;
   cmd->uploader.streams.current_bo = NULL;
   cmd->uploader.streams.map = NULL;
   cmd->uploader.streams.base = 0;
   cmd->uploader.streams.offset = 0;
   cmd->uploader.streams.needs_clean = false;
   cmd->uploader.streams.capacity = 0;
   cmd->uploader.streams.cpu_cached = false;

   cmd->current_cs.gfx = NULL;
   cmd->current_cs.cs = NULL;
   cmd->current_cs.post_gfx = NULL;
   cmd->current_cs.pre_gfx = NULL;

   assert(!cmd->in_meta);
   assert(!cmd->conditional_meta);
   cmd->geom_index_buffer = 0;
   cmd->geom_index_count = 0;
   cmd->geom_instance_count = 0;
   cmd->uses_heap = false;
   cmd->heap_slot_assigned = false;
   cmd->heap_slot = 0;
   cmd->robust_index_inline_used_B = 0;
   hk_sync_reset(cmd);
   hk_g17p_storage_cmd_reset(&cmd->g17p_storage);
   if (cmd->m5_pushed_images)
      _mesa_set_clear(cmd->m5_pushed_images, NULL);
   util_dynarray_clear(&cmd->oq_ends);
   util_dynarray_clear(&cmd->event_cmds);
   cmd->ts_qreset_inline_count = 0;
   cmd->ts_qreset_overflow = false;
   hk_release_oq_segments(cmd);

   /* Reset the small common prefix of `state`, leaving the guarded tail
    * (deferred_clear, pending_msaa_resolve, pending_dual_store, cs, gfx) to
    * their individual guards below. */
   const size_t state_tail =
      offsetof(struct hk_cmd_buffer, state.deferred_clear) -
      offsetof(struct hk_cmd_buffer, state);
   static_assert(offsetof(struct hk_cmd_buffer, state.deferred_clear_count) <
                    offsetof(struct hk_cmd_buffer, state.deferred_clear) &&
                 offsetof(struct hk_cmd_buffer, state.pending_msaa_resolve) >
                    offsetof(struct hk_cmd_buffer, state.deferred_clear) &&
                 offsetof(struct hk_cmd_buffer, state.pending_dual_store) >
                    offsetof(struct hk_cmd_buffer, state.pending_msaa_resolve) &&
                 offsetof(struct hk_cmd_buffer, state.cs) >
                    offsetof(struct hk_cmd_buffer, state.pending_dual_store) &&
                 offsetof(struct hk_cmd_buffer, state.gfx) >
                    offsetof(struct hk_cmd_buffer, state.cs),
                 "deferred_clear, pending_msaa_resolve, pending_dual_store, cs, and gfx must sit at the tail of state");
   memset(&cmd->state, 0, state_tail);
   cmd->state.pending_msaa_resolve.cs = NULL;
   cmd->state.pending_msaa_resolve.resolve_pass_active = false;
   cmd->state.pending_dual_store.cs = NULL;
   cmd->state.pending_dual_store.copy_pass_active = false;
   cmd->state.fs2cs.pending = false;
   cmd->state.fs2cs.pending_clear = false;
   cmd->state.fs2cs.pending_clear_from_begin_rendering = false;
   cmd->state.fs2cs.carried_clear = false;
   cmd->state.fs2cs.carried_clear_iview = NULL;
   cmd->state.fs2cs.draw_count = 0;
   cmd->state.fs2cs.multidraw_eligible = false;
   cmd->state.fs2cs.last_draw_captured = false;
   cmd->state.fs2cs.holds_secondary_state = false;
   cmd->state.fs2cs.in_secondary_exec = false;
   cmd->state.fs2cs.end_held = false;
   cmd->state.fs2cs.inline_barrier_count = 0;
   cmd->state.fs2cs.inline_mem_count = 0;
   cmd->state.fs2cs.inline_buf_count = 0;
   cmd->state.fs2cs.inline_img_count = 0;
   cmd->state.fs2cs.inline_rp_mask = 0;
   cmd->state.fs2cs.has_cmd_queue_cmds = false;
   if (cmd->used_cs) {
      static_assert(offsetof(struct hk_compute_state, descriptors) == 0,
                    "descriptors must be first in hk_compute_state");
      hk_descriptor_state_reset(&cmd->state.cs.descriptors, true);
      memset((char *)&cmd->state.cs + sizeof(cmd->state.cs.descriptors), 0,
             sizeof(cmd->state.cs) - sizeof(cmd->state.cs.descriptors));
      cmd->used_cs = false;
   } else {
      cmd->state.cs.cdm_barrier_pending = false;
      cmd->state.cs.cdm_barrier_full_needed = false;
      cmd->state.cs.cdm_barrier_war_only = false;
      cmd->state.cs.cdm_stream_has_images = false;
      cmd->state.cs.cdm_stream_optimal_images_only = false;
      cmd->state.cs.cdm_stream_xfer_images_only = false;
      cmd->state.cs.cdm_dirty_img_bloom = 0;
      cmd->state.cs.cdm_stream_has_as_build = false;
   }
   if (cmd->used_gfx) {
      /* Reset state.gfx around its descriptor table (cleared via
       * hk_descriptor_state_reset), the contiguous guarded graphics caches
       * (g17p_ioto..g17p_spilled_rt_descs), and the dynamic VI/SL storage
       * owned by vk_dynamic_graphics_state_clear() plus direct_draw_fast. */
      const size_t desc_off = offsetof(struct hk_graphics_state, descriptors);
      const size_t after_desc = desc_off + sizeof(cmd->state.gfx.descriptors);
      const size_t caches_start = offsetof(struct hk_graphics_state, g17p_ioto);
      const size_t caches_end =
         offsetof(struct hk_graphics_state, g17p_spilled_rt_descs) +
         sizeof(cmd->state.gfx.g17p_spilled_rt_descs);
      const size_t gfx_tail = offsetof(struct hk_graphics_state, _dynamic_vi);
      static_assert(offsetof(struct hk_graphics_state, descriptors) +
                          sizeof(((struct hk_graphics_state *)0)->descriptors) <=
                       offsetof(struct hk_graphics_state, root_fragment_snapshot_cpu) &&
                    offsetof(struct hk_graphics_state, root_fragment_snapshot_cpu) <
                       offsetof(struct hk_graphics_state, g17p_ioto) &&
                    offsetof(struct hk_graphics_state, fs_root_fragment_snapshot_cpu) <
                       offsetof(struct hk_graphics_state, g17p_ioto),
                    "descriptors and fragment snapshot guards must precede skipped caches");
      static_assert(offsetof(struct hk_graphics_state, root_fragment_snapshot) >
                       offsetof(struct hk_graphics_state, g17p_ioto) &&
                    offsetof(struct hk_graphics_state, fast_link_fs) <
                       offsetof(struct hk_graphics_state, g17p_spilled_rt_descs),
                    "guarded graphics caches must sit inside [g17p_ioto, g17p_spilled_rt_descs]");
      static_assert(offsetof(struct hk_graphics_state, _dynamic_vi) >
                       offsetof(struct hk_graphics_state, g17p_spilled_rt_descs) &&
                    offsetof(struct hk_graphics_state, _dynamic_sl) >
                       offsetof(struct hk_graphics_state, _dynamic_vi) &&
                    offsetof(struct hk_graphics_state, direct_draw_fast) >
                       offsetof(struct hk_graphics_state, _dynamic_sl) &&
                    offsetof(struct hk_graphics_state, direct_draw_fast) +
                          sizeof(((struct hk_graphics_state *)0)->direct_draw_fast) ==
                       sizeof(struct hk_graphics_state),
                    "_dynamic_vi, _dynamic_sl, and direct_draw_fast must sit contiguously at the tail of state.gfx");
      memset(&cmd->state.gfx, 0, desc_off);
      hk_descriptor_state_reset(&cmd->state.gfx.descriptors, false);
      memset((char *)&cmd->state.gfx + after_desc, 0,
             caches_start - after_desc);
      memset((char *)&cmd->state.gfx + caches_end, 0, gfx_tail - caches_end);
      cmd->state.gfx.direct_draw_fast.valid = false;
      cmd->state.gfx.direct_draw_fast.unsupported_linked_vs = NULL;
      cmd->state.gfx.g17p_bind_tail.valid = false;
      cmd->state.gfx.g17p_bind_tail.fs_record_in_tail_valid = false;
      cmd->state.gfx.g17p_bind_tail_memo.valid = false;
      cmd->state.gfx.g17p_bind_tail_memo.viewport_valid = false;
      cmd->state.gfx.g17p_bind_tail_memo.fs_record_words[0] = 0;
      cmd->state.gfx.g17p_vdm_update_memo.valid = false;
      hk_gfx_invalidate_link_caches(&cmd->state.gfx);
      if (cmd->g17p_gfx_caches_used) {
         for (unsigned stage = 0; stage < ARRAY_SIZE(cmd->state.gfx.g17p_ioto);
              ++stage) {
            cmd->state.gfx.g17p_ioto[stage].loader = NULL;
            cmd->state.gfx.g17p_ioto[stage].inline_push_loader = NULL;
            cmd->state.gfx.g17p_ioto[stage].loader_linked = NULL;
            cmd->state.gfx.g17p_ioto[stage].loader_program = 0;
            cmd->state.gfx.g17p_ioto[stage].mru_digest_program = 0;
            cmd->state.gfx.g17p_ioto[stage].loader_range_count = 0;
            cmd->state.gfx.g17p_ioto[stage].inline_push_count = 0;
            cmd->state.gfx.g17p_ioto[stage].inline_has_draw_params = false;
            cmd->state.gfx.g17p_ioto[stage].history_count = 0;
            cmd->state.gfx.g17p_ioto[stage].history_miss_streak = 0;
            cmd->state.gfx.g17p_ioto[stage].admit.s = NULL;
            cmd->state.gfx.g17p_ioto[stage].admit.linked = NULL;
         }
         hk_gfx_invalidate_ioto_prog_cache(&cmd->state.gfx);
         cmd->state.gfx.g17p_launch_valid_mask[0] = 0;
         cmd->state.gfx.g17p_launch_valid_mask[1] = 0;
         cmd->state.gfx.g17p_launch_victim_mask[0] = 0;
         cmd->state.gfx.g17p_launch_victim_mask[1] = 0;
         cmd->state.gfx.g17p_combined_sampler_valid_mask = 0;
         cmd->state.gfx.g17p_smooth_memo_valid_mask = 0;
         cmd->state.gfx.g17p_vdm_update_cache_valid_mask = 0;
         hk_gfx_invalidate_bind_tail_cache(&cmd->state.gfx);
         hk_gfx_invalidate_sets_slice_cache(&cmd->state.gfx);
         cmd->state.gfx.g17p_spilled_rt_descs.valid = false;
         cmd->g17p_gfx_caches_used = false;
      }
      cmd->used_gfx = false;
   } else {
      assert(!cmd->g17p_gfx_caches_used);
   }
   if (cmd->g17p_bg_eot_cache_used) {
      for (unsigned i = 0; i < HK_G17P_BG_EOT_CACHE_ENTRIES; ++i)
         cmd->g17p_bg_eot_cache[i].valid = false;
      cmd->g17p_bg_eot_cache_next = 0;
      cmd->g17p_bg_eot_cache_used = false;
   }
   cmd->empty_bg_eot_cache.valid = false;
   if (cmd->g17p_cs_cache_used) {
      hk_g17p_cs_cache_invalidate_all(cmd);
      cmd->g17p_cs_tex_cache.write_control_va = 0;
      cmd->g17p_cs_tex_cache.rw_control_va = 0;
      cmd->g17p_cs_tex_cache.pointers_va = 0;
      cmd->g17p_cs_tex_cache.pointer_count = 0;
      cmd->g17p_cs_cache_used = false;
   }
   if (unlikely(cmd->used_rt)) {
      static_assert(offsetof(struct hk_ray_tracing_state, descriptors) == 0,
                    "descriptors must be first in hk_ray_tracing_state");
      hk_descriptor_state_reset(&cmd->rt.descriptors, true);
      memset((char *)&cmd->rt + sizeof(cmd->rt.descriptors), 0,
             sizeof(cmd->rt) - sizeof(cmd->rt.descriptors));
      cmd->used_rt = false;
   }
   cmd->rt_stack_replay_size = 0;
   cmd->has_rt_stack_replay = false;
   if (cmd->used_group_count_cache) {
      for (unsigned i = 0; i < ARRAY_SIZE(cmd->group_count_cache); ++i)
         cmd->group_count_cache[i].valid = 0;
      cmd->used_group_count_cache = false;
   }
   if (cmd->used_draw_params_cache) {
      for (unsigned i = 0; i < ARRAY_SIZE(cmd->draw_params_cache); ++i)
         cmd->draw_params_cache[i].valid = 0;
      cmd->used_draw_params_cache = false;
   }
   if (cmd->used_draw_id_cache) {
      for (unsigned i = 0; i < ARRAY_SIZE(cmd->draw_id_cache); ++i)
         cmd->draw_id_cache[i].valid = 0;
      cmd->used_draw_id_cache = false;
   }
   if (cmd->used_ppp_record_cache) {
      cmd->ppp_record_cache_valid_mask[0] = 0;
      cmd->ppp_record_cache_valid_mask[1] = 0;
      cmd->used_ppp_record_cache = false;
   }
   if (cmd->used_varying_table_cache) {
      cmd->varying_table_cache_valid_mask = 0;
      cmd->used_varying_table_cache = false;
   }
   cmd->pass_merge.valid = false;
   cmd->suspended_pass.valid = false;
   hk_m5_superset_clear(cmd);
   hk_render_pack_reset(&cmd->render_pack);
   hk_cclear_reset(cmd);
   util_dynarray_clear(&cmd->render_pack_undef_alias_va);
   util_dynarray_clear(&cmd->render_pack_undef_alias_images);
   if (flags & VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT) {
      hk_gfx_free_caches(&cmd->state.gfx);
      hk_g17p_cs_cache_free(cmd);
   }
   /* Nothing has been recorded since this reset. */
   cmd->g17p_pristine = true;
}

static void
hk_reset_cmd_buffer(struct vk_command_buffer *vk_cmd_buffer,
                    VkCommandBufferResetFlags flags)
{
   struct hk_cmd_buffer *cmd =
      container_of(vk_cmd_buffer, struct hk_cmd_buffer, vk);

   if (cmd->g17p_pristine &&
       cmd->vk.state == MESA_VK_COMMAND_BUFFER_STATE_INITIAL &&
       !(flags & VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT))
      return;

   hk_device_quiesce_cmd_buffer_submissions(
      hk_cmd_pool_device(hk_cmd_buffer_pool(cmd)), &cmd->vk);
   hk_reset_cmd_buffer_quiesced(cmd, flags, false);
}

const struct vk_command_buffer_ops hk_cmd_buffer_ops = {
   .create = hk_create_cmd_buffer,
   .reset = hk_reset_cmd_buffer,
   .destroy = hk_destroy_cmd_buffer,
};

VKAPI_ATTR void VKAPI_CALL
hk_CmdBeginRenderPass2(VkCommandBuffer commandBuffer,
                       const VkRenderPassBeginInfo *pRenderPassBegin,
                       const VkSubpassBeginInfo *pSubpassBeginInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   cmd->state.subpass_contents = pSubpassBeginInfo->contents;
   vk_common_CmdBeginRenderPass2(commandBuffer, pRenderPassBegin,
                                 pSubpassBeginInfo);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdNextSubpass2(VkCommandBuffer commandBuffer,
                   const VkSubpassBeginInfo *pSubpassBeginInfo,
                   const VkSubpassEndInfo *pSubpassEndInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   cmd->state.subpass_contents = pSubpassBeginInfo->contents;
   vk_common_CmdNextSubpass2(commandBuffer, pSubpassBeginInfo, pSubpassEndInfo);
}

/* Whether vkCmdExecuteCommands() is the only valid command until the end of the
 * subpass or render pass instance being recorded. With the nestedCommandBuffer
 * feature, secondaries may execute secondaries and go on recording, and a pass
 * for secondaries may have inline contents too. */
static bool
hk_pass_has_only_secondaries(const struct hk_cmd_buffer *cmd)
{
   if (!cmd->sync.in_pass ||
       cmd->vk.base.device->enabled_features.nestedCommandBuffer)
      return false;

   if (cmd->vk.render_pass)
      return cmd->state.subpass_contents ==
             VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS;

   const VkRenderingFlags contents =
      VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT |
      VK_RENDERING_CONTENTS_INLINE_BIT_KHR;
   return (cmd->state.gfx.render.flags & contents) ==
          VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdExecuteCommands(VkCommandBuffer commandBuffer,
                      uint32_t commandBufferCount,
                      const VkCommandBuffer *pCommandBuffers)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   cmd->state.reorder_fence_epoch++;
   hk_fs2cs_flush_pending(cmd);
   hk_copy_pending_drain(cmd);

   /* Not the command_dispatch_table: the commands after a pass that the
    * secondary ends may have to wait (hk_fs2cs_hold_end()). */
   const struct vk_device_dispatch_table *disp =
      &cmd->vk.base.device->dispatch_table;
   const struct hk_conditional_render_state primary_conditional =
      cmd->state.conditional;
   cmd->state.pending_msaa_resolve.cs = NULL;
   cmd->state.pending_msaa_resolve.resolve_pass_active = false;
   const struct hk_pending_dual_store saved_dual_store =
      ((!cmd->state.deferred_clear_count ||
        hk_deferred_clears_all_kept_vdms(cmd)) &&
       !primary_conditional.active &&
       cmd->state.pending_dual_store.cs != NULL)
         ? cmd->state.pending_dual_store
         : (struct hk_pending_dual_store){0};

   /* Inside an active render pass without conditional rendering,
    * hk_CmdBeginRendering() already flushed every conflicting or non-VDM
    * deferred clear via hk_flush_deferred_clears_for_render_ex().  Replaying
    * the secondary's command queue through `disp` runs
    * hk_barrier_deferred_clears() on any in-pass barrier and updates
    * cs->m5_read_img_view_bloom on every draw, while hk_end_rendering()
    * validates carried non_att_visible clears against that bloom and keeps
    * pass-merge / render-pack active via cs_kept_deferred. */
   if (!cmd->sync.in_pass || primary_conditional.active ||
       !hk_deferred_clears_all_kept_vdms(cmd)) {
      if (cmd->sync.in_pass && cmd->used_gfx &&
          cmd->state.gfx.render.deferred_color_mask)
         hk_m5_materialize_deferred_colors(cmd, NULL);
      hk_flush_deferred_clears(cmd);
      if (saved_dual_store.cs)
         cmd->state.pending_dual_store = saved_dual_store;
   }
   hk_g17p_cs_cache_invalidate_all(cmd);

   /* Secondary command buffers are materialized by replaying their common
    * command queues into the primary through `disp`, so every replayed draw,
    * dispatch, transfer, clear, and barrier updates zclear/cclear and CDM
    * barrier/image-write tracking directly on `cmd` without needing blanket
    * secondary invalidations.  Their last bound state is therefore also the
    * driver's cached state in the primary after replay.  Vulkan makes that
    * state undefined (except for the active render pass), so an application is
    * required to bind it again.  Invalidate here so binding the same object
    * used by the secondary cannot be incorrectly elided.
    *
    * A draw that hk_fs2cs_try_defer_draw() deferred needs that state until it
    * is recorded, at the end of the pass if it is the only one (DXVK records
    * whole passes in a secondary on tilers). If nothing can bind other state
    * before then, leave the state in place, and let whatever records the draw
    * invalidate it (hk_fs2cs_pending::holds_secondary_state).
    */
   const bool may_defer =
      !primary_conditional.active && hk_pass_has_only_secondaries(cmd);
   const bool prev_in_secondary = cmd->state.fs2cs.in_secondary_exec;
   cmd->state.fs2cs.in_secondary_exec = true;
   for (uint32_t i = 0; i < commandBufferCount; ++i) {
      VK_FROM_HANDLE(hk_cmd_buffer, secondary, pCommandBuffers[i]);

      /* The queued commands replay into `cmd`, so establish the conditional
       * state promised by the secondary's inheritance declaration. Explicit
       * begin/end scopes recorded inside the secondary may change this state
       * during replay; always restore the primary at the command-buffer
       * boundary. Fail closed on zclear/cclear if a secondary drops an active
       * primary conditional scope. */
      if (unlikely(primary_conditional.active &&
                   !secondary->state.conditional.inherited))
         hk_zclear_write_all(cmd, HK_ZCLEAR_STAT_ALL_SECONDARY);
      cmd->state.conditional = hk_conditional_render_replay_state(
         &primary_conditional, secondary->state.conditional.inherited);
      vk_cmd_queue_execute(&secondary->vk.cmd_queue, commandBuffer, disp);
      hk_fs2cs_release_end(cmd);
      /* Copies and deferred FS2CS draws queued by the secondary end with it,
       * before restoring conditional state and invalidating graphics state,
       * unless the draw may wait for the end of the pass. */
      if (!may_defer)
         hk_fs2cs_flush_pending(cmd);
      hk_copy_pending_drain(cmd);
      cmd->state.conditional = primary_conditional;
   }
   cmd->state.fs2cs.in_secondary_exec = prev_in_secondary;

   if (cmd->state.fs2cs.pending) {
      cmd->state.fs2cs.holds_secondary_state = true;
      cmd->state.fs2cs.multidraw_eligible = false;
   } else
      hk_cmd_invalidate_graphics_state(cmd);
   hk_cmd_invalidate_compute_state(cmd);
}

static VkResult
hk_cmd_buffer_alloc_bo(struct hk_cmd_buffer *cmd,
                       const struct hk_uploader *uploader, uint32_t size,
                       enum hk_cmd_bo_type type, struct hk_cmd_bo **bo_out)
{
   struct hk_cmd_pool *pool = hk_cmd_buffer_pool(cmd);
   const uint32_t span = uploader == &cmd->uploader.streams
                            ? HK_CMD_STREAM_SPAN_SIZE
                            : HK_CMD_SPAN_SIZE;
   VkResult result =
      !uploader->map && size <= span && list_is_empty(&pool->free_bos[type]) &&
            hk_cmd_bo_can_suballoc_span(&hk_cmd_buffer_device(cmd)->dev, type)
         ? hk_cmd_pool_alloc_bo_span(pool, type, span, bo_out)
         : hk_cmd_pool_alloc_bo(pool, type, bo_out);
   if (result != VK_SUCCESS)
      return result;

   if (type == HK_CMD_BO_USC)
      list_addtail(&(*bo_out)->link, &cmd->uploader.usc.bos);
   else if (type == HK_CMD_BO_ROOT)
      list_addtail(&(*bo_out)->link, &cmd->uploader.root.bos);
   else
      list_addtail(&(*bo_out)->link, &cmd->uploader.main.bos);

   return VK_SUCCESS;
}

struct agx_ptr
hk_pool_alloc_from_slow_cached(struct hk_cmd_buffer *cmd,
                               struct hk_uploader *uploader, uint32_t size,
                               uint32_t alignment, enum hk_cmd_bo_type type,
                               bool *cpu_cached_out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (cpu_cached_out)
      *cpu_cached_out = false;

   /* Specially handle large allocations, e.g. used for statically allocated
    * vertex output buffers with geometry shaders: whole BOs the command pool
    * recycles (hk_cmd_pool_alloc_large_bo()).
    */
   if (size > HK_CMD_BO_SIZE) {
      enum agx_bo_flags flags =
         type == HK_CMD_BO_USC    ? AGX_BO_LOW_VA
         : type == HK_CMD_BO_ROOT ? AGX_BO_WRITEBACK
                                  : 0;
      struct agx_bo *bo =
         hk_cmd_pool_alloc_large_bo(hk_cmd_buffer_pool(cmd), size, flags);

      if (unlikely(bo == NULL)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return (struct agx_ptr){0};
      }

      void *cpu = agx_bo_map(bo);
      if (unlikely(cpu == NULL)) {
         agx_bo_unreference(&dev->dev, bo);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return (struct agx_ptr){0};
      }

      struct agx_bo **slot =
         util_dynarray_grow(&cmd->pool_large_bos, struct agx_bo *, 1);
      if (unlikely(slot == NULL)) {
         agx_bo_unreference(&dev->dev, bo);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return (struct agx_ptr){0};
      }
      *slot = bo;
      if (cpu_cached_out)
         *cpu_cached_out = (bo->flags & AGX_BO_WRITEBACK) != 0;
      return (struct agx_ptr){
         .gpu = bo->va->addr,
         .cpu = cpu,
      };
   }

   assert(size <= HK_CMD_BO_SIZE);
   assert(alignment > 0);

   uint32_t offset = align(uploader->offset, alignment);

   if (uploader->map != NULL && offset <= uploader->capacity &&
       size <= uploader->capacity - offset) {
      uploader->offset = offset + size;
      if (cpu_cached_out)
         *cpu_cached_out = uploader->cpu_cached;

      return (struct agx_ptr){
         .gpu = uploader->base + offset,
         .cpu = uploader->map + offset,
      };
   }

   struct hk_cmd_bo *bo;
   VkResult result = hk_cmd_buffer_alloc_bo(cmd, uploader, size, type, &bo);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return (struct agx_ptr){0};
   }
   bo->stream_only = type == HK_CMD_BO_MAIN &&
                     uploader == &cmd->uploader.streams;

   const bool bo_cpu_cached = bo->bo && (bo->bo->flags & AGX_BO_WRITEBACK);

   /* Pick whichever of the current upload BO and the new BO will have more
    * room left to be the BO for the next upload.  If our upload size is
    * bigger than the old offset, we're better off burning the whole new
    * upload BO on this one allocation and continuing on the current upload
    * BO.
    */
   if (uploader->map == NULL ||
       bo->size - size > uploader->capacity - uploader->offset) {
      if (uploader->current_bo) {
         uploader->current_bo->used_size =
            MAX2(uploader->current_bo->used_size, uploader->offset);
      }
      uploader->current_bo = bo;
      uploader->map = bo->map;
      uploader->base = bo->addr;
      uploader->offset = size;
      uploader->capacity = bo->size;
      uploader->cpu_cached = bo_cpu_cached;
      bo->used_size = size;
   } else {
      /* Burned BO for a single allocation [0, size): record its exact written
       * extent so cache publication does not clean unwritten tail bytes. */
      bo->used_size = size;
   }

   if (cpu_cached_out)
      *cpu_cached_out = bo_cpu_cached;

   return (struct agx_ptr){
      .gpu = bo->addr,
      .cpu = bo->map,
   };
}

struct agx_ptr
hk_pool_alloc_from_slow(struct hk_cmd_buffer *cmd,
                        struct hk_uploader *uploader, uint32_t size,
                        uint32_t alignment, enum hk_cmd_bo_type type)
{
   return hk_pool_alloc_from_slow_cached(cmd, uploader, size, alignment, type,
                                         NULL);
}

static inline struct agx_ptr
hk_pool_alloc_cached(struct hk_cmd_buffer *cmd, uint32_t size,
                     uint32_t alignment, bool *cpu_cached_out)
{
   struct hk_uploader *uploader = &cmd->uploader.main;
   assert(alignment > 0);
   const uint32_t offset = align(uploader->offset, alignment);
   if (likely(uploader->map != NULL && offset <= uploader->capacity &&
              size <= uploader->capacity - offset)) {
      uploader->offset = offset + size;
      *cpu_cached_out = uploader->cpu_cached;
      return (struct agx_ptr){
         .gpu = uploader->base + offset,
         .cpu = uploader->map + offset,
      };
   }

   return hk_pool_alloc_from_slow_cached(cmd, uploader, size, alignment,
                                         HK_CMD_BO_MAIN, cpu_cached_out);
}

static __attribute__((hot)) struct agx_ptr
hk_pool_alloc_internal(struct hk_cmd_buffer *cmd, uint32_t size,
                       uint32_t alignment, bool usc)
{
   struct hk_uploader *uploader =
      usc ? &cmd->uploader.usc : &cmd->uploader.main;
   return hk_pool_alloc_from(cmd, uploader, size, alignment,
                             usc ? HK_CMD_BO_USC : HK_CMD_BO_MAIN);
}

struct agx_ptr
hk_pool_cs_alloc(struct hk_cmd_buffer *cmd, uint32_t size, uint32_t alignment)
{
   /* Keep control-stream roots on their own bump cursor so allocating one takes
    * a 64 KiB stream span instead of overflowing a 16 KiB main upload span into
    * a whole 128 KiB BO, cannot evict a partially used main-upload BO, and
    * marks unlinked stream BOs stream_only for exact-extent cache cleans at
    * vkEndCommandBuffer(). Ownership remains on the ordinary main BO list. */
   return hk_pool_alloc_from(cmd, &cmd->uploader.streams, size, alignment,
                             HK_CMD_BO_MAIN);
}


struct agx_ptr
hk_pool_vdm_primary_alloc(struct hk_cmd_buffer *cmd, uint32_t size,
                          uint32_t alignment)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!hk_g17p_vdm_low_window_enabled(&dev->dev))
      return hk_pool_alloc(cmd, size, alignment);

   struct hk_uploader *uploader = &cmd->uploader.vdm;
   uint32_t offset = align(uploader->offset, alignment);
   if (uploader->map && offset <= uploader->capacity &&
       size <= uploader->capacity - offset) {
      uploader->offset = offset + size;
      return (struct agx_ptr){
         .gpu = uploader->base + offset,
         .cpu = uploader->map + offset,
      };
   }

   const uint32_t chunk_size =
      align(MAX2(size, HK_G17P_VDM_UPLOAD_CHUNK_SIZE),
            HK_G17P_VDM_UPLOAD_CHUNK_SIZE);
   const uint32_t chunk_alignment =
      MAX2(alignment, HK_G17P_VDM_UPLOAD_CHUNK_SIZE);
   struct agx_ptr chunk = {0};
   struct hk_vdm_allocation *allocation = NULL;
   const VkResult result = hk_cmd_pool_alloc_vdm_span(
      hk_cmd_buffer_pool(cmd), chunk_size, chunk_alignment, &chunk,
      &allocation);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return (struct agx_ptr){0};
   }

   if (uploader->current_vdm) {
      uploader->current_vdm->used_size =
         MAX2(uploader->current_vdm->used_size, uploader->offset);
   }
   list_addtail(&allocation->link, &cmd->vdm_allocations);
   hk_g17p_vdm_cache_insert_alloc(cmd, allocation);
   uploader->current_vdm = allocation;
   uploader->map = chunk.cpu;
   uploader->base = chunk.gpu;
   uploader->offset = size;
   uploader->capacity = chunk_size;
   uploader->vdm_alias = allocation->alias + (chunk.gpu - allocation->addr);
   allocation->used_size = size;
   return chunk;
}

__attribute__((hot)) uint64_t
hk_pool_upload(struct hk_cmd_buffer *cmd, const void *data, uint32_t size,
               uint32_t alignment)
{
   struct agx_ptr T = hk_pool_alloc(cmd, size, alignment);
   if (unlikely(T.cpu == NULL))
      return 0;

   memcpy(T.cpu, data, size);
   return T.gpu;
}

uint64_t
hk_g17p_texture_state_pointer(struct hk_cmd_buffer *cmd, uint64_t texture_va,
                              const void *descriptor, uint32_t available_B)
{
   if (!(texture_va & (HK_G17P_TEXTURE_STATE_ALIGN - 1)))
      return texture_va;

   if (!descriptor || available_B < HK_TEXTURE_DESCRIPTOR_AGX3_SIZE)
      return 0;

   return hk_pool_upload(cmd, descriptor,
                         hk_g17p_texture_state_copy_B(available_B),
                         HK_G17P_TEXTURE_STATE_ALIGN);
}

uint64_t
hk_pool_usc_upload(struct hk_cmd_buffer *cmd, const void *data, uint32_t size,
                   uint32_t alignment)
{
   struct agx_ptr T = hk_pool_usc_alloc(cmd, size, alignment);
   if (unlikely(T.cpu == NULL))
      return 0;

   memcpy(T.cpu, data, size);
   return T.gpu;
}

static void
hk_cmd_buffer_mark_stream_linked_cpu(struct hk_cmd_buffer *cmd, const void *ptr)
{
   if (!ptr || !cmd->uploader.main.bos.next)
      return;
   const uintptr_t p = (uintptr_t)ptr;
   struct hk_cmd_bo *cur = cmd->uploader.main.current_bo;
   if (cur) {
      const uintptr_t base = (uintptr_t)cur->map;
      if (cur->size <= UINTPTR_MAX - base && p >= base && p < base + cur->size) {
         if (cur->stream_only)
            cur->stream_linked = true;
         return;
      }
   }
   list_for_each_entry(struct hk_cmd_bo, bo, &cmd->uploader.main.bos, link) {
      if (!bo->stream_only || bo->stream_linked)
         continue;
      const uintptr_t base = (uintptr_t)bo->map;
      if (bo->size <= UINTPTR_MAX - base && p >= base && p < base + bo->size) {
         bo->stream_linked = true;
         return;
      }
   }
}

void
hk_cmd_buffer_mark_stream_linked_gpu(struct hk_cmd_buffer *cmd, uint64_t gpu)
{
   if (!gpu || !cmd->uploader.main.bos.next)
      return;
   struct hk_cmd_bo *cur = cmd->uploader.main.current_bo;
   if (cur && cur->size <= UINT64_MAX - cur->addr && gpu >= cur->addr &&
       gpu < cur->addr + cur->size) {
      if (cur->stream_only)
         cur->stream_linked = true;
      return;
   }
   list_for_each_entry(struct hk_cmd_bo, bo, &cmd->uploader.main.bos, link) {
      if (!bo->stream_only || bo->stream_linked)
         continue;
      if (bo->size <= UINT64_MAX - bo->addr && gpu >= bo->addr &&
          gpu < bo->addr + bo->size) {
         bo->stream_linked = true;
         return;
      }
   }
}

static void *
hk_cmd_buffer_emit_cs_jump_ex(struct hk_cmd_buffer *cmd, void *current,
                              uint64_t target, bool vdm, bool mark_bo_linked)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const uint64_t raw_target = target;

   if (vdm && hk_g17p_vdm_low_window_enabled(&dev->dev))
      target = hk_g17p_vdm_compact(cmd, target);
   else if (vdm && agx_chip_hal300_path(dev->dev.chip)) {
      if (!agx_m5_vdm_compact(target, &target)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return current;
      }
   }

   void *next = NULL;
   switch (agx_chip_command_stream_generation(dev->dev.chip)) {
   case AGX_CS_GENERATION_AGX2:
      next = agx_cs_jump(current, target, vdm);
      break;

   case AGX_CS_GENERATION_G15:
   case AGX_CS_GENERATION_HAL200:
   case AGX_CS_GENERATION_HAL300:
      if (vdm) {
         struct agx_vdm_stream_link_core link;
         if (agx_vdm_stream_link_core_pack(dev->dev.chip, target, &link)) {
            memcpy(current, link.bytes, link.length);
            next = (uint8_t *)current + link.length;
         }
      } else {
         const struct agx3_cdm_stream_link_info info = {
            .chip = dev->dev.chip,
            .target = target,
            .with_return = false,
         };
         uint8_t link[AGX3_CDM_STREAM_LINK_SIZE];
         if (agx3_cdm_stream_link_pack(&info, link)) {
            memcpy(current, link, sizeof(link));
            next = (uint8_t *)current + sizeof(link);
         }
      }
      break;

   case AGX_CS_GENERATION_UNKNOWN:
   default:
      break;
   }

   if (next) {
      if (next != current && mark_bo_linked) {
         hk_cmd_buffer_mark_stream_linked_cpu(cmd, current);
         hk_cmd_buffer_mark_stream_linked_gpu(cmd, raw_target);
      }
      return next;
   }

   mesa_loge("no grounded %s stream link for %s", vdm ? "VDM" : "CDM",
             agx_chip_name(dev->dev.chip));
   vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
   return current;
}

void *
hk_cmd_buffer_emit_cs_jump(struct hk_cmd_buffer *cmd, void *current,
                           uint64_t target, bool vdm)
{
   return hk_cmd_buffer_emit_cs_jump_ex(cmd, current, target, vdm, true);
}

void *
hk_cmd_buffer_emit_cdm_terminate(struct hk_cmd_buffer *cmd, void *current)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   switch (agx_chip_command_stream_generation(dev->dev.chip)) {
   case AGX_CS_GENERATION_AGX2:
      return agx_cdm_terminate(current);

   case AGX_CS_GENERATION_G15:
   case AGX_CS_GENERATION_HAL200:
   case AGX_CS_GENERATION_HAL300: {
      uint8_t terminate[AGX3_CDM_STREAM_TERMINATE_SIZE];
      if (agx3_cdm_stream_terminate_pack(dev->dev.chip, terminate)) {
         memcpy(current, terminate, sizeof(terminate));
         return (uint8_t *)current + sizeof(terminate);
      }
      break;
   }

   case AGX_CS_GENERATION_UNKNOWN:
   default:
      break;
   }

   mesa_loge("no grounded CDM stream terminator for %s",
             agx_chip_name(dev->dev.chip));
   vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
   return current;
}

void *
hk_cmd_buffer_emit_vdm_terminate(struct hk_cmd_buffer *cmd, void *current)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   /* Draw emission leaves the stream open for further state, draws or links.
    * EndCommandStream supplies exactly one terminal record here. Do not infer
    * termination from the preceding dword: it may be a draw's vertex_start.
    */
   switch (agx_chip_command_stream_generation(dev->dev.chip)) {
   case AGX_CS_GENERATION_AGX2:
      return agx_vdm_terminate(current);

   case AGX_CS_GENERATION_G15:
   case AGX_CS_GENERATION_HAL200:
   case AGX_CS_GENERATION_HAL300: {
      struct agx_vdm_stream_terminate_core terminate;
      if (agx_vdm_stream_terminate_core_pack(dev->dev.chip, &terminate)) {
         memcpy(current, terminate.bytes, terminate.length);
         return (uint8_t *)current + terminate.length;
      }
      break;
   }

   case AGX_CS_GENERATION_UNKNOWN:
   default:
      break;
   }

   mesa_loge("no grounded VDM stream terminator for %s",
             agx_chip_name(dev->dev.chip));
   vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
   return current;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_BeginCommandBuffer(VkCommandBuffer commandBuffer,
                      const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   /* An explicit vkResetCommandBuffer/pool reset already left this buffer in
    * exactly the state the implicit reset below produces (nothing can be
    * recorded between that reset and this begin), so doing it again would
    * only repeat the teardown and the full state memset. */
   if (!cmd->g17p_pristine)
      hk_reset_cmd_buffer(&cmd->vk, 0);
   vk_command_buffer_begin(&cmd->vk, pBeginInfo);
   cmd->g17p_pristine = false;
   cmd->recorded_while_lost =
      hk_device_lost_or_vm_error(hk_cmd_buffer_device(cmd));
   if (!list_is_linked(&cmd->dirty_link))
      list_addtail(&cmd->dirty_link, &hk_cmd_buffer_pool(cmd)->dirty_cmds);
   cmd->usage_flags = pBeginInfo->flags;
   cmd->has_stamp_redirects = false;
   cmd->qcopy_record_gen = __atomic_load_n(
      &hk_cmd_buffer_device(cmd)->qcopy_dst_bind_gen, __ATOMIC_ACQUIRE);
   cmd->qcopy_xfer_mem_barrier_gen = 0;
   cmd->qcopy_xfer_exec_barrier_gen = 0;
   cmd->qcopy_had_untracked_host_xfer = false;
   cmd->has_fused_copy = false;
   cmd->submit_flags = 0;
   p_atomic_set(&cmd->pack_gen, 0);
   cmd->undef_contents.count = 0;
   /* A secondary command buffer is replayed into its primary, which then
    * tracks what it records. One that may be pending twice at once has no
    * single submission to decide its passes for. */
   cmd->zclear = (struct hk_zclear_state){
      .enabled = cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
                 !(pBeginInfo->flags &
                   VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT) &&
                 hk_zclear_device_enabled(hk_cmd_buffer_device(cmd)),
   };

   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY) {
      if (pBeginInfo->pInheritanceInfo) {
         const VkCommandBufferInheritanceConditionalRenderingInfoEXT *conditional =
            vk_find_struct_const(
               pBeginInfo->pInheritanceInfo->pNext,
               COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT);

         cmd->state.conditional.inherited =
            conditional && conditional->conditionalRenderingEnable;
      }
      return VK_SUCCESS;
   }

   if (hk_cmd_buffer_is_video(cmd))
      return VK_SUCCESS;

   cmd->state.compute_pair_simultaneous =
      pBeginInfo->flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;

   perf_debug(cmd, "Begin command buffer");
   hk_cmd_buffer_begin_compute(cmd, pBeginInfo);
   hk_cmd_buffer_begin_graphics(cmd, pBeginInfo);

   /* Submit-time render packing: until something but a pipeline barrier is
    * recorded, the first render pass instance may continue the previous
    * command buffer's last one (hk_render_pack.h). */
   cmd->render_pack.head_open = true;
   cmd->render_pack.head_epoch = cmd->sync.epoch;
   util_dynarray_clear(&cmd->render_pack_undef_alias_va);
   util_dynarray_clear(&cmd->render_pack_undef_alias_images);

   return VK_SUCCESS;
}

/*
 * Merge adjacent compute control streams. Except for reading timestamps, there
 * is no reason to submit two CDM streams back-to-back in the same command
 * buffer. However, it is challenging to avoid constructing such sequences due
 * to the gymnastics required to reorder compute around graphics. Merging at
 * EndCommandBuffer is cheap O(# of control streams) and lets us get away with
 * the sloppiness. On M5 a stream that waits for a render the one before it
 * does not wait for stays separate (hk_sync_merge_delays()): merged, the
 * earlier work would wait for that render too.
 */
void
hk_cmd_buffer_merge_control_streams(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool g18 = agx_chip_is_agx3d(dev->dev.chip);
   const uint32_t m5_window = hk_m5_rt_window_threads(&dev->m5_rt);
   const uint32_t att_limit = hk_compute_attachment_limit(dev);
   struct hk_cs *last = NULL;

   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      /* G18G CDM streams merge inline up to HK_AGX3D_BATCH_LAUNCHES while
       * combining g18_compute_resources in hk_cs_merge_cdm(). G18G has no
       * grounded CDM stream link, so skip any merge that would need one. */
      const bool g18_merge_ok =
         !g18 ||
         (last && last->stats.cmds <= HK_AGX3D_BATCH_LAUNCHES &&
          cs->stats.cmds <= HK_AGX3D_BATCH_LAUNCHES - last->stats.cmds &&
          !last->stream_linked && !cs->stream_linked &&
          !cs->reads_ro_shadow &&
          hk_cs_space_fits((uint8_t *)last->end - (uint8_t *)last->current,
                           (uint8_t *)cs->current - (uint8_t *)cs->start,
                           AGX_CDM_STREAM_LINK_LENGTH));
      if (cs->type == HK_CS_CDM && last && last->type == HK_CS_CDM &&
          g18_merge_ok &&
          !last->cdm_barrier_split &&
          !last->g17p_storage_no_merge && !cs->g17p_storage_no_merge &&
          !last->g18_dispatch_sealed && !cs->g18_dispatch_sealed &&
          !last->rt_global_stack_bo && !cs->rt_global_stack_bo &&
          !last->rt_stack_replay && !cs->rt_stack_replay &&
          (!dev->host_qcopy_enabled ||
           hk_cs_has_only_host_qcopies(last) ==
              hk_cs_has_only_host_qcopies(cs)) &&
          (!dev->host_qreset_enabled ||
           hk_cs_is_pure_ts_qreset(last) == hk_cs_is_pure_ts_qreset(cs)) &&
          !last->timestamp.end.handle && !last->timestamp.end.event &&
          !(last->timestamp.start.handle && cs->g17p_timestamp_query) &&
          !(last->timestamp.start.handle && cs->timestamp.start.handle) &&
          !(last->sync.heap_slot && cs->sync.heap_slot &&
            last->sync.heap_slot != cs->sync.heap_slot) &&
          !(last->gen1_native_rq && cs->gen1_native_rq &&
            last->gen1_native_rq_compact != cs->gen1_native_rq_compact) &&
          hk_m5_rt_window_holds(m5_window,
                                last->m5_native_rq || cs->m5_native_rq,
                                MAX2(last->m5_max_workgroup_threads,
                                     cs->m5_max_workgroup_threads)) &&
          (!att_limit ||
           hk_drm_attachment_set_can_add(&last->compute_attachments,
                                         cs->compute_attachments.list,
                                         cs->compute_attachments.count,
                                         att_limit)) &&
          !hk_sync_merge_delays(cmd, last, cs)) {

         /* When `cs` (e.g. a pre-graphics indirect-VDM build stream) depends
          * on `last` (e.g. a compute culling stream), fusing them removes the
          * inter-stream kernel CDM barrier. Ensure an in-stream strong CDM
          * visibility barrier separates `last` and `cs` so writes in `last`
          * are visible to reads in `cs` across all agx3b/agx3c/agx3d chips
          * (agx3d launches already end in an inline flags=5 strong flush).
          * On G15 (agx_chip_indirect_geometry_flush()), a successor containing
          * a direct-CDM indirect launch (Mode-1 GROUPS_MODE or Mode-2
          * INDIRECT_LOCAL) requires wide-visibility 0x600215fe ahead of it. */
         const bool dep_on_last =
            cs->sync.dep[HK_SYNC_CDM].cut == last ||
            cs->sync.dep_ta[HK_SYNC_CDM].cut == last;
         const bool indirect_geom_merge =
            agx_chip_indirect_geometry_flush(dev->dev.chip) &&
            cs->has_indirect_groups;
         const bool ro_shadow_merge =
            cs->reads_ro_shadow &&
            (last->may_write_ro_shadow_buf ||
             last->has_unflushed_sparse_xfer_dst);
         if (!g18 && (dep_on_last || indirect_geom_merge || ro_shadow_merge) &&
             last->stats.cmds > 0 && cs->stats.cmds > 0) {
            const bool alias_scope = hk_cmd_alias_scope(cmd);
            const bool last_opt_img = hk_cs_has_opt_img_alias_writes(cmd, last);
            const bool flush_mem =
               alias_scope || indirect_geom_merge || ro_shadow_merge ||
               (hk_cdm_opt_img_alias_active(dev) && last_opt_img);
            if (hk_cdm_visibility_flush_needed(dev, last, flush_mem)) {
               hk_cdm_ensure_flush_space(cmd, last);
               if (!vk_command_buffer_has_error(&cmd->vk)) {
                  hk_cdm_visibility_flush(dev, last, flush_mem);
                  if (!flush_mem)
                     hk_cdm_note_alias_site_flags(
                        cmd, last, last_opt_img ? HK_ALIAS_SITE_OPT_IMG : 0);
               }
            }
         }

         hk_sync_merge(cmd, last, cs);
         if (!hk_cs_merge_cdm(last, cs))
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         last->att_only_expose_mark =
            MAX2(last->att_only_expose_mark, cs->att_only_expose_mark);
         last->att_only_expose_gen =
            MAX2(last->att_only_expose_gen, cs->att_only_expose_gen);
         last->zclear_unknown_gen =
            MAX2(last->zclear_unknown_gen, cs->zclear_unknown_gen);
         last->cdm_barrier_split |= cs->cdm_barrier_split;
         list_del(&cs->node);
         hk_cs_recycle_for_cmd(cmd, cs);
      } else {
         last = cs;
      }
   }
}

static void
hk_cmd_buffer_publish_root_uploads(struct hk_cmd_buffer *cmd,
                                   bool already_fenced)
{
   if (list_is_empty(&cmd->uploader.root.bos))
      return;

   if (util_has_cache_ops()) {
      /* When hk_cmd_buffer_publish_cached_uploads() ran (AGX3 path), it
       * already cleaned, invalidated, and fenced cmd->uploader.root.bos. */
      if (already_fenced)
         return;

      bool cleaned = false;
      list_for_each_entry(struct hk_cmd_bo, bo, &cmd->uploader.root.bos, link) {
         size_t size = MIN2(bo->used_size, bo->size);
         if (cmd->uploader.root.current_bo == bo ||
             (cmd->uploader.root.map && cmd->uploader.root.map == bo->map))
            size = MIN2((size_t)bo->size,
                        MAX2(size, (size_t)cmd->uploader.root.offset));
         if (size) {
            util_flush_inval_range_no_fence(bo->map, size);
            cleaned = true;
         }
      }
      if (cleaned) {
         util_post_flush_fence();
         hk_desc_clear_unfence_flush();
      } else {
         hk_desc_drain_flush_fence();
      }
      return;
   }

   list_for_each_entry(struct hk_cmd_bo, bo, &cmd->uploader.root.bos, link) {
      agx_bo_assert_range(bo->bo, 0, bo->bo->size);
   }
}

/* A dedicated stream BO can reserve much more space than the stream wrote.
 * For unlinked streams (and chunk-only-linked streams whose finished
 * predecessor chunks were already cleaned at jump time), clean only the
 * written extent [chunk_start, cs->current) — bytes past cs->current were
 * never dirtied by this recording (fresh BOs are zeroed and flushed at
 * creation, recycled BOs were flushed by their prior recording). Removed
 * inline-merged streams are no longer referenced. Externally linked layouts
 * retain the conservative BO-level path. */
static bool
hk_cmd_bo_clean_unlinked_streams(struct hk_cmd_buffer *cmd,
                                 const struct hk_cmd_bo *bo, bool *cleaned)
{
   const uintptr_t base = (uintptr_t)bo->map;
   if (bo->size > UINTPTR_MAX - base)
      return false;
   const uintptr_t limit = base + bo->size;

   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->stream_linked && !cs->chunk_only_linked) {
         const uintptr_t start = (uintptr_t)cs->start;
         const uintptr_t current = (uintptr_t)cs->current;
         if ((start >= base && start < limit) ||
             (current >= base && current <= limit))
            return false;
         continue;
      }

      /* A chunk-only-linked VDM stream may have its chunk-0 USC-inval barrier
       * word patched during recording after hk_ensure_cs_has_space() cleaned
       * chunk 0; clean that 4-byte word when its BO is visited. */
      if (cs->chunk_only_linked && cs->agx3_vdm_barrier_ptr) {
         const uintptr_t bar = (uintptr_t)cs->agx3_vdm_barrier_ptr;
         if (bar >= base && bar + sizeof(uint32_t) <= limit) {
            util_flush_inval_range_no_fence(cs->agx3_vdm_barrier_ptr,
                                            sizeof(uint32_t));
            *cleaned = true;
         }
      }

      const uintptr_t chunk_start =
         (uintptr_t)(cs->chunk.cpu ? cs->chunk.cpu : cs->start);
      if (chunk_start < base || chunk_start >= limit)
         continue;
      const uintptr_t current = (uintptr_t)cs->current;
      const uintptr_t end = (uintptr_t)cs->end;
      if (current < chunk_start || current > end || end > limit)
         return false;
      const size_t bytes = current - chunk_start;
      if (bytes) {
         util_flush_inval_range_no_fence((void *)chunk_start, bytes);
         *cleaned = true;
      }
   }
   return true;
}

/* Clean and invalidate everything recording wrote to CPU-cached command
 * memory (see hk_g17p_cached_cmd_memory()), including root descriptor tables
 * (hk_pool_root_alloc()), so lines are evicted from CPU L2 before GPU
 * consumption, and issue one completion fence. */
bool
hk_cmd_buffer_publish_cached_uploads(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!hk_g17p_cached_cmd_memory(&dev->dev))
      return false;

   /* Mark any stream_only BO that hosts an externally linked control stream
    * (including streams linked directly without hk_cmd_buffer_emit_cs_jump)
    * so only that BO falls back from exact unlinked-stream cleaning. */
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->stream_linked && !cs->chunk_only_linked) {
         hk_cmd_buffer_mark_stream_linked_cpu(cmd, cs->start);
         hk_cmd_buffer_mark_stream_linked_cpu(cmd, cs->current);
      }
   }

   /* Each BO tracks its high-water written extent (used_size) when retired or
    * burned; an uploader's current BO extends up to its live offset. Dedicated
    * unlinked stream BOs instead have exact written extents, independent of
    * reserved capacity. */
   const struct hk_uploader *current[] = {
      &cmd->uploader.main, &cmd->uploader.streams, &cmd->uploader.usc,
      &cmd->uploader.root,
   };
   struct list_head *const bo_lists[] = {
      &cmd->uploader.main.bos, &cmd->uploader.usc.bos,
      &cmd->uploader.root.bos,
   };
   bool cleaned = false;
   if (cmd->uploader.streams.needs_clean) {
      cleaned = true;
      cmd->uploader.streams.needs_clean = false;
   }
   for (unsigned l = 0; l < ARRAY_SIZE(bo_lists); ++l) {
      list_for_each_entry(struct hk_cmd_bo, bo, bo_lists[l], link) {
         if (bo->stream_only && !bo->stream_linked &&
             hk_cmd_bo_clean_unlinked_streams(cmd, bo, &cleaned))
            continue;
         size_t size = MIN2(bo->used_size, bo->size);
         for (unsigned u = 0; u < ARRAY_SIZE(current); ++u) {
            if (current[u]->current_bo == bo ||
                (current[u]->map && current[u]->map == bo->map))
               size = MIN2((size_t)bo->size,
                           MAX2(size, (size_t)current[u]->offset));
         }
         if (size) {
            util_flush_inval_range_no_fence(bo->map, size);
            cleaned = true;
         }
      }
   }
   list_for_each_entry(struct hk_vdm_allocation, allocation,
                       &cmd->vdm_allocations, link) {
      size_t size = MIN2((size_t)allocation->used_size, (size_t)allocation->size);
      if (allocation == cmd->uploader.vdm.current_vdm ||
          (cmd->uploader.vdm.map && cmd->uploader.vdm.base == allocation->addr))
         size = MIN2((size_t)allocation->size,
                     MAX2(size, (size_t)cmd->uploader.vdm.offset));
      if (size) {
         hk_cmd_pool_clean_vdm_range(allocation, size);
         cleaned = true;
      }
   }
   cleaned |= hk_ioto_arena_clean(cmd);
   if (!cleaned) {
      hk_desc_drain_flush_fence();
      return false;
   }

   util_post_flush_fence();
   hk_desc_clear_unfence_flush();
   return true;
}

static void
hk_log_record_error(struct hk_cmd_buffer *cmd)
{
   /* vkEndCommandBuffer is where the application learns of a recording
    * error, long after the command that caused it: name the site. */
   if (vk_command_buffer_has_error(&cmd->vk) && cmd->vk.record_result_file) {
      mesa_loge("hk: vkEndCommandBuffer fails with %s, set at %s:%d",
                vk_Result_to_str(cmd->vk.record_result),
                cmd->vk.record_result_file, cmd->vk.record_result_line);
   }
}

void
hk_cmd_buffer_finalize_submit_flags(struct hk_cmd_buffer *cmd)
{
   uint32_t flags = HK_CMD_SUBMIT_FLAGS_VALID;
   struct hk_cmd_submit_summary summary = {0};

   const struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   const bool native_attachments =
      dev && agx_chip_uses_attachment_hints(dev->dev.chip);
   const bool fragment_attachments =
      dev && agx_uses_fragment_attachments(&dev->dev);
   const bool has_compute_res =
      dev && ((agx_chip_g17_m5(dev->dev.chip) &&
               (dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_RESOURCES)) ||
              (dev->gen1_native_rq && hk_gen1_rq_resources(&dev->dev)));
   const bool has_g18_compute_res =
      dev && agx_g18_compute_resources(&dev->dev);
   const bool has_compute_ta_barriers =
      dev && !has_g18_compute_res &&
      (dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_TA_BARRIERS) != 0;
   const bool has_g18_render_res =
      dev && agx_g18_graphics_scratch(&dev->dev);
   const bool has_render_res =
      dev && (dev->dev.params.features & DRM_ASAHI_FEATURE_RENDER_RESOURCES) != 0;
   const uint32_t max_att = dev ? dev->dev.params.max_attachments : 0;

   list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams, node) {
      summary.sq_count[hk_sync_sq(cs)]++;
      summary.heap_slots |= hk_sync_heap_slots(&cs->sync);
      if (unlikely(hk_cs_end_alias_count(cs) > 0))
         summary.has_ts_alias = true;
      if (cs->type == HK_CS_VDM) {
         flags |= HK_CMD_SUBMIT_HAS_VDM;
         if (unlikely(cs->gen1_native_vertex_rq))
            summary.has_vertex_rq = true;
         if (unlikely(cs->gen1_native_fragment_rq))
            summary.has_fragment_rq = true;
         if (unlikely(cs->scratch.vs.main || cs->scratch.vs.preamble))
            summary.has_vs_scratch = true;
         if (unlikely(cs->scratch.fs.main || cs->scratch.fs.preamble))
            summary.has_fs_scratch = true;
         if (unlikely(cs->fused_copy != NULL)) {
            summary.has_fused_copy = true;
            if (cs->fused_copy->has_cover_draw ||
                cs->fused_copy->has_affine_ubo)
               flags |= HK_CMD_SUBMIT_HAS_COVER_CONSUMERS;
         }
         if (unlikely(cs->cover_draw.bg.usc != 0 || cs->cover_draw.depth))
            flags |= HK_CMD_SUBMIT_HAS_COVER_CONSUMERS;
         summary.est_payload_bytes +=
            sizeof(struct drm_asahi_cmd_header) +
            (has_g18_render_res ? sizeof(struct agx_drm_cmd_render_g18_staged)
                                : sizeof(struct drm_asahi_cmd_render_staged));
         if (fragment_attachments) {
            const uint32_t att_cnt =
               cs->fragment_attachments.count + (cs->fused_copy != NULL ? 1u : 0u);
            summary.est_payload_bytes +=
               sizeof(struct drm_asahi_cmd_header) +
               MIN2(att_cnt, max_att) *
                  sizeof(struct drm_asahi_attachment);
         }
         if (has_render_res) {
            summary.est_payload_bytes +=
               sizeof(struct drm_asahi_cmd_header) +
               sizeof(struct drm_asahi_render_program_v2) *
                  (1 + cs->gen1_native_vertex_rq +
                   cs->gen1_native_fragment_rq) +
               cs->render_resources.size;
         }
      } else {
         flags |= HK_CMD_SUBMIT_HAS_COMPUTE;
         if (cs->uses_global_atomics)
            flags |= HK_CMD_SUBMIT_HAS_CDM_ATOMICS;
         if (unlikely(cs->host_qcopies.size != 0))
            summary.has_host_qcopy = true;
         if (unlikely(cs->ts_qresets.size != 0))
            summary.has_host_qreset = true;
         if (unlikely(cs->scratch.cs.main || cs->scratch.cs.preamble))
            summary.has_cs_scratch = true;
         summary.est_payload_bytes +=
            sizeof(struct drm_asahi_cmd_header) +
            (has_g18_compute_res
                ? sizeof(struct drm_asahi_cmd_compute_g18)
                : (has_compute_ta_barriers
                      ? sizeof(struct drm_asahi_cmd_compute_with_ta_prior)
                      : sizeof(struct drm_asahi_cmd_compute_with_prior)));
         if (native_attachments) {
            summary.est_payload_bytes +=
               sizeof(struct drm_asahi_cmd_header) +
               MIN2(cs->compute_attachments.count, max_att) *
                  sizeof(struct drm_asahi_attachment);
         }
         if (has_compute_res) {
            summary.est_payload_bytes +=
               sizeof(struct drm_asahi_cmd_header) + cs->compute_resources.size;
         }
      }
   }

   summary.has_single_stream =
      (summary.sq_count[HK_SYNC_VDM] + summary.sq_count[HK_SYNC_CDM]) == 1;
   if (flags & HK_CMD_SUBMIT_HAS_VDM) {
      summary.has_head_vdm_edge =
         hk_render_pack_find_head_vdm(cmd, NULL, NULL) != NULL;
      summary.has_tail_vdm_edge =
         hk_render_pack_find_tail_vdm(cmd, NULL, NULL) != NULL;
   }

   hk_sync_dag_summarize(cmd, &summary);

   if (cmd->cover_copies.size != 0)
      flags |= HK_CMD_SUBMIT_HAS_COVER_COPIES |
               HK_CMD_SUBMIT_HAS_COVER_CONSUMERS;
   if (cmd->alias_sites.size != 0)
      flags |= HK_CMD_SUBMIT_HAS_ALIAS_SITES;
   if (cmd->sparse_sites.size != 0 && !p_atomic_read(&cmd->sparse_patched)) {
      flags |= HK_CMD_SUBMIT_HAS_SPARSE_SITES;
      if (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT)
         flags |= HK_CMD_SUBMIT_HAS_SIM_SPARSE_SITES;
   }
   if (cmd->zclear.has_passes)
      flags |= HK_CMD_SUBMIT_HAS_ZCLEAR;
   if (cmd->cclear.passes)
      flags |= HK_CMD_SUBMIT_HAS_CCLEAR;
   if ((flags & HK_CMD_SUBMIT_HAS_VDM) &&
       hk_sync_find_deferred_lead_ts(cmd, HK_SYNC_LEAD_TS_DETACH_DRAWS) != NULL)
      flags |= HK_CMD_SUBMIT_HAS_LEAD_TS;
   if ((flags & HK_CMD_SUBMIT_HAS_COMPUTE) && !(flags & HK_CMD_SUBMIT_HAS_VDM) &&
       hk_cmd_is_pure_ts_qreset(cmd))
      flags |= HK_CMD_SUBMIT_HAS_PURE_TS_QRESET;
   if (cmd->sync.has_unordered_start_ts)
      flags |= HK_CMD_SUBMIT_HAS_UNORDERED_TS;
   if (cmd->state.alias_host_wait)
      flags |= HK_CMD_SUBMIT_HAS_ALIAS_HOST_WAIT;
   if (cmd->has_rt_stack_replay)
      flags |= HK_CMD_SUBMIT_HAS_RT_REPLAY;

   cmd->submit_summary = summary;
   cmd->submit_flags = flags;
}

/* Whether memory may have a second GPU address that later work can reach the
 * stores of a render's shaders through. Chips without VA-tagged caches have no
 * hk_cdm_alias_scope(): the caches of a render keep its stores all the same,
 * and there the count of such resources decides. */
static bool
hk_render_stores_may_alias(struct hk_cmd_buffer *cmd)
{
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (hk_cmd_alias_scope(cmd) ||
       (!dev->host_alias.dynamic &&
        p_atomic_read(&dev->va_alias_resources) != 0))
      return true;
   if (!dev->host_alias.dynamic)
      return false;

   /* If no explicit write class was recorded (e.g. callers setting
    * HK_RENDER_STORES_PENDING directly), fail closed to both classes. */
   const uint8_t cls =
      cmd->state.render_stores & (HK_RENDER_STORES_BUF | HK_RENDER_STORES_IMG);
   const bool may_write_buf = !cls || (cls & HK_RENDER_STORES_BUF) != 0;
   const bool may_write_img = !cls || (cls & HK_RENDER_STORES_IMG) != 0;
   return (may_write_buf &&
           p_atomic_read(&dev->ro_shadow_writable_live) != 0) ||
          (may_write_img && p_atomic_read(&dev->opt_img_alias_live) != 0);
}

/*
 * Make what the shaders of earlier renders stored visible at every address of
 * the memory. The end of a render does not: its stores can reach memory after
 * a later write through another address, and then replace it for good.
 *
 * The flush that does is the memory-scoped one of a compute command that runs
 * after the render. It follows a launch, a small one of its own if the stream
 * has none yet: a command that holds nothing but a flush hangs the compute pipe
 * of the M4 (hk_cdm_host_flush_needed()) and never completes on the M3 Pro
 * (AGX_RECORD_CDM_BARRIER_ONLY_COMMAND).
 *
 * The stream is the driver's own, so every later source scope covers it. Work
 * of the kinds in dst_kinds waits for it at once.
 */
static void
hk_flush_render_stores(struct hk_cmd_buffer *cmd, uint16_t dst_kinds)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   hk_fs2cs_flush_pending(cmd);
   hk_copy_pending_drain(cmd);
   hk_flush_deferred_clears(cmd);
   hk_sync_fold_att_barrier(cmd);
   hk_sync_fold_barrier_skip(cmd);
   hk_sync_fold_cdm_ro_img_barriers(cmd);
   hk_sync_fold_def_buf_barriers(cmd);
   hk_sync_invalidate_usc_anchor(cmd);
   hk_cdm_flush_deferred_att(cmd, cmd->current_cs.cs);

   cmd->sync.kind_override = HK_SYNC_ALL;
   struct hk_cs *cs = hk_sync_get_cs_for_scope(cmd, HK_SYNC_GFX);
   if (cs && unlikely(cs->pending_indirect.size))
      hk_flush_pending_indirect(cmd, cs);

   if (cs && cs->stats.cmds == 0) {
      const struct agx_ptr scratch = hk_pool_alloc(cmd, 16, 16);
      if (scratch.gpu && agx_chip_native_agx3(dev->dev.chip)) {
         hk_g17p_meta_fill_addr(cmd, &cmd->current_cs.cs, scratch.gpu,
                                sizeof(uint32_t), 0);
      } else if (scratch.gpu) {
         const bool was_global_store = cmd->state.xfer_global_store_recording;
         cmd->state.xfer_global_store_recording = true;
         libagx_write_u32(
            cmd, agx_1d(1),
            hk_cdm_flush_recorded(dev) && !HK_PERF(dev, FULLCDMBARRIER)
               ? AGX_BARRIER_NONE
               : AGX_BARRIER_ALL,
            scratch.gpu, 0);
         cmd->state.xfer_global_store_recording = was_global_store;
      }
      cs = cmd->current_cs.cs;
   }

   if (cs && hk_cdm_visibility_flush_needed(dev, cs, true)) {
      hk_cdm_ensure_flush_space(cmd, cs);
      hk_cdm_visibility_flush(dev, cs, true);
   }
   cmd->sync.kind_override = 0;

   if (cs && dst_kinds)
      hk_sync_after_stream(cmd, cs, dst_kinds);

   /* An ended pass instance cannot continue across this work. */
   cmd->pass_merge.valid = false;
   hk_m5_superset_clear(cmd);
   cmd->render_pack.tail_open = false;
   cmd->render_pack.tail_why = "render store flush";
   cmd->state.render_stores = 0;
}

void
hk_cmd_finish_sparse_ro_xfer_write(struct hk_cmd_buffer *cmd, bool prev_state)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   /* Flush any queued tiled uploads to this read-only sparse image before
    * emitting the memory-scoped visibility flush so the upload dispatches
    * execute with sparse_ro_xfer_write still active (for sealed G18G streams)
    * and are covered by the flush below. */
   hk_tiled_upload_pending_drain(cmd);

   if (!vk_command_buffer_has_error(&cmd->vk)) {
      struct hk_cs *cs = cmd->current_cs.cs;
      if (cs && cs->stats.cmds > 0 && !cs->g18_dispatch_sealed) {
         /* Prevent a following overlapping launch (e.g. G18G precomp/app
          * dispatch elision) from rewinding and stripping the FLUSH_MEMORY
          * barrier even when it was already emitted inline. */
         cs->app_dispatch_end = NULL;
         cs->overlap_precomp_end = NULL;
         cs->rt_batch_end = NULL;
         cs->rt_batch_count = 0;
         if (hk_cdm_visibility_flush_needed(dev, cs, true)) {
            hk_cdm_ensure_flush_space(cmd, cs);
            if (!vk_command_buffer_has_error(&cmd->vk))
               hk_cdm_visibility_flush(dev, cs, true);
         }
      }

      if (agx_chip_cdm_flush_reaches_render_stores(dev->dev.chip) &&
          !list_is_empty(&cmd->control_streams)) {
         struct hk_cs *last =
            list_last_entry(&cmd->control_streams, struct hk_cs, node);
         if (last->type == HK_CS_VDM || cmd->state.render_stores)
            hk_flush_render_stores(cmd, 0);
      }
   }

   cmd->state.sparse_ro_xfer_write = prev_state;
}

/* The flush goes ahead of the dependency, whose own work, such as a layout
 * transition, may already use the memory. Within a render pass instance there
 * is no place for it: the stores stay noted for the next dependency after the
 * instance, or for the end of the command buffer. */
void
hk_render_stores_barrier(struct hk_cmd_buffer *cmd,
                         const VkDependencyInfo *info)
{
   if (likely(!cmd->state.render_stores) || !hk_render_stores_may_alias(cmd))
      return;

   if (!hk_dependency_exposes_render_stores(info, &cmd->state.render_stores) ||
       cmd->sync.in_pass)
      return;

   uint16_t src_kinds, dst_kinds;
   hk_sync_dependency_kinds(info, hk_sync_image_class(cmd), &src_kinds,
                            &dst_kinds);
   hk_flush_render_stores(cmd, dst_kinds);
}

/* Note a compute stream that does not publish its writes to the CPU by its end
 * (hk_event_set_is_final()). */
static void
hk_cmd_note_unpublished_cdm(struct hk_cmd_buffer *cmd, const struct hk_cs *cs)
{
   if (!cmd->state.unpublished_cdm ||
       cs->sync.seq < cmd->state.unpublished_cdm_seq)
      cmd->state.unpublished_cdm_seq = cs->sync.seq;
   cmd->state.unpublished_cdm = true;
}

static uint64_t
hk_vdm_hoist_link_target(struct hk_cmd_buffer *cmd, uint64_t addr)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (hk_g17p_vdm_low_window_enabled(&dev->dev)) {
      const uint64_t compact = hk_g17p_vdm_compact(cmd, addr);
      return compact;
   }
   if (agx_chip_hal300_path(dev->dev.chip)) {
      uint64_t compact = 0;
      return agx_m5_vdm_compact(addr, &compact) ? compact : 0;
   }
   return addr;
}

static uint64_t
hk_vdm_hoist_upload_table(struct hk_cmd_buffer *cmd, const void *data,
                          size_t size, size_t align, bool usc)
{
   return usc ? hk_pool_usc_upload(cmd, data, size, align)
              : hk_pool_upload(cmd, data, size, align);
}

static const struct hk_vdm_hoist_ops hk_vdm_hoist_ops = {
   .mark_linked = hk_cmd_buffer_mark_stream_linked_cpu,
   .link_target = hk_vdm_hoist_link_target,
   .upload_table = hk_vdm_hoist_upload_table,
   .recycle_cs = hk_cs_recycle_for_cmd,
};

VKAPI_ATTR VkResult VKAPI_CALL
hk_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   if (hk_cmd_buffer_is_video(cmd)) {
      hk_log_record_error(cmd);
      return vk_command_buffer_end(&cmd->vk);
   }
   hk_fs2cs_release_end(cmd);
   hk_copy_pending_drain(cmd);

   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY) {
      assert(!cmd->used_gfx && !cmd->used_cs && !cmd->used_rt);
      assert(list_is_empty(&cmd->control_streams));
      assert(list_is_empty(&cmd->uploader.main.bos));
      assert(list_is_empty(&cmd->uploader.usc.bos));
      assert(list_is_empty(&cmd->uploader.root.bos));
      assert(list_is_empty(&cmd->vdm_allocations));
      assert(cmd->current_cs.gfx == NULL && cmd->current_cs.pre_gfx == NULL &&
             cmd->current_cs.cs == NULL && cmd->current_cs.post_gfx == NULL);
      hk_log_record_error(cmd);
      return vk_command_buffer_end(&cmd->vk);
   }

   assert(cmd->current_cs.gfx == NULL && cmd->current_cs.pre_gfx == NULL &&
          "must end rendering before ending the command buffer");

   perf_debug(cmd, "End command buffer");
   if (unlikely(cmd->marker_pending.count))
      hk_marker_pending_flush(cmd);
   cmd->state.deferred_clear_flushing_at_end = true;
   hk_flush_deferred_clears(cmd);
   cmd->state.deferred_clear_flushing_at_end = false;

   /* Later command buffers do not know of the stores, and a semaphore may be
    * all that comes between. After a suspended instance no work may be
    * recorded: the one that resumes it notes the stores again. */
   if (unlikely(cmd->state.render_stores) && !cmd->state.render_suspended &&
       hk_render_stores_may_alias(cmd))
      hk_flush_render_stores(cmd, 0);

   hk_flush_oq_merges(cmd);
   hk_sync_flush_stamp_copies(cmd);
   hk_sync_flush_pending_timestamp(cmd);
   if (unlikely(cmd->state.evicted_carry_clear_count))
      hk_coalesce_evicted_deferred_clears(cmd, "end command buffer");
   hk_cmd_buffer_end_compute(cmd);
   cmd->state.cs.cdm_barrier_pending = false;
   cmd->state.cs.cdm_barrier_full_needed = false;
   cmd->state.cs.cdm_barrier_war_only = false;
   cmd->state.cs.cdm_stream_has_images = false;
   cmd->state.cs.cdm_stream_optimal_images_only = false;
   cmd->state.cs.cdm_stream_xfer_images_only = false;
   cmd->state.cs.cdm_dirty_img_bloom = 0;
   cmd->state.cs.cdm_stream_has_as_build = false;

   hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.post_gfx);
   hk_resolve_pending_oq_available(cmd);
   hk_resolve_deferred_oq_available(cmd);
   hk_cclear_end_cmd(cmd);

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool rpack_tail_clean =
      cmd->render_pack.tail_open &&
      cmd->render_pack.tail_epoch == cmd->sync.epoch;
   if (likely(!(dev->dev.debug & AGX_DBG_NOMERGE))) {
      hk_cmd_buffer_merge_control_streams(cmd);
      const unsigned hoisted =
         hk_render_pack_reorder_vdm(cmd, &hk_vdm_hoist_ops);
      if (hoisted && unlikely(dev->frame_anatomy)) {
         hk_frame_anatomy_note(dev, "pass-merge hoist-pack: merged=%u",
                               hoisted);
      }
   }
   if (rpack_tail_clean && cmd->render_pack.tail_open)
      cmd->render_pack.tail_epoch = cmd->sync.epoch;

   /* We cannot terminate CDM control streams until after merging, since merging
    * needs to append stream links late. Now that we've merged, insert all the
    * missing stream terminates.
    */
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      /* A G18G native dispatch stream is sealed: the launch is followed by its
       * barrier and its own stream terminate (hk_cmd_dispatch.c, hk_cmd_buffer.c
       * helper path).  Appending a second terminate makes the stream 52 bytes;
       * the G18 kernel admits at most 48 (one dispatch) and refuses the submit
       * with ENOTSUPP ("G18 compute admission rejected ... stream_bytes=52").
       */
      if (cs->type == HK_CS_CDM && !cs->g18_dispatch_sealed) {
         /* M5 with host_alias.dynamic: every stream holding work ends with
          * the memory-scoped strong flush, also where its last record is an
          * application barrier recorded without memory scope. Each command
          * then writes back what it wrote by its end, as the memory scope of
          * each barrier did under the per-device rule, so a later command
          * reads it through any address, also through a resource that
          * aliases created in between, whose patch sites cover only the
          * commands recorded before it (hk_cdm_alias_scope()), or through
          * another device's, process's or API's mapping of the same pages,
          * which Vulkan orders after this work only at a submission
          * boundary. Submit packing keeps the scope at a packet's end, and
          * between two members unless both use only the memory's own address
          * (hk_pack_runs()). The end of a G17P command already
          * publishes its writes to every address (bt xsub with the second
          * address created while the writer runs reads exact), so G17P
          * streams end with their own records.
          *
          * On any AGX3 chip the streams end that way if an event tells the
          * host to read what they wrote. The flush in front of the event
          * covers only the command it is in (hk_event_write()). */
         if (((dev->host_alias.dynamic &&
               (agx_chip_g17_m5(dev->dev.chip) ||
                (agx_chip_is_agx3d(dev->dev.chip) &&
                 cs->may_write_ro_shadow_buf &&
                 p_atomic_read(&dev->ro_shadow_writable_live) != 0))) ||
              cmd->state.host_event ||
              (hk_cdm_host_flush_needed(dev) &&
               p_atomic_read_relaxed(&dev->has_timestamp_query_pool) &&
               (cs->qcopy_dst_has_write || cs->qcopy_dst_write_untracked ||
                ((cs->writes_bda || cs->as_build) &&
                 hk_device_qcopy_needs_bda_end_flush(dev))))) &&
             hk_cdm_visibility_flush_needed(dev, cs, true)) {
            hk_cdm_ensure_flush_space(cmd, cs);
            hk_cdm_visibility_flush(dev, cs, true);
         } else if (dev->host_alias.dynamic &&
                    agx_chip_is_agx3d(dev->dev.chip) &&
                    !hk_cdm_visible_completion(dev) &&
                    cs->current == cs->strong_flush_end &&
                    cs->current != cs->memory_flush_end) {
            hk_cdm_note_alias_site_flags(
               cmd, cs,
               cs->may_write_ro_shadow_buf ? HK_ALIAS_SITE_RO_SHADOW : 0);
         }

         /* Where the kernel lets another queue's kick wait for this stream's
          * completion in firmware, which a weak or device-scoped tail reports
          * before the stream's writes are globally visible, end the stream
          * with the strong memory-scoped flush, upgrading the trailing barrier
          * in place, and say so in the command
          * (DRM_ASAHI_COMPUTE_VISIBLE_COMPLETION).
          */
         if (hk_cdm_visible_completion(dev)) {
            if (cs->current == cs->weak_barrier_end ||
                (agx_chip_is_agx3d(dev->dev.chip) &&
                 cs->current == cs->strong_flush_end &&
                 cs->current != cs->memory_flush_end))
               hk_cdm_visibility_flush(dev, cs, true);
            cs->visible_completion = cs->current == cs->strong_flush_end &&
                                     cs->current == cs->memory_flush_end;
         }
         cs->ends_with_memory_flush =
            !hk_cdm_visibility_flush_needed(dev, cs, true);
         if (!cs->ends_with_memory_flush)
            hk_cmd_note_unpublished_cdm(cmd, cs);
         cs->current = hk_cmd_buffer_emit_cdm_terminate(cmd, cs->current);
      } else if (cs->type == HK_CS_CDM) {
         cs->ends_with_memory_flush = cs->memory_flush_end != NULL;
         if (!cs->ends_with_memory_flush) {
            /* The last launch of a sealed stream decided its flush. */
            hk_cmd_note_unpublished_cdm(cmd, cs);
         }
      }
   }

   /* G17P roots use cached mappings. Publish the completed recording once,
    * after every root table is immutable and before submission can consume
    * any address embedded in the command streams. */
   const bool fenced = hk_cmd_buffer_publish_cached_uploads(cmd);
   hk_cmd_buffer_publish_root_uploads(cmd, fenced);
   hk_desc_drain_flush_fence();
   hk_cmd_buffer_end_alias_sites(cmd);
   hk_cmd_buffer_end_sparse_sites(cmd);
   const bool eager_lazy_twin_patch =
      cmd->state.alias_host_wait ||
      (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT) != 0;
   if (unlikely(eager_lazy_twin_patch &&
                hk_lazy_twin_site_count(&cmd->lazy_twin_sites))) {
      VkResult patch_res = hk_cmd_buffer_patch_lazy_twin_sites(cmd, true);
      if (patch_res != VK_SUCCESS)
         vk_command_buffer_set_error(&cmd->vk, patch_res);
   }

   /* Deferred barriers (attachment-only, barrier-skip, CDM read-only image,
    * and placed buffer barriers) were already classified by
    * hk_render_pack_note_barrier() when recorded via vkCmdPipelineBarrier2();
    * folding them into cmd->sync.req at command-buffer end bumps
    * cmd->sync.epoch for mid-recording caches but introduces no unclassified
    * dependency for render-pack head/tail edges. Exclude command buffers using
    * events, where hk_CmdWaitEvents2() records barriers without calling
    * hk_render_pack_barrier_done(). */
   const bool rpack_head_fold_clean =
      !cmd->state.uses_events &&
      cmd->render_pack.head_open &&
      cmd->render_pack.head_epoch == cmd->sync.epoch;
   const bool rpack_tail_fold_clean =
      !cmd->state.uses_events &&
      cmd->render_pack.tail_open &&
      cmd->render_pack.tail_epoch == cmd->sync.epoch;
   hk_sync_fold_att_barrier(cmd);
   hk_sync_fold_barrier_skip(cmd);
   hk_sync_fold_cdm_ro_img_barriers(cmd);
   hk_sync_fold_def_buf_barriers(cmd);
   if (rpack_head_fold_clean && cmd->render_pack.head_open)
      cmd->render_pack.head_epoch = cmd->sync.epoch;
   if (rpack_tail_fold_clean && cmd->render_pack.tail_open)
      cmd->render_pack.tail_epoch = cmd->sync.epoch;
   hk_render_pack_end_cmd(cmd);
   if (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT)
      hk_sync_assign_submit_slots(cmd);

   hk_cmd_buffer_finalize_submit_flags(cmd);

   hk_cmd_print_upload_stats(cmd);

   hk_log_record_error(cmd);

   VkResult res = vk_command_buffer_end(&cmd->vk);
   if (res == VK_SUCCESS)
      p_atomic_set(&cmd->pack_gen, p_atomic_inc_return(&dev->next_pack_gen));
   return res;
}

static bool
brl_barrier_needs_metadata_init(const struct hk_cmd_buffer *cmd,
                                const VkImageMemoryBarrier2 *bar,
                                bool *acquire);

/* Whether any barrier in the dependency requests write availability (source
 * write accesses) or read/host visibility (destination read or host write
 * accesses), or performs a memory operation of its own. A barrier with none
 * is execution-only or WAR and requires execution ordering rather than a
 * cache flush/invalidation.
 *
 * Queue family ownership transfers always stay conservative (a release or
 * acquire is defined by differing queue family indices even when the other
 * half's scope does not apply). Image layout transitions perform no memory
 * conversion in Borealis except compressed metadata initialization
 * (brl_barrier_needs_metadata_init(): discarded compressed storage images on
 * non-HAL300 chips, and ZERO_INITIALIZED_EXT compressed images on chips where
 * zeroed metadata does not decode as zero), so layout-only/WAR transitions
 * without availability or visibility accesses do not require a strong cache
 * flush. */
static bool
hk_barrier_fences_vdm_reorder(const VkDependencyInfo *info)
{
   if (!info || info->pNext != NULL)
      return true;
   if ((info->memoryBarrierCount && !info->pMemoryBarriers) ||
       (info->bufferMemoryBarrierCount && !info->pBufferMemoryBarriers) ||
       (info->imageMemoryBarrierCount && !info->pImageMemoryBarriers))
      return true;
   const VkPipelineStageFlags2 host_stage = VK_PIPELINE_STAGE_2_HOST_BIT;
   const VkAccessFlags2 host_access =
      VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT;
   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      if (b->pNext != NULL ||
          ((b->srcStageMask | b->dstStageMask) & host_stage) ||
          ((b->srcAccessMask | b->dstAccessMask) & host_access))
         return true;
   }
   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      if (b->pNext != NULL ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT ||
          ((b->srcStageMask | b->dstStageMask) & host_stage) ||
          ((b->srcAccessMask | b->dstAccessMask) & host_access))
         return true;
   }
   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      if (b->pNext != NULL ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT ||
          ((b->srcStageMask | b->dstStageMask) & host_stage) ||
          ((b->srcAccessMask | b->dstAccessMask) & host_access))
         return true;
      if (b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
         VK_FROM_HANDLE(hk_image, img, b->image);
         if (!img || img->vk.external_handle_types ||
             img->vk.tiling != VK_IMAGE_TILING_OPTIMAL || img->ax03 ||
             (img->vk.create_flags & (VK_IMAGE_CREATE_ALIAS_BIT |
                                      VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                      VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                                      VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)))
            return true;
      }
   }
   return false;
}

static bool
hk_dependency_needs_cache_flush_impl(const struct hk_cmd_buffer *cmd,
                                     const VkDependencyInfo *info,
                                     VkPipelineStageFlags2 strip_stages)
{
   if (!info || info->pNext != NULL)
      return true;
   if ((info->memoryBarrierCount && !info->pMemoryBarriers) ||
       (info->bufferMemoryBarrierCount && !info->pBufferMemoryBarriers) ||
       (info->imageMemoryBarrierCount && !info->pImageMemoryBarriers))
      return true;

   const VkPipelineStageFlags2 strip_expanded =
      strip_stages ? (strip_stages | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                      VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
                      VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT)
                   : 0;

   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      if (b->pNext != NULL)
         return true;
      const VkPipelineStageFlags2 src_stages =
         vk_expand_src_stage_flags2(b->srcStageMask) & ~strip_expanded;
      const VkPipelineStageFlags2 dst_stages =
         vk_expand_dst_stage_flags2(b->dstStageMask) & ~strip_expanded;
      if (vk_filter_src_access_flags2(src_stages, b->srcAccessMask) ||
          vk_filter_dst_access_flags2(dst_stages, b->dstAccessMask))
         return true;
   }

   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      if (b->pNext != NULL ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT)
         return true;
      const VkPipelineStageFlags2 src_stages =
         vk_expand_src_stage_flags2(b->srcStageMask) & ~strip_expanded;
      const VkPipelineStageFlags2 dst_stages =
         vk_expand_dst_stage_flags2(b->dstStageMask) & ~strip_expanded;
      if (vk_filter_src_access_flags2(src_stages, b->srcAccessMask) ||
          vk_filter_dst_access_flags2(dst_stages, b->dstAccessMask))
         return true;
   }

   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      bool acquire = false;
      if (b->pNext != NULL ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT ||
          brl_barrier_needs_metadata_init(cmd, b, &acquire))
         return true;
      const VkPipelineStageFlags2 src_stages =
         vk_expand_src_stage_flags2(b->srcStageMask) & ~strip_expanded;
      const VkPipelineStageFlags2 dst_stages =
         vk_expand_dst_stage_flags2(b->dstStageMask) & ~strip_expanded;
      if (vk_filter_src_access_flags2(src_stages, b->srcAccessMask) ||
          vk_filter_dst_access_flags2(dst_stages, b->dstAccessMask))
         return true;
   }

   return false;
}

bool
hk_dependency_needs_cache_flush(const struct hk_cmd_buffer *cmd,
                                const VkDependencyInfo *info)
{
   return hk_dependency_needs_cache_flush_impl(cmd, info, 0);
}

/* Strictly VDM-exclusive graphics stages that never execute inside an open
 * compute CDM stream (current_cs.cs when !gfx_open). Excludes DRAW_INDIRECT,
 * CONDITIONAL_RENDERING, ALL_COMMANDS, HOST, TOP/BOTTOM_OF_PIPE, and any
 * unknown stages so all CDM-capable stages remain fail-closed. */
#define HK_VDM_ONLY_STAGES                                                     \
   (VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |                                     \
    VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |                                      \
    VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |                           \
    VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |                                    \
    VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |                      \
    VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |                   \
    VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |                                  \
    VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |                        \
    VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |                                  \
    VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |                                  \
    VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT |                           \
    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |                             \
    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |                                  \
    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |                              \
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |                          \
    VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT)

bool
hk_dependency_needs_cdm_cache_flush(const struct hk_cmd_buffer *cmd,
                                    const VkDependencyInfo *info)
{
   return hk_dependency_needs_cache_flush_impl(cmd, info, HK_VDM_ONLY_STAGES);
}

/* hk_dependency_reads_only() for the scopes of one memory barrier. */
static bool
barrier_scopes_read_only(VkPipelineStageFlags2 src_stage,
                         VkAccessFlags2 src_access,
                         VkPipelineStageFlags2 dst_stage,
                         VkAccessFlags2 dst_access, bool gfx_work)
{
   /* What compute and transfer commands read. */
   const VkAccessFlags2 cdm_reads =
      VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT |
      VK_ACCESS_2_TRANSFER_READ_BIT |
      VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
      VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR;
   /* Strictly VDM-exclusive accesses that never originate from an open compute
    * stream without graphics work (!gfx_work). When batched with ALL_COMMANDS
    * (e.g. COLOR_ATTACHMENT_WRITE -> SHADER_READ from a render target before a
    * compute dispatch), vk_filter_src_access_flags2() already strips them from
    * src_stages; counting them here distinguishes that barrier from a
    * visibility-alone barrier whose srcAccessMask is genuinely NONE. */
   const VkAccessFlags2 vdm_only_access =
      VK_ACCESS_2_INDEX_READ_BIT | VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
   /* Indirect arguments, descriptor buffers and MEMORY_READ are not here:
    * they need more than the flags of an earlier deferred flush tell
    * (hk_cs::pending_indirect_arg_flush). Device-only MEMORY_WRITE is safe
    * because HOST_BIT is rejected above. */
   const VkAccessFlags2 dst_allowed =
      cdm_reads | VK_ACCESS_2_INDEX_READ_BIT |
      VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_TRANSFER_WRITE_BIT |
      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
      VK_ACCESS_2_MEMORY_WRITE_BIT;

   /* A dependency to the host records no flush in the stream, and one from
    * the host may extend it. */
   if ((src_stage | dst_stage) & VK_PIPELINE_STAGE_2_HOST_BIT)
      return false;

   /* Its source work is in no compute stream. Recorded alone it would not
    * flush the open one, either. */
   if (!(hk_sync_kinds_src(src_stage) &
         (HK_SYNC_COMPUTE | HK_SYNC_XFER | (gfx_work ? HK_SYNC_GFX : 0))))
      return true;

   const VkPipelineStageFlags2 strip = gfx_work ? 0 : HK_VDM_ONLY_STAGES;
   /* vk_expand_*_stage_flags2() leaves ALL_COMMANDS / TOP_OF_PIPE /
    * BOTTOM_OF_PIPE set alongside the concrete stages; strip those meta-bits
    * too so vk_filter_*_access_flags2() does not re-admit VDM-only accesses
    * that were stripped above. */
   const VkPipelineStageFlags2 strip_expanded =
      strip ? (strip | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
               VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
               VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT)
            : 0;
   const VkPipelineStageFlags2 src_stages =
      vk_expand_src_stage_flags2(src_stage) & ~strip_expanded;
   if (vk_filter_src_access_flags2(src_stages, src_access))
      return false;

   const VkPipelineStageFlags2 dst_stages =
      vk_expand_dst_stage_flags2(dst_stage) & ~strip_expanded;
   if (!vk_filter_dst_access_flags2(dst_stages, dst_access))
      return true;

   /* A first scope with no accesses at all is the second half of a split
    * dependency. Keep its flush. */
   const VkAccessFlags2 non_empty_src =
      cdm_reads | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
      (!gfx_work ? vdm_only_access : 0);
   return (src_access & non_empty_src) && !(dst_access & ~dst_allowed);
}

bool
hk_dependency_has_host_dst_stage(const VkDependencyInfo *info)
{
   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      if (info->pMemoryBarriers[i].dstStageMask & VK_PIPELINE_STAGE_2_HOST_BIT)
         return true;
   }
   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      if (info->pBufferMemoryBarriers[i].dstStageMask &
          VK_PIPELINE_STAGE_2_HOST_BIT)
         return true;
   }
   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      if (info->pImageMemoryBarriers[i].dstStageMask &
          VK_PIPELINE_STAGE_2_HOST_BIT)
         return true;
   }
   return false;
}

bool
hk_dependency_has_qf_transfer_or_pnext(const VkDependencyInfo *info)
{
   if (info->pNext != NULL)
      return true;
   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      if (info->pMemoryBarriers[i].pNext != NULL)
         return true;
   }
   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      if (b->pNext != NULL ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT)
         return true;
   }
   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      if (b->pNext != NULL ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT)
         return true;
   }
   return false;
}

/* Whether the commands of the open compute stream only read in the first scope
 * of a dependency, as in a D3D12 transition from a shader resource to an
 * unordered access view. Its second scope may read: it has nothing to make
 * visible that an earlier flush did not. The writes of the stream were made
 * available
 *  - by a dependency that named them, which flushed or left a pending flag
 *    that the next launch to need it, or the end of the stream, takes;
 *  - or by one that did neither, and hk_cs::unflushed_avail is set; the caller
 *    checks it;
 *  - or not yet, and then this dependency does not name them.
 * So the ordering record of the last launch is enough, whatever the stream
 * wrote and however many addresses that memory has.
 *
 * An application often adds the source access of a render to that of a dispatch
 * in one barrier, for all stages that may read a render target. No compute or
 * transfer command writes an attachment, so such an access does not count
 * unless gfx_work says that the stream may hold graphics work: full-screen
 * passes and clears recorded as dispatches.
 *
 * Transitions that discard an image, initialize its metadata or change its
 * queue family are left out. */
bool
hk_dependency_reads_only(const struct hk_cmd_buffer *cmd,
                         const VkDependencyInfo *info, bool gfx_work)
{
   if (info->pNext != NULL ||
       (info->dependencyFlags & ~VK_DEPENDENCY_BY_REGION_BIT) != 0)
      return false;

   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      if (b->pNext != NULL ||
          !barrier_scopes_read_only(b->srcStageMask, b->srcAccessMask,
                                    b->dstStageMask, b->dstAccessMask,
                                    gfx_work))
         return false;
   }

   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      if (b->pNext != NULL ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT ||
          !barrier_scopes_read_only(b->srcStageMask, b->srcAccessMask,
                                    b->dstStageMask, b->dstAccessMask,
                                    gfx_work))
         return false;
   }

   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      bool acquire = false;
      if (b->pNext != NULL ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT ||
          b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
          b->oldLayout == VK_IMAGE_LAYOUT_PREINITIALIZED ||
          b->oldLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT ||
          brl_barrier_needs_metadata_init(cmd, b, &acquire) ||
          !barrier_scopes_read_only(b->srcStageMask, b->srcAccessMask,
                                    b->dstStageMask, b->dstAccessMask,
                                    gfx_work))
         return false;
   }

   return true;
}

/* Images are compared as whole resources. Subresource-disjoint barriers may
 * still split, and aliasable/sparse attachments disable the unwritten-image
 * proof. Never infer disjointness from different Vulkan handles alone.
 */
static uint32_t
hk_classify_pass_barrier(struct hk_cmd_buffer *cmd, const VkDependencyInfo *info,
                         bool *used_local_read)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   VkImage images[HK_MAX_RTS + 2];
   struct hk_barrier_state state = {
      .shader_writes = render->barrier_shader_writes,
      .pre_graphics = cmd->current_cs.pre_gfx != NULL,
      .post_graphics = cmd->current_cs.post_gfx != NULL ||
                       cmd->state.oq_pending_render != NULL,
      .tilebuffer_spilled = agx_tilebuffer_spills(&render->tilebuffer),
      .attachments = images,
   };
   const struct hk_attachment *attachments[HK_MAX_RTS + 2];
   unsigned count = 0;
   for (unsigned i = 0; i < render->color_att_count; ++i)
      attachments[count++] = &render->color_att[i];
   attachments[count++] = &render->depth_att;
   attachments[count++] = &render->stencil_att;

   bool aliases = false;
   for (unsigned i = 0; i < count; ++i) {
      if (!attachments[i]->iview)
         continue;
      struct vk_image *image = attachments[i]->iview->vk.image;
      aliases |= hk_barrier_image_may_alias(
         image->create_flags, image->tiling, image->external_handle_types);
      const VkImageAspectFlags aspect =
         i < render->color_att_count ? VK_IMAGE_ASPECT_COLOR_BIT :
         i == render->color_att_count ? VK_IMAGE_ASPECT_DEPTH_BIT :
                                       VK_IMAGE_ASPECT_STENCIL_BIT;
      if (!hk_barrier_attachment_may_write(
             attachments[i]->layout, aspect,
             attachments[i]->clear ? VK_ATTACHMENT_LOAD_OP_CLEAR :
                                      attachments[i]->load_op,
             attachments[i]->resolve_mode))
         continue;
      /* Do not mark a shared image client_visible while recording in parallel. */
      images[state.attachment_count++] =
         (VkImage)(uintptr_t)vk_object_to_u64_handle(&image->base);
      if (i < render->color_att_count)
         state.color_attachment_count++;
   }
   state.attachments_alias = state.attachment_count && aliases;
   state.depth_stencil_writes =
      state.attachment_count > state.color_attachment_count;
   state.color_input_local_read =
      hk_local_read_tilebuffer(dev->dev.chip) && render->view_mask == 0 &&
      cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
      !(render->flags & (VK_RENDERING_SUSPENDING_BIT |
                         VK_RENDERING_RESUMING_BIT)) &&
      !state.tilebuffer_spilled && !state.attachments_alias;

   return hk_barrier_classify_ex(info, &state, used_local_read);
}

static bool
hk_image_range_has_compressed_level(const struct hk_image *image,
                                    const VkImageSubresourceRange *range)
{
   const uint32_t level_count =
      vk_image_subresource_level_count(&image->vk, range);
   const bool z = (range->aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
   const bool s = (range->aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
   unsigned first_plane = (s && !z) ? 1 : 0;
   unsigned last_plane = s ? 1 : 0;
   if (image->plane_count == 1) {
      first_plane = 0;
      last_plane = 0;
   }

   for (unsigned plane = first_plane; plane <= last_plane; ++plane) {
      const struct ail_layout *layout = &image->planes[plane].layout;
      if (!layout->compressed)
         continue;
      for (uint32_t l = 0; l < level_count; ++l) {
         if (ail_is_level_logically_compressed(layout, range->baseMipLevel + l))
            return true;
      }
   }
   return false;
}

/* Use the zero-initialized path to set up compression metadata. */
static VkImageLayout
hk_image_barrier_old_layout(const struct hk_image *image,
                            const VkImageMemoryBarrier2 *bar)
{
   return image->undefined_reads_zero &&
                bar->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED
             ? VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT
             : bar->oldLayout;
}

/* Whether an image barrier requires compression metadata initialization on
 * this queue:
 *
 *  1. Discarding a compressed storage image from UNDEFINED on chips where
 *     storage PBEs cannot merge partial writes over stale metadata.
 *  2. Transitioning a compressed image out of ZERO_INITIALIZED_EXT on chips
 *     where zeroed metadata does not decode as zero (AGX2 and Gen9/HAL200),
 *     so subsequent reads observe bit-exact zero through solid-zero metadata
 *     instead of forcing every ZERO_INITIALIZED_EXT image uncompressed.
 *
 * Of an ownership transfer, only the acquire initializes (*acquire). */
static bool
brl_barrier_needs_metadata_init(const struct hk_cmd_buffer *cmd,
                                const VkImageMemoryBarrier2 *bar,
                                bool *acquire)
{
   VK_FROM_HANDLE(hk_image, image, bar->image);
   if (!image)
      return false;

   const enum agx_chip chip = hk_cmd_buffer_device(cmd)->dev.chip;
   const VkImageLayout old_layout = hk_image_barrier_old_layout(image, bar);
   bool needs_init = false;

   if (old_layout == VK_IMAGE_LAYOUT_UNDEFINED &&
       bar->newLayout != VK_IMAGE_LAYOUT_UNDEFINED) {
      if ((image->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
          image->planes[0].layout.compressed &&
          !hk_chip_supports_compressed_storage_pbe(chip)) {
         needs_init = true;
      }
   } else if (old_layout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT &&
              bar->newLayout != VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT &&
              bar->newLayout != VK_IMAGE_LAYOUT_UNDEFINED) {
      if (!hk_chip_zeroed_compression_reads_zero(chip) &&
          hk_image_range_has_compressed_level(image, &bar->subresourceRange)) {
         needs_init = true;
      }
   }

   if (!needs_init)
      return false;

   *acquire = false;
   if (image->vk.sharing_mode != VK_SHARING_MODE_EXCLUSIVE ||
       bar->srcQueueFamilyIndex == bar->dstQueueFamilyIndex)
      return true;

   *acquire = bar->dstQueueFamilyIndex == cmd->vk.pool->queue_family_index;
   return *acquire;
}

static bool
hk_deferred_clear_barrier_flush_mask(const struct hk_cmd_buffer *cmd,
                                     const VkDependencyInfo *info,
                                     bool flush_out[HK_MAX_DEFERRED_CLEARS]);
static void
hk_flush_deferred_clears_masked(struct hk_cmd_buffer *cmd, const char *why,
                                const bool flush_in[HK_MAX_DEFERRED_CLEARS],
                                bool render_follows);
static void
hk_flush_deferred_clears_for_barrier_init(struct hk_cmd_buffer *cmd,
                                          const VkDependencyInfo *info);

static bool
hk_deferred_clears_overlap_image_range(const struct hk_cmd_buffer *cmd,
                                       const struct hk_image *image,
                                       const VkImageSubresourceRange *range)
{
   if (!cmd || !image || !range || !cmd->state.deferred_clear_count)
      return false;

   const uint32_t base_mip = range->baseMipLevel;
   const uint32_t mip_count =
      vk_image_subresource_level_count(&image->vk, range);
   const uint32_t mip_end = base_mip + mip_count;
   const uint32_t base_layer = range->baseArrayLayer;
   const uint32_t layer_count =
      vk_image_subresource_layer_count(&image->vk, range);
   const uint32_t layer_end = base_layer + layer_count;
   for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
      const struct hk_deferred_clear *e = &cmd->state.deferred_clear[i];
      if (!e->image)
         continue;
      if (e->image == image) {
         if (e->base_mip_level >= base_mip && e->base_mip_level < mip_end &&
             e->base_array_layer >= base_layer &&
             e->base_array_layer < layer_end)
            return true;
      } else if (hk_images_va_overlap_exact(e->image, image)) {
         return true;
      }
   }
   return false;
}

bool
brl_discard_init_prepare(struct hk_cmd_buffer *cmd,
                         const VkDependencyInfo *info, uint16_t ax03_src,
                         uint16_t *dst_kinds)
{
   /* A valid dependency inside a render pass instance keeps every layout. */
   if (cmd->sync.in_pass)
      return false;

   uint16_t src_kinds = 0;
   bool any = false, ax03 = false, after_indirect = false;
   *dst_kinds = 0;
   util_dynarray_clear(&cmd->g17p_storage.barrier_ops);
   cmd->g17p_storage.barrier_buf_alias_flush = false;
   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; i++) {
      const VkImageMemoryBarrier2 *bar = &info->pImageMemoryBarriers[i];
      bool acquire;
      if (hk_ax03_barrier_acquires(cmd, bar)) {
         acquire = ax03 = true;
         /* ax03_src has its source stages. */
         after_indirect |=
            ax03_src && hk_sync_src_after_indirect(bar->srcStageMask);
      } else {
         VK_FROM_HANDLE(hk_image, image, bar->image);
         if (image && image->g17p_storage_decomp) {
            bool skipped_guard = false;
            bool skipped_reset_only = false;
            const bool has_deferred_clear =
               hk_deferred_clears_overlap_image_range(
                  cmd, image, &bar->subresourceRange);
            const enum hk_g17p_storage_barrier_op op =
               hk_g17p_storage_classify_barrier_ex(
                  &cmd->g17p_storage, image, bar,
                  cmd->vk.pool->queue_family_index, has_deferred_clear,
                  &acquire, &skipped_guard, &skipped_reset_only);
            if (op == HK_G17P_STORAGE_BAR_NONE) {
               if (skipped_guard) {
                  hk_g17p_storage_cmd_note_skipped_range(
                     cmd, image, &bar->subresourceRange, skipped_reset_only);
               }
               continue;
            }
            if (cmd->g17p_storage.barrier_ops.size <
                info->imageMemoryBarrierCount) {
               uint8_t *buf = util_dynarray_grow(
                  &cmd->g17p_storage.barrier_ops, uint8_t,
                  info->imageMemoryBarrierCount -
                     cmd->g17p_storage.barrier_ops.size);
               if (buf)
                  memset(buf, HK_G17P_STORAGE_BAR_NONE,
                         info->imageMemoryBarrierCount);
            }
            if (i < cmd->g17p_storage.barrier_ops.size)
               ((uint8_t *)cmd->g17p_storage.barrier_ops.data)[i] = (uint8_t)op;

            VkImageMemoryBarrier2 b = *bar;
            /* In-place metadata reset / decompression rewrites tile/metadata
             * state for the whole subresource: order every later command after
             * it (even readers outside the barrier's narrow dstStageMask), and
             * if a decompress barrier carried srcStageMask == NONE (relying on
             * an earlier barrier chain), order it after all prior work. */
            b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            if (op == HK_G17P_STORAGE_BAR_DECOMPRESS &&
                b.srcStageMask == VK_PIPELINE_STAGE_2_NONE)
               b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

            after_indirect |= brl_sync_transition_kinds(
               info, &b, hk_sync_image_class(cmd), acquire,
               cmd->vk.runtime_rp_barrier, &src_kinds, dst_kinds);
            any = true;
            continue;
         }
         if (!brl_barrier_needs_metadata_init(cmd, bar, &acquire))
            continue;
      }

      /* An image in ZERO_INITIALIZED_EXT already reads as zero, so the
       * application does not know this transition writes it, and the
       * barrier's second scope may leave out later reads (the CTS samples
       * it in a fragment shader after a barrier whose only destination
       * stage is the compute shader). Order every later command after the
       * solid-zero metadata, as if the barrier named ALL_COMMANDS. */
      VK_FROM_HANDLE(hk_image, image, bar->image);
      VkImageMemoryBarrier2 b = *bar;
      if (hk_image_barrier_old_layout(image, bar) ==
          VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT)
         b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

      after_indirect |= brl_sync_transition_kinds(
         info, &b, hk_sync_image_class(cmd), acquire,
         cmd->vk.runtime_rp_barrier, &src_kinds, dst_kinds);
      any = true;
   }

   if (hk_g17p_storage_dep_needs_buf_alias_flush(cmd, info)) {
      cmd->g17p_storage.barrier_buf_alias_flush = true;
      src_kinds |= HK_SYNC_ALL;
      /* All later work waits for this itself, so no chain can add to it. */
      *dst_kinds |= HK_SYNC_ALL;
      any = true;
   }

   if (!any) {
      util_dynarray_clear(&cmd->g17p_storage.barrier_ops);
      return false;
   }
   if (ax03)
      src_kinds |= ax03_src;

   /* A deferred clear was recorded before the dependency: it belongs to
    * the first scope like any other earlier work. Disjoint kept-VDM clears in
    * storage-hidden layouts on non-aliased images cannot be touched by
    * per-image metadata init/decompression of unrelated images and stay
    * deferred (with carried_across_draw armed once the transition stream opens). */
   if (ax03 || cmd->g17p_storage.barrier_buf_alias_flush)
      hk_flush_deferred_clears(cmd);
   else
      hk_flush_deferred_clears_for_barrier_init(cmd, info);
   brl_sync_transition_prepare(cmd, src_kinds);
   if (after_indirect)
      brl_sync_transition_chain(cmd);
   return true;
}

static bool
brl_discard_init_can_overlap_clear(struct hk_cmd_buffer *cmd,
                                   struct hk_storage_batch *batch,
                                   const struct hk_image *image,
                                   const VkImageSubresourceRange *range,
                                   bool compressed_only)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool overlap =
      agx_chip_elide_app_dispatch_barrier(dev->dev.chip) &&
      hk_cdm_flush_recorded(dev) && !HK_PERF(dev, FULLCDMBARRIER) &&
      !hk_cmd_alias_scope(cmd);
   if (!overlap) {
      hk_g17p_storage_batch_end(cmd, batch);
      return false;
   }

   const uint32_t level_count =
      vk_image_subresource_level_count(&image->vk, range);
   const bool z = (range->aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
   const bool s = (range->aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
   unsigned first_plane = (s && !z) ? 1 : 0;
   unsigned last_plane = s ? 1 : 0;
   if (image->plane_count == 1) {
      first_plane = 0;
      last_plane = 0;
   }

   struct hk_storage_batch_op ops[HK_STORAGE_BATCH_MAX_OPS];
   uint32_t op_count = 0;
   bool fits = true;
   for (unsigned plane = first_plane; plane <= last_plane && fits; ++plane) {
      const struct ail_layout *layout = &image->planes[plane].layout;
      if (compressed_only && !layout->compressed)
         continue;
      const uint64_t base = image->planes[plane].addr;
      for (uint32_t l = 0; l < level_count; ++l) {
         const uint32_t level = range->baseMipLevel + l;
         if (compressed_only &&
             !ail_is_level_logically_compressed(layout, level))
            continue;
         const VkExtent3D extent = vk_image_mip_level_extent(&image->vk, level);
         const uint32_t base_layer =
            image->vk.image_type == VK_IMAGE_TYPE_3D ? 0
                                                     : range->baseArrayLayer;
         const uint32_t layer_count =
            image->vk.image_type == VK_IMAGE_TYPE_3D
               ? extent.depth
               : vk_image_subresource_layer_count(&image->vk, range);
         if (!layer_count || !ail_get_level_size_B(layout, level))
            continue;
         if (op_count == HK_STORAGE_BATCH_MAX_OPS) {
            fits = false;
            break;
         }
         ops[op_count++] = (struct hk_storage_batch_op){
            .layout = layout,
            .base = base,
            .level = level,
            .layer = base_layer,
            .layer_count = layer_count,
         };
      }
   }

   if (!fits) {
      hk_g17p_storage_batch_end(cmd, batch);
      return false;
   }

   bool disjoint = batch->count + op_count <= HK_STORAGE_BATCH_MAX_OPS;
   for (uint32_t j = 0; disjoint && j < op_count; ++j) {
      for (uint32_t k = 0; disjoint && k < batch->count; ++k)
         disjoint = hk_storage_batch_ops_disjoint(&batch->ops[k], &ops[j]);
   }
   if (!disjoint)
      hk_g17p_storage_batch_end(cmd, batch);

   if (batch->count == 0 && cmd->current_cs.cs)
      cmd->current_cs.cs->overlap_precomp_end = NULL;

   for (uint32_t j = 0; j < op_count; ++j)
      batch->ops[batch->count++] = ops[j];
   return true;
}

void
brl_discard_init_record(struct hk_cmd_buffer *cmd,
                        const VkDependencyInfo *info, uint16_t dst_kinds)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool saved_retain = cmd->state.deferred_clear_compute_retain;
   const bool saved_bloom_valid = cmd->state.deferred_clear_compute_bloom_valid;
   const uint64_t saved_bloom = cmd->state.deferred_clear_compute_bloom;
   const bool saved_uab_ok = cmd->state.deferred_clear_compute_bloom_uab_ok;
   const uint64_t saved_uab_base =
      cmd->state.deferred_clear_compute_bloom_uab_base;
   if (!cmd->g17p_storage.barrier_buf_alias_flush) {
      cmd->state.deferred_clear_compute_retain = true;
      cmd->state.deferred_clear_compute_bloom_valid = true;
      cmd->state.deferred_clear_compute_bloom = 0;
      cmd->state.deferred_clear_compute_bloom_uab_ok = false;
      cmd->state.deferred_clear_compute_bloom_uab_base = 0;
   }

   /* The clears get streams of their own, which wait on the transition's
    * requirement alone. */
   hk_cmd_buffer_end_compute(cmd);
   brl_sync_transition_begin(cmd);

   const uint8_t *cached_ops = cmd->g17p_storage.barrier_ops.data;
   const size_t cached_op_count = cmd->g17p_storage.barrier_ops.size;
   struct hk_storage_batch batch = {0};
   bool ax03_decoded = false;

   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; i++) {
      const VkImageMemoryBarrier2 *bar = &info->pImageMemoryBarriers[i];
      bool acquire;

      /* An AX03 import's acquire decodes the frame into its shadow. */
      if (hk_ax03_barrier_acquires(cmd, bar)) {
         VK_FROM_HANDLE(hk_image, image, bar->image);
         hk_g17p_storage_batch_end(cmd, &batch);
         hk_ax03_record_decode(cmd, image);
         ax03_decoded = true;
         continue;
      }

      VK_FROM_HANDLE(hk_image, image, bar->image);
      if (image && image->g17p_storage_decomp) {
         const enum hk_g17p_storage_barrier_op op =
            i < cached_op_count
               ? (enum hk_g17p_storage_barrier_op)cached_ops[i]
               : HK_G17P_STORAGE_BAR_NONE;
         if (op != HK_G17P_STORAGE_BAR_NONE) {
            hk_g17p_storage_emit_image_range(cmd, &batch, image,
                                             &bar->subresourceRange,
                                             op == HK_G17P_STORAGE_BAR_RESET);
         }
         continue;
      }

      if (!brl_barrier_needs_metadata_init(cmd, bar, &acquire))
         continue;

      const bool zero_init = hk_image_barrier_old_layout(image, bar) ==
                             VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT;
      const bool tracked = brl_discard_init_can_overlap_clear(
         cmd, &batch, image, &bar->subresourceRange, zero_init);
      if (zero_init) {
         hk_init_zero_compressed_image(cmd, image, &bar->subresourceRange);
      } else {
         const uint32_t zero[4] = {0};
         hk_clear_image(cmd, image, PIPE_FORMAT_NONE, zero,
                        &bar->subresourceRange, true);
      }
      if (!tracked && cmd->current_cs.cs) {
         /* An untracked clear (> HK_STORAGE_BATCH_MAX_OPS or non-overlapping)
          * cannot be checked for VA overlap by later storage ops in the same
          * barrier: flush before anything else overlaps with it. */
         struct hk_cs *cur = cmd->current_cs.cs;
         if ((i + 1 < info->imageMemoryBarrierCount ||
              cmd->g17p_storage.barrier_buf_alias_flush) &&
             hk_cdm_visibility_flush_needed(dev, cur, false)) {
            hk_cdm_ensure_flush_space(cmd, cur);
            hk_cdm_visibility_flush(dev, cur, false);
         }
         cur->overlap_precomp_end = NULL;
      }
   }

   if (cmd->g17p_storage.barrier_buf_alias_flush)
      hk_g17p_storage_flush_buf_alias_dirty(cmd, &batch, info);
   const bool had_batch = batch.count != 0;
   batch.count = 0;
   util_dynarray_clear(&cmd->g17p_storage.barrier_ops);
   cmd->g17p_storage.barrier_buf_alias_flush = false;

   /* The decompresses and clears are device writes that the second scope
    * reads, as an application transfer-to-shader dependency would order them.
    * Coalesce the trailing storage-batch flush and transition visibility flush
    * into one flush for the entire transition stream. */
   const bool alias_scope = hk_cmd_alias_scope(cmd);
   struct hk_cs *cs = cmd->current_cs.cs;
   if (cs && (had_batch || dst_kinds || ax03_decoded)) {
      const bool need_mem =
         (dst_kinds || ax03_decoded) &&
         (alias_scope || (hk_cdm_opt_img_alias_active(dev) &&
                          hk_cs_has_opt_img_alias_writes(cmd, cs)));
      if (hk_cdm_visibility_flush_needed(dev, cs, need_mem)) {
         hk_cdm_ensure_flush_space(cmd, cs);
         hk_cdm_visibility_flush(dev, cs, need_mem);
      }
   }
   hk_cmd_buffer_end_compute(cmd);
   brl_sync_transition_end(cmd, dst_kinds);

   /* The transition is work now: an ended pass instance cannot continue
    * across it (hk_m5_pass_merge_classify() assumes transitions do none). */
   cmd->pass_merge.valid = false;
   hk_m5_superset_clear(cmd);
   cmd->render_pack.tail_open = false;
   cmd->render_pack.tail_why = "layout transition work";
   cmd->state.deferred_clear_compute_retain = saved_retain;
   cmd->state.deferred_clear_compute_bloom_valid = saved_bloom_valid;
   cmd->state.deferred_clear_compute_bloom = saved_bloom;
   cmd->state.deferred_clear_compute_bloom_uab_ok = saved_uab_ok;
   cmd->state.deferred_clear_compute_bloom_uab_base = saved_uab_base;
}

/* An empty-source UNDEFINED -> TRANSFER_DST_OPTIMAL image layout transition
 * with no metadata initialization has no dependency on any prior work, so
 * queued tiled uploads can stay open across it and batch consecutive
 * per-texture upload sequences into one dispatch. */
bool
hk_tiled_upload_pending_barrier_keeps(struct hk_cmd_buffer *cmd,
                                      const VkDependencyInfo *dep)
{
   if (!dep || dep->pNext != NULL ||
       (dep->dependencyFlags & ~VK_DEPENDENCY_BY_REGION_BIT) != 0)
      return false;

   if (dep->memoryBarrierCount == 0 && dep->bufferMemoryBarrierCount == 0 &&
       dep->imageMemoryBarrierCount == 0)
      return true;

   const VkPipelineStageFlags2 empty_src =
      VK_PIPELINE_STAGE_2_NONE | VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;

   /* Empty-source UNDEFINED -> TRANSFER_DST image transitions with no metadata
    * initialization have no dependency on prior queued uploads. */
   if (dep->memoryBarrierCount == 0 && dep->bufferMemoryBarrierCount == 0 &&
       dep->imageMemoryBarrierCount != 0 && dep->pImageMemoryBarriers) {
      bool empty_init_only = true;
      for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; ++i) {
         const VkImageMemoryBarrier2 *b = &dep->pImageMemoryBarriers[i];
         bool acquire = false;
         if (b->pNext != NULL ||
             b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
             b->oldLayout != VK_IMAGE_LAYOUT_UNDEFINED ||
             b->newLayout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL ||
             (b->srcStageMask & ~empty_src) != 0 ||
             b->srcAccessMask != 0 ||
             (b->dstStageMask & VK_PIPELINE_STAGE_2_HOST_BIT) != 0 ||
             brl_barrier_needs_metadata_init(cmd, b, &acquire) || acquire) {
            empty_init_only = false;
            break;
         }
      }
      if (empty_init_only)
         return true;
   }

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_tiled_upload_pending *p = &cmd->tiled_upload_pending;
   struct hk_cs *cs = cmd->current_cs.cs;
   if (!p->single_address_ok || HK_PERF(dev, FULLCDMBARRIER) ||
       !hk_cdm_flush_recorded(dev) || cmd->sync.in_pass ||
       cmd->current_cs.gfx || cmd->current_cs.pre_gfx ||
       cmd->current_cs.post_gfx || cmd->state.as_build_recording ||
       hk_sync_dependency_has_host_access(dep) ||
       (cs && (cs->as_build || cs->imm_writes.size)))
      return false;

   /* As for queued buffer copies, a dependency between transfers leaves the
    * queue open whatever else the stream holds, and even while other memory
    * has a second address: each upload in the queue reaches its memory through
    * the only one, so an upload that depends on it overlaps it and flushes the
    * batch. Any other transfer drains the queue, and the synthetic barrier
    * behind the batch has memory scope if the device needs it.
    *
    * Across deferrable transfer visibility and coherent transfer barriers, the
    * queue stays open only when no image or app-compute work is open and no
    * memory has a second address. */
   if (!hk_dependency_is_xfer_only(dep) &&
       (!agx_chip_cdm_pure_ssbo_weak(dev->dev.chip) ||
        cmd->state.cs.cdm_stream_has_images || hk_cmd_alias_scope(cmd) ||
        (cs && (!cs->has_unflushed_xfer_write ||
                cs->has_unflushed_sparse_xfer_dst)) ||
        (!hk_dependency_is_deferrable_xfer_visibility(dep) &&
         !hk_dependency_is_coherent_xfer_barrier_ex(
            dep, !hk_cs_has_unflushed_fs2cs(dev, cs)
                    ? HK_COHERENT_XFER_ALLOW_ATT_WRITE
                    : 0))))
      return false;

   /* brl_discard_init_prepare() can turn a buffer or memory barrier
    * into a dispatch that rewrites aliased storage. A synthetic dependency
    * after the batch cannot order its staging reads before that dispatch. */
   if ((dep->bufferMemoryBarrierCount || dep->memoryBarrierCount) &&
       hk_g17p_storage_dep_needs_buf_alias_flush(cmd, dep))
      return false;

   VkPipelineStageFlags2 dst_stages = 0;
   VkAccessFlags2 dst_access = 0;
   bool crossed = false;

   for (uint32_t i = 0; i < dep->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &dep->pMemoryBarriers[i];
      if ((b->srcStageMask & ~empty_src) || b->srcAccessMask) {
         crossed = true;
         dst_stages |= b->dstStageMask;
         dst_access |= b->dstAccessMask;
      }
   }
   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &dep->pBufferMemoryBarriers[i];
      if ((b->srcStageMask & ~empty_src) || b->srcAccessMask) {
         crossed = true;
         dst_stages |= b->dstStageMask;
         dst_access |= b->dstAccessMask;
      }
   }
   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &dep->pImageMemoryBarriers[i];
      /* GENERAL can decompress the image in place even when the
       * transition needs no metadata initialization. */
      VK_FROM_HANDLE(hk_image, image, b->image);
      if (image && image->g17p_storage_decomp &&
          b->newLayout == VK_IMAGE_LAYOUT_GENERAL)
         return false;
      bool acquire = false;
      if (brl_barrier_needs_metadata_init(cmd, b, &acquire) || acquire)
         return false;
      if ((b->srcStageMask & ~empty_src) || b->srcAccessMask) {
         crossed = true;
         dst_stages |= b->dstStageMask;
         dst_access |= b->dstAccessMask;
      }
   }

   if (crossed) {
      p->crossed_barrier = true;
      p->crossed_dst_stages |= dst_stages;
      p->crossed_dst_access |= dst_access;
   }
   return true;
}

/* Whether a barrier lets compute work read memory other than through shader
 * loads. Unlike what waits for a barrier, only the stages it names read. */
static bool
hk_barrier_compute_fetch(VkPipelineStageFlags2 dst_stages,
                         VkAccessFlags2 dst_access)
{
   return (hk_sync_kinds_dst(dst_stages) & HK_SYNC_COMPUTE) &&
          (dst_access & (VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT |
                         VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT |
                         VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR |
                         VK_ACCESS_2_MEMORY_READ_BIT));
}

/* Whether a deferred pure-SSBO or coherent-transfer dependency names
 * VK_ACCESS_2_MEMORY_READ_BIT in a compute-capable destination scope, which
 * covers descriptor-buffer and ray-tracing SBT fetches in addition to shader,
 * indirect, and image reads. Image barriers cover only their image. */
static bool
hk_dependency_covers_compute_memory_read(const VkDependencyInfo *dep)
{
   for (uint32_t i = 0; i < dep->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &dep->pMemoryBarriers[i];
      if ((b->dstAccessMask & VK_ACCESS_2_MEMORY_READ_BIT) &&
          (hk_sync_kinds_dst(b->dstStageMask) & HK_SYNC_COMPUTE))
         return true;
   }
   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &dep->pBufferMemoryBarriers[i];
      if ((b->dstAccessMask & VK_ACCESS_2_MEMORY_READ_BIT) &&
          (hk_sync_kinds_dst(b->dstStageMask) & HK_SYNC_COMPUTE))
         return true;
   }
   return false;
}

/* The stages (hk_sync_chain_dst()) that a barrier takes a dependency chain to,
 * or none if it starts from no stage in from. COPY -> VERTEX_SHADER then
 * VERTEX_INPUT -> COPY form no chain, but COPY -> VERTEX_INPUT then
 * VERTEX_SHADER -> COPY do. */
static uint16_t
hk_barrier_chain_link(uint16_t from, VkPipelineStageFlags2 src_stages,
                      VkPipelineStageFlags2 dst_stages)
{
   return hk_sync_chain_src(src_stages) & from ? hk_sync_chain_dst(dst_stages)
                                               : 0;
}

/* The same for a whole dependency. Its barriers do not continue each other, so
 * each one counts by itself. Sets *fetch if one of them also lets compute work
 * read memory other than through shader loads: descriptor buffers,
 * preprocessed commands, or anything (MEMORY_READ). An image barrier makes only
 * its image visible, and shaders that read images never skip a flush. */
uint16_t
hk_dependency_chain_links(const VkDependencyInfo *dep, uint16_t from,
                          bool *fetch)
{
   uint16_t links = 0;

   for (uint32_t i = 0; i < dep->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &dep->pMemoryBarriers[i];
      const uint16_t link =
         hk_barrier_chain_link(from, b->srcStageMask, b->dstStageMask);
      *fetch |=
         link && hk_barrier_compute_fetch(b->dstStageMask, b->dstAccessMask);
      links |= link;
   }
   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &dep->pBufferMemoryBarriers[i];
      const uint16_t link =
         hk_barrier_chain_link(from, b->srcStageMask, b->dstStageMask);
      *fetch |=
         link && hk_barrier_compute_fetch(b->dstStageMask, b->dstAccessMask);
      links |= link;
   }
   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &dep->pImageMemoryBarriers[i];
      links |= hk_barrier_chain_link(from, b->srcStageMask, b->dstStageMask);
   }

   return links;
}

/* Ends the render for a barrier inside a render pass instance. `reasons` is
 * what hk_classify_pass_barrier() returned. */
static void
hk_split_pass_at_barrier(struct hk_cmd_buffer *cmd, uint32_t reasons)
{
   if (hk_cmd_buffer_end_graphics(cmd)) {
      cmd->state.barrier_stats.splits++;
      u_foreach_bit(r, reasons)
         cmd->state.barrier_stats.reason[r]++;
      return;
   }

   /* A resumed instance that has not drawn yet has no render to end. The draws
    * that the barrier orders are in an earlier command buffer, and only the
    * submission can keep their render apart from this one. */
   if (cmd->render_pack.head && !cmd->render_pack.head_ended &&
       (cmd->state.gfx.render.flags & VK_RENDERING_RESUMING_BIT))
      cmd->render_pack.head_split = true;
}

/* Host availability, non-attachment alias visibility, and overlapping alias
 * transitions must observe or precede deferred clears in recorded order.
 * An in-pass barrier that exposes a deferred clear to non-attachment stages
 * commits its kept VDM stream in place before the active render pass so a
 * later pass cannot drop a clear this pass already observed. */
void
hk_barrier_deferred_clears(struct hk_cmd_buffer *cmd,
                           const VkDependencyInfo *info)
{
   hk_barrier_pending_z_store(cmd, info);
   if (!cmd->state.deferred_clear_count)
      return;

   bool flush[HK_MAX_DEFERRED_CLEARS] = {false};
   if (hk_deferred_clear_barrier_flush_mask(cmd, info, flush))
      hk_flush_deferred_clears_masked(cmd, __func__, flush, false);

   if (cmd->state.deferred_clear_count &&
       hk_deferred_clear_note_barrier(cmd, info) && cmd->sync.in_pass) {
      bool in_pass_flush[HK_MAX_DEFERRED_CLEARS] = {false};
      bool any = false;
      for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
         if (cmd->state.deferred_clear[i].non_att_visible) {
            in_pass_flush[i] = true;
            any = true;
         }
      }
      if (any)
         hk_flush_deferred_clears_masked(cmd, __func__, in_pass_flush, true);
   }
}

/* In-pass dependencies stay scoped to the API pass, even when its
 * physical render must end. Keep local attachment operations in tile
 * memory; descriptor/input-attachment reads still require a store because
 * the compiler lowers them to texture fetches. Software vertex work needs
 * a boundary only when the destination scope can name it.
 */
static void
hk_pipeline_barrier_in_pass(struct hk_cmd_buffer *cmd,
                            const VkDependencyInfo *info)
{
   bool used_local_read = false;
   const uint32_t reasons =
      hk_classify_pass_barrier(cmd, info, &used_local_read);
   if (reasons) {
      hk_split_pass_at_barrier(cmd, reasons);
   } else {
      if (cmd->current_cs.gfx)
         cmd->state.barrier_stats.kept++;
      if (used_local_read)
         cmd->state.gfx.render.kept_local_read_barrier = true;
   }
   /* Ending an empty render can replace its clear with a CDM job. Capture
    * the first scope only after that replacement has its physical stream. */
   hk_sync_pass_pipeline_barrier(cmd, info, hk_sync_image_class(cmd));
}

static void
hk_cmd_note_qcopy_barrier(struct hk_cmd_buffer *cmd,
                          const VkDependencyInfo *dep)
{
   if (!hk_cmd_buffer_device(cmd)->host_qcopy_enabled || cmd->driver_barrier)
      return;

   const VkPipelineStageFlags2 copy_src_stages =
      VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
      VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
   const VkPipelineStageFlags2 non_gpu_dst_stages =
      VK_PIPELINE_STAGE_2_NONE | VK_PIPELINE_STAGE_2_HOST_BIT;
   const VkAccessFlags2 copy_src_access =
      VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

   bool mem_bar = false;
   bool exec_bar = false;

   for (uint32_t i = 0; i < dep->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &dep->pMemoryBarriers[i];
      if (!(b->srcStageMask & copy_src_stages) ||
          !(b->dstStageMask & ~non_gpu_dst_stages))
         continue;
      exec_bar = true;
      /* Treat any transfer-write availability barrier into a GPU stage as a
       * memory barrier even when dstAccessMask == 0 so split availability +
       * visibility barrier chains (COPY/TRANSFER_WRITE -> GPU/0 followed by
       * GPU/0 -> GPU/SHADER_READ) are never missed. */
      if (b->srcAccessMask & copy_src_access) {
         mem_bar = true;
         break;
      }
   }

   for (uint32_t i = 0; !mem_bar && i < dep->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &dep->pBufferMemoryBarriers[i];
      if (!(b->srcStageMask & copy_src_stages) ||
          !(b->dstStageMask & ~non_gpu_dst_stages))
         continue;
      exec_bar = true;
      if (b->srcAccessMask & copy_src_access) {
         VK_FROM_HANDLE(hk_buffer, buf, b->buffer);
         if (!buf || buf->raw_addr_wrapper || buf->va != NULL ||
             buf->qcopy_dst_mem != NULL) {
            mem_bar = true;
            break;
         }
      }
   }

   for (uint32_t i = 0; !exec_bar && i < dep->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &dep->pImageMemoryBarriers[i];
      if ((b->srcStageMask & copy_src_stages) &&
          (b->dstStageMask & ~non_gpu_dst_stages)) {
         exec_bar = true;
         break;
      }
   }

   if (exec_bar)
      cmd->qcopy_xfer_exec_barrier_gen++;
   if (mem_bar)
      cmd->qcopy_xfer_mem_barrier_gen++;
}

/* Compute an exact per-image bloom filter for CDM dirty/clean tracking.
 * Returns true with a non-zero *bloom_out only for non-aliasing, non-sparse,
 * non-external, optimal images whose planes all have valid GPU VAs. Fails
 * closed (returns false, *bloom_out = UINT64_MAX) otherwise. */
static inline bool
hk_image_cdm_bloom(const struct hk_image *image, uint64_t *bloom_out)
{
   if (!image) {
      *bloom_out = UINT64_MAX;
      return false;
   }
   const struct vk_image *vk_img = &image->vk;
   const VkImageCreateFlags unsafe_flags =
      VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
      VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
      VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
   if ((vk_img->create_flags & unsafe_flags) || vk_img->external_handle_types ||
       vk_img->tiling != VK_IMAGE_TILING_OPTIMAL || image->swapchain_memory ||
       image->ax03 || image->alias_fd || image->plane_count == 0 ||
       image->plane_count > ARRAY_SIZE(image->planes) ||
       ((vk_img->create_flags & VK_IMAGE_CREATE_ALIAS_BIT) &&
        (!image->va_bind_tracked || image->disjoint ||
         (image->plane_count > 1 && !hk_split_depth_stencil(vk_img->format)))) ||
       __atomic_load_n(&image->has_va_alias, __ATOMIC_SEQ_CST) != 0) {
      *bloom_out = UINT64_MAX;
      return false;
   }
   uint64_t bloom = 0;
   for (uint8_t p = 0; p < image->plane_count; ++p) {
      if (!image->planes[p].addr) {
         *bloom_out = UINT64_MAX;
         return false;
      }
      bloom |= hk_sync_image_bloom(image->planes[p].addr);
   }
   if (!bloom) {
      *bloom_out = UINT64_MAX;
      return false;
   }
   *bloom_out = bloom;
   return true;
}

/* Whether @info consists solely of optimal-image barriers transitioning or
 * publishing attachment writes to read-only graphics shader stages (no
 * memory/buffer barriers, no UNDEFINED/PREINITIALIZED layouts, no attachment
 * or compute/transfer/indirect destinations, every image valid under
 * hk_image_cdm_bloom()). Used on FS2CS CDM streams to defer the strong PBE
 * cache flush into pending_img_flush_bloom until an overlapping FS2CS pass,
 * compute consumer, chaining barrier, or stream close runs. */
static bool
hk_dependency_is_fs2cs_opt_img_shader_read(const VkDependencyInfo *info,
                                           uint64_t *bloom_out)
{
   *bloom_out = 0;
   if (!info || info->memoryBarrierCount != 0 ||
       info->bufferMemoryBarrierCount != 0 ||
       info->imageMemoryBarrierCount == 0)
      return false;

   const VkPipelineStageFlags2 allowed_src_stages =
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
   const VkAccessFlags2 allowed_src_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT;
   const VkPipelineStageFlags2 allowed_dst_stages =
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
      VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
      VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
      VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT;
   const VkAccessFlags2 allowed_dst_access =
      VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT;

   uint64_t bloom = 0;
   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      if (b->pNext != NULL ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
          b->oldLayout == VK_IMAGE_LAYOUT_PREINITIALIZED ||
          b->oldLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT ||
          b->newLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
          b->newLayout == VK_IMAGE_LAYOUT_PREINITIALIZED ||
          b->newLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT ||
          b->srcStageMask == 0 || b->dstStageMask == 0 ||
          (b->srcStageMask & ~allowed_src_stages) != 0 ||
          (b->srcAccessMask & ~allowed_src_access) != 0 ||
          (b->dstStageMask & ~allowed_dst_stages) != 0 ||
          (b->dstAccessMask & ~allowed_dst_access) != 0)
         return false;

      VK_FROM_HANDLE(hk_image, img, b->image);
      uint64_t img_bloom = 0;
      if (!hk_image_cdm_bloom(img, &img_bloom))
         return false;
      bloom |= img_bloom;
   }
   if (!bloom)
      return false;
   *bloom_out = bloom;
   return true;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                       const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   if (hk_cmd_buffer_is_video(cmd))
      return;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   /* Everything below tells barriers apart by their scopes, and a stage it does
    * not know costs a full flush. */
   if (hk_dependency_reads_preprocess(pDependencyInfo)) {
      const VkDependencyInfo *dep = pDependencyInfo;
      STACK_ARRAY(VkMemoryBarrier2, memory, dep->memoryBarrierCount);
      STACK_ARRAY(VkBufferMemoryBarrier2, buffers,
                  dep->bufferMemoryBarrierCount);
      STACK_ARRAY(VkImageMemoryBarrier2, images, dep->imageMemoryBarrierCount);
      const bool lowered = memory && buffers && images;

      if (lowered) {
         VkDependencyInfo info;
         hk_dependency_lower_preprocess(dep, &info, memory, buffers, images);
         hk_CmdPipelineBarrier2(commandBuffer, &info);
      }

      STACK_ARRAY_FINISH(memory);
      STACK_ARRAY_FINISH(buffers);
      STACK_ARRAY_FINISH(images);
      /* Out of memory: the barrier as given flushes more than it has to. */
      if (lowered)
         return;
   }

   if (unlikely(cmd->state.fs2cs.end_held) &&
       hk_fs2cs_hold_barrier(cmd, pDependencyInfo))
      return;

   if (unlikely(cmd->as_build_pending.infos.size)) {
      if (!(cmd->state.render_stores & HK_RENDER_STORES_AVAILABLE) &&
          hk_as_build_pending_barrier_keeps(cmd, pDependencyInfo)) {
         hk_as_build_pending_note_kept_barrier(cmd, pDependencyInfo);
         hk_cmd_note_qcopy_barrier(cmd, pDependencyInfo);
         if (pDependencyInfo->bufferMemoryBarrierCount)
            hk_cmd_note_alias_fd_dep(cmd, pDependencyInfo);
         cmd->suspended_pass.valid = false;
         return;
      }
      hk_as_build_pending_drain(cmd);
   }

   if (cmd->sync.in_pass) {
      hk_fs2cs_flush_pending(cmd);
      if (unlikely(cmd->used_gfx && cmd->state.gfx.render.deferred_color_mask))
         hk_m5_materialize_deferred_colors(cmd, NULL);
   }

   /* Queued buffer copies stay open across a dependency between transfers
    * (hk_cmd_meta.c); any other dependency may name them. */
   if (unlikely(cmd->copy_pending.batch.count)) {
      if (hk_copy_pending_barrier_keeps(pDependencyInfo) &&
          !hk_g17p_storage_dep_needs_buf_alias_flush(cmd, pDependencyInfo))
         cmd->copy_pending.crossed_barrier = true;
      else
         hk_copy_pending_flush(cmd);
   }
   if (unlikely(cmd->tiled_upload_pending.count)) {
      if (!hk_tiled_upload_pending_barrier_keeps(cmd, pDependencyInfo))
         hk_tiled_upload_pending_flush(cmd);
   }
   if (unlikely(cmd->marker_pending.count))
      hk_marker_pending_barrier(cmd, pDependencyInfo);

   if (HK_PERF(dev, NOBARRIER))
      return;

   if (unlikely(pDependencyInfo->pNext)) {
      VkDependencyInfo lowered;
      VkBufferMemoryBarrier2 *b = NULL;
      VkResult lower_res =
         hk_lower_range_barriers(pDependencyInfo, &lowered, &b);
      if (unlikely(lower_res != VK_SUCCESS)) {
         vk_command_buffer_set_error(&cmd->vk, lower_res);
         return;
      }
      if (b) {
         hk_CmdPipelineBarrier2(commandBuffer, &lowered);
         free(b);
         return;
      }
   }

   if (unlikely(dev->frame_anatomy) && !cmd->driver_barrier) {
      const VkDependencyInfo *dep = pDependencyInfo;
      for (uint32_t i = 0; i < dep->memoryBarrierCount; ++i) {
         cmd->anatomy_bar.src |= dep->pMemoryBarriers[i].srcStageMask;
         cmd->anatomy_bar.dst |= dep->pMemoryBarriers[i].dstStageMask;
         cmd->anatomy_bar.src_access |= dep->pMemoryBarriers[i].srcAccessMask;
         cmd->anatomy_bar.dst_access |= dep->pMemoryBarriers[i].dstAccessMask;
      }
      for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; ++i) {
         cmd->anatomy_bar.src |= dep->pBufferMemoryBarriers[i].srcStageMask;
         cmd->anatomy_bar.dst |= dep->pBufferMemoryBarriers[i].dstStageMask;
         cmd->anatomy_bar.src_access |= dep->pBufferMemoryBarriers[i].srcAccessMask;
         cmd->anatomy_bar.dst_access |= dep->pBufferMemoryBarriers[i].dstAccessMask;
      }
      for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; ++i) {
         cmd->anatomy_bar.src |= dep->pImageMemoryBarriers[i].srcStageMask;
         cmd->anatomy_bar.dst |= dep->pImageMemoryBarriers[i].dstStageMask;
         cmd->anatomy_bar.src_access |= dep->pImageMemoryBarriers[i].srcAccessMask;
         cmd->anatomy_bar.dst_access |= dep->pImageMemoryBarriers[i].dstAccessMask;
      }
      cmd->anatomy_bar.mem += dep->memoryBarrierCount;
      cmd->anatomy_bar.buf += dep->bufferMemoryBarrierCount;
      cmd->anatomy_bar.img += dep->imageMemoryBarrierCount;
      cmd->anatomy_bar.count++;
      if (cmd->current_cs.cs)
         cmd->current_cs.cs->anatomy_bar_in++;
   }

   if (pDependencyInfo->memoryBarrierCount == 0 &&
       pDependencyInfo->bufferMemoryBarrierCount == 0 &&
       pDependencyInfo->imageMemoryBarrierCount == 0)
      return;

   hk_cmd_note_qcopy_barrier(cmd, pDependencyInfo);
   hk_cmd_note_alias_fd_dep(cmd, pDependencyInfo);

   /* For an event behind this one (hk_event_write()). */
   if (!cmd->state.host_dep)
      cmd->state.host_dep = hk_sync_host_flush_kinds(pDependencyInfo) != 0;

   if (hk_barrier_fences_vdm_reorder(pDependencyInfo))
      cmd->state.reorder_fence_epoch++;

   cmd->suspended_pass.valid = false;

   perf_debug(cmd, "Pipeline barrier");

   hk_render_stores_barrier(cmd, pDependencyInfo);

   if (unlikely(cmd->state.pending_msaa_resolve.cs)) {
      if (cmd->sync.in_pass) {
         cmd->state.pending_msaa_resolve.cs = NULL;
         cmd->state.pending_msaa_resolve.resolve_pass_active = false;
      } else if (hk_resolve_fold_barrier_orders_fs(pDependencyInfo)) {
         cmd->state.pending_msaa_resolve.fs_barrier_seen = true;
      }
   }
   if (unlikely(cmd->state.pending_dual_store.cs) && !cmd->sync.in_pass &&
       hk_resolve_fold_barrier_orders_fs(pDependencyInfo))
      cmd->state.pending_dual_store.fs_barrier_seen = true;

   /* M5 records its barriers with the native dependency tracker. */
   if (!agx_chip_agx3bc_path(dev->dev.chip)) {
      if (unlikely(cmd->pass_merge.valid))
         hk_m5_pass_merge_barrier(cmd, pDependencyInfo);
      if (hk_pass_merge_supported(dev->dev.chip) &&
          (cmd->render_pack.head_open || cmd->render_pack.tail_open ||
           cmd->pass_merge.valid))
         hk_render_pack_note_barrier(cmd, pDependencyInfo);

      hk_barrier_deferred_clears(cmd, pDependencyInfo);
      hk_cclear_note_barrier(cmd, pDependencyInfo);

      if (cmd->sync.in_pass) {
         hk_cdm_flush_deferred_att(cmd, cmd->current_cs.cs);
         hk_cdm_flush_deferred_gfx_vis(cmd, cmd->current_cs.cs);
         hk_pipeline_barrier_in_pass(cmd, pDependencyInfo);
         if (cmd->current_cs.cs) {
            cmd->current_cs.cs->app_dispatch_end = NULL;
            cmd->current_cs.cs->overlap_precomp_end = NULL;
            cmd->current_cs.cs->rt_batch_end = NULL;
            cmd->current_cs.cs->rt_batch_count = 0;
         }
         return;
      }

      /* Outside a render pass, keep an open compute stream alive across the
       * barrier on AGX2 (so the next pure compute SSBO launch can narrow the
       * previous launch's trailing barrier word in place) and on non-M5 HAL300
       * (G18G, where every native launch already ends in a flags=5 strong
       * flush and batches up to HK_AGX3D_BATCH_LAUNCHES). Sealed streams,
       * fullcdmbarrier, host-access barriers, and open graphics batches still
       * end the compute stream.
       *
       * On chips that need a memory-scoped host flush (G18G), keep an open,
       * clean unsealed compute stream alive until hk_sync_host_flush() can
       * upgrade its trailing barrier in place before ending the stream,
       * matching the M5/G17P path instead of forcing a standalone host-flush
       * command at submission end. */
      uint16_t src_kinds, dst_kinds;
      hk_sync_dependency_kinds(pDependencyInfo, hk_sync_image_class(cmd),
                               &src_kinds, &dst_kinds);
      if (cmd->current_cs.cs && cmd->current_cs.cs->pending_indirect.size)
         hk_flush_pending_indirect(cmd, cmd->current_cs.cs);
      if (cmd->current_cs.cs && cmd->current_cs.cs->imm_writes.size &&
          (src_kinds & HK_SYNC_XFER))
         hk_dispatch_imm_writes(cmd, cmd->current_cs.cs);
      const bool end_cs = hk_cdm_record_pipeline_barrier(cmd, pDependencyInfo);
      const bool host_flush = hk_cdm_host_flush_needed(dev);
      struct hk_cs *cs = cmd->current_cs.cs;
      const bool defer_end_cs =
         end_cs && host_flush && unlikely(cmd->state.host_dep) && cs &&
         cs->stats.cmds > 0 && !cs->g18_dispatch_sealed &&
         !cs->imm_writes.size && !cs->query_reset_pending &&
         !cs->robust_index_pending.count &&
         !cs->g17p_mesh_skip_pending.count &&
         !hk_cs_has_dgc_pending(cs) &&
         !cs->vdm_truncate_pending.count &&
         hk_sync_dependency_has_host_access(pDependencyInfo);
      if (end_cs && !defer_end_cs)
         hk_cmd_buffer_end_compute(cmd);

      hk_cmd_buffer_end_graphics(cmd);
      /* G18G and AGX2 on drm/aurora (hk_sync_image_class() == true) record the
       * full per-barrier dependency graph like the native AGX3 chips below. On
       * legacy serialized drm/asahi AGX2 queues, the submit wire header
       * preserves full prefix ordering on both engines; record the barrier's
       * exact stage classes so queue->sync.stage_overlap can keep fragment-only
       * dependencies out of the tiling prefix. Any other chip here keeps the
       * conservative HK_SYNC_ALL barrier. */
      uint16_t init_dst;
      hk_g17p_storage_cmd_note_barrier(cmd, pDependencyInfo);
      const bool init =
         brl_discard_init_prepare(cmd, pDependencyInfo, 0, &init_dst);
      if (hk_sync_image_class(cmd)) {
         hk_sync_pipeline_barrier_info(cmd, pDependencyInfo,
                                       hk_sync_image_class(cmd));
      } else if (agx_chip_command_stream_generation(dev->dev.chip) ==
                 AGX_CS_GENERATION_AGX2) {
         hk_sync_dependency_barrier(cmd, pDependencyInfo,
                                    hk_sync_image_class(cmd));
      } else {
         hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_ALL);
      }
      if (init) {
         if (agx_chip_is_agx3d(dev->dev.chip) && cmd->current_cs.cs) {
            struct hk_cs *open_cs = cmd->current_cs.cs;
            hk_cdm_flush_deferred_att(cmd, open_cs);
            hk_cdm_flush_deferred_gfx_vis(cmd, open_cs);
            open_cs->app_dispatch_end = NULL;
            open_cs->overlap_precomp_end = NULL;
            if (open_cs->pending_xfer_visibility_flush &&
                open_cs->current == open_cs->strong_flush_end) {
               const bool alias_scope = hk_cmd_alias_scope(cmd);
               const bool opt_img_writes =
                  hk_cs_has_opt_img_alias_writes(cmd, open_cs);
               const bool flush_mem =
                  alias_scope || open_cs->has_unflushed_sparse_xfer_dst ||
                  (hk_cdm_opt_img_alias_active(dev) && opt_img_writes);
               hk_cdm_ensure_flush_space(cmd, open_cs);
               hk_cdm_visibility_flush(dev, open_cs, flush_mem);
               if (!flush_mem && open_cs->current != open_cs->memory_flush_end)
                  hk_cdm_note_alias_site_flags(
                     cmd, open_cs, opt_img_writes ? HK_ALIAS_SITE_OPT_IMG : 0);
            }
            open_cs->pending_xfer_visibility_flush = false;
            open_cs->pending_xfer_chain = false;
            open_cs->pending_xfer_reaches = 0;
         }
         brl_discard_init_record(cmd, pDependencyInfo, init_dst);
      }
      if (unlikely(cmd->state.host_dep) && host_flush) {
         struct hk_cs *flush = hk_sync_host_flush(cmd, pDependencyInfo);
         if (flush) {
            hk_cdm_ensure_flush_space(cmd, flush);
            hk_cdm_visibility_flush(dev, flush, true);
         }
         if (defer_end_cs)
            hk_cmd_buffer_end_compute(cmd);
      }
      if (unlikely(cmd->pass_merge.valid))
         cmd->pass_merge.sync_epoch = cmd->sync.epoch;
      if (hk_pass_merge_supported(dev->dev.chip))
         hk_render_pack_barrier_done(cmd);
      hk_undef_contents_note_barrier(cmd, pDependencyInfo);
      return;
   }

   /* M5: a render pass instance that ended may still be continued by the
    * next one if this dependency is framebuffer-local. */
   if (unlikely(cmd->pass_merge.valid))
      hk_m5_pass_merge_barrier(cmd, pDependencyInfo);
   /* Likewise across command buffers, at submission (hk_render_pack.h): a
    * barrier before the first instance or after the last. */
   if (cmd->render_pack.head_open || cmd->render_pack.tail_open ||
       cmd->pass_merge.valid)
      hk_render_pack_note_barrier(cmd, pDependencyInfo);

   hk_barrier_deferred_clears(cmd, pDependencyInfo);
   hk_cclear_note_barrier(cmd, pDependencyInfo);

   if (cmd->sync.in_pass) {
      hk_cdm_flush_deferred_att(cmd, cmd->current_cs.cs);
      hk_cdm_flush_deferred_gfx_vis(cmd, cmd->current_cs.cs);
      hk_pipeline_barrier_in_pass(cmd, pDependencyInfo);
      if (cmd->current_cs.cs) {
         cmd->current_cs.cs->rt_batch_end = NULL;
         cmd->current_cs.cs->rt_batch_count = 0;
      }
      return;
   }

   /* Metadata initialization of discarded compressed storage images and
    * ZERO_INITIALIZED_EXT compressed images: its first scope is taken before
    * this dependency is recorded. */
   hk_g17p_storage_cmd_note_barrier(cmd, pDependencyInfo);
   uint16_t init_dst;
   const bool init =
      brl_discard_init_prepare(cmd, pDependencyInfo, 0, &init_dst);

   uint16_t src_kinds, dst_kinds;
   hk_sync_dependency_kinds(pDependencyInfo, hk_sync_image_class(cmd),
                            &src_kinds, &dst_kinds);

   /* Compute work that stays in the open compute stream is ordered by the
    * stream itself; what it needs at a barrier is visibility. Every native
    * launch ends in a weak ordering barrier record, and the strong cache
    * flush is that same record with Apple's flags, upgraded in place. While
    * memory can be reached through two addresses, the flush needs memory
    * scope (hk_cdm_alias_scope()); where a later host import could add one,
    * the record is a patch site. */
   struct hk_cs *cs = cmd->current_cs.cs;
   if (cs && unlikely(cs->pending_indirect.size))
      hk_flush_pending_indirect(cmd, cs);
   if (cs && cs->imm_writes.size && (src_kinds & HK_SYNC_XFER)) {
      hk_dispatch_imm_writes(cmd, cs);
      cs = cmd->current_cs.cs;
   }
   const bool defer_att =
      !init && hk_cdm_defer_att_barrier(cmd, cs, pDependencyInfo);
   if (!defer_att)
      hk_cdm_flush_deferred_att(cmd, cs);
   const bool alias_scope = hk_cmd_alias_scope(cmd);
   /* A chain such as COPY -> FRAGMENT then FRAGMENT -> COMPUTE starts at this
    * stream even though its last barrier names only graphics stages. Shaders
    * that use only buffers may skip a flush the stream still owes, but the
    * fetch of their descriptors may not. */
   const bool chains_fetch =
      hk_sync_dependency_chains_cdm_fetch(cs, pDependencyInfo);
   bool chains_cdm_host = false;
   const bool chains_cdm =
      hk_sync_dependency_chains_cdm(cs, pDependencyInfo, &chains_cdm_host);
   const bool gfx_open = cmd->current_cs.gfx ||
                         cmd->current_cs.pre_gfx ||
                         cmd->current_cs.post_gfx;
   const bool fs2cs_stream = hk_cs_has_unflushed_fs2cs(dev, cs);
   const bool multi_die_scoped = agx_cdm_ordering_memory_scope(&dev->dev);
   const uint64_t dirty_img_bloom =
      cmd->state.cs.cdm_stream_has_images
         ? (cmd->state.cs.cdm_dirty_img_bloom
               ? cmd->state.cs.cdm_dirty_img_bloom
               : UINT64_MAX)
         : 0;
   uint64_t bar_imgs_bloom = 0;
   bool all_vis_imgs_clean = true;
   bool all_undef_imgs_safe_clean = true;
   bool all_layout_imgs_clean = true;
   for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b =
         &pDependencyInfo->pImageMemoryBarriers[i];
      VK_FROM_HANDLE(hk_image, img, b->image);
      uint64_t img_bloom = UINT64_MAX;
      const bool img_safe = hk_image_cdm_bloom(img, &img_bloom);
      bar_imgs_bloom |= img_bloom;
      if (b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
         if (!img_safe || (img_bloom & dirty_img_bloom) != 0)
            all_undef_imgs_safe_clean = false;
      } else {
         if (b->oldLayout != b->newLayout &&
             (!img_safe || (img_bloom & dirty_img_bloom) != 0))
            all_layout_imgs_clean = false;
         if (b->srcAccessMask == 0 && b->dstAccessMask != 0 &&
             (!img_safe || (img_bloom & dirty_img_bloom) != 0))
            all_vis_imgs_clean = false;
      }
   }
   const bool exec_only =
      !(!gfx_open && !fs2cs_stream
           ? hk_dependency_needs_cdm_cache_flush(cmd, pDependencyInfo)
           : hk_dependency_needs_cache_flush(cmd, pDependencyInfo));
   /* Nor does a dependency that only reads in its first scope have anything
    * to flush for: it makes zero writes available to any cache or die. Work
    * that is queued or deferred may write what the queue itself knows of, so
    * leave those to the branches below. */
   const bool reads_only =
      cs && !exec_only && !init && !chains_fetch && !chains_cdm &&
      !cs->unflushed_avail && !cs->has_unflushed_xfer_write &&
      !cs->has_unflushed_sparse_xfer_dst &&
      !cs->pending_xfer_visibility_flush && !cs->imm_writes.size &&
      !cmd->copy_pending.batch.count && !cmd->tiled_upload_pending.count &&
      !cmd->state.as_build_recording &&
      hk_dependency_reads_only(cmd, pDependencyInfo, gfx_open || fs2cs_stream);
   const bool no_cache_flush =
      !HK_PERF(dev, FULLCDMBARRIER) &&
      (agx_chip_is_agx3_single_die(dev->dev.chip) || multi_die_scoped) &&
      !init && !chains_fetch && !chains_cdm &&
      (!multi_die_scoped ||
       (cs && !cs->unflushed_avail && !cs->has_unflushed_sparse_xfer_dst &&
        all_undef_imgs_safe_clean)) &&
      (exec_only || reads_only);
   /* The last link of a dependency chain from the transfers that wait for the
    * deferred flush to a later transfer, such as TRANSFER -> FRAGMENT then
    * FRAGMENT -> TRANSFER with no draw between them. An earlier link made the
    * writes available, so this one need not name them: taken alone it is
    * execution-only, or starts at no work of this stream. It has to start
    * from a stage that an earlier link reached. TRANSFER -> COMPUTE then
    * VERTEX_INPUT -> TRANSFER form no chain, and neither do TRANSFER ->
    * FRAGMENT then TRANSFER -> TRANSFER with no source access. */
   bool chain_fetch = false;
   const uint16_t chain_links =
      cs && cs->pending_xfer_visibility_flush
         ? hk_dependency_chain_links(pDependencyInfo, cs->pending_xfer_reaches,
                                     &chain_fetch)
         : 0;
   const bool xfer_chain =
      (chain_links & HK_SYNC_XFER) &&
      ((exec_only && !hk_sync_dependency_has_host_access(pDependencyInfo)) ||
       !(src_kinds &
         (HK_SYNC_COMPUTE | HK_SYNC_XFER | (fs2cs_stream ? HK_SYNC_GFX : 0))));
   const bool disjoint_fs2cs_att_only =
      fs2cs_stream && !no_cache_flush &&
      !(cs->sync.kind & (HK_SYNC_COMPUTE | HK_SYNC_XFER)) &&
      !alias_scope && !HK_PERF(dev, FULLCDMBARRIER) && !init && !gfx_open &&
      !hk_sync_dependency_has_host_access(pDependencyInfo) &&
      hk_sync_dependency_is_disjoint_att_only(cmd, pDependencyInfo,
                                              cs->fs2cs_dirty_att_bloom);
   const bool xfer_forgets_to_gfx =
      (src_kinds & HK_SYNC_XFER) &&
      (dst_kinds & (HK_SYNC_GFX | HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG |
                    HK_SYNC_GFX_VTX_MEM | HK_SYNC_GFX_VTX_VB |
                    HK_SYNC_GFX_VTX_UBO)) &&
      cs &&
      (cs->has_unflushed_xfer_write || !cs->xfer_writes_flushed ||
       alias_scope) &&
      hk_sync_xfer_pending_in_cs(&cmd->sync, cs);
   const bool cs_xfer_is_buf_only =
      cs && cs->has_unflushed_xfer_buffer_only &&
      !cs->has_unflushed_xfer_image_write &&
      !cs->has_unflushed_tiled_upload;
   const bool xfer_active_in_cs =
      (cs && (cs->has_unflushed_xfer_write ||
              cs->pending_xfer_visibility_flush || cs->imm_writes.size)) ||
      cmd->copy_pending.batch.count || cmd->tiled_upload_pending.count ||
      xfer_forgets_to_gfx;
   const bool no_linear_image_alias = hk_cmd_no_linear_image_alias(dev);
   const bool xfer_image_active_in_cs =
      (cs && ((cs->has_unflushed_xfer_write &&
               !cs->has_unflushed_xfer_buffer_only) ||
              cs->has_unflushed_xfer_image_write ||
              cs->has_unflushed_tiled_upload ||
              (cs->pending_xfer_visibility_flush && !cs_xfer_is_buf_only) ||
              cs->imm_writes.size)) ||
      cmd->copy_pending.batch.count || cmd->tiled_upload_pending.count ||
      xfer_forgets_to_gfx;
   const bool coherent_xfer_images_ok =
      !cmd->state.cs.cdm_stream_has_images ||
      (cmd->state.cs.cdm_stream_optimal_images_only &&
       cs && !cs->has_unflushed_xfer_image_write &&
       !cs->has_unflushed_tiled_upload && !alias_scope &&
       no_linear_image_alias);
   const bool coherent_buf_xfer_open =
      cs &&
      (cs->pending_xfer_requires_global_store ||
       (cs->has_unflushed_xfer_buffer_only &&
        !cs->pending_xfer_visibility_flush)) &&
      coherent_xfer_images_ok;
   const bool xfer_blocks_weak =
      (cs && cs->has_unflushed_sparse_xfer_dst) ||
      (cs && cs->has_unflushed_xfer_write &&
       !(coherent_buf_xfer_open && !(src_kinds & HK_SYNC_XFER))) ||
      xfer_forgets_to_gfx;
   bool buffer_only_with_images = false;
   if (cmd->state.cs.cdm_stream_has_images &&
       pDependencyInfo->memoryBarrierCount == 0 &&
       pDependencyInfo->bufferMemoryBarrierCount > 0 &&
       no_linear_image_alias) {
      /* cdm_stream_has_images covers all PBE writes: optimal image writes, but
       * also storage texel buffer writes.
       *
       * Optimal image writes in this open CDM stream cannot legally alias a
       * VkBuffer without an UNDEFINED layout transition. A pure
       * VkBufferMemoryBarrier2 (plus any batched image barriers carrying no
       * availability or visibility work) therefore does not publish them.
       *
       * Texel buffer writes do write a VkBuffer, and this barrier does publish
       * them. The weak record is enough because later launches of the stream
       * see PBE writes at the same address without a cache flush. That is
       * measured, not derived: brl-vulkan-texel-store-barrier found no stale
       * read on G16G and G17C. It has not run on G15, G17P, G17G or G17S. If it
       * fails on a chip, that chip must flush here after texel buffer writes.
       *
       * Keep cdm_stream_has_images set so any later
       * VkImageMemoryBarrier2, VkMemoryBarrier2, or stream close flushes them,
       * and mark linear_img_deferred_ro_tex so late linear-image/buffer alias
       * creation patches this weak barrier site to strong. */
      const VkAccessFlags2 image_read_only_access =
         VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
         VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT |
         VK_ACCESS_2_INDEX_READ_BIT |
         VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
         VK_ACCESS_2_UNIFORM_READ_BIT |
         VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |
         VK_ACCESS_2_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR |
         VK_ACCESS_2_FRAGMENT_DENSITY_MAP_READ_BIT_EXT |
         VK_ACCESS_2_SHADER_READ_BIT |
         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
         VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
         VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
         VK_ACCESS_2_COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT |
         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
         VK_ACCESS_2_TRANSFER_READ_BIT |
         VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
      const bool allow_non_cdm_img = !init && !gfx_open && !fs2cs_stream;
      const VkPipelineStageFlags2 non_cdm_forbidden_src =
         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
         VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
         VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
         VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR |
         VK_PIPELINE_STAGE_2_MICROMAP_BUILD_BIT_EXT |
         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
         VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
      const VkPipelineStageFlags2 att_src_stages =
         VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
         VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
      const VkPipelineStageFlags2 xfer_src_stages =
         VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
         VK_PIPELINE_STAGE_2_COPY_BIT |
         VK_PIPELINE_STAGE_2_BLIT_BIT |
         VK_PIPELINE_STAGE_2_RESOLVE_BIT |
         VK_PIPELINE_STAGE_2_CLEAR_BIT;
      const VkPipelineStageFlags2 non_cdm_mem_write_stages =
         (allow_non_cdm_img ? att_src_stages : 0) |
         (!xfer_active_in_cs ? xfer_src_stages : 0);
      const VkPipelineStageFlags2 non_cdm_mem_write_allowed =
         non_cdm_mem_write_stages | VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
         VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
         VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
         VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT;
      const VkAccessFlags2 non_cdm_write_access =
         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
         (!xfer_active_in_cs ? VK_ACCESS_2_TRANSFER_WRITE_BIT : 0);
      bool images_have_no_cdm_work = true;
      for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; ++i) {
         const VkImageMemoryBarrier2 *b =
            &pDependencyInfo->pImageMemoryBarriers[i];
         if ((b->srcAccessMask & ~image_read_only_access) == 0 &&
             b->dstAccessMask == 0)
            continue;
         const bool non_cdm_only_mem_write =
            non_cdm_mem_write_stages != 0 &&
            (b->srcStageMask & non_cdm_mem_write_stages) != 0 &&
            (b->srcStageMask & ~non_cdm_mem_write_allowed) == 0;
         const VkAccessFlags2 allowed_non_cdm_src =
            image_read_only_access | non_cdm_write_access |
            (non_cdm_only_mem_write ? VK_ACCESS_2_MEMORY_WRITE_BIT : 0);
         const bool non_cdm_img =
            allow_non_cdm_img &&
            b->oldLayout != VK_IMAGE_LAYOUT_UNDEFINED &&
            b->oldLayout != VK_IMAGE_LAYOUT_PREINITIALIZED &&
            b->oldLayout != VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT &&
            b->newLayout != VK_IMAGE_LAYOUT_UNDEFINED &&
            (b->srcStageMask & non_cdm_forbidden_src) == 0 &&
            !(b->srcAccessMask == 0 && b->dstAccessMask != 0) &&
            (b->srcAccessMask & ~allowed_non_cdm_src) == 0;
         if (!non_cdm_img) {
            images_have_no_cdm_work = false;
            break;
         }
      }
      buffer_only_with_images = images_have_no_cdm_work;
   }
   /* When every PBE write in this open stream wrote non-texel-buffer images
    * (cdm_stream_optimal_images_only) and no linear image aliases a VkBuffer,
    * subsequent pure-SSBO compute dispatches cannot observe those image writes.
    * Keep the weak ordering record and defer the PBE flush via
    * pending_image_write_flush until the next image-accessing dispatch or
    * stream close; post-record linear-image alias creation patches the site. */
   const bool defer_optimal_image_writes =
      cmd->state.cs.cdm_stream_has_images &&
      cmd->state.cs.cdm_stream_optimal_images_only &&
      !buffer_only_with_images && !init && no_linear_image_alias;
   const bool allow_non_compute_image_layout =
      (!cmd->state.cs.cdm_stream_has_images || buffer_only_with_images) &&
      !init && no_linear_image_alias;
   const bool allow_clean_vis_image_layout =
      all_vis_imgs_clean && !init && !gfx_open && !fs2cs_stream &&
      (!cs || !cs->unflushed_avail) && !xfer_image_active_in_cs &&
      no_linear_image_alias;
   const bool allow_clean_undef_images =
      all_undef_imgs_safe_clean && !init && !gfx_open && !fs2cs_stream &&
      (!cs || !cs->unflushed_avail) && !xfer_image_active_in_cs &&
      no_linear_image_alias;
   const bool allow_clean_non_undef_layout =
      all_layout_imgs_clean && !init && !gfx_open && !fs2cs_stream &&
      (!cs || !cs->unflushed_avail) && !xfer_image_active_in_cs &&
      no_linear_image_alias;
   const bool pure_buf_dep =
      pDependencyInfo->memoryBarrierCount == 0 &&
      pDependencyInfo->bufferMemoryBarrierCount > 0;
   const uint32_t ssbo_barrier_flags =
      HK_CDM_SSBO_BARRIER_ALLOW_ALL_COMMANDS |
      (!init ? HK_CDM_SSBO_BARRIER_ALLOW_NOOP_IMAGES : 0) |
      (!init && !gfx_open && !fs2cs_stream
          ? HK_CDM_SSBO_BARRIER_ALLOW_ATT_WRITE_IMAGES
          : 0) |
      (!init && !gfx_open && !fs2cs_stream && !xfer_active_in_cs
          ? HK_CDM_SSBO_BARRIER_ALLOW_XFER_WRITE
          : 0) |
      ((!cmd->state.cs.cdm_stream_has_images ||
        (buffer_only_with_images &&
         cmd->state.cs.cdm_stream_optimal_images_only) ||
        defer_optimal_image_writes)
          ? HK_CDM_SSBO_BARRIER_ALLOW_MEMORY_READ
          : 0) |
      (defer_optimal_image_writes ? HK_CDM_SSBO_BARRIER_ALLOW_IMAGE_LAYOUT : 0) |
      (allow_non_compute_image_layout
          ? HK_CDM_SSBO_BARRIER_ALLOW_NON_COMPUTE_IMAGE_LAYOUT
          : 0) |
      (allow_clean_vis_image_layout
          ? HK_CDM_SSBO_BARRIER_ALLOW_CLEAN_VIS_IMAGE_LAYOUT
          : 0) |
      (allow_clean_undef_images
          ? HK_CDM_SSBO_BARRIER_ALLOW_CLEAN_UNDEF_IMAGES
          : 0) |
      ((!cmd->state.cs.cdm_stream_has_images || buffer_only_with_images ||
        defer_optimal_image_writes) &&
       !init && !gfx_open
          ? HK_CDM_SSBO_BARRIER_ALLOW_XFER_DST
          : 0) |
      (agx_chip_cdm_indirect_arg_weak(dev->dev.chip)
          ? HK_CDM_SSBO_BARRIER_ALLOW_DRAW_INDIRECT_DST
          : 0);
   const bool pure_ssbo_weak =
      agx_chip_cdm_pure_ssbo_weak(dev->dev.chip) &&
      !alias_scope && !HK_PERF(dev, FULLCDMBARRIER) && !gfx_open &&
      !chains_cdm &&
      (!cmd->state.cs.cdm_stream_has_images || buffer_only_with_images ||
       defer_optimal_image_writes) &&
      !cmd->copy_pending.batch.count &&
      !cmd->tiled_upload_pending.count &&
      (!cs || !cs->imm_writes.size) &&
      !xfer_blocks_weak &&
      hk_dependency_is_compute_stream_ssbo_ex(pDependencyInfo,
                                              ssbo_barrier_flags);
   const bool weak_only =
      no_cache_flush || pure_ssbo_weak || disjoint_fs2cs_att_only;
   const uint16_t weak_buf_extra_dst =
      (!cmd->state.cs.cdm_stream_has_images || buffer_only_with_images ||
       defer_optimal_image_writes
          ? HK_SYNC_XFER
          : 0) |
      (pure_buf_dep && agx_chip_cdm_indirect_arg_weak(dev->dev.chip)
          ? HK_SYNC_GFX_INDIRECT
          : 0);
   const bool weak_scope_ok =
      disjoint_fs2cs_att_only
         ? true
      : no_cache_flush
         ? ((src_kinds & (HK_SYNC_COMPUTE | HK_SYNC_XFER |
                          (fs2cs_stream ? HK_SYNC_GFX : 0))) &&
            dst_kinds && !xfer_forgets_to_gfx)
         : ((src_kinds & HK_SYNC_COMPUTE) &&
            (dst_kinds & (HK_SYNC_COMPUTE | weak_buf_extra_dst)));
   const bool weak_alias_ok = !alias_scope || no_cache_flush;
   /* Copies and fills that reach their memory through its only address see
    * each other's writes without memory scope, whatever else is mapped at a
    * second one. That holds for a dependency whose scopes are all transfers
    * and a stream in which nothing else awaits a memory-scoped flush. */
   const bool one_address_xfer =
      cs && cs->one_address_cmds == cs->stats.cmds &&
      hk_copy_pending_barrier_keeps(pDependencyInfo);
   const bool opt_img_alias = hk_cdm_opt_img_alias_active(dev);
   const bool stream_opt_img_writes = hk_cs_has_opt_img_alias_writes(cmd, cs);
   bool barrier_may_cover_sparse_img =
      chains_cdm || chains_fetch || pDependencyInfo->memoryBarrierCount > 0 ||
      (cs &&
       ((cs->pending_image_write_flush &&
         (cs->pending_img_flush_bloom == 0 ||
          cs->pending_img_flush_bloom == UINT64_MAX)) ||
        cs->pending_xfer_visibility_flush || cs->pending_att_flush ||
        cs->pending_gfx_visibility_flush));
   if (!barrier_may_cover_sparse_img) {
      for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; ++i) {
         VK_FROM_HANDLE(hk_image, img,
                        pDependencyInfo->pImageMemoryBarriers[i].image);
         if (!img ||
             (img->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT)) {
            barrier_may_cover_sparse_img = true;
            break;
         }
      }
   }
   const bool stream_opt_img_covers =
      stream_opt_img_writes && barrier_may_cover_sparse_img;
   const bool stream_opt_img_alias = opt_img_alias && stream_opt_img_covers;
   const bool allow_coherent_xfer_clean_imgs =
      cs_xfer_is_buf_only && !cs->unflushed_avail && no_linear_image_alias &&
      all_layout_imgs_clean && all_vis_imgs_clean && all_undef_imgs_safe_clean;
   const bool allow_coherent_xfer_vis_only =
      cs_xfer_is_buf_only && !cs->unflushed_avail && !chains_cdm &&
      !chains_fetch &&
      (pDependencyInfo->imageMemoryBarrierCount == 0 ||
       allow_coherent_xfer_clean_imgs);
   const uint32_t opt_img_site_flag =
      stream_opt_img_covers ? HK_ALIAS_SITE_OPT_IMG : 0;
   bool keeps_record = false;
   bool deferred_gfx_vis = false;
   bool coherent_xfer_deferred = false;
   uint64_t fs2cs_bar_bloom = 0;
   if (cs) {
      cs->rt_batch_end = NULL;
      cs->rt_batch_count = 0;
   }
   if (defer_att) {
      /* No record and no change to what the next launch may overlap: the next
       * pass, launch or dependency decides (hk_cdm_defer_att_barrier()). */
      if (hk_cdm_visibility_flush_needed(dev, cs, false))
         cs->pending_att_flush = true;
      else
         hk_cdm_note_alias_site_flags(cmd, cs, opt_img_site_flag);
   } else if (xfer_chain) {
      /* The deferred first link left the uploads before it free to overlap
       * the next one, which this link orders after them. Order the chain like
       * the transfer-to-transfer dependency it adds up to: coherent global
       * stores keep the weak ordering record, and anything else takes the
       * strong flush the first link still owes. Where memory may have a
       * second address, only transfers that use no other address keep the
       * record, as for a single such dependency below. */
      cs->app_dispatch_end = NULL;
      cs->overlap_precomp_end = NULL;
      const bool xfer_alias = alias_scope || stream_opt_img_alias ||
                              cs->has_unflushed_sparse_xfer_dst;
      if (coherent_xfer_images_ok && !cs->has_unflushed_sparse_xfer_dst &&
          agx_chip_cdm_pure_ssbo_weak(dev->dev.chip) &&
          (!xfer_alias || one_address_xfer) && !init &&
          cs->current == cs->weak_barrier_end) {
         /* Dispatches that only load from storage buffers may go on skipping
          * the flush if they already could, unless this link also makes the
          * writes visible to other reads. */
         if (!cs->pending_xfer_requires_global_store || !exec_only)
            cs->pending_xfer_chain = true;
         cs->pending_xfer_requires_global_store = true;
         cs->pending_xfer_one_address |= xfer_alias;
         if (cmd->state.cs.cdm_stream_has_images) {
            cs->pending_image_write_flush = true;
            cs->pending_img_flush_bloom |= dirty_img_bloom;
            if (dev->host_alias.dynamic)
               cmd->linear_img_deferred_ro_tex = true;
         }
         if (!xfer_alias)
            hk_cdm_note_alias_site_flags(cmd, cs, opt_img_site_flag);
      } else {
         if (hk_cdm_visibility_flush_needed(dev, cs, xfer_alias)) {
            hk_cdm_ensure_flush_space(cmd, cs);
            hk_cdm_visibility_flush(dev, cs, xfer_alias);
         }
         if (!xfer_alias)
            hk_cdm_note_alias_site_flags(cmd, cs, opt_img_site_flag);
      }
   } else if (cs &&
       (!fs2cs_stream || no_cache_flush || disjoint_fs2cs_att_only ||
        (pure_ssbo_weak && !(src_kinds & HK_SYNC_GFX) &&
         cmd->state.cs.cdm_stream_has_images &&
         cmd->state.cs.cdm_stream_optimal_images_only &&
         no_linear_image_alias && !cs->unflushed_avail)) &&
       weak_only && weak_alias_ok && weak_scope_ok &&
       !hk_sync_dependency_has_host_access(pDependencyInfo) &&
       (cs->current == cs->weak_barrier_end ||
        cs->current == cs->link_weak_end ||
        !hk_cdm_visibility_flush_needed(dev, cs,
                                        no_cache_flush ? false : alias_scope))) {
      /* Keep the preceding launch's weak ordering record in place (do not let
       * the next application dispatch elide it; that of a single-kick trace is
       * in its launch slot, link_weak_end) and skip the flags-5 cache flush
       * when the barrier is execution-only/WAR, only reads in its first scope
       * (hk_dependency_reads_only()), or is a pure compute-stream SSBO
       * barrier (agx_chip_cdm_pure_ssbo_weak() chips, no prior image
       * accesses or buffer-only barrier with no live linear shader images, and
       * no VA aliasing). The first two make no writes available even under VA
       * aliasing, so they need neither memory scope now nor a later alias
       * patch site. */
      keeps_record = true;
      if (unlikely(dev->frame_anatomy) && reads_only)
         cs->anatomy_bar_reads_only++;
      cs->app_dispatch_end = NULL;
      cs->overlap_precomp_end = NULL;
      if (pure_ssbo_weak && !no_cache_flush) {
         if (cs->current == cs->weak_barrier_end ||
             cs->current == cs->link_weak_end) {
            cs->pending_ssbo_barrier_end = cs->current;
            cs->pending_ssbo_image_flush = true;
            if (defer_optimal_image_writes) {
               const bool has_mem_bar = pDependencyInfo->memoryBarrierCount > 0;
               const uint64_t flush_bloom =
                  cs->unflushed_avail
                     ? UINT64_MAX
                     : (has_mem_bar ? dirty_img_bloom
                                    : (dirty_img_bloom & bar_imgs_bloom));
               if (flush_bloom != 0) {
                  cs->pending_image_write_flush = true;
                  cs->pending_img_flush_bloom |= flush_bloom;
               }
            }
            if (hk_dependency_covers_indirect_read(pDependencyInfo))
               cs->pending_indirect_arg_flush = true;
            if (hk_dependency_covers_compute_memory_read(pDependencyInfo))
               cs->pending_memory_read_flush = true;
         }
         /* If optimal-image sparse aliasing is active and an earlier sparse
          * optimal image write is still pending a memory-scoped flush
          * (including behind an intervening plain strong flush from a
          * non-sparse image barrier) and this barrier covers it, keep
          * pending_image_write_flush armed so pure-SSBO dispatches stay weak
          * while any image reader or stream close emits FLUSH_MEMORY. */
         if (stream_opt_img_alias) {
            cs->pending_image_write_flush = true;
            cs->pending_img_flush_bloom = UINT64_MAX;
         }
      }
      if (pure_ssbo_weak &&
          (buffer_only_with_images || defer_optimal_image_writes ||
           (cs && cs->has_unflushed_xfer_write) ||
           ((allow_non_compute_image_layout || allow_clean_vis_image_layout ||
             allow_clean_undef_images) &&
            pDependencyInfo->imageMemoryBarrierCount > 0)) &&
          !no_cache_flush && dev->host_alias.dynamic)
         cmd->linear_img_deferred_ro_tex = true;
      if (!no_cache_flush) {
         /* When pure_ssbo_weak deferred sparse optimal-image writes onto
          * pending_image_write_flush, the materialized flush (not this weak
          * barrier) carries HK_ALIAS_SITE_OPT_IMG. Otherwise (for example,
          * a covering barrier after a non-sparse image barrier while
          * opt_img_alias_live == 0), tag this barrier so late promotion still
          * upgrades it to FLUSH_MEMORY. */
         hk_cdm_note_alias_site_flags(
            cmd, cs,
            (pure_ssbo_weak && cs->pending_image_write_flush)
               ? 0
               : opt_img_site_flag);
      }
   } else if (cs && cs->has_unflushed_xfer_write &&
              !HK_PERF(dev, FULLCDMBARRIER) && hk_cdm_flush_recorded(dev) &&
              !init && !gfx_open && !cmd->state.as_build_recording &&
              !cs->as_build && !cmd->copy_pending.batch.count &&
              !cs->imm_writes.size &&
              !hk_sync_dependency_has_host_access(pDependencyInfo) &&
              (cs->current == cs->weak_barrier_end ||
               cs->current == cs->link_weak_end ||
               cs->current == cs->strong_flush_end) &&
              !((pDependencyInfo->imageMemoryBarrierCount == 0 ||
                 allow_coherent_xfer_clean_imgs) &&
                !fs2cs_stream && coherent_xfer_images_ok &&
                agx_chip_cdm_pure_ssbo_weak(dev->dev.chip) && !alias_scope &&
                !stream_opt_img_alias && !cs->has_unflushed_sparse_xfer_dst &&
                hk_dependency_is_coherent_xfer_barrier_ex(
                   pDependencyInfo,
                   HK_COHERENT_XFER_ALLOW_ATT_WRITE |
                      HK_COHERENT_XFER_ALLOW_XFER_STAGE_SRC |
                      (cs->has_unflushed_xfer_buffer_only &&
                       !cs->has_unflushed_tiled_upload
                          ? HK_COHERENT_XFER_ALLOW_MEMORY_READ
                          : 0) |
                      (cmd->state.cs.cdm_stream_has_images
                          ? HK_COHERENT_XFER_OPTIMAL_IMG_STREAM
                          : 0) |
                      (allow_coherent_xfer_clean_imgs
                          ? HK_COHERENT_XFER_ALLOW_CLEAN_IMAGES
                          : 0) |
                      (allow_coherent_xfer_vis_only
                          ? HK_COHERENT_XFER_ALLOW_VIS_ONLY
                          : 0))) &&
              hk_dependency_is_deferrable_xfer_visibility(pDependencyInfo)) {
      /* Defer a TRANSFER_WRITE -> non-TRANSFER visibility barrier across
       * subsequent independent CopyBufferToImage uploads in the same CDM
       * stream. Materialized with full alias/memory scope before the first
       * non-upload dispatch (hk_agx3_prepare_cdm_dispatch_ex()) or at stream
       * close (hk_cdm_end_stream_flush()), keeping app_dispatch_end and
       * overlap_precomp_end intact so adjacent uploads overlap on AGX3 CDM.
       * Buffer-only coherent global-store transfer barriers fall through to
       * the global-store branch below so pure-SSBO compute consumers can stay
       * deferred under weak 0x60000160 ordering (without overlap). If an
       * earlier dependency took that branch, such a consumer still skips the
       * flush, and only the ordering record keeps it behind the buffer copies
       * recorded since. */
      if (cs->pending_xfer_requires_global_store) {
         cs->app_dispatch_end = NULL;
         cs->overlap_precomp_end = NULL;
      }
      const bool xfer_need_mem = alias_scope || stream_opt_img_alias ||
                                 cs->has_unflushed_sparse_xfer_dst;
      if (hk_cdm_visibility_flush_needed(dev, cs, xfer_need_mem))
         cs->pending_xfer_visibility_flush = true;
      else if (!xfer_need_mem)
         hk_cdm_note_alias_site_flags(cmd, cs, opt_img_site_flag);
   } else if (cs && cs->has_unflushed_xfer_write &&
              !cs->has_unflushed_sparse_xfer_dst && !fs2cs_stream &&
              coherent_xfer_images_ok &&
              agx_chip_cdm_pure_ssbo_weak(dev->dev.chip) &&
              (!(alias_scope || stream_opt_img_alias) || one_address_xfer) &&
              !HK_PERF(dev, FULLCDMBARRIER) && hk_cdm_flush_recorded(dev) &&
              !init && !gfx_open && !cmd->state.as_build_recording &&
              !cs->as_build && !cs->imm_writes.size &&
              !hk_sync_dependency_has_host_access(pDependencyInfo) &&
              (cs->current == cs->weak_barrier_end ||
               cs->current == cs->link_weak_end ||
               cs->current == cs->strong_flush_end) &&
              hk_dependency_is_coherent_xfer_barrier_ex(
                 pDependencyInfo,
                 (!(alias_scope || stream_opt_img_alias)
                     ? (HK_COHERENT_XFER_ALLOW_ATT_WRITE |
                        HK_COHERENT_XFER_ALLOW_XFER_STAGE_SRC |
                        (!cs->has_unflushed_tiled_upload
                            ? HK_COHERENT_XFER_ALLOW_MEMORY_READ
                            : 0) |
                        (allow_coherent_xfer_clean_imgs
                            ? HK_COHERENT_XFER_ALLOW_CLEAN_IMAGES
                            : 0) |
                        (allow_coherent_xfer_vis_only
                            ? HK_COHERENT_XFER_ALLOW_VIS_ONLY
                            : 0))
                     : 0) |
                    (cmd->state.cs.cdm_stream_has_images
                        ? HK_COHERENT_XFER_OPTIMAL_IMG_STREAM
                        : 0))) {
      /* All prior writes in this CDM stream are coherent global-store
       * transfers (plus optional optimal-only non-aliasing compute image
       * writes deferred under pending_image_write_flush) with no VA aliasing.
       * Keep the weak 0x60000160 ordering barrier in place (disallowing
       * overlap) so later coherent global-store transfers and pure-SSBO
       * compute consumers see ordered, coherent memory while arming
       * pending_xfer_requires_global_store (and pending_image_write_flush when
       * cdm_stream_has_images is set) so PBE, image, texel, RT, indirect-arg,
       * or stream-end consumers materialize the strong cache flush. When
       * MEMORY_READ_BIT covers a compute-capable destination scope after
       * buffer transfers (not tiled image uploads), arm
       * pending_memory_read_flush so descriptor-buffer and ray-tracing SBT
       * launches materialize the flush too; non-transfer MEMORY_READ barriers
       * after tiled image uploads flush immediately, matching
       * hk_tiled_upload_pending_barrier_keeps(). Where memory may have a
       * second address, only transfers that use no other address stay deferred
       * (pending_xfer_one_address): everything else, and the end of the
       * stream, takes the memory-scoped flush. The record is then no patch
       * site, which would turn it into that flush at submission. */
      cs->app_dispatch_end = NULL;
      cs->overlap_precomp_end = NULL;
      const bool xfer_alias = alias_scope || stream_opt_img_alias;
      if (hk_cdm_visibility_flush_needed(dev, cs, xfer_alias)) {
         cs->pending_xfer_visibility_flush = true;
         cs->pending_xfer_requires_global_store = true;
         cs->pending_xfer_one_address |= xfer_alias;
         if (hk_dependency_covers_indirect_read(pDependencyInfo))
            cs->pending_indirect_arg_flush = true;
         if (hk_dependency_covers_compute_memory_read(pDependencyInfo))
            cs->pending_memory_read_flush = true;
         if (cmd->state.cs.cdm_stream_has_images) {
            const bool has_mem_bar = pDependencyInfo->memoryBarrierCount > 0;
            const uint64_t flush_bloom =
               cs->unflushed_avail
                  ? UINT64_MAX
                  : (has_mem_bar ? dirty_img_bloom
                                 : (dirty_img_bloom & bar_imgs_bloom));
            if (flush_bloom != 0) {
               cs->pending_image_write_flush = true;
               cs->pending_img_flush_bloom |= flush_bloom;
            }
            if (dev->host_alias.dynamic)
               cmd->linear_img_deferred_ro_tex = true;
         } else if (pDependencyInfo->imageMemoryBarrierCount > 0 &&
                    dev->host_alias.dynamic) {
            cmd->linear_img_deferred_ro_tex = true;
         }
         coherent_xfer_deferred = true;
      }
      if (!xfer_alias)
         hk_cdm_note_alias_site_flags(cmd, cs, opt_img_site_flag);
   } else if (cs && multi_die_scoped &&
              !HK_PERF(dev, FULLCDMBARRIER) &&
              !cs->has_unflushed_sparse_xfer_dst &&
              !chains_cdm && !chains_fetch &&
              src_kinds == HK_SYNC_COMPUTE && dst_kinds &&
              !(dst_kinds & ~(HK_SYNC_COMPUTE | HK_SYNC_XFER)) &&
              !chain_links && pDependencyInfo->imageMemoryBarrierCount == 0 &&
              (!cmd->state.cs.cdm_stream_has_images ||
               (cmd->state.cs.cdm_stream_xfer_images_only &&
                cs->pending_xfer_visibility_flush &&
                cs->current == cs->weak_barrier_end &&
                !(dst_kinds & HK_SYNC_COMPUTE))) &&
              !hk_sync_xfer_pending(&cmd->sync) &&
              !hk_sync_dependency_has_host_access(pDependencyInfo) &&
              !hk_sync_dependency_has_cdm_fetch(pDependencyInfo) &&
              (cs->current == cs->weak_barrier_end ||
               cs->current == cs->link_weak_end)) {
      /* Where every launch's ordering record has memory scope
       * (agx_cdm_ordering_memory_scope()), a dependency from compute to
       * compute or transfer work with no image barrier and no pending compute
       * or RT image writes keeps the preceding launch's record (including a
       * single-kick trace's template record via link_weak_end, which is
       * cleared whenever rt_batch_count > 1) in place of the strong flush;
       * the next application dispatch may not drop it. Streams with pending
       * non-upload image writes (cdm_stream_has_images &&
       * !cdm_stream_xfer_images_only), image barriers, transfer sources,
       * chains from transfers that wait for a flush, and host access take the
       * memory-scoped strong flush below. When cdm_stream_xfer_images_only and
       * pending_xfer_visibility_flush are both set on weak_barrier_end with a
       * non-compute destination and !chain_links, every pending image write in
       * the stream came from deferred transfer uploads already tracked for
       * stream close. Descriptor buffer and MEMORY_READ reads of compute work
       * also take the strong flush, as on the chips with weak ordering records
       * (hk_dependency_is_compute_stream_ssbo_ex()): whether the scoped record
       * covers the fetch of descriptors that a dispatch wrote has not been
       * measured (mesa#3748). */
      cs->app_dispatch_end = NULL;
      cs->overlap_precomp_end = NULL;
   } else if (cs && cs->stats.cmds > 0 && cs == cmd->current_cs.cs &&
              (agx_chip_is_agx3_single_die(dev->dev.chip) ||
               multi_die_scoped) && !gfx_open &&
              !fs2cs_stream && !init && !HK_PERF(dev, FULLCDMBARRIER) &&
              hk_cdm_flush_recorded(dev) && !cs->g18_dispatch_sealed &&
              !cmd->state.as_build_recording && !cs->as_build &&
              !cmd->copy_pending.batch.count &&
              !cmd->tiled_upload_pending.count && !cs->imm_writes.size &&
              !cs->has_unflushed_xfer_write &&
              !cs->has_unflushed_sparse_xfer_dst && !xfer_forgets_to_gfx &&
              !chains_fetch && !chains_cdm &&
              !hk_sync_dependency_has_host_access(pDependencyInfo) &&
              !hk_dependency_has_host_dst_stage(pDependencyInfo) &&
              !hk_dependency_has_qf_transfer_or_pnext(pDependencyInfo) &&
              (src_kinds & HK_SYNC_COMPUTE) && dst_kinds &&
              !(dst_kinds &
                (HK_SYNC_COMPUTE | HK_SYNC_XFER | HK_SYNC_GFX_INDIRECT)) &&
              (cs->current == cs->weak_barrier_end ||
               cs->current == cs->link_weak_end ||
               cs->current == cs->strong_flush_end)) {
      /* Compute -> strictly graphics-only barrier (VDM runs in a separate
       * stream that waits on this CDM stream's end; ALL_GRAPHICS carries
       * HK_SYNC_GFX_INDIRECT for in-stream indirect/predicated compute
       * dispatches and is excluded above). Defer the visibility flush to
       * stream close (hk_cdm_end_stream_flush()), keeping
       * app_dispatch_end/overlap_precomp_end intact so later independent
       * compute work keeps overlapping. Any barrier chaining back through
       * pending_gfx_chain to compute/transfer/indirect/host, or any
       * event/pass/fs2cs boundary, materializes the flush before that consumer
       * runs. */
      deferred_gfx_vis = true;
      const bool gfx_vis_need_mem = alias_scope || stream_opt_img_alias;
      if (hk_cdm_visibility_flush_needed(dev, cs, gfx_vis_need_mem)) {
         cs->pending_gfx_visibility_flush = true;
         cs->pending_gfx_vis_images_only = false;
         cs->pending_gfx_visibility_alias |= alias_scope;
      } else if (!gfx_vis_need_mem) {
         hk_cdm_note_alias_site_flags(cmd, cs, opt_img_site_flag);
      }
   } else if (cs && cs->stats.cmds > 0 && cs == cmd->current_cs.cs &&
              fs2cs_stream && agx_chip_is_agx3_single_die(dev->dev.chip) &&
              !agx_cdm_ordering_memory_scope(&dev->dev) && !gfx_open && !init &&
              !HK_PERF(dev, FULLCDMBARRIER) && hk_cdm_flush_recorded(dev) &&
              !cs->g18_dispatch_sealed && !cmd->state.as_build_recording &&
              !cs->as_build && !cmd->copy_pending.batch.count &&
              !cmd->tiled_upload_pending.count && !cs->imm_writes.size &&
              !cs->has_unflushed_xfer_write &&
              !cs->has_unflushed_sparse_xfer_dst && !xfer_forgets_to_gfx &&
              !chains_fetch && !chains_cdm && !cs->unflushed_avail &&
              !alias_scope && !stream_opt_img_alias && no_linear_image_alias &&
              cmd->state.cs.cdm_stream_has_images &&
              cmd->state.cs.cdm_stream_optimal_images_only &&
              src_kinds == HK_SYNC_GFX && dst_kinds &&
              !(dst_kinds &
                (HK_SYNC_COMPUTE | HK_SYNC_XFER | HK_SYNC_GFX_INDIRECT)) &&
              !hk_sync_dependency_has_host_access(pDependencyInfo) &&
              !hk_dependency_has_host_dst_stage(pDependencyInfo) &&
              !hk_dependency_has_qf_transfer_or_pnext(pDependencyInfo) &&
              (cs->current == cs->weak_barrier_end ||
               cs->current == cs->link_weak_end ||
               cs->current == cs->strong_flush_end) &&
              hk_dependency_is_fs2cs_opt_img_shader_read(pDependencyInfo,
                                                         &fs2cs_bar_bloom)) {
      deferred_gfx_vis = true;
      cs->app_dispatch_end = NULL;
      cs->overlap_precomp_end = NULL;
      cs->pending_att_read_order = true;
      const uint64_t dirty_overlap = dirty_img_bloom & fs2cs_bar_bloom;
      if (dirty_overlap != 0 &&
          hk_cdm_visibility_flush_needed(dev, cs, false)) {
         cs->pending_gfx_vis_images_only =
            !cs->pending_gfx_visibility_flush ||
            cs->pending_gfx_vis_images_only;
         cs->pending_gfx_visibility_flush = true;
         if (cs->pending_image_write_flush &&
             cs->pending_img_flush_bloom == 0)
            cs->pending_img_flush_bloom = UINT64_MAX;
         cs->pending_image_write_flush = true;
         cs->pending_img_flush_bloom |= dirty_overlap;
      } else {
         hk_cdm_note_alias_site_flags(cmd, cs, opt_img_site_flag);
      }
      if (dev->host_alias.dynamic)
         cmd->linear_img_deferred_ro_tex = true;
   } else if (cs && cs == cmd->current_cs.cs &&
              !HK_PERF(dev, FULLCDMBARRIER) &&
              !cs->g18_dispatch_sealed && !init && !gfx_open &&
              !fs2cs_stream && !chains_fetch && !chains_cdm &&
              !cs->unflushed_avail && !cs->pending_gfx_visibility_flush &&
              !cs->has_unflushed_sparse_xfer_dst &&
              !cmd->state.as_build_recording && !cs->as_build &&
              ((agx_chip_is_agx3_single_die(dev->dev.chip) &&
                !multi_die_scoped && !alias_scope &&
                (!xfer_active_in_cs ||
                 (!cs->has_unflushed_xfer_write &&
                  !cs->pending_xfer_visibility_flush && !cs->imm_writes.size &&
                  !cmd->tiled_upload_pending.count && !xfer_forgets_to_gfx &&
                  cmd->copy_pending.batch.count &&
                  hk_copy_pending_barrier_keeps(pDependencyInfo)) ||
                 (cs_xfer_is_buf_only && !(src_kinds & HK_SYNC_XFER) &&
                  !cs->imm_writes.size && !cmd->copy_pending.batch.count &&
                  !cmd->tiled_upload_pending.count && !xfer_forgets_to_gfx &&
                  (!cs->pending_xfer_visibility_flush ||
                   cs->pending_xfer_requires_global_store || !chain_links))) &&
                (!cmd->state.cs.cdm_stream_has_images ||
                 (cmd->state.cs.cdm_stream_optimal_images_only &&
                  no_linear_image_alias))) ||
               (multi_die_scoped && !xfer_active_in_cs &&
                (!cmd->state.cs.cdm_stream_has_images ||
                 cmd->state.cs.cdm_stream_optimal_images_only))) &&
              !(src_kinds & HK_SYNC_COMPUTE) &&
              (src_kinds & (HK_SYNC_GFX | HK_SYNC_XFER)) && dst_kinds &&
              !hk_sync_dependency_has_host_access(pDependencyInfo) &&
              !hk_dependency_has_host_dst_stage(pDependencyInfo) &&
              !hk_dependency_has_qf_transfer_or_pnext(pDependencyInfo) &&
              (cs->current == cs->weak_barrier_end ||
               cs->current == cs->link_weak_end ||
               !hk_cdm_visibility_flush_needed(dev, cs, multi_die_scoped)) &&
              hk_dependency_is_non_cdm_src_only(
                 pDependencyInfo,
                 allow_clean_undef_images ||
                    (multi_die_scoped && all_undef_imgs_safe_clean &&
                     !cmd->state.cs.cdm_stream_has_images),
                 allow_clean_vis_image_layout ||
                    (multi_die_scoped && all_vis_imgs_clean),
                 allow_clean_non_undef_layout ||
                    (multi_die_scoped && all_layout_imgs_clean))) {
      /* Every barrier entry names strictly non-CDM producer stages (graphics,
       * transfer, or both) while no graphics, FS2CS, or emitted transfer work
       * is active in this open CDM stream (!gfx_open && !fs2cs_stream &&
       * !xfer_active_in_cs, or on single-die chips an unemitted copy_pending
       * batch kept open across a pure transfer-to-transfer barrier). Prior
       * closed VDM/transfer streams are already flushed and ordered by
       * hk_sync_pipeline_barrier_info(), and any image layout transition in
       * this dependency was verified clean against cdm_dirty_img_bloom. Keep
       * the trailing ordering record (0x60000160 on single-die, 0x60000170 on
       * multi-die M5) instead of issuing a redundant strong CDM cache flush. */
      keeps_record = true;
      cs->app_dispatch_end = NULL;
      cs->overlap_precomp_end = NULL;
      if (cs->pending_ssbo_image_flush || cs->pending_image_write_flush ||
          cs->pending_xfer_visibility_flush) {
         if (hk_dependency_covers_indirect_read(pDependencyInfo))
            cs->pending_indirect_arg_flush = true;
         if (hk_dependency_covers_compute_memory_read(pDependencyInfo))
            cs->pending_memory_read_flush = true;
      }
      if (pDependencyInfo->imageMemoryBarrierCount > 0 &&
          dev->host_alias.dynamic)
         cmd->linear_img_deferred_ro_tex = true;
      if (!multi_die_scoped)
         hk_cdm_note_alias_site(cmd, cs);
   } else if (cs && ((((src_kinds & (HK_SYNC_COMPUTE | HK_SYNC_XFER |
                                     (fs2cs_stream ? HK_SYNC_GFX : 0))) ||
                       chains_fetch) &&
                      dst_kinds) ||
                     chains_cdm)) {
      const bool flush_mem = alias_scope || chains_cdm_host ||
                             stream_opt_img_alias ||
                             cs->has_unflushed_sparse_xfer_dst;
      cs->app_dispatch_end = NULL;
      cs->overlap_precomp_end = NULL;
      if (hk_cdm_visibility_flush_needed(dev, cs, flush_mem)) {
         if (unlikely(dev->frame_anatomy)) {
            if (flush_mem)
               cs->anatomy_bar_flush_alias++;
            else if (cmd->state.cs.cdm_stream_has_images)
               cs->anatomy_bar_flush_images++;
            else
               cs->anatomy_bar_flush_other++;
         }
         hk_cdm_ensure_flush_space(cmd, cs);
         hk_cdm_visibility_flush(dev, cs, flush_mem);
      } else if (cs->current == cs->strong_flush_end &&
                 cs == cmd->current_cs.cs) {
         cmd->state.cs.cdm_stream_has_images = false;
         cmd->state.cs.cdm_stream_optimal_images_only = false;
         cmd->state.cs.cdm_stream_xfer_images_only = false;
         cmd->state.cs.cdm_dirty_img_bloom = 0;
         cmd->state.cs.cdm_stream_has_as_build = false;
      }
      if (!flush_mem)
         hk_cdm_note_alias_site_flags(cmd, cs, opt_img_site_flag);
   }

   /* On G15 with native Mode-1 GROUPS_MODE (agx_dev_native_indirect_groups()),
    * CDM fetch of indirect group counts needs the wide-visibility flush
    * (0x600215fe). Record whenever a dependency covers indirect command reads
    * (including visibility-only links chained off an earlier availability
    * barrier) while prior stream writes are not already behind that flush, so
    * an intervening plain strong flush (0x60001560) cannot clear the need.
    * Non-indirect compute/attachment/image barriers leave this clear so FS2CS
    * attachment deferral and non-indirect streams are unaffected. */
   if (cs && cs->stats.cmds > 0 &&
       agx_chip_indirect_geometry_flush(dev->dev.chip) &&
       agx_dev_native_indirect_groups(&dev->dev) &&
       cs->current != cs->memory_flush_end &&
       hk_dependency_covers_indirect_read(pDependencyInfo)) {
      cs->pending_indirect_geom_flush = true;
      uint32_t *word =
         (uint32_t *)((uint8_t *)cs->current - AGX3_CDM_BARRIER_SIZE);
      if (cs->current == cs->strong_flush_end &&
          !((uintptr_t)word & (sizeof(*word) - 1)))
         cs->pending_indirect_geom_word = word;
      else
         cs->pending_indirect_geom_word = NULL;
   }

   /* A chain starts where a transfer's writes are made available, and goes on
    * from any stage it reached. Once it lets compute work fetch descriptors,
    * no dispatch may skip the flush that is still owed. Direct coherent
    * global-store transfer barriers that deferred MEMORY_READ_BIT track
    * descriptor-buffer and RT-SBT launches via pending_memory_read_flush
    * instead of unconditionally blocking pure-SSBO dispatches. */
   if (cs && cs->pending_xfer_visibility_flush) {
      cs->pending_xfer_reaches |= chain_links;
      if (!exec_only) {
         bool direct_fetch = false;
         cs->pending_xfer_reaches |= hk_dependency_chain_links(
            pDependencyInfo, HK_SYNC_XFER, &direct_fetch);
         if (!coherent_xfer_deferred)
            chain_fetch |= direct_fetch;
      }
      if (!coherent_xfer_deferred)
         cs->pending_xfer_chain |= chain_fetch;
   }

   const bool unflushed_avail = cs && cs->unflushed_avail;
   hk_sync_pipeline_barrier_info(cmd, pDependencyInfo,
                                 hk_sync_image_class(cmd));
   hk_sync_note_gfx_chain(cs, pDependencyInfo);

   /* The dependency was dealt with in the stream above: it is flushed or
    * pending_att_flush stands for it. One that kept the ordering record adds
    * nothing to what was available without a flush. */
   if (cs && cs == cmd->current_cs.cs) {
      if (defer_att || cs->current == cs->strong_flush_end) {
         cs->unflushed_cut = false;
         cs->unflushed_avail = false;
      } else if (keeps_record || deferred_gfx_vis) {
         cs->unflushed_avail = unflushed_avail;
      }
   }

   if (init)
      brl_discard_init_record(cmd, pDependencyInfo, init_dst);

   /* Host availability: where the strong CDM flush has a memory-scoped form,
    * that record writes the device's writes back for the host (a strong
    * flush alone leaves them in the GPU caches, and the end of a command
    * does not reliably write them back before completion is reported when
    * render work shares the queue). An open compute stream holding work
    * after the dependency's first scope takes the record, so the command
    * that ends with the scope's work ends with the flush. Otherwise the
    * host, which can only observe it at the end of the submission or
    * through an event, gets it there (hk_sync_defer_host_flush()) instead of
    * from a compute command of its own between the work around it. */
   if (hk_cdm_host_flush_needed(dev)) {
      struct hk_cs *flush = hk_sync_host_flush(cmd, pDependencyInfo);
      if (flush) {
         hk_cdm_ensure_flush_space(cmd, flush);
         hk_cdm_visibility_flush(dev, flush, true);
      }
   }

   /* The dependency this barrier recorded is the one a continued instance
    * applies to its stream (hk_sync_merge_rendering()); a stream it created
    * or extended still ends the candidacy there. */
   if (unlikely(cmd->pass_merge.valid))
      cmd->pass_merge.sync_epoch = cmd->sync.epoch;
   hk_render_pack_barrier_done(cmd);
   hk_undef_contents_note_barrier(cmd, pDependencyInfo);
}

__attribute__((hot)) void
hk_cmd_bind_shaders(struct vk_command_buffer *vk_cmd, uint32_t stage_count,
                    const mesa_shader_stage *stages,
                    struct vk_shader **const shaders)
{
   struct hk_cmd_buffer *cmd = container_of(vk_cmd, struct hk_cmd_buffer, vk);

   for (uint32_t i = 0; i < stage_count; i++) {
      struct hk_api_shader *shader = shaders[i]
         ? container_of(shaders[i], struct hk_api_shader, vk)
         : NULL;
      /* A write through a physical pointer may reach any addressable slab,
       * even if its address was never queried through this particular buffer.
       * Reads can't change the bytes that a coverage proof depends on. */
      if (unlikely(shader && !shader->cover_no_physical_writes && !cmd->in_meta))
         hk_cover_note_physical_write(hk_cmd_buffer_device(cmd),
                                      HK_COVER_PHYS_SHADER);
      if (stages[i] == MESA_SHADER_COMPUTE || stages[i] == MESA_SHADER_KERNEL)
         hk_cmd_bind_compute_shader(cmd, shader);
      else
         hk_cmd_bind_graphics_shader(cmd, stages[i], shader);
   }

}

static bool
hk_descriptor_sets_unchanged(const struct hk_descriptor_state *desc)
{
   if (desc->push_active || desc->buffer_active || desc->uab_sets_mask)
      return false;

   u_foreach_bit(s, desc->bound_sets_mask) {
      const struct hk_descriptor_set *set = desc->sets[s];
      assert(set != NULL);
      if (p_atomic_read_relaxed(&set->update_seq) != desc->set_update_seq[s])
         return false;
   }

   return true;
}

/* Ordinary graphics programs whose descriptor values are fetched through the
 * root/table in GPU memory qualify, as do CPU-decoded combined-sampler
 * programs while every bound set uses a static (non-update-after-bind) layout
 * and has not been modified since it was bound.
 */
static bool
hk_can_retain_descriptor_root(struct hk_cmd_buffer *cmd,
                              const struct hk_descriptor_state *desc)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   if (likely(desc == &gfx->descriptors && fast->valid &&
              fast->can_retain_desc_root && !gfx->shaders_dirty &&
              cmd->vk.dynamic_graphics_state.generation ==
                 fast->dyn_generation &&
              !p_atomic_read_relaxed(
                 &gfx->shaders[MESA_SHADER_VERTEX]
                     ->any_variant_combined_sampler) &&
              (!fast->fs_api ||
               !p_atomic_read_relaxed(
                  &fast->fs_api->any_variant_combined_sampler))))
      return true;

   if (desc != &gfx->descriptors ||
       gfx->shaders[MESA_SHADER_GEOMETRY] ||
       gfx->shaders[MESA_SHADER_TESS_CTRL] ||
       gfx->shaders[MESA_SHADER_TESS_EVAL] ||
       gfx->shaders[MESA_SHADER_TASK])
      return false;

   struct hk_api_shader *vs = gfx->shaders[MESA_SHADER_MESH]
                                 ? gfx->shaders[MESA_SHADER_MESH]
                                 : gfx->shaders[MESA_SHADER_VERTEX];
   struct hk_api_shader *fs = hk_bound_fs_obj(gfx);
   if (!vs)
      return false;

   const struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);
   if (!hw_vs || !hw_vs->compiled)
      return false;

   bool combined_sampler =
      hw_vs->info.agx3_combined_sampler_valid ||
      p_atomic_read_relaxed(&vs->any_variant_combined_sampler);

   if (fs) {
      const unsigned samples =
         cmd->vk.dynamic_graphics_state.ms.rasterization_samples;
      if (fs->g17p_sample_variants &&
          !(samples == 0 || samples == 1 || samples == 2 || samples == 4 ||
            (samples == 8 && fs->g17p_sample_variants == 4)))
         return false;

      const unsigned fs_idx =
         fs->g17p_sample_variants && samples > 1 ? util_logbase2(samples) : 0;
      if (!hk_fs_sample_variant_ready(fs, fs_idx))
         return false;

      const struct hk_shader *hw_fs = &fs->variants[fs_idx];
      if (!hw_fs->compiled)
         return false;

      combined_sampler =
         combined_sampler || hw_fs->info.agx3_combined_sampler_valid ||
         p_atomic_read_relaxed(&fs->any_variant_combined_sampler);
   }

   return !combined_sampler || hk_descriptor_sets_unchanged(desc);
}

static ATTRIBUTE_NOINLINE void
hk_bind_descriptor_sets(struct hk_cmd_buffer *cmd,
                        struct hk_descriptor_state *desc,
                        VkPipelineLayout _layout,
                        uint32_t first_set,
                        uint32_t descriptor_set_count,
                        const VkDescriptorSet *descriptor_sets,
                        uint32_t dynamic_offset_count,
                        const uint32_t *dynamic_offsets)
{
   static_assert(HK_MAX_SETS <= 16,
                 "bound_sets_mask/uab_sets_mask require HK_MAX_SETS <= 16");
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, _layout);

   /* From the Vulkan 1.3.275 spec:
    *
    *    "When binding a descriptor set (see Descriptor Set Binding) to
    *    set number N...
    *
    *    If, additionally, the previously bound descriptor set for set
    *    N was bound using a pipeline layout not compatible for set N,
    *    then all bindings in sets numbered greater than N are
    *    disturbed."
    *
    * This means that, if some earlier set gets bound in such a way that
    * it changes set_dynamic_buffer_start[s], this binding is implicitly
    * invalidated.
    */
   uint8_t dyn_buffer_start =
      pipeline_layout->dynamic_descriptor_offset[first_set];

   bool non_dynbuf_root_changed = false;
   uint64_t dynbuf_changed_mask = 0;
   bool binding_changed = false;
   bool set_updated = false;
   uint32_t next_dyn_offset = 0;
   const uint32_t push_or_buf_active = desc->push_active | desc->buffer_active;
   const uint32_t push_or_buf_any = push_or_buf_active | desc->push_dirty;

   for (uint32_t i = 0; i < descriptor_set_count; ++i) {
      const unsigned s = i + first_set;
      const uint32_t bit = BITFIELD_BIT(s);
      VK_FROM_HANDLE(hk_descriptor_set, set, descriptor_sets[i]);
      if (unlikely(set && __atomic_load_n(&set->has_alias_fd, __ATOMIC_RELAXED)))
         hk_cmd_note_alias_fd(cmd);
      const bool same_set =
         desc->sets[s] == set && !(push_or_buf_active & bit);
      bool set_dynbufs_unchanged =
         same_set && ((desc->dynbuf_valid_mask & bit) != 0);

      if (!same_set) {
         binding_changed = true;
         if (set != NULL) {
            hk_descriptor_set_flush_uncleaned(set);
            const uint32_t seq = p_atomic_read(&set->update_seq);
            const uint64_t set_addr = hk_descriptor_set_addr(set);
            non_dynbuf_root_changed |= desc->root.sets[s] != set_addr;
            desc->root.sets[s] = set_addr;
            desc->set_sizes[s] = set->size;
            desc->set_update_seq[s] = seq;
            desc->bound_sets_mask |= (uint16_t)bit;
            if (unlikely(hk_descriptor_set_layout_allows_update_after_bind(
                    set->layout)))
               desc->uab_sets_mask |= (uint16_t)bit;
            else
               desc->uab_sets_mask &= (uint16_t)~bit;
            if (unlikely(__atomic_load_n(&set->has_minmax_sampler,
                                         __ATOMIC_ACQUIRE)))
               desc->minmax_sets_mask |= (uint16_t)bit;
            else
               desc->minmax_sets_mask &= (uint16_t)~bit;
            const uint8_t bflags =
               __atomic_load_n(&set->border_sampler_flags, __ATOMIC_ACQUIRE);
            if (unlikely(bflags & HK_BORDER_SAMPLER_CUSTOM))
               desc->border_sets_mask |= (uint16_t)bit;
            else
               desc->border_sets_mask &= (uint16_t)~bit;
            if (unlikely(bflags & HK_BORDER_SAMPLER_DEFERRED_RGBA4))
               desc->deferred_rgba4_sets_mask |= (uint16_t)bit;
            else
               desc->deferred_rgba4_sets_mask &= (uint16_t)~bit;
         } else {
            non_dynbuf_root_changed |= desc->root.sets[s] != 0;
            desc->root.sets[s] = 0;
            desc->set_sizes[s] = 0;
            desc->set_update_seq[s] = 0;
            desc->bound_sets_mask &= (uint16_t)~bit;
            desc->uab_sets_mask &= (uint16_t)~bit;
            desc->minmax_sets_mask &= (uint16_t)~bit;
            desc->border_sets_mask &= (uint16_t)~bit;
            desc->deferred_rgba4_sets_mask &= (uint16_t)~bit;
            desc->dynbuf_valid_mask &= (uint16_t)~bit;
         }
         desc->embedded_samplers_mask &= (uint16_t)~bit;
         desc->sets[s] = set;
         desc->sets_dirty |= bit;
         desc->fast_sets_dirty |= (uint16_t)bit;
      } else if (set != NULL) {
         const uint32_t seq_relaxed = p_atomic_read_relaxed(&set->update_seq);
         if (unlikely(desc->set_update_seq[s] != seq_relaxed)) {
            const uint32_t seq = p_atomic_read(&set->update_seq);
            set_updated = true;
            set_dynbufs_unchanged = false;
            desc->set_update_seq[s] = seq;
            if (unlikely(__atomic_load_n(&set->has_minmax_sampler,
                                         __ATOMIC_ACQUIRE)))
               desc->minmax_sets_mask |= (uint16_t)bit;
            else
               desc->minmax_sets_mask &= (uint16_t)~bit;
            const uint8_t bflags =
               __atomic_load_n(&set->border_sampler_flags, __ATOMIC_ACQUIRE);
            if (unlikely(bflags & HK_BORDER_SAMPLER_CUSTOM))
               desc->border_sets_mask |= (uint16_t)bit;
            else
               desc->border_sets_mask &= (uint16_t)~bit;
            if (unlikely(bflags & HK_BORDER_SAMPLER_DEFERRED_RGBA4))
               desc->deferred_rgba4_sets_mask |= (uint16_t)bit;
            else
               desc->deferred_rgba4_sets_mask &= (uint16_t)~bit;
            desc->sets_dirty |= bit;
            desc->fast_sets_dirty |= (uint16_t)bit;
         }
      }

      /* Binding descriptors invalidates push and buffer descriptors. */
      if (unlikely(push_or_buf_any & bit)) {
         desc->push_active &= ~bit;
         desc->push_dirty &= ~bit;
         desc->buffer_active &= ~bit;
         desc->embedded_samplers_mask &= (uint16_t)~bit;
      }
      if (unlikely(desc->push[s] != NULL))
         hk_push_descriptor_set_reset_upload(desc->push[s]);

      if (unlikely(desc->root.set_dynamic_buffer_start[s] != dyn_buffer_start)) {
         non_dynbuf_root_changed = true;
         desc->root.set_dynamic_buffer_start[s] = dyn_buffer_start;
         set_dynbufs_unchanged = false;
      }

      if (pipeline_layout->set_layouts[s] != NULL) {
         const struct hk_descriptor_set_layout *set_layout =
            vk_to_hk_descriptor_set_layout(pipeline_layout->set_layouts[s]);
         const uint32_t dyn_count = set_layout->vk.dynamic_descriptor_count;

         if (set != NULL && dyn_count > 0) {
            const struct hk_buffer_address *src_dyn = set->dynamic_buffers;
            struct hk_buffer_address *dst_dyn =
               &desc->root.dynamic_buffers[dyn_buffer_start];
            const uint32_t *offs = &dynamic_offsets[next_dyn_offset];

            /* The slow path validated both sizes and the sparse map for
             * these slots. A new set, update_seq, start or overlapping
             * layout invalidates that proof. Only offsets can change here. */
            if (likely(set_dynbufs_unchanged)) {
               for (uint32_t j = 0; j < dyn_count; ++j) {
                  uint64_t new_addr = src_dyn[j].base_addr;
                  if (likely(src_dyn[j].size))
                     new_addr += offs[j];
                  if (dst_dyn[j].base_addr != new_addr) {
                     dynbuf_changed_mask |=
                        BITFIELD64_BIT(dyn_buffer_start + j);
                     dst_dyn[j].base_addr = new_addr;
                  }
               }
            } else {
               for (uint32_t j = 0; j < dyn_count; ++j) {
                  struct hk_buffer_address addr = src_dyn[j];
                  /* A null buffer stays at the zero page (hk_ubo_addr_format). */
                  if (addr.size)
                     addr.base_addr += offs[j];
                  if (dst_dyn[j].base_addr != addr.base_addr ||
                      dst_dyn[j].size != addr.size ||
                      dst_dyn[j].sparse_map_page != addr.sparse_map_page) {
                     dynbuf_changed_mask |=
                        BITFIELD64_BIT(dyn_buffer_start + j);
                     dst_dyn[j] = addr;
                  }
                  const uint64_t new_size64 = set->dynamic_buffer_sizes
                                                 ? set->dynamic_buffer_sizes[j]
                                                 : addr.size;
                  if (desc->root.dynamic_buffer_sizes[dyn_buffer_start + j] !=
                      new_size64) {
                     desc->root.dynamic_buffer_sizes[dyn_buffer_start + j] =
                        new_size64;
                     non_dynbuf_root_changed = true;
                  }
               }
               /* Writing dynamic_buffers[] under a new set or layout could
                * overlap slots previously populated by an incompatible layout;
                * keep only sets bound in this compatible call [first_set..s]. */
               const uint16_t keep_mask =
                  (uint16_t)(((1u << (s + 1)) - 1u) &
                             ~((1u << first_set) - 1u));
               desc->dynbuf_valid_mask =
                  (uint16_t)((desc->dynbuf_valid_mask & keep_mask) | bit);
            }
            next_dyn_offset += dyn_count;
         }

         dyn_buffer_start += dyn_count;
      } else {
         assert(set == NULL);
      }
   }
   assert(dyn_buffer_start <= HK_MAX_DYNAMIC_BUFFERS);
   assert(next_dyn_offset <= dynamic_offset_count);
   non_dynbuf_root_changed |= desc->dynamic_buffer_end < dyn_buffer_start;
   desc->dynamic_buffer_end = MAX2(desc->dynamic_buffer_end, dyn_buffer_start);

   hk_upload_stat(cmd, descriptor_binds, 1);
   /* Inspect bound programs only when the upload might be avoidable. */
   const bool retain_root =
      !non_dynbuf_root_changed && !set_updated &&
      !(binding_changed && dynbuf_changed_mask) &&
      hk_can_retain_descriptor_root(cmd, desc);
   if (!binding_changed && retain_root) {
      if (!dynbuf_changed_mask) {
         hk_upload_stat(cmd, descriptor_noops, 1);
         return;
      }
      hk_root_mark_dynbuf_dirty(desc, dynbuf_changed_mask);
      desc->generation++;
      desc->root_value_gen++;
      desc->non_push_generation++;
      return;
   }

   /* CPU-decoded descriptor programs retain their conservative invalidation:
    * their inputs can change in set memory without changing its address. */
   if (!retain_root)
      hk_root_mark_sets_dirty(desc);
   desc->generation++;
   desc->non_push_generation++;
   desc->non_dynbuf_generation++;
}

/* Fast path for steady-state single-set graphics dynamic-offset rebinds
 * (the common DX11/VK per-draw constant-buffer ring update): avoids the
 * multi-set loop and callee-saved spills when the bound set, its update_seq,
 * layout start, and descriptor-root retention proof are all unchanged. */
static ALWAYS_INLINE bool
hk_bind_gfx_dynbuf_only_fast(struct hk_cmd_buffer *cmd,
                             VkPipelineLayout _layout, uint32_t first_set,
                             VkDescriptorSet _set,
                             uint32_t dynamic_offset_count,
                             const uint32_t *dynamic_offsets)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   const struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   VK_FROM_HANDLE(hk_descriptor_set, set, _set);
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, _layout);

   const uint32_t bit = BITFIELD_BIT(first_set);
   if (unlikely(!set || desc->sets[first_set] != set ||
                ((desc->push_active | desc->buffer_active |
                  desc->push_dirty) & bit) != 0 ||
                (desc->dynbuf_valid_mask & bit) == 0 ||
                desc->push[first_set] != NULL ||
                __atomic_load_n(&set->has_alias_fd, __ATOMIC_RELAXED) ||
                desc->set_update_seq[first_set] !=
                   p_atomic_read_relaxed(&set->update_seq) ||
                !fast->valid || !fast->can_retain_desc_root ||
                gfx->shaders_dirty ||
                cmd->vk.dynamic_graphics_state.generation !=
                   fast->dyn_generation ||
                p_atomic_read_relaxed(
                   &gfx->shaders[MESA_SHADER_VERTEX]
                       ->any_variant_combined_sampler) ||
                (likely(fast->fs_api != NULL) &&
                 unlikely(p_atomic_read_relaxed(
                    &fast->fs_api->any_variant_combined_sampler)))))
      return false;

   const uint8_t dyn_buffer_start =
      pipeline_layout->dynamic_descriptor_offset[first_set];
   const struct vk_descriptor_set_layout *vk_sl =
      pipeline_layout->set_layouts[first_set];
   if (unlikely(desc->root.set_dynamic_buffer_start[first_set] !=
                   dyn_buffer_start ||
                !vk_sl))
      return false;

   const uint32_t dyn_count = vk_sl->dynamic_descriptor_count;
   const uint32_t dyn_end = dyn_buffer_start + dyn_count;
   if (unlikely(!dyn_count || dyn_end > desc->dynamic_buffer_end))
      return false;

   assert(dyn_end <= HK_MAX_DYNAMIC_BUFFERS);
   assert(dyn_count <= dynamic_offset_count);

   const struct hk_buffer_address *src_dyn = set->dynamic_buffers;
   struct hk_buffer_address *dst_dyn =
      &desc->root.dynamic_buffers[dyn_buffer_start];
   uint64_t dynbuf_changed_mask = 0;
   if (likely(dyn_count <= 2)) {
      uint64_t new_addr0 = src_dyn[0].base_addr;
      if (likely(src_dyn[0].size))
         new_addr0 += dynamic_offsets[0];
      if (dst_dyn[0].base_addr != new_addr0) {
         dynbuf_changed_mask = BITFIELD64_BIT(dyn_buffer_start);
         dst_dyn[0].base_addr = new_addr0;
      }
      if (dyn_count == 2) {
         uint64_t new_addr1 = src_dyn[1].base_addr;
         if (likely(src_dyn[1].size))
            new_addr1 += dynamic_offsets[1];
         if (dst_dyn[1].base_addr != new_addr1) {
            dynbuf_changed_mask |= BITFIELD64_BIT(dyn_buffer_start + 1);
            dst_dyn[1].base_addr = new_addr1;
         }
      }
   } else {
      for (uint32_t j = 0; j < dyn_count; ++j) {
         uint64_t new_addr = src_dyn[j].base_addr;
         if (likely(src_dyn[j].size))
            new_addr += dynamic_offsets[j];
         if (dst_dyn[j].base_addr != new_addr) {
            dynbuf_changed_mask |= BITFIELD64_BIT(dyn_buffer_start + j);
            dst_dyn[j].base_addr = new_addr;
         }
      }
   }

   hk_upload_stat(cmd, descriptor_binds, 1);
   if (unlikely(!dynbuf_changed_mask)) {
      hk_upload_stat(cmd, descriptor_noops, 1);
      return true;
   }

   hk_root_mark_dynbuf_dirty(desc, dynbuf_changed_mask);
   desc->generation++;
   desc->root_value_gen++;
   desc->non_push_generation++;
   return true;
}

static ATTRIBUTE_NOINLINE void
hk_cmd_bind_descriptor_sets_slow(struct hk_cmd_buffer *cmd,
                                 VkPipelineBindPoint pipelineBindPoint,
                                 VkPipelineLayout layout, uint32_t firstSet,
                                 uint32_t descriptorSetCount,
                                 const VkDescriptorSet *pDescriptorSets,
                                 uint32_t dynamicOffsetCount,
                                 const uint32_t *pDynamicOffsets)
{
   if (likely(pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS)) {
      hk_fs2cs_before_state_change(cmd);
      hk_cmd_mark_gfx_used(cmd);
      hk_m5_pass_merge_note_sets_bind(cmd, descriptorSetCount, pDescriptorSets);
      hk_bind_descriptor_sets(cmd, &cmd->state.gfx.descriptors, layout,
                              firstSet, descriptorSetCount, pDescriptorSets,
                              dynamicOffsetCount, pDynamicOffsets);
   } else if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE) {
      cmd->used_cs = true;
      hk_bind_descriptor_sets(cmd, &cmd->state.cs.descriptors, layout,
                              firstSet, descriptorSetCount, pDescriptorSets,
                              dynamicOffsetCount, pDynamicOffsets);
   } else if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
      cmd->used_rt = true;
      hk_bind_descriptor_sets(cmd, &cmd->rt.descriptors, layout, firstSet,
                              descriptorSetCount, pDescriptorSets,
                              dynamicOffsetCount, pDynamicOffsets);
   } else {
      UNREACHABLE("Unsupported pipeline bind point");
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBindDescriptorSets(VkCommandBuffer commandBuffer,
                         VkPipelineBindPoint pipelineBindPoint,
                         VkPipelineLayout layout,
                         uint32_t firstSet,
                         uint32_t descriptorSetCount,
                         const VkDescriptorSet *pDescriptorSets,
                         uint32_t dynamicOffsetCount,
                         const uint32_t *pDynamicOffsets)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   if (likely(pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS &&
              descriptorSetCount == 1 && dynamicOffsetCount > 0 &&
              cmd->used_gfx &&
              !cmd->state.fs2cs.pending && !cmd->state.fs2cs.pending_clear)) {
      struct hk_cs *cs = cmd->current_cs.gfx;
      if (likely(!cs || likely(!cs->m5_ordered_needs_att_split) ||
                 cs->m5_layout_proof) &&
          likely(hk_bind_gfx_dynbuf_only_fast(cmd, layout, firstSet,
                                              pDescriptorSets[0],
                                              dynamicOffsetCount,
                                              pDynamicOffsets)))
         return;
   }

   hk_cmd_bind_descriptor_sets_slow(cmd, pipelineBindPoint, layout, firstSet,
                                    descriptorSetCount, pDescriptorSets,
                                    dynamicOffsetCount, pDynamicOffsets);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBindDescriptorSets2KHR(
   VkCommandBuffer commandBuffer,
   const VkBindDescriptorSetsInfoKHR *pBindDescriptorSetsInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   const VkShaderStageFlags stage_flags = pBindDescriptorSetsInfo->stageFlags;
   if (stage_flags & (VK_SHADER_STAGE_ALL_GRAPHICS |
                      VK_SHADER_STAGE_TASK_BIT_EXT |
                      VK_SHADER_STAGE_MESH_BIT_EXT))
      hk_fs2cs_before_state_change(cmd);
   const VkPipelineLayout layout = pBindDescriptorSetsInfo->layout;
   const uint32_t first_set = pBindDescriptorSetsInfo->firstSet;
   const uint32_t set_count = pBindDescriptorSetsInfo->descriptorSetCount;
   const VkDescriptorSet *sets = pBindDescriptorSetsInfo->pDescriptorSets;
   const uint32_t dyn_count = pBindDescriptorSetsInfo->dynamicOffsetCount;
   const uint32_t *dyn_offsets = pBindDescriptorSetsInfo->pDynamicOffsets;

   if (stage_flags & (VK_SHADER_STAGE_ALL_GRAPHICS |
                      VK_SHADER_STAGE_TASK_BIT_EXT |
                      VK_SHADER_STAGE_MESH_BIT_EXT)) {
      hk_cmd_mark_gfx_used(cmd);
      hk_m5_pass_merge_note_sets_bind(cmd, set_count, sets);
      hk_bind_descriptor_sets(cmd, &cmd->state.gfx.descriptors, layout,
                              first_set, set_count, sets, dyn_count,
                              dyn_offsets);
   }

   if (stage_flags & VK_SHADER_STAGE_COMPUTE_BIT) {
      cmd->used_cs = true;
      hk_bind_descriptor_sets(cmd, &cmd->state.cs.descriptors, layout,
                              first_set, set_count, sets, dyn_count,
                              dyn_offsets);
   }

   if (unlikely(stage_flags & HK_RT_SHADER_STAGES)) {
      cmd->used_rt = true;
      hk_bind_descriptor_sets(cmd, &cmd->rt.descriptors, layout, first_set,
                              set_count, sets, dyn_count, dyn_offsets);
   }
}

/* Read the two lanes in push-data order on either host byte order. */
static inline uint32_t
hk_push_pair_changed_dwords(uint64_t diff)
{
   uint32_t words[2];
   memcpy(words, &diff, sizeof(words));
   return (words[0] != 0) | ((words[1] != 0) << 1);
}

static inline void
hk_push_constants_raw(struct hk_cmd_buffer *cmd,
                      struct hk_descriptor_state *desc, uint32_t offset,
                      uint32_t size, const void *values, bool is_cs)
{
   const uint32_t first_dw = offset >> 2;
   const uint32_t dw_count = size >> 2;
   if (likely(first_dw < 64 && dw_count > 0)) {
      const uint32_t clamped = MIN2(dw_count, 64 - first_dw);
      const uint64_t mask =
         clamped == 64 ? UINT64_MAX : ((UINT64_C(1) << clamped) - 1);
      desc->push_written_dwords |= mask << first_dw;
   }

   if (is_cs && !cmd->in_meta && offset < HK_COMPUTE_OPT_PUSH_BYTES) {
      unsigned clamped_size = MIN2(size, HK_COMPUTE_OPT_PUSH_BYTES - offset);
      desc->identity_copy4_push_mask |= BITFIELD64_MASK(clamped_size) << offset;
   }

   /* D3D translation layers re-push unchanged constants before most draws.
    * While the root is clean the uploaded root holds exactly these bytes, so
    * an identical push changes nothing; keep the root and every preparation
    * keyed to the current descriptor generation. Specialize the common small
    * sizes (4, 8, 16 B) to avoid PLT memcmp/memcpy calls in draw loops. */
   static_assert(HK_MAX_PUSH_SIZE == 64 * sizeof(uint32_t),
                 "push dword mask must cover the entire push range");
   if (unlikely(offset >= HK_MAX_PUSH_SIZE || size > HK_MAX_PUSH_SIZE - offset))
      return;

   uint8_t *dst = desc->root.push + offset;
   uint64_t changed_dwords = 0;
   if (unlikely((offset | size) & 3)) {
      if (memcmp(dst, values, size) == 0)
         return;
      memcpy(dst, values, size);
   } else if (size == 16) {
      uint64_t old0, old1, new0, new1;
      memcpy(&old0, dst, 8);
      memcpy(&old1, dst + 8, 8);
      memcpy(&new0, values, 8);
      memcpy(&new1, (const uint8_t *)values + 8, 8);
      const uint64_t diff0 = old0 ^ new0, diff1 = old1 ^ new1;
      if ((diff0 | diff1) == 0)
         return;
      changed_dwords = hk_push_pair_changed_dwords(diff0) |
                       (hk_push_pair_changed_dwords(diff1) << 2);
      memcpy(dst, &new0, 8);
      memcpy(dst + 8, &new1, 8);
   } else if (size == 4) {
      uint32_t old0, new0;
      memcpy(&old0, dst, 4);
      memcpy(&new0, values, 4);
      if (old0 == new0)
         return;
      changed_dwords = 1;
      memcpy(dst, &new0, 4);
   } else if (size == 8) {
      uint64_t old0, new0;
      memcpy(&old0, dst, 8);
      memcpy(&new0, values, 8);
      const uint64_t diff = old0 ^ new0;
      if (diff == 0)
         return;
      changed_dwords = hk_push_pair_changed_dwords(diff);
      memcpy(dst, &new0, 8);
   } else {
      if (memcmp(dst, values, size) == 0)
         return;
      /* Each pair contributes two bits, with the final pair at most at
       * bit 62. Neither the source nor the destination needs 8B alignment. */
      const uint8_t *src = values;
      uint32_t dw = 0;
      for (; dw + 1 < dw_count; dw += 2) {
         uint64_t old_pair, new_pair;
         memcpy(&old_pair, dst + dw * 4, 8);
         memcpy(&new_pair, src + dw * 4, 8);
         const uint64_t diff = old_pair ^ new_pair;
         if (diff) {
            changed_dwords |= (uint64_t)hk_push_pair_changed_dwords(diff) << dw;
            memcpy(dst + dw * 4, &new_pair, 8);
         }
      }
      if (size & 4) {
         uint32_t old_word, new_word;
         memcpy(&old_word, dst + dw * 4, 4);
         memcpy(&new_word, src + dw * 4, 4);
         if (old_word != new_word) {
            changed_dwords |= UINT64_C(1) << dw;
            memcpy(dst + dw * 4, &new_word, 4);
         }
      }
      if (!changed_dwords)
         return;
   }

   /* Adjacent push dwords can be read by different shaders. */
   if (changed_dwords)
      hk_root_mark_push_dirty_mask(desc, changed_dwords << first_dw);
   else
      hk_root_mark_push_dirty_range(desc, offset, size);

   /* non_push_generation intentionally does not advance on push constants
    * (push constants carry no tracked resource addresses; BDA transfers
    * already set sync.xfer_any). */
   desc->generation++;
   desc->root_value_gen++;
}

static ATTRIBUTE_NOINLINE void
hk_cmd_push_constants_slow(struct hk_cmd_buffer *cmd,
                           VkShaderStageFlags stageFlags, uint32_t offset,
                           uint32_t size, const void *pValues)
{
   const VkShaderStageFlags gfx_stages = VK_SHADER_STAGE_ALL_GRAPHICS |
                                         VK_SHADER_STAGE_TASK_BIT_EXT |
                                         VK_SHADER_STAGE_MESH_BIT_EXT;
   if (stageFlags & gfx_stages)
      hk_fs2cs_before_state_change(cmd);

   if (stageFlags & gfx_stages) {
      hk_cmd_mark_gfx_used(cmd);
      hk_push_constants_raw(cmd, &cmd->state.gfx.descriptors, offset, size,
                            pValues, false);
   }

   if (stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      cmd->used_cs = true;
      hk_push_constants_raw(cmd, &cmd->state.cs.descriptors, offset, size,
                            pValues, true);
   }

   if (unlikely(stageFlags & HK_RT_SHADER_STAGES)) {
      cmd->used_rt = true;
      hk_push_constants_raw(cmd, &cmd->rt.descriptors, offset, size, pValues,
                            false);
   }
}

static ALWAYS_INLINE void
hk_cmd_push_constants_fast(struct hk_cmd_buffer *cmd,
                           VkShaderStageFlags stageFlags, uint32_t offset,
                           uint32_t size, const void *pValues)
{
   const VkShaderStageFlags gfx_stages = VK_SHADER_STAGE_ALL_GRAPHICS |
                                         VK_SHADER_STAGE_TASK_BIT_EXT |
                                         VK_SHADER_STAGE_MESH_BIT_EXT;
   if (unlikely((stageFlags & ~gfx_stages) != 0 || stageFlags == 0 ||
                !cmd->used_gfx ||
                (cmd->state.fs2cs.pending && !cmd->state.fs2cs.end_held) ||
                offset >= HK_MAX_PUSH_SIZE ||
                size > HK_MAX_PUSH_SIZE - offset || (offset & 3u) != 0 ||
                (size != 16 && size != 4 && size != 8))) {
      hk_cmd_push_constants_slow(cmd, stageFlags, offset, size, pValues);
      return;
   }

   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   const uint32_t first_dw = offset >> 2;
   uint8_t *dst = desc->root.push + offset;
   uint64_t changed_dwords;
   if (size == 16) {
      desc->push_written_dwords |= UINT64_C(0xf) << first_dw;
      uint64_t old0, old1, new0, new1;
      memcpy(&old0, dst, 8);
      memcpy(&old1, dst + 8, 8);
      memcpy(&new0, pValues, 8);
      memcpy(&new1, (const uint8_t *)pValues + 8, 8);
      const uint64_t diff0 = old0 ^ new0, diff1 = old1 ^ new1;
      if ((diff0 | diff1) == 0)
         return;
      changed_dwords = hk_push_pair_changed_dwords(diff0) |
                       (hk_push_pair_changed_dwords(diff1) << 2);
      memcpy(dst, &new0, 8);
      memcpy(dst + 8, &new1, 8);
   } else if (size == 4) {
      desc->push_written_dwords |= UINT64_C(1) << first_dw;
      uint32_t old0, new0;
      memcpy(&old0, dst, 4);
      memcpy(&new0, pValues, 4);
      if (old0 == new0)
         return;
      changed_dwords = 1;
      memcpy(dst, &new0, 4);
   } else {
      desc->push_written_dwords |= UINT64_C(0x3) << first_dw;
      uint64_t old0, new0;
      memcpy(&old0, dst, 8);
      memcpy(&new0, pValues, 8);
      const uint64_t diff = old0 ^ new0;
      if (diff == 0)
         return;
      changed_dwords = hk_push_pair_changed_dwords(diff);
      memcpy(dst, &new0, 8);
   }

   hk_root_mark_push_dirty_mask(desc, changed_dwords << first_dw);
   desc->generation++;
   desc->root_value_gen++;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdPushConstants(VkCommandBuffer commandBuffer, VkPipelineLayout layout,
                    VkShaderStageFlags stageFlags, uint32_t offset,
                    uint32_t size, const void *pValues)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_cmd_push_constants_fast(cmd, stageFlags, offset, size, pValues);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdPushConstants2KHR(VkCommandBuffer commandBuffer,
                        const VkPushConstantsInfoKHR *pPushConstantsInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_cmd_push_constants_fast(cmd, pPushConstantsInfo->stageFlags,
                              pPushConstantsInfo->offset,
                              pPushConstantsInfo->size,
                              pPushConstantsInfo->pValues);
}

/* VK_EXT_descriptor_buffer */
VKAPI_ATTR void VKAPI_CALL
hk_CmdBindDescriptorBuffersEXT(
   VkCommandBuffer commandBuffer, uint32_t bufferCount,
   const VkDescriptorBufferBindingInfoEXT *pBindingInfos)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   /* Only vkCmdSetDescriptorBufferOffsets2EXT() reads these addresses, so a
    * deferred FS2CS draw keeps the sets it was recorded with. DXVK binds the
    * buffers in the primary again between vkCmdExecuteCommands() and
    * vkCmdEndRendering(). */

   /* Push descriptors keep their own command-buffer storage
    * (bufferlessPushDescriptors is true) and do not require or read a bound
    * push descriptor buffer. */
   assert(bufferCount <= HK_MAX_DESCRIPTOR_BUFFERS);
   for (uint32_t i = 0; i < bufferCount; i++) {
      cmd->state.descriptor_buffers[i] = pBindingInfos[i].address;
      cmd->state.descriptor_buffer_ends[i] = hk_descriptor_buffer_end(
         hk_cmd_buffer_device(cmd), pBindingInfos[i].address);
   }
}

/* Bind set s to `size` bytes of descriptors at `addr`. */
static void
hk_bind_buffer_set(struct hk_descriptor_state *desc,
                   const struct vk_pipeline_layout *pipeline_layout,
                   uint32_t s, uint64_t addr, uint32_t size)
{
   const uint32_t bit = BITFIELD_BIT(s);
   desc->root.sets[s] = addr;
   desc->set_sizes[s] = size;
   desc->sets[s] = NULL;
   desc->set_update_seq[s] = 0;
   desc->bound_sets_mask &= (uint16_t)~bit;
   desc->uab_sets_mask &= (uint16_t)~bit;
   desc->minmax_sets_mask &= (uint16_t)~bit;
   desc->border_sets_mask &= (uint16_t)~bit;
   desc->deferred_rgba4_sets_mask &= (uint16_t)~bit;
   desc->embedded_samplers_mask &= (uint16_t)~bit;
   desc->dynbuf_valid_mask &= (uint16_t)~bit;
   desc->sets_dirty |= bit;
   desc->fast_sets_dirty |= (uint16_t)bit;
   desc->push_active &= ~bit;
   desc->push_dirty &= ~bit;
   desc->buffer_active |= bit;
   if (desc->push[s])
      hk_push_descriptor_set_reset_upload(desc->push[s]);

   /* Descriptor-buffer layouts have no dynamic buffers. */
   desc->root.set_dynamic_buffer_start[s] =
      pipeline_layout->dynamic_descriptor_offset[s];
}

static bool
hk_set_descriptor_buffer_offsets(struct hk_cmd_buffer *cmd,
                                 struct hk_descriptor_state *desc,
                                 const VkSetDescriptorBufferOffsetsInfoEXT *info)
{
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, info->layout);
   bool changed = false;

   for (uint32_t i = 0; i < info->setCount; ++i) {
      const uint32_t s = info->firstSet + i;
      const struct hk_descriptor_set_layout *set_layout =
         pipeline_layout->set_layouts[s]
            ? vk_to_hk_descriptor_set_layout(pipeline_layout->set_layouts[s])
            : NULL;
      assert(info->pBufferIndices[i] < HK_MAX_DESCRIPTOR_BUFFERS);
      const uint64_t addr =
         cmd->state.descriptor_buffers[info->pBufferIndices[i]] +
         info->pOffsets[i];
      /* A layout may declare more descriptors than the buffer has. */
      const uint64_t end =
         cmd->state.descriptor_buffer_ends[info->pBufferIndices[i]];
      const uint32_t layout_B = set_layout ? set_layout->max_buffer_size : 0;
      const uint32_t size =
         end ? MIN2(layout_B, end > addr ? end - addr : 0) : layout_B;
      const uint32_t bit = BITFIELD_BIT(s);

      if ((desc->buffer_active & bit) && !(desc->push_active & bit) &&
          !(desc->embedded_samplers_mask & bit) &&
          desc->sets[s] == NULL && desc->root.sets[s] == addr &&
          desc->set_sizes[s] == size &&
          desc->root.set_dynamic_buffer_start[s] ==
             pipeline_layout->dynamic_descriptor_offset[s])
         continue;

      hk_bind_buffer_set(desc, pipeline_layout, s, addr, size);
      changed = true;
   }

   if (!changed)
      return false;

   hk_root_mark_sets_dirty(desc);
   desc->generation++;
   desc->non_push_generation++;
   desc->non_dynbuf_generation++;
   return true;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdSetDescriptorBufferOffsets2EXT(
   VkCommandBuffer commandBuffer,
   const VkSetDescriptorBufferOffsetsInfoEXT *pInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   if (pInfo->stageFlags & (VK_SHADER_STAGE_ALL_GRAPHICS |
                            VK_SHADER_STAGE_TASK_BIT_EXT |
                            VK_SHADER_STAGE_MESH_BIT_EXT))
      hk_fs2cs_before_state_change(cmd);

   if (pInfo->stageFlags & (VK_SHADER_STAGE_ALL_GRAPHICS |
                            VK_SHADER_STAGE_TASK_BIT_EXT |
                            VK_SHADER_STAGE_MESH_BIT_EXT)) {
      hk_cmd_mark_gfx_used(cmd);
      if (hk_set_descriptor_buffer_offsets(cmd, &cmd->state.gfx.descriptors, pInfo))
         hk_m5_pass_merge_note_set_bind(cmd);
   }

   if (pInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      cmd->used_cs = true;
      hk_set_descriptor_buffer_offsets(cmd, &cmd->state.cs.descriptors, pInfo);
   }

   if (pInfo->stageFlags & HK_RT_SHADER_STAGES) {
      cmd->used_rt = true;
      hk_set_descriptor_buffer_offsets(cmd, &cmd->rt.descriptors, pInfo);
   }
}

static bool
hk_bind_embedded_samplers(struct hk_cmd_buffer *cmd,
                          struct hk_descriptor_state *desc,
                          const VkBindDescriptorBufferEmbeddedSamplersInfoEXT *info)
{
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, info->layout);
   const struct hk_descriptor_set_layout *set_layout =
      vk_to_hk_descriptor_set_layout(pipeline_layout->set_layouts[info->set]);
   assert(set_layout->embedded_samplers != NULL);

   const uint32_t size = MAX2(set_layout->non_variable_descriptor_buffer_size,
                              HK_MIN_UBO_ALIGNMENT);
   uint64_t addr;
   if (likely(set_layout->embedded_samplers_bo != NULL)) {
      /* Retain the device-lifetime BO on the command buffer so the descriptors
       * remain valid even if the layout is destroyed before submission. */
      hk_cmd_buffer_retain_bo(cmd, set_layout->embedded_samplers_bo);
      addr = set_layout->embedded_samplers_bo->va->addr;
   } else {
      addr = hk_pool_upload(cmd, set_layout->embedded_samplers,
                            size, HK_MIN_UBO_ALIGNMENT);
   }

   const uint32_t s = info->set;
   const uint32_t bit = BITFIELD_BIT(s);
   const uint8_t bflags = set_layout->immutable_border_sampler_flags;
   if ((desc->buffer_active & bit) && !(desc->push_active & bit) &&
       (desc->embedded_samplers_mask & bit) &&
       !!(desc->minmax_sets_mask & bit) ==
          set_layout->has_minmax_immutable_sampler &&
       !!(desc->border_sets_mask & bit) ==
          !!(bflags & HK_BORDER_SAMPLER_CUSTOM) &&
       !!(desc->deferred_rgba4_sets_mask & bit) ==
          !!(bflags & HK_BORDER_SAMPLER_DEFERRED_RGBA4) &&
       desc->sets[s] == NULL && desc->root.sets[s] == addr &&
       desc->set_sizes[s] == size &&
       desc->root.set_dynamic_buffer_start[s] ==
          pipeline_layout->dynamic_descriptor_offset[s])
      return false;

   hk_bind_buffer_set(desc, pipeline_layout, s, addr, size);
   desc->embedded_samplers_mask |= (uint16_t)bit;
   if (unlikely(set_layout->has_minmax_immutable_sampler))
      desc->minmax_sets_mask |= (uint16_t)bit;
   if (unlikely(bflags & HK_BORDER_SAMPLER_CUSTOM))
      desc->border_sets_mask |= (uint16_t)bit;
   if (unlikely(bflags & HK_BORDER_SAMPLER_DEFERRED_RGBA4))
      desc->deferred_rgba4_sets_mask |= (uint16_t)bit;
   hk_root_mark_sets_dirty(desc);
   desc->generation++;
   desc->non_push_generation++;
   desc->non_dynbuf_generation++;
   return true;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBindDescriptorBufferEmbeddedSamplers2EXT(
   VkCommandBuffer commandBuffer,
   const VkBindDescriptorBufferEmbeddedSamplersInfoEXT *pInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   if (pInfo->stageFlags & (VK_SHADER_STAGE_ALL_GRAPHICS |
                            VK_SHADER_STAGE_TASK_BIT_EXT |
                            VK_SHADER_STAGE_MESH_BIT_EXT))
      hk_fs2cs_before_state_change(cmd);

   if (pInfo->stageFlags & (VK_SHADER_STAGE_ALL_GRAPHICS |
                            VK_SHADER_STAGE_TASK_BIT_EXT |
                            VK_SHADER_STAGE_MESH_BIT_EXT)) {
      hk_cmd_mark_gfx_used(cmd);
      if (hk_bind_embedded_samplers(cmd, &cmd->state.gfx.descriptors, pInfo))
         hk_m5_pass_merge_note_set_bind(cmd);
   }

   if (pInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      cmd->used_cs = true;
      hk_bind_embedded_samplers(cmd, &cmd->state.cs.descriptors, pInfo);
   }

   if (pInfo->stageFlags & HK_RT_SHADER_STAGES) {
      cmd->used_rt = true;
      hk_bind_embedded_samplers(cmd, &cmd->rt.descriptors, pInfo);
   }
}

static struct hk_push_descriptor_set *
hk_cmd_push_descriptors(struct hk_cmd_buffer *cmd,
                        struct hk_descriptor_state *desc, uint32_t set)
{
   assert(set < HK_MAX_SETS);
   if (unlikely(desc->push[set] == NULL)) {
      struct hk_cmd_pool *pool = hk_cmd_buffer_pool(cmd);
      if (pool->num_free_push_sets) {
         struct hk_push_descriptor_set *push =
            pool->free_push_sets[--pool->num_free_push_sets];
         pool->free_push_sets[pool->num_free_push_sets] = NULL;
         const uint32_t dirty =
            MIN2(MAX2(push->dirty_size, push->size), (uint32_t)sizeof(push->data));
         memset(push, 0, offsetof(struct hk_push_descriptor_set, data) + dirty);
         desc->push[set] = push;
      } else {
         desc->push[set] =
            vk_zalloc(&cmd->vk.pool->alloc, sizeof(*desc->push[set]), 8,
                      VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
         if (unlikely(desc->push[set] == NULL)) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            return NULL;
         }
      }
      desc->push[set]->data_dirty = true;
   }

   return desc->push[set];
}

static inline void
hk_cmd_finish_push_descriptors(struct hk_descriptor_state *desc, uint32_t set,
                               const struct hk_push_descriptor_set *push_set)
{
   const uint32_t bit = BITFIELD_BIT(set);
   const uint32_t size = MAX2(push_set->size, HK_MIN_UBO_ALIGNMENT);
   const uint8_t bflags = push_set->border_sampler_flags;
   if (!push_set->data_dirty && (desc->push_active & bit) &&
       !(desc->push_dirty & bit) &&
       !!(desc->minmax_sets_mask & bit) == push_set->has_minmax_sampler &&
       !!(desc->border_sets_mask & bit) ==
          !!(bflags & HK_BORDER_SAMPLER_CUSTOM) &&
       !!(desc->deferred_rgba4_sets_mask & bit) ==
          !!(bflags & HK_BORDER_SAMPLER_DEFERRED_RGBA4) &&
       push_set->last_gpu_addr != 0 &&
       desc->root.sets[set] == push_set->last_gpu_addr &&
       desc->set_sizes[set] == size)
      return;

   /* Pushing descriptors replaces whatever sets are bound */
   desc->sets[set] = NULL;
   desc->set_update_seq[set] = 0;
   desc->bound_sets_mask &= (uint16_t)~bit;
   desc->uab_sets_mask &= (uint16_t)~bit;
   desc->embedded_samplers_mask &= (uint16_t)~bit;
   if (unlikely(push_set->has_minmax_sampler))
      desc->minmax_sets_mask |= (uint16_t)bit;
   else
      desc->minmax_sets_mask &= (uint16_t)~bit;
   if (unlikely(bflags & HK_BORDER_SAMPLER_CUSTOM))
      desc->border_sets_mask |= (uint16_t)bit;
   else
      desc->border_sets_mask &= (uint16_t)~bit;
   if (unlikely(bflags & HK_BORDER_SAMPLER_DEFERRED_RGBA4))
      desc->deferred_rgba4_sets_mask |= (uint16_t)bit;
   else
      desc->deferred_rgba4_sets_mask &= (uint16_t)~bit;
   desc->dynbuf_valid_mask &= (uint16_t)~bit;
   desc->buffer_active &= ~bit;
   desc->push_dirty |= bit;
   desc->push_active |= bit;
}

/* Whether a descriptor of this type names an image view. */
static inline bool
hk_descriptor_type_has_image_view(VkDescriptorType type)
{
   return type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
          type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
          type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
          type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
}

/* AGX3 render pass continuation: the image views a graphics push descriptor
 * update writes (hk_m5_pass_merge_note_push()). */
static void
hk_m5_note_push_writes(struct hk_cmd_buffer *cmd, uint32_t count,
                       const VkWriteDescriptorSet *writes)
{
   const enum agx_chip chip = hk_cmd_buffer_device(cmd)->dev.chip;
   if (!hk_pass_merge_supported(chip))
      return;

   for (uint32_t i = 0; i < count; ++i) {
      if (!hk_descriptor_type_has_image_view(writes[i].descriptorType))
         continue;
      for (uint32_t j = 0; j < writes[i].descriptorCount; ++j) {
         VK_FROM_HANDLE(hk_image_view, iview,
                        writes[i].pImageInfo[j].imageView);
         if (iview)
            hk_m5_pass_merge_note_push(cmd, iview);
      }
   }
}

static void
hk_m5_note_push_template(struct hk_cmd_buffer *cmd,
                         const struct vk_descriptor_update_template *template,
                         const void *data)
{
   const enum agx_chip chip = hk_cmd_buffer_device(cmd)->dev.chip;
   if (!hk_pass_merge_supported(chip))
      return;

   for (uint32_t i = 0; i < template->entry_count; ++i) {
      const struct vk_descriptor_template_entry *entry = &template->entries[i];
      if (!hk_descriptor_type_has_image_view(entry->type))
         continue;
      for (uint32_t j = 0; j < entry->array_count; ++j) {
         const VkDescriptorImageInfo *info =
            (const void *)((const uint8_t *)data + entry->offset +
                           j * entry->stride);
         VK_FROM_HANDLE(hk_image_view, iview, info->imageView);
         if (iview)
            hk_m5_pass_merge_note_push(cmd, iview);
      }
   }
}

static void
hk_push_descriptor_set(struct hk_cmd_buffer *cmd,
                       struct hk_descriptor_state *desc,
                       const VkPushDescriptorSetInfoKHR *info)
{
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, info->layout);

   if (desc == &cmd->state.gfx.descriptors)
      hk_m5_note_push_writes(cmd, info->descriptorWriteCount,
                             info->pDescriptorWrites);

   struct hk_push_descriptor_set *push_set =
      hk_cmd_push_descriptors(cmd, desc, info->set);
   if (unlikely(push_set == NULL))
      return;

   struct hk_descriptor_set_layout *set_layout =
      vk_to_hk_descriptor_set_layout(pipeline_layout->set_layouts[info->set]);

   if (!hk_push_descriptor_set_update(push_set, set_layout,
                                      info->descriptorWriteCount,
                                      info->pDescriptorWrites)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (unlikely(push_set->has_alias_fd))
      hk_cmd_note_alias_fd(cmd);
   hk_cmd_finish_push_descriptors(desc, info->set, push_set);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdPushDescriptorSet2KHR(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetInfoKHR *pPushDescriptorSetInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   if (pPushDescriptorSetInfo->stageFlags & (VK_SHADER_STAGE_ALL_GRAPHICS |
       VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT))
      hk_fs2cs_flush_pending_draws(cmd);

   if (pPushDescriptorSetInfo->stageFlags & (VK_SHADER_STAGE_ALL_GRAPHICS |
       VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT)) {
      hk_cmd_mark_gfx_used(cmd);
      hk_push_descriptor_set(cmd, &cmd->state.gfx.descriptors,
                             pPushDescriptorSetInfo);
   }

   if (pPushDescriptorSetInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      cmd->used_cs = true;
      hk_push_descriptor_set(cmd, &cmd->state.cs.descriptors,
                             pPushDescriptorSetInfo);
   }

   if (pPushDescriptorSetInfo->stageFlags & HK_RT_SHADER_STAGES) {
      cmd->used_rt = true;
      hk_push_descriptor_set(cmd, &cmd->rt.descriptors,
                             pPushDescriptorSetInfo);
   }
}

void
hk_cmd_buffer_flush_push_descriptors(struct hk_cmd_buffer *cmd,
                                     struct hk_descriptor_state *desc)
{
   bool root_changed = false;

   u_foreach_bit(set_idx, desc->push_dirty) {
      struct hk_push_descriptor_set *push_set = desc->push[set_idx];
      /* Only the bytes the pushed layout uses; the rest is never read.
       * hk_push_descriptor_set_begin() keeps that within the storage. */
      STATIC_ASSERT(HK_MIN_UBO_ALIGNMENT <= HK_PUSH_DESCRIPTOR_SET_SIZE);
      const uint32_t size = MAX2(push_set->size, HK_MIN_UBO_ALIGNMENT);
      uint64_t push_set_addr;

      /* last_cpu_ptr is only populated when the backing command-pool allocation
       * is mapped CPU write-back (AGX_BO_WRITEBACK); write-combined allocations
       * leave it NULL so this path never reads back WC pages. When data_dirty
       * is false, push_set->data was proven unchanged on write and
       * last_gpu_addr can be reused directly on both WB and WC pools without a
       * full memcmp. */
      if (push_set->last_gpu_addr && push_set->last_size == size &&
          (!push_set->data_dirty ||
           (push_set->last_cpu_ptr &&
            memcmp(push_set->last_cpu_ptr, push_set->data, size) == 0))) {
         push_set->data_dirty = false;
         push_set_addr = push_set->last_gpu_addr;
      } else {
         bool cpu_cached = false;
         struct agx_ptr uploaded =
            hk_pool_alloc_cached(cmd, size, HK_MIN_UBO_ALIGNMENT, &cpu_cached);
         if (likely(uploaded.cpu != NULL)) {
            memcpy(uploaded.cpu, push_set->data, size);
            if (cpu_cached) {
               push_set->last_gpu_addr = uploaded.gpu;
               push_set->last_cpu_ptr = uploaded.cpu;
               push_set->last_size = size;
               push_set->data_dirty = false;
            } else {
               hk_push_descriptor_set_reset_upload(push_set);
            }
            push_set_addr = uploaded.gpu;
         } else {
            hk_push_descriptor_set_reset_upload(push_set);
            push_set_addr = 0;
         }
      }

      if (desc->root.sets[set_idx] != push_set_addr ||
          desc->set_sizes[set_idx] != size) {
         desc->root.sets[set_idx] = push_set_addr;
         desc->set_sizes[set_idx] = size;
         desc->fast_sets_dirty |= (uint16_t)BITFIELD_BIT(set_idx);
         root_changed = true;
      }
   }

   if (root_changed) {
      hk_root_mark_sets_dirty(desc);
      desc->generation++;
      desc->non_push_generation++;
      desc->non_dynbuf_generation++;
   }
   desc->push_dirty = 0;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdPushDescriptorSetWithTemplate2KHR(
   VkCommandBuffer commandBuffer, const VkPushDescriptorSetWithTemplateInfoKHR
                                     *pPushDescriptorSetWithTemplateInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_fs2cs_flush_pending_draws(cmd);
   VK_FROM_HANDLE(vk_descriptor_update_template, template,
                  pPushDescriptorSetWithTemplateInfo->descriptorUpdateTemplate);
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout,
                  pPushDescriptorSetWithTemplateInfo->layout);

   struct hk_descriptor_state *desc =
      hk_get_descriptors_state(cmd, template->bind_point);
   struct hk_push_descriptor_set *push_set = hk_cmd_push_descriptors(
      cmd, desc, pPushDescriptorSetWithTemplateInfo->set);
   if (unlikely(push_set == NULL))
      return;

   struct hk_descriptor_set_layout *set_layout = vk_to_hk_descriptor_set_layout(
      pipeline_layout->set_layouts[pPushDescriptorSetWithTemplateInfo->set]);

   if (desc == &cmd->state.gfx.descriptors)
      hk_m5_note_push_template(cmd, template,
                               pPushDescriptorSetWithTemplateInfo->pData);

   if (!hk_push_descriptor_set_update_template(
          push_set, set_layout, template,
          pPushDescriptorSetWithTemplateInfo->pData)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (unlikely(push_set->has_alias_fd))
      hk_cmd_note_alias_fd(cmd);
   hk_cmd_finish_push_descriptors(
      desc, pPushDescriptorSetWithTemplateInfo->set, push_set);
}

static uint64_t
hk_upload_native_spilled_rt_descs(struct hk_cmd_buffer *cmd)
{
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   uint8_t entries[HK_MAX_RTS][AGX_G17P_EMRT_DESCRIPTOR_SIZE] = {0};
   for (unsigned rt = 0; rt < render->color_att_count; ++rt) {
      if (!render->tilebuffer.spilled[rt])
         continue;
      const struct hk_image_view *view = render->color_att[rt].iview;
      if (!view || !view->planes[0].emrt_pbe_valid ||
          !view->planes[0].emrt_read_heap_index) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FORMAT_NOT_SUPPORTED);
         return 0;
      }
      memcpy(entries[rt], &view->planes[0].emrt_texture, 32);
      memcpy(entries[rt] + 32, &view->planes[0].emrt_pbe, 32);
      memcpy(entries[rt] + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET,
             &view->planes[0].emrt_read_heap_index, 4);
      memcpy(entries[rt] + AGX_G17P_SAMPLED_HEAP_INDEX_OFFSET,
             &view->planes[0].emrt_read_heap_index, 4);
      memcpy(entries[rt] + AGX_G17P_IMAGE_ATOMIC_SW_OFFSET,
             &view->planes[0].emrt_atomic_sw, 8);
      memcpy(entries[rt] + AGX_G17P_EMRT_ALIGNED_WIDTH_OFFSET,
             &view->planes[0].emrt_aligned_width, 4);
   }

   const size_t size = render->color_att_count * sizeof(entries[0]);
   __typeof__(cmd->state.gfx.g17p_spilled_rt_descs) *cached =
      &cmd->state.gfx.g17p_spilled_rt_descs;
   if (cached->valid && cached->color_att_count == render->color_att_count &&
       !memcmp(cached->entries, entries, size))
      return cached->pointer;

   const uint64_t address = hk_pool_upload(cmd, entries, size, 32);
   const uint64_t pointer = address ? hk_pool_upload(cmd, &address, 8, 8) : 0;
   if (pointer) {
      memcpy(cached->entries, entries, size);
      cached->address = address;
      cached->pointer = pointer;
      cached->color_att_count = render->color_att_count;
      cached->valid = true;
      cmd->g17p_gfx_caches_used = true;
   }
   return pointer;
}

void
hk_usc_upload_spilled_rt_descs(struct agx_usc_builder *b,
                               struct hk_cmd_buffer *cmd)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const unsigned generation =
      agx_chip_descriptor_generation(dev->dev.chip);

   if (!hk_native_pbe_hardware_supported(generation)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   const unsigned texture_size = hk_texture_descriptor_size(generation);
   const unsigned pbe_size = hk_pbe_descriptor_size(generation);
   const unsigned pair_size = texture_size + pbe_size;

   /* Upload texture/PBE descriptors for each render target so we can clear
    * spilled render targets.
    */
   struct agx_ptr descs =
      hk_pool_alloc(cmd, pair_size * render->color_att_count, 64);
   uint8_t *desc = descs.cpu;
   if (!desc)
      return;

   for (unsigned i = 0; i < render->color_att_count; ++i) {
      struct hk_image_view *iview = render->color_att[i].iview;
      if (!iview) {
         /* XXX: probably should emit a null descriptor here...? */
         continue;
      }

      if (!iview->planes[0].emrt_pbe_valid) {
         vk_command_buffer_set_error(&cmd->vk,
                                     VK_ERROR_FORMAT_NOT_SUPPORTED);
         return;
      }

      memcpy(desc + i * pair_size, &iview->planes[0].emrt_texture,
             texture_size);
      memcpy(desc + i * pair_size + texture_size,
             &iview->planes[0].emrt_pbe, pbe_size);
   }

   /* Bind the base as u0_u1 for bindless access */
   uint64_t ptr_va = hk_pool_upload(cmd, &descs.gpu, 8, 8);
   cmd->state.gfx.g17p_spilled_rt_descs.pointer = ptr_va;
   agx_usc_uniform(b, 0, 4, ptr_va);
}

void
hk_reserve_scratch_slow(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        struct hk_shader *s)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   uint32_t max_scratch_size =
      MAX2(s->b.info.scratch_size, s->b.info.preamble_scratch_size);

   unsigned preamble_size = (s->b.info.preamble_scratch_size > 0) ? 1 : 0;

   /* Note: this uses the hardware stage, not the software stage */
   if (!hk_device_alloc_scratch(dev, s->b.info.stage, max_scratch_size)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   perf_debug(cmd, "Reserving %u (%u) bytes of scratch for stage %s",
              s->b.info.scratch_size, s->b.info.preamble_scratch_size,
              _mesa_shader_stage_to_abbrev(s->b.info.stage));

   switch (s->b.info.stage) {
   case MESA_SHADER_FRAGMENT:
      cs->scratch.fs.main = true;
      cs->scratch.fs.preamble = MAX2(cs->scratch.fs.preamble, preamble_size);
      break;
   case MESA_SHADER_VERTEX:
      cs->scratch.vs.main = true;
      cs->scratch.vs.preamble = MAX2(cs->scratch.vs.preamble, preamble_size);
      break;
   default:
      cs->scratch.cs.main = true;
      cs->scratch.cs.preamble = MAX2(cs->scratch.cs.preamble, preamble_size);
      break;
   }
}

static inline const struct hk_shader *
hk_bound_hw_vs_or_null(struct hk_graphics_state *gfx)
{
   return (gfx->shaders[MESA_SHADER_VERTEX] || gfx->shaders[MESA_SHADER_MESH])
             ? hk_bound_hw_vs(gfx)
             : NULL;
}

static inline bool
hk_g17p_basic_fragment_layout(const struct hk_device *dev,
                              const struct hk_cmd_buffer *cmd)
{
   const struct agx_tilebuffer_layout *tib = &cmd->state.gfx.render.tilebuffer;
   if (likely(tib->nr_samples <= 1))
      return cmd->state.gfx.render.g17p_rt0_layout_supported;
   if (agx_chip_hal300_path(dev->dev.chip)) {
      return (tib->nr_samples == 2 || tib->nr_samples == 4 ||
              (agx_chip_g17_m5(dev->dev.chip) && tib->nr_samples == 8)) &&
             (tib->tile_size == 32 * 32 || tib->tile_size == 32 * 16 ||
              tib->tile_size == 16 * 16) &&
             tib->sample_size_B >= 8 && !(tib->sample_size_B & 7) &&
             tib->sample_size_B <= tib->max_sample_size_B &&
             tib->nr_samples * tib->tile_size <= tib->max_samples_per_tile &&
             tib->sample_size_B * tib->nr_samples * tib->tile_size <=
                tib->max_bytes_per_tile;
   }
   return cmd->state.gfx.render.g17p_rt0_layout_supported;
}

/* Keep native interpolation bounded to the f32 UVS layout already supported
 * by hk_agx3_g17p_vertex_program_info: position plus up to 64 user words.
 * The HAL200 varying table uses the same CF entry encoding for
 * smooth, linear and flat inputs, including their mixture in one shader.
 * Flat inputs select C. Native G17P Point and Triangle pipelines have identical
 * complete fragment text for flat vec2/vec3/vec4 inputs. The provoking selector
 * is topology-independent, so line lists and strips use the same witnessed
 * first/last selector values as triangles. First-provoking fans use their
 * dedicated selector and the fragment shader's draw-root B/C coefficient
 * choice. Position Z and reciprocal W use native coefficient sources.
 */
static bool
hk_g17p_smooth_varyings_supported_uncached(struct hk_cmd_buffer *cmd,
                                          const struct hk_linked_shader *linked)
{
   if (!linked)
      return false;
   const struct agx_varyings_fs *cf = &linked->b.cf;
   if (cf->nr_bindings == 0)
      return cf->nr_cf == 0;

   /* The coefficients describe the hardware vertex program the draw
    * launches: the API vertex shader, the post-tessellation vertex program,
    * or the geometry raster-copy variant. */
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const bool mesh=gfx->shaders[MESA_SHADER_MESH]!=NULL;
   const struct hk_shader *vs =
      (gfx->shaders[MESA_SHADER_VERTEX]||mesh) ? hk_bound_hw_vs(gfx) : NULL;
   if (!vs || cf->nr_bindings > HK_AGX3_G17P_MAX_COEFFICIENTS ||
       cf->nr_cf > HK_AGX3_G17P_MAX_COEFFICIENTS ||
       ((!mesh || vs->info.stage!=MESA_SHADER_MESH) &&
        vs->agx3_vdm_state_update.source_layout !=
          AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT) ||
       vs->info.uvs.user_size > HK_MAX_INTERPOLATED_WORDS)
      return false;

   unsigned next_cf = 0;
   bool has_rhw = false, has_z = false;
   unsigned user_bindings = 0;
   for (unsigned i = 0; i < cf->nr_bindings; ++i) {
      const struct agx_cf_binding *b = &cf->bindings[i];
      if (b->count == 0 || b->count > 4 || b->cf_base != next_cf)
         return false;
      if (!b->smooth) {
         const bool point = gfx->topology == AGX_PRIMITIVE_POINTS &&
                            gfx->provoking == 0;
         const bool line =
            (gfx->topology == AGX_PRIMITIVE_LINES ||
             gfx->topology == AGX_PRIMITIVE_LINE_STRIP) &&
            (gfx->provoking == 0 || gfx->provoking == 2);
         const bool triangle =
            (gfx->topology == AGX_PRIMITIVE_TRIANGLES ||
             gfx->topology == AGX_PRIMITIVE_TRIANGLE_STRIP) &&
            (gfx->provoking == 0 || gfx->provoking == 2);
         const bool fan = gfx->topology == AGX_PRIMITIVE_TRIANGLE_FAN &&
                          (gfx->provoking == 1 || gfx->provoking == 2);
         if (b->perspective || b->barycentric ||
             (!point && !line && !triangle && !fan))
            return false;
      }
      if (b->slot == VARYING_SLOT_POS) {
         /* System coefficients precede user coefficients: optional W,
          * then optional Z. agx_link_varyings assigns native Z source1. */
         if (user_bindings || b->count != 1 || b->perspective || !b->smooth)
            return false;
         if (b->offset == 3) {
            if (i != 0 || has_rhw || has_z)
               return false;
            has_rhw = true;
         } else if (b->offset == 2) {
            if (has_z || !cf->reads_z)
               return false;
            has_z = true;
         } else {
            return false;
         }
      } else {
         /* Fragment layer and gl_ViewportIndex are ordinary flat varyings
          * that the vertex shader also writes out as user words. Clip-distance
          * inputs use the compiler's compact coefficient layout while the
          * fixed-function clipper consumes the same VS output, and
          * cull-distance inputs have slots of their own. Cull-distance
          * emulation similarly links the VS-generated CULL_PRIMITIVE words
          * into its FS prolog as noperspective coefficients. */
         const bool cull_slot =
            b->slot == VARYING_SLOT_CULL_PRIMITIVE ||
            b->slot == VARYING_SLOT_CULL_PRIMITIVE + 1;
         const bool clip_slot = b->slot >= VARYING_SLOT_CLIP_DIST0 &&
                                b->slot <= VARYING_SLOT_CULL_DIST1;
         /* gl_PrimitiveID that the hardware vertex program does not write is
          * not a UVS word at all: agx_link_varyings_vs_fs() gives its binding
          * AGX_COEFFICIENT_SOURCE_PRIMITIVE_ID and asks the VDM to generate
          * the value, which hk_flush_dynamic_state() already plumbs through
          * generate_primitive_id. Admit it as a system coefficient beside
          * FragCoord Z and 1/W -- scalar, flat, and indexing no vertex
          * output.
          *
          * One that it writes is a flat user word and links like any other
          * below. Mesh shaders write one, and so do evaluation shaders, the
          * patch index (poly_nir_write_tes_patch_id()), and geometry shaders:
          * the application's, and those that the driver adds, which pass on
          * that index. */
         const bool primitive_id = b->slot == VARYING_SLOT_PRIMITIVE_ID;
         if (primitive_id &&
             (b->count != 1 || b->offset != 0 || b->smooth || b->perspective))
            return false;
         if (primitive_id &&
             !gfx->linked_varyings.slots[VARYING_SLOT_PRIMITIVE_ID]) {
            ++user_bindings;
            next_cf += b->count;
            continue;
         }
         /* gl_PointCoord is the third hardware-generated coefficient source,
          * beside FragCoord Z and gl_PrimitiveID: nir_lower_sysvals_to_varyings
          * turns the system value into a VARYING_SLOT_PNTC input and
          * agx_link_varyings_vs_fs() gives that binding
          * AGX_COEFFICIENT_SOURCE_POINT_COORD with base slot 0, so it indexes
          * no vertex output and needs no UVS word. The rasterizer supplies the
          * sprite UV, selected by the Object Type nibble that
          * translate_object_type() already sets to POINT_SPRITE_UV01 for point
          * topology and that hk_g17p_emit_native_bind_tail() already packs into
          * both face words. The CF entry is the same 4-byte encoding HAL200
          * updateVaryingTable consumes for every other source, so nothing else
          * in the native tail changes.
          *
          * agx_link_varyings_vs_fs() asserts base offset 0 and overwrites the
          * base slot, so a binding starting at .y has no correct encoding on
          * any chip. The compiler starts it at .x even if the shader reads only
          * .y (assign_coefficient_regs()).
          *
          * The CF entry carries no topology or provoking selector, so this is
          * not gated on point topology: a dynamic-topology pipeline may bind
          * the same fragment shader for a triangle draw, where Vulkan leaves
          * gl_PointCoord undefined. Refusing there would turn a legal draw
          * into VK_ERROR_FEATURE_NOT_PRESENT for no conformance gain. */
         if (b->barycentric) {
            if (b->offset != 0 || b->count != 2 || !b->smooth ||
                (b->perspective && !has_rhw))
               return false;
            ++user_bindings;
            next_cf += b->count;
            continue;
         }
         if (b->slot == VARYING_SLOT_PNTC) {
            if (b->offset != 0 || b->count > 2 || !b->smooth ||
                (b->perspective && !has_rhw))
               return false;
            ++user_bindings;
            next_cf += b->count;
            continue;
         }
         /* A full vertex interface omits the synthetic Layer
          * (hk_lower_hw_vs()). The linker leaves its scalar binding at slot
          * zero (RHW), and the fragment shader selects zero using the absent
          * Layer UVS index. Do not admit missing user varyings or a malformed
          * Layer binding. */
         if (b->slot == VARYING_SLOT_LAYER && !mesh &&
             vs->info.default_layer_zero &&
             !gfx->linked_varyings.slots[VARYING_SLOT_LAYER] &&
             !vs->info.uvs.components[VARYING_SLOT_LAYER] &&
             vs->info.uvs.user_size == HK_MAX_INTERPOLATED_WORDS &&
             b->count == 1 && !b->offset && !b->smooth && !b->perspective) {
            ++user_bindings;
            ++next_cf;
            continue;
         }
         const bool primitive_page = mesh &&
            vs->info.uvs.mesh_primitive_page &&
            b->slot == AGX_MESH_PRIMITIVE_PAGE_SLOT &&
            b->count == vs->info.uvs.components[AGX_MESH_PRIMITIVE_PAGE_SLOT] &&
            b->count >= 1 && b->count <= 2 &&
            b->offset == 0 && !b->smooth && !b->perspective;
         const bool stipple_slot =
            b->slot == AGX_LINE_STIPPLE_SLOT && b->offset == 0 &&
            b->count == 2 && !b->smooth && !b->perspective;
         const bool user_slot = primitive_page || primitive_id ||
                                stipple_slot ||
                                (b->slot >= VARYING_SLOT_VAR0 &&
                                 b->slot <= VARYING_SLOT_VAR31) ||
                                b->slot == VARYING_SLOT_LAYER ||
                                b->slot == VARYING_SLOT_VIEWPORT || clip_slot ||
                                cull_slot ||
                                /* PerVertexKHR vertex indices (flat) and
                                 * barycentric weights */
                                b->slot == POLY_VERTEX_INDEX_SLOT ||
                                b->slot == POLY_BARYCENTRIC_SLOT ||
                                b->slot == POLY_BARYCENTRIC_NOPERSPECTIVE_SLOT;
         if (!user_slot || (cull_slot && (b->perspective || !b->smooth)) ||
             (b->perspective && !has_rhw))
            return false;
         ++user_bindings;
         if (!hk_g17p_user_varying_binding_fits(
                b->offset, b->count, vs->info.uvs.components[b->slot],
                gfx->linked_varyings.slots[b->slot], vs->info.uvs.size))
            return false;
      }
      next_cf += b->count;
   }
   return (user_bindings || has_rhw || has_z) &&
          has_z == cf->reads_z && next_cf == cf->nr_cf;
}

/* Evaluated for every draw that republishes its fragment program. The
 * answer depends only on the linked fragment coefficients, the hardware
 * vertex shader's outputs, the topology, the provoking vertex and the
 * current linked_varyings slot table, so remember the last evaluation. */
bool
hk_g17p_smooth_varyings_supported(struct hk_cmd_buffer *cmd,
                                 const struct hk_linked_shader *linked)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_shader *vs = hk_bound_hw_vs_or_null(gfx);
   const bool use_memo = linked && vs && gfx->linked_varyings_vs == vs;
   const bool mesh = gfx->shaders[MESA_SHADER_MESH] != NULL;
   unsigned slot = 0;
   if (likely(use_memo)) {
      static_assert(HK_G17P_SMOOTH_MEMO_SLOTS == 64u,
                    "smooth memo slot hash assumes 64 slots");
      uint64_t mix = (uintptr_t)linked ^
                     ((uintptr_t)vs * UINT64_C(0x9e3779b97f4a7c15));
      mix ^= mix >> 30;
      mix *= UINT64_C(0xbf58476d1ce4e5b9);
      mix ^= mix >> 27;
      mix *= UINT64_C(0x94d049bb133111eb);
      mix ^= mix >> 31;
      slot = (unsigned)(mix & (HK_G17P_SMOOTH_MEMO_SLOTS - 1u));
      if (gfx->g17p_smooth_memo_valid_mask & BITFIELD64_BIT(slot)) {
         const __typeof__(gfx->g17p_smooth_memo[0]) *memo =
            &gfx->g17p_smooth_memo[slot];
         if (memo->linked == linked && memo->vs == vs &&
             memo->fs_flat == gfx->linked_varyings_flat &&
             memo->fs_linear == gfx->linked_varyings_linear &&
             memo->topology == gfx->topology &&
             memo->provoking == gfx->provoking && memo->mesh == mesh)
            return memo->result;
      }
   }

   const bool result = hk_g17p_smooth_varyings_supported_uncached(cmd, linked);
   if (likely(use_memo)) {
      gfx->g17p_smooth_memo[slot] = (__typeof__(gfx->g17p_smooth_memo[0])){
         .linked = linked,
         .vs = vs,
         .fs_flat = gfx->linked_varyings_flat,
         .fs_linear = gfx->linked_varyings_linear,
         .topology = (uint8_t)gfx->topology,
         .provoking = (uint8_t)gfx->provoking,
         .mesh = mesh,
         .result = result,
      };
      gfx->g17p_smooth_memo_valid_mask |= BITFIELD64_BIT(slot);
      cmd->g17p_gfx_caches_used = true;
   }
   return result;
}

static bool
hk_g17p_basic_graphics_program_supported(struct hk_cmd_buffer *cmd,
                                         struct hk_shader *s,
                                         struct hk_linked_shader *linked)
{
   const bool native_spills = s->info.stage == MESA_SHADER_FRAGMENT &&
      agx_tilebuffer_spills(&cmd->state.gfx.render.tilebuffer);
   /* First native CProg qualification covers the imported-input region.
    * Local/spill frame use needs its own native metadata witnesses before
    * admission. This is not a fallback:
    * a candidate outside the bounded protocol is refused. */
   /* Every G17P hardware vertex program (API VS, GS raster and native TES
    * variants) is compiled with a native CProg when anything is hoistable;
    * its VertexProgramVariant carries the TI counts. The stage branches
    * below still require that variant. */
   const bool native_preamble =
      (s->b.info.stage == MESA_SHADER_VERTEX ||
       s->info.stage == MESA_SHADER_FRAGMENT) &&
      hk_g17p_native_cprog_qualified(&s->b.info);
   const uint32_t max_scratch_B = hk_graphics_max_scratch_B(
      &hk_cmd_buffer_device(cmd)->dev, s->b.info.stage);
   if (!linked || !linked->b.bo || !linked->b.bo->va || linked->b.size == 0 ||
       linked->b.size > UINT32_MAX || (s->b.info.has_preamble && !native_preamble) ||
       MAX2(s->b.info.scratch_size, s->b.info.agx3_spectpr_scratch_size) >
          max_scratch_B ||
       (s->b.info.preamble_scratch_size != 0 && !native_preamble) ||
       MAX2(linked->b.scratch_size, linked->b.agx3_spectpr_scratch_size) >
          max_scratch_B ||
       s->b.info.texture_state_count != 0 ||
       (s->b.info.sampler_state_count != 0 &&
        !(s->info.agx3_indexed_sampler_valid &&
          s->b.info.sampler_state_count == 1)) ||
       s->b.info.uses_sampler_heap ||
       (linked->b.uses_txf && !s->info.agx3_indexed_sampler_valid && !native_spills) ||
       s->info.set_count > HK_AGX3_G17P_MAX_ROOT_SETS) {
      mesa_loge_once(
         "G17P graphics program refused: linked=%u bo=%u va=%u size=%zu "
         "preamble=%u scratch=%u/%u/%u textures=%u samplers=%u "
         "indexed_sampler=%u sampler_heap=%u txf=%u sets=%u",
         linked != NULL, linked && linked->b.bo != NULL,
         linked && linked->b.bo && linked->b.bo->va != NULL,
         linked ? linked->b.size : 0, s->b.info.has_preamble,
         s->b.info.scratch_size, s->b.info.preamble_scratch_size,
         linked ? linked->b.scratch_size : 0,
         s->b.info.texture_state_count, s->b.info.sampler_state_count,
         s->info.agx3_indexed_sampler_valid, s->b.info.uses_sampler_heap,
         linked ? linked->b.uses_txf : 0, s->info.set_count);
      return false;
   }

   if (s->info.stage == MESA_SHADER_VERTEX) {
      const unsigned nr_attribs = DIV_ROUND_UP(
         BITSET_LAST_BIT(s->info.vs.attrib_components_read), 4);
      /* Software indexing is admitted when the bound program is still the
       * hardware vertex shader and only fetches its own indices, which is
       * what an adjacency topology without a geometry shader compiles to.
       * Its extra state is the VERTEX_PARAMS uniform, which
       * hk_flush_dynamic_state() already uploads for exactly this case. The
       * geometry and tessellation shape, where the software vertex shader
       * runs as a compute kernel, stays refused. */
      const bool ok =
         (!linked->sw_indexing || linked->sw_indexing_hw_vs) &&
         nr_attribs <= AGX_MAX_VBUFS &&
         s->agx3_vdm_state_update.source_layout ==
            AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT;

      if (!ok) {
         mesa_loge_once("G17P graphics program refused: stage=vs "
                        "sw_indexing=%u attribs=%u/%u source_layout=%u "
                        "(want %u)",
                        linked->sw_indexing, nr_attribs, AGX_MAX_VBUFS,
                        (unsigned)s->agx3_vdm_state_update.source_layout,
                        (unsigned)
                        AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT);
      }

      return ok;
   }

   /* The raster variant produced by poly_nir_lower_gs is a hardware vertex
    * program while retaining the API geometry stage in hk_shader_info.  It
    * pulls generated vertices through the root ABI rather than vertex
    * attributes, then performs the XFB stores before rasterization.  The
    * post-tessellation vertex program likewise keeps the evaluation stage and
    * reads the control shader's outputs through the root ABI. */
   if ((s->info.stage == MESA_SHADER_GEOMETRY ||
        s->info.stage == MESA_SHADER_TESS_EVAL) &&
       s->b.info.stage == MESA_SHADER_VERTEX) {
      const bool ok =
         !linked->sw_indexing &&
         s->agx3_vdm_state_update.source_layout ==
            AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT;

      if (!ok) {
         mesa_loge_once("G17P graphics program refused: stage=gs-raster "
                        "sw_indexing=%u source_layout=%u (want %u)",
                        linked->sw_indexing,
                        (unsigned)s->agx3_vdm_state_update.source_layout,
                        (unsigned)
                        AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT);
      }

      return ok;
   }

   if (s->info.stage != MESA_SHADER_FRAGMENT) {
      mesa_loge_once("G17P graphics program refused: stage=%u has no native "
                     "G17P graphics path (sw stage %u, hw stage %u)",
                     (unsigned)s->info.stage, (unsigned)s->info.stage,
                     (unsigned)s->b.info.stage);
      return false;
   }

   {
      const bool smooth = hk_g17p_smooth_varyings_supported(cmd, linked);
      /* The narrow RT0 colour-link layout is a G17G witness-profile guard.
       * The G18G general path binds any tile layout through the general
       * graphics core and the separately validated EEOT, so it is not a
       * composer constraint there. */
      const struct hk_device *dev = hk_cmd_buffer_device(cmd);
      const bool layout =
         agx_chip_is_agx3d(dev->dev.chip) ||
         hk_g17p_basic_fragment_layout(dev, cmd);

      if (!smooth || !layout) {
         mesa_loge_once("G17P graphics program refused: stage=fs "
                        "smooth_varyings=%u basic_fragment_layout=%u",
                        smooth, layout);
      }

      return smooth && layout;
   }
}

/*
 * Every uniform range hk_g17p_graphics_uniform_ranges() below can emit, by the
 * branch that emits it. A vertex program can request all of the first block;
 * a fragment program the second. Keeping the budget derived from this instead
 * of hand-set is what stops a legal program from being refused fail-closed --
 * a budget of five silently refused every Firefox/Zink vertex program that
 * sampled a texture and promoted a constant.
 */
#define HK_G17P_VERTEX_RANGES                                                  \
   (2 /* attribute bases and clamps */ + 1 /* draw parameters */ +             \
    1 /* draw ID */ + 1 /* indexed sampler heap */ + 1 /* root */ +            \
    1 /* promoted constants */ +                                               \
    1 /* Gen1 ray query block or results of a hoisted preamble, never both:    \
       * a preamble of a shader with ray queries is not hoistable */)
/* The compiler counts the ranges of its uniform DMA spans, two for a buffer
 * span: its buffer part and a zero-page tail
 * (hk_g17p_graphics_uniform_ranges()). */
#define HK_G17P_DMA_RANGES AGX3_UNIFORM_DMA_MAX_RANGES

#define HK_G17P_FRAGMENT_RANGES                                                \
   (1 /* blend constants */ + 1 /* combined sampler heap */ +                  \
    1 /* indexed sampler heap */ + 1 /* root */ + 1 /* promoted constants */ + \
    1 /* native spill table */ + 1 /* Gen1 ray query block */)

#define HK_G17P_MESH_RANGES                                                    \
   (1 /* indexed sampler heap */ + 1 /* mesh launch index */ + 1 /* root */ +  \
    1 /* promoted constants */)

static_assert(HK_AGX3_G17P_GRAPHICS_MAX_RANGES >=
                    HK_G17P_VERTEX_RANGES + HK_G17P_DMA_RANGES &&
                 HK_AGX3_G17P_GRAPHICS_MAX_RANGES >=
                    HK_G17P_FRAGMENT_RANGES + HK_G17P_DMA_RANGES &&
                 HK_AGX3_G17P_GRAPHICS_MAX_RANGES >=
                    HK_G17P_MESH_RANGES + HK_G17P_DMA_RANGES,
              "the graphics range budget must cover every range "
              "hk_g17p_graphics_uniform_ranges() can emit, or a legal "
              "program is refused and ranges[] is written past its end");
static_assert(HK_IOTO_PATCH_MAX_RANGES >= HK_AGX3_G17P_GRAPHICS_MAX_RANGES &&
                 AGX3D_IOTO_PATCH_MAX_RANGES >=
                    HK_AGX3_G17P_GRAPHICS_MAX_RANGES,
              "every graphics range layout needs a patchable loader");

/*
 * Record how many uniform ranges the collector had already committed when it
 * refused. Without it the refusal diagnostic cannot distinguish "this program
 * needs more ranges than the budget allows" from the several structural
 * rejections that share the same message, which is exactly the ambiguity that
 * made the Firefox hardware refusal unreadable.
 */
static bool
hk_g17p_graphics_ranges_refused(size_t *range_count, size_t count)
{
   *range_count = count;
   return false;
}

/*
 * AGX_G17P_UNIFORM_DMA sources its span from a pointer uniform: either the
 * root table (a root-relative address, so it follows the root's identity) or
 * a descriptor-set pointer.  For a set pointer the span address is the set's
 * address *value*, copied from the CPU-side root when the launch program is
 * built.  A program reused on root identity alone (the exact-last cache, a
 * program prepared at vkCmdBindPipeline, or the bind tail that embeds it)
 * therefore keeps reading the set that was bound when it was built.
 * Minecraft binds its pipeline before its descriptor sets, so every draw
 * after a pipeline switch read the previous pipeline's set: wrong UBOs,
 * wrong colours, and UBO-bounded loops that never terminate.
 *
 * Return that value (0 when the span is root-relative or absent) so every
 * reuse path can require it to be unchanged.
 */
int8_t
hk_g17p_dma_set_index(const struct hk_shader *s)
{
   static_assert(HK_MAX_SETS <= INT8_MAX,
                 "descriptor set index fits in int8_t");
   if (!s)
      return -1;

   const unsigned root_uniform = s->info.agx3_root_uniform;
   for (unsigned i = 0; i < s->b.info.agx3_uniform_dma_count; ++i) {
      const struct agx3_uniform_dma_span *span =
         &s->b.info.agx3_uniform_dma[i];
      const unsigned pointer = span->pointer;
      if (span->source != AGX3_UNIFORM_DMA_POINTER ||
          pointer == root_uniform || pointer < root_uniform + 4 ||
          (pointer - root_uniform - 4) % 4 != 0 ||
          (pointer - root_uniform - 4) / 4 >= HK_MAX_SETS)
         continue;

      /* The compiler copies through at most one set pointer. */
      return (int8_t)((pointer - root_uniform - 4) / 4);
   }
   return -1;
}

uint64_t
hk_g17p_dma_set_base(const struct hk_cmd_buffer *cmd,
                     const struct hk_shader *s)
{
   return hk_g17p_dma_set_base_from_index(cmd, hk_g17p_dma_set_index(s));
}

/* The buffer descriptor an AGX3_UNIFORM_DMA_BUFFER span names, as the root
 * this draw publishes (set < 0) or the descriptor set bound or pushed at
 * `set` holds it. The shader was compiled for a static layout of that set
 * (agx_shader_key::g17p_dma_static_set_mask), so its contents cannot change
 * before the launch runs. An unbound set reads as a null buffer. */
static ALWAYS_INLINE bool
hk_g17p_dma_buffer_in_inline(const struct hk_descriptor_state *desc, int set,
                             unsigned descriptor_B,
                             struct hk_buffer_address *buffer)
{
   const void *table;
   size_t table_B;
   if (set < 0) {
      const unsigned buffers_B = hk_root_descriptor_offset(dynamic_buffers);
      if (unlikely(descriptor_B < buffers_B ||
                   descriptor_B + sizeof(*buffer) >
                      buffers_B + sizeof(desc->root.dynamic_buffers)))
         return false;
      table = &desc->root;
      table_B = sizeof(desc->root);
   } else if (unlikely(desc->buffer_active & BITFIELD_BIT(set))) {
      /* Descriptor buffers are never static (hk_static_set_mask()). */
      return false;
   } else if (unlikely(desc->push_active & BITFIELD_BIT(set))) {
      if (unlikely(!desc->push[set]))
         return false;
      table = desc->push[set]->data;
      table_B = sizeof(desc->push[set]->data);
   } else if (likely(desc->sets[set])) {
      table = desc->sets[set]->mapped_ptr;
      table_B = desc->sets[set]->size;
   } else {
      *buffer = (struct hk_buffer_address){0};
      return true;
   }

   if (unlikely(descriptor_B + sizeof(*buffer) > table_B))
      return false;
   memcpy(buffer, (const uint8_t *)table + descriptor_B, sizeof(*buffer));
   return true;
}

bool
hk_g17p_dma_buffer_in(const struct hk_descriptor_state *desc, int set,
                      unsigned descriptor_B, struct hk_buffer_address *buffer)
{
   return hk_g17p_dma_buffer_in_inline(desc, set, descriptor_B, buffer);
}

/* The buffer descriptor of a uniform DMA span from the descriptors bound
 * at bind_point. */
static bool
hk_g17p_dma_buffer(const struct hk_cmd_buffer *cmd,
                   VkPipelineBindPoint bind_point, int set,
                   unsigned descriptor_B, struct hk_buffer_address *buffer)
{
   const struct hk_descriptor_state *desc =
      bind_point == VK_PIPELINE_BIND_POINT_COMPUTE ? &cmd->state.cs.descriptors
                                                   : &cmd->state.gfx.descriptors;
   return hk_g17p_dma_buffer_in_inline(desc, set, descriptor_B, buffer);
}

/* Native compute IOTO reads immutable addresses when the launch runs, as
 * the original constant loads did. Buffer descriptors are eligible only for
 * layouts whose contents cannot be updated after recording (compiler mask).
 * Every dispatch resolves the currently bound compute descriptor state; no
 * pointer-value cache or GPU prepass is introduced. */
bool
hk_m5_compute_uniform_dma_ranges_for_bind_point(
   struct hk_cmd_buffer *cmd, VkPipelineBindPoint bind_point,
   const struct hk_root_descriptor_table *root_override,
   const struct hk_shader *s, uint64_t root_ptr,
   struct agx3_ioto_uniform_range *ranges, size_t capacity, size_t *count)
{
   if (!cmd || !s || !ranges || !count || *count > capacity)
      return false;
   const struct hk_descriptor_state *desc =
      hk_get_descriptors_state(cmd, bind_point);
   const unsigned root = s->info.agx3_root_uniform;
   for (unsigned i = 0; i < s->b.info.agx3_uniform_dma_count; ++i) {
      const struct agx3_uniform_dma_span *span = &s->b.info.agx3_uniform_dma[i];
      const unsigned pointer = span->pointer;
      const int set = pointer == root ? -1
         : pointer >= root + 4 && (pointer - root - 4) % 4 == 0 &&
           (pointer - root - 4) / 4 < HK_MAX_SETS
            ? (int)(pointer - root - 4) / 4 : -2;
      if (set == -2 || (span->dest & 1) || (span->halfs & 1) ||
          (span->offset_B & 3) || *count >= capacity)
         return false;
      if (span->source == AGX3_UNIFORM_DMA_BUFFER) {
         struct hk_buffer_address buffer;
         if (!hk_g17p_dma_buffer(cmd, bind_point, set,
                                span->descriptor_B, &buffer))
            return false;
         const uint64_t size_B = (uint64_t)buffer.size & ~UINT64_C(3);
         const unsigned covered = size_B > span->offset_B
            ? MIN2(span->halfs, (size_B - span->offset_B) / 2) : 0;
         if (covered) {
            const uint64_t address = buffer.base_addr + span->offset_B;
            if (address & 3)
               return false;
            ranges[(*count)++] = (struct agx3_ioto_uniform_range){
               .start_halfs = span->dest, .size_halfs = covered,
               .address = address,
            };
         }
         if (covered < span->halfs) {
            if (*count >= capacity)
               return false;
            ranges[(*count)++] = (struct agx3_ioto_uniform_range){
               .start_halfs = span->dest + covered,
               .size_halfs = span->halfs - covered,
               .address = AGX_ZERO_PAGE_ADDRESS,
            };
         }
      } else if (span->source == AGX3_UNIFORM_DMA_POINTER) {
         const uint64_t base =
            set < 0 ? root_ptr
                    : (root_override ? root_override->sets[set]
                                     : desc->root.sets[set]);
         if (set < 0 && !base)
            return false;
         const uint64_t address = base ? base + span->offset_B
                                       : AGX_ZERO_PAGE_ADDRESS;
         if (address & 3)
            return false;
         ranges[(*count)++] = (struct agx3_ioto_uniform_range){
            .start_halfs = span->dest, .size_halfs = span->halfs,
            .address = address,
         };
      } else {
         return false;
      }
   }
   return true;
}

bool
hk_m5_compute_uniform_dma_ranges(
   struct hk_cmd_buffer *cmd, const struct hk_shader *s, uint64_t root_ptr,
   struct agx3_ioto_uniform_range *ranges, size_t capacity, size_t *count)
{
   return hk_m5_compute_uniform_dma_ranges_for_bind_point(
      cmd, VK_PIPELINE_BIND_POINT_COMPUTE, NULL, s, root_ptr, ranges, capacity,
      count);
}

/*
 * Publish the uniform DMA spans of `s` (agx_shader_info::agx3_uniform_dma)
 * after the *count_io ranges already collected: root-relative spans from
 * root_ptr, set-pointer spans from the set addresses of `desc`, buffer spans
 * from the root's or a static set's buffer descriptor (zero page past the
 * buffer's end), indexed spans from the set addresses and push constants of
 * `desc` (hk_g17p_dma_indexed_address()). Shared by graphics stages and
 * compute kernels; the launch reads the memory when it runs, as the loads
 * did. sources may be NULL.
 */
bool
hk_g17p_dma_ranges_with_root(
   const struct hk_descriptor_state *desc,
   const struct hk_root_descriptor_table *root_override,
   const struct hk_shader *s, uint64_t root_ptr,
   struct agx3_ioto_uniform_range *ranges, size_t max_ranges, size_t *count_io,
   uint8_t *sources)
{
   uint8_t ignored_sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   if (!sources)
      sources = ignored_sources;
   if (max_ranges > HK_AGX3_G17P_GRAPHICS_MAX_RANGES)
      return false;
   const unsigned root_uniform = s->info.agx3_root_uniform;
   for (unsigned i = 0; i < s->b.info.agx3_uniform_dma_count; ++i) {
      const struct agx3_uniform_dma_span *span =
         &s->b.info.agx3_uniform_dma[i];
      const unsigned pointer = span->pointer;
      const int set = pointer == root_uniform ? -1
                      : pointer >= root_uniform + 4 &&
                            (pointer - root_uniform - 4) % 4 == 0 &&
                            (pointer - root_uniform - 4) / 4 < HK_MAX_SETS
                         ? (int)(pointer - root_uniform - 4) / 4
                         : -2;
      if (*count_io >= max_ranges || set == -2 ||
          (span->dest & 1) || (span->halfs & 1) || (span->offset_B & 3))
         return false;

      if (span->source == AGX3_UNIFORM_DMA_BUFFER) {
         struct hk_buffer_address buffer;
         if (!hk_g17p_dma_buffer_in_inline(desc, set, span->descriptor_B,
                                           &buffer))
            return false;

         /* Dwords below the size rounded up to 4 bytes come from the buffer,
          * later ones from the zero page (AGX3_UNIFORM_DMA_BUFFER). A buffer
          * holding none of the span, such as a null one, is all zero page.
          * Both addresses come from the root's or a static set's contents.
          * For a split span the prefix checks the exact rounded end on
          * replay, so its zero-page tail can use a constant address. */
         const uint64_t size_B = ALIGN_POT((uint64_t)buffer.size, 4);
         const unsigned buffer_halfs =
            size_B > span->offset_B
               ? MIN2(span->halfs, (size_B - span->offset_B) / 2)
               : 0;
         if (buffer_halfs) {
            const uint64_t address = buffer.base_addr + span->offset_B;
            if (address & 3)
               return false;
            sources[*count_io] = buffer_halfs == span->halfs
                                ? HK_IOTO_RANGE_SOURCE_BUFFER
                                : HK_IOTO_RANGE_SOURCE_BUFFER_PREFIX;
            ranges[(*count_io)++] = (struct agx3_ioto_uniform_range){
               .start_halfs = span->dest,
               .size_halfs = buffer_halfs,
               .address = address,
            };
         }
         if (buffer_halfs < span->halfs) {
            if (*count_io >= max_ranges)
               return false;
            sources[*count_io] = buffer_halfs
                                    ? HK_IOTO_RANGE_SOURCE_CONSTANT
                                    : HK_IOTO_RANGE_SOURCE_BUFFER_ZERO;
            ranges[(*count_io)++] = (struct agx3_ioto_uniform_range){
               .start_halfs = span->dest + buffer_halfs,
               .size_halfs = span->halfs - buffer_halfs,
               .address = AGX_ZERO_PAGE_ADDRESS,
            };
         }
         continue;
      }

      if (span->source == AGX3_UNIFORM_DMA_INDEXED) {
         const struct hk_root_descriptor_table *root =
            root_override ? root_override : &desc->root;
         if (set < 0 || !hk_g17p_dma_indexed_valid(span))
            return false;
         const uint64_t address = hk_g17p_dma_indexed_address(
            span, root->sets[set], desc->set_sizes[set], root->push);
         if (address & 3)
            return false;
         sources[*count_io] = HK_IOTO_RANGE_SOURCE_INDEXED;
         ranges[(*count_io)++] = (struct agx3_ioto_uniform_range){
            .start_halfs = span->dest,
            .size_halfs = span->halfs,
            .address = address,
         };
         continue;
      }

      uint64_t base;
      if (set < 0) {
         base = root_ptr;
         if (!base)
            return false;
      } else {
         base = root_override ? root_override->sets[set] : desc->root.sets[set];
      }
      /* A set the draw never binds is only read on statically dead paths
       * (reading it is invalid usage); give the launch a mapped zero page
       * instead of a fault. */
      const uint64_t address =
         base ? base + span->offset_B : AGX_ZERO_PAGE_ADDRESS;
      if (address & 3)
         return false;

      /* A root-relative span follows the root (or root.push[] when wholly
       * inside the push-constant window), a set-pointer span the set's
       * address (hk_g17p_dma_set_base(), which every reuse of a published
       * launcher still compares). */
      if (set < 0) {
         const size_t push_lo = hk_root_descriptor_offset(push);
         const size_t push_hi = push_lo + HK_MAX_PUSH_SIZE;
         const bool in_push =
            span->offset_B >= push_lo && span->offset_B <= push_hi &&
            2u * span->halfs <= push_hi - span->offset_B;
         sources[*count_io] = in_push ? HK_IOTO_RANGE_SOURCE_PUSH
                                      : HK_IOTO_RANGE_SOURCE_ROOT;
      } else {
         sources[*count_io] = HK_IOTO_RANGE_SOURCE_SET;
      }
      ranges[(*count_io)++] = (struct agx3_ioto_uniform_range){
         .start_halfs = span->dest,
         .size_halfs = span->halfs,
         .address = address,
      };
   }

   return true;
}

bool
hk_g17p_dma_ranges(const struct hk_descriptor_state *desc,
                   const struct hk_shader *s, uint64_t root_ptr,
                   struct agx3_ioto_uniform_range *ranges, size_t max_ranges,
                   size_t *count_io, uint8_t *sources)
{
   return hk_g17p_dma_ranges_with_root(desc, NULL, s, root_ptr, ranges,
                                       max_ranges, count_io, sources);
}

static inline bool
hk_g17p_static_binding(const struct hk_descriptor_state *desc, unsigned set)
{
   /* Dynamic descriptors are snapshots in the root. Their spans have no
    * source set index, so conservatively decline UAB for the whole root. */
   if (set == HK_IOTO_LAUNCH_ROOT_SET)
      return !desc->uab_sets_mask;

   return !((desc->uab_sets_mask | desc->push_active | desc->buffer_active) &
            BITFIELD_BIT(set));
}

/* sources, when not NULL, receives each range's enum hk_ioto_range_source.
 * Root ranges address root_ptr, the root this stage's program follows. */
bool
hk_g17p_graphics_uniform_ranges(
   struct hk_cmd_buffer *cmd, struct hk_shader *s,
   const struct hk_linked_shader *linked, uint64_t root_ptr,
   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES],
   size_t *range_count, uint8_t *sources)
{
   uint8_t ignored_sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   if (!sources)
      sources = ignored_sources;
   /* A range whose source is not recorded below is not re-derivable: the
    * compact launcher cache must then republish rather than patch it. */
   memset(sources, HK_IOTO_RANGE_SOURCE_UPLOADED,
          HK_AGX3_G17P_GRAPHICS_MAX_RANGES);

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   size_t count = 0;
   const unsigned root_uniform = s->info.agx3_root_uniform;
   const unsigned texture_uniform_base =
      s->info.agx3_gen1_fragment_rq ? HK_NATIVE_QUERY_STATE_HALFS : 0;
   if (s->info.agx3_gen1_fragment_rq) {
      if (linked->g17p_prolog_uses_root ||
          agx_tilebuffer_spills(&cmd->state.gfx.render.tilebuffer) ||
          hk_cmd_uses_blend_constant(cmd) ||
          agx_chip_g17_m5(dev->dev.chip) ||
          !hk_gen1_upload_fragment_query_state(cmd, s->info.stage != MESA_SHADER_FRAGMENT, &ranges[count]))
         return hk_g17p_graphics_ranges_refused(range_count,count);
      cmd->state.gfx.gen1_rq_range[s->info.stage == MESA_SHADER_FRAGMENT] =
         ranges[count];
      count++;
   }

   const bool native_spills = s->info.stage == MESA_SHADER_FRAGMENT &&
      agx_tilebuffer_spills(&cmd->state.gfx.render.tilebuffer);

   if (s->info.stage == MESA_SHADER_VERTEX) {
      const unsigned nr_attribs = DIV_ROUND_UP(
         BITSET_LAST_BIT(s->info.vs.attrib_components_read), 4);
      const unsigned uniform_base = (s->info.agx3_indexed_sampler_valid
         ? AGX_ABI_G17P_TEXTURE_POINTER_HALFS
         : 0) + texture_uniform_base;
      if (nr_attribs > AGX_MAX_VBUFS)
         return hk_g17p_graphics_ranges_refused(range_count, count);

      const unsigned bases = uniform_base + AGX_ABI_VUNI_VBO_BASE(0);
      const unsigned clamps =
         uniform_base + AGX_ABI_VUNI_VBO_CLAMP(nr_attribs, 0);

      /* With static vertex input the main shader and its preamble own all
       * attribute reads. A separately compiled fetch prolog has its own
       * reads, so keep both tables intact for it. */
      const struct agx_shader_info *info = &s->b.info;
      const bool known = !s->info.vs.use_prolog &&
                         info->agx3_root_uniform_usage_valid &&
                         info->agx3_uniform_halfs_valid;
      const unsigned words = ARRAY_SIZE(info->agx3_uniform_halfs);
      const unsigned base_count = hk_agx3_live_uniform_prefix(
         info->agx3_uniform_halfs, words, known, bases, nr_attribs, 4);
      const unsigned clamp_count = hk_agx3_live_uniform_prefix(
         info->agx3_uniform_halfs, words, known, clamps, nr_attribs, 2);

      if (nr_attribs && !root_ptr)
         return hk_g17p_graphics_ranges_refused(range_count, count);

      if (base_count) {
         sources[count] = HK_IOTO_RANGE_SOURCE_ATTRIB_BASE;
         ranges[count++] = (struct agx3_ioto_uniform_range){
            .start_halfs = bases,
            .size_halfs = 4 * base_count,
            .address =
               root_ptr + hk_root_descriptor_offset(draw.attrib_base),
         };
      }
      if (clamp_count) {
         sources[count] = HK_IOTO_RANGE_SOURCE_ATTRIB_CLAMP;
         ranges[count++] = (struct agx3_ioto_uniform_range){
            .start_halfs = clamps,
            .size_halfs = 2 * clamp_count,
            .address =
               root_ptr + hk_root_descriptor_offset(draw.attrib_clamps),
         };
      }

      /* The compiler's vertex ABI reserves these independent ranges after
       * attribute bases/clamps. Direct draws already upload baseVertex and
       * firstInstance together; native Ioto can bind them without a prolog
       * specialization, shader patch or pre-render compute dispatch. */
      if (cmd->state.gfx.draw_params) {
         sources[count] = HK_IOTO_RANGE_SOURCE_DRAW_PARAMS;
         ranges[count++] = (struct agx3_ioto_uniform_range){
            .start_halfs = uniform_base +
                           AGX_ABI_VUNI_FIRST_VERTEX(nr_attribs),
            .size_halfs = 4,
            .address = cmd->state.gfx.draw_params,
         };
      }
      if (cmd->state.gfx.draw_id_ptr) {
         /* The shader reads gl_DrawID as a single half, but a uniform range
          * is loaded in 32-bit dwords -- agx3_ioto_uniform_program.c rejects
          * an odd size_halfs outright -- so a one-half range could never be
          * published and every gl_DrawID vertex program was refused. Publish
          * the containing dword instead. AGX_ABI_VUNI_DRAW_ID is always
          * FIRST_VERTEX + 4 and AGX_ABI_VUNI_VERTEX_PARAMS is at least
          * FIRST_VERTEX + 8, so the second half is reserved ABI padding that
          * no other range claims. hk_cmd_draw.c uploads the matching dword. */
         sources[count] = HK_IOTO_RANGE_SOURCE_DRAW_ID;
         ranges[count++] = (struct agx3_ioto_uniform_range){
            .start_halfs = uniform_base +
                           AGX_ABI_VUNI_DRAW_ID(nr_attribs),
            .size_halfs = 2,
            .address = cmd->state.gfx.draw_id_ptr,
         };
      }

   } else if (s->info.stage == MESA_SHADER_MESH ||
              s->info.stage == MESA_SHADER_TASK) {
      /* Native TA mesh and object bodies have the same driver-root/descriptor
       * ranges, without vertex attribute or base-instance ABI ranges. */
   } else if ((s->info.stage == MESA_SHADER_GEOMETRY ||
               s->info.stage == MESA_SHADER_TESS_EVAL) &&
              s->b.info.stage == MESA_SHADER_VERTEX) {
      /* The compiled geometry/tessellation raster variant owns its root
       * layout. Do not infer it from the original API stage. */
   } else if (s->info.stage == MESA_SHADER_FRAGMENT) {
      if (native_spills) {
         const uint64_t pointer = hk_upload_native_spilled_rt_descs(cmd);
         if (!pointer || !linked->g17p_emrt_heap_base)
            return hk_g17p_graphics_ranges_refused(range_count, count);
         sources[count] = HK_IOTO_RANGE_SOURCE_SPILLED_RTS;
         ranges[count++] = (struct agx3_ioto_uniform_range){
            .start_halfs = linked->g17p_emrt_heap_base,
            .size_halfs = 4, .address = pointer,
         };
      }
      if (linked && linked->host_unif.n_out) {
         /* A G16G inline-blend program with host-evaluated uniforms reads
          * them in halves [0, 2 * n_out), which only the spill table and the
          * blend constants otherwise use: it is built for neither (an inline
          * program refuses epilogs reading blend constants). */
         if (native_spills || !root_ptr)
            return hk_g17p_graphics_ranges_refused(range_count, count);
         sources[count] = HK_IOTO_RANGE_SOURCE_ROOT;
         ranges[count++] = (struct agx3_ioto_uniform_range){
            .start_halfs = 0,
            .size_halfs = 2 * linked->host_unif.n_out,
            .address = root_ptr + hk_root_descriptor_offset(host_unif),
         };
      } else if (!(linked && linked->g17p_blend_const_from_root) &&
                 hk_cmd_uses_blend_constant(cmd)) {
         /* The non-monolithic blend epilog reads the four constants from
          * the base selected by its linked key. It is half4 for the standard
          * ABI and moves beyond the main shader footprint when HAL200 native
          * texture/sampler pointers occupy halves0..7. */
         const uint16_t blend_base = linked->g17p_blend_constant_base
                                        ? linked->g17p_blend_constant_base
                                        : AGX_ABI_FUNI_BLEND_R;
         if (!root_ptr ||
             !hk_agx3_g17p_fragment_blend_constants_range(
                blend_base,
                root_ptr + hk_root_descriptor_offset(draw.blend_constant),
                &ranges[count]))
            return hk_g17p_graphics_ranges_refused(range_count, count);
         sources[count] = HK_IOTO_RANGE_SOURCE_BLEND_CONST;
         count++;
      }
   } else if (s->info.stage != MESA_SHADER_MESH &&
              s->info.stage != MESA_SHADER_TASK) {
      return hk_g17p_graphics_ranges_refused(range_count, count);
   }

   if (s->info.agx3_combined_sampler_valid) {
      if (s->info.stage != MESA_SHADER_FRAGMENT || s->info.set_count != 0)
         return hk_g17p_graphics_ranges_refused(range_count, count);

      struct hk_descriptor_state *descriptors =
         &cmd->state.gfx.descriptors;
      struct hk_descriptor_set *set = descriptors->sets[0];
      const void *set_map = set ? set->mapped_ptr : NULL;
      uint32_t set_size = set ? set->size : 0;
      uint64_t set_addr = set ? hk_descriptor_set_addr(set) : 0;
      if (!set && descriptors->push[0] && descriptors->root.sets[0] &&
          !(descriptors->buffer_active & BITFIELD_BIT(0))) {
         set_map = descriptors->push[0]->data;
         set_size = sizeof(descriptors->push[0]->data);
         set_addr = descriptors->root.sets[0];
      }
      const struct agx_g17p_combined_sampler_binding *binding =
         &s->info.agx3_combined_sampler;
      if (!set_map || !set_addr ||
          binding->texture_offset_B > set_size ||
          set_size - binding->texture_offset_B < 32 ||
          binding->sampler_index_offset_B > set_size ||
          set_size - binding->sampler_index_offset_B < sizeof(uint16_t))
         return hk_g17p_graphics_ranges_refused(range_count, count);

      uint16_t sampler_index;
      memcpy(&sampler_index,
             (const uint8_t *)set_map +
                binding->sampler_index_offset_B,
             sizeof(sampler_index));
      sampler_index = hk_sampler_heap_index(
         set ? set->layout->native_sampler_indices
             : agx_chip_agx3_path(dev->dev.chip),
         sampler_index);

      const unsigned sampler_element_size =
         agx_chip_sampler_heap_element_size(dev->dev.chip);
      if (!dev->samplers.table.bo || !dev->samplers.table.bo->va ||
          dev->samplers.table.alloc > UINT16_MAX ||
          sampler_element_size > UINT16_MAX)
         return hk_g17p_graphics_ranges_refused(range_count, count);

      const struct hk_agx3_g17p_combined_sampler_heap heap = {
         .descriptor_set_va = set_addr,
         .sampler_heap_va = dev->samplers.table.bo->va->addr,
         .texture_offset_B = binding->texture_offset_B,
         .sampler_index = sampler_index,
         .sampler_count = dev->samplers.table.alloc,
         .sampler_element_size_B = sampler_element_size,
      };
      uint64_t pointers[2];
      if (!hk_agx3_g17p_combined_sampler_pointers(&heap, pointers))
         return hk_g17p_graphics_ranges_refused(range_count, count);

      /* On HAL200 compiler bindpoints 0x31/0x35 are the texture and sampler
       * table addresses, at driver qwords +0xc0/+0xe0. Render state carries
       * the raw texture/sampler table VAs there; ESL copies them to uniform
       * dwords 0..3. Keep this upload immutable for the command-buffer
       * lifetime, just like the per-draw graphics state. Both shader indices
       * are zero.
       */
      const unsigned cache_index =
         ((pointers[0] >> 4) ^ (pointers[0] >> 32) ^
          (pointers[1] >> 4) ^ (pointers[1] >> 32)) &
         (ARRAY_SIZE(cmd->state.gfx.g17p_combined_sampler_pointers) - 1);
      __typeof__(cmd->state.gfx.g17p_combined_sampler_pointers[0]) *cached =
         &cmd->state.gfx.g17p_combined_sampler_pointers[cache_index];
      const bool stable = set && hk_g17p_static_binding(descriptors, 0);
      const bool copied = pointers[0] & (HK_G17P_TEXTURE_STATE_ALIGN - 1);
      /* At least 32 of these bytes were bounds-checked above. */
      const uint8_t *source =
         (const uint8_t *)set_map + binding->texture_offset_B;
      const uint32_t source_B =
         hk_g17p_texture_state_copy_B(set_size - binding->texture_offset_B);
      /* A misaligned texture state is a copy of source_B bytes, the texture
       * word and the software fields that descriptor crawls read through
       * the same pointer. The copy is a function of those bytes alone, so it
       * is current while they are, however set 0 is bound and whatever else
       * in it was written; reusing it keeps the pointer pair's address and
       * with it the Ioto program. Launch replay of a static set 0
       * (HK_IOTO_RANGE_SOURCE_COMBINED_SAMPLER) still checks update_seq. */
      uint64_t pointers_va;
      if (hk_g17p_combined_sampler_valid(&cmd->state.gfx, cache_index) &&
          !memcmp(cached->pointers, pointers, sizeof(pointers)) &&
          (!copied || (cached->source_B == source_B &&
                       !memcmp(cached->source, source, source_B)))) {
         pointers_va = cached->address;
      } else {
         /* Publish the aligned state, retaining the original key. */
         const uint64_t published[2] = {
            hk_g17p_texture_state_pointer(
               cmd, pointers[0], source,
               set_size - binding->texture_offset_B),
            pointers[1],
         };
         pointers_va = published[0]
            ? hk_pool_upload(cmd, published, sizeof(published), 8)
            : 0;
         if (pointers_va) {
            memcpy(cached->pointers, pointers, sizeof(pointers));
            memcpy(cached->published, published, sizeof(published));
            cached->address = pointers_va;
            cached->source_B = copied ? source_B : 0;
            if (copied)
               memcpy(cached->source, source, source_B);
            hk_g17p_combined_sampler_set_valid(&cmd->state.gfx, cache_index,
                                               true);
            cmd->g17p_gfx_caches_used = true;
         }
      }
      if (!pointers_va)
         return hk_g17p_graphics_ranges_refused(range_count, count);

      sources[count] = stable ? HK_IOTO_RANGE_SOURCE_COMBINED_SAMPLER
                              : HK_IOTO_RANGE_SOURCE_UPLOADED;
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = texture_uniform_base,
         .size_halfs = 8,
         .address = pointers_va,
      };
   }

   if (native_spills && s->info.agx3_combined_sampler_valid)
      return hk_g17p_graphics_ranges_refused(range_count, count);

   if (s->info.agx3_indexed_sampler_valid || native_spills) {
      if ((s->b.info.stage != MESA_SHADER_FRAGMENT &&
           s->b.info.stage != MESA_SHADER_VERTEX &&
           s->b.info.stage != MESA_SHADER_MESH &&
           !(agx_chip_g17_m5(dev->dev.chip) &&
             s->b.info.stage == MESA_SHADER_TASK)) ||
          !dev->sampled_images.base_va || !dev->samplers.table.bo ||
          !dev->rodata.indexed_heap_pointers)
         return hk_g17p_graphics_ranges_refused(range_count, count);
      const uint64_t pointers_va = dev->rodata.indexed_heap_pointers;
      sources[count] = HK_IOTO_RANGE_SOURCE_CONSTANT;
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = texture_uniform_base, .size_halfs = 8, .address = pointers_va,
      };
   }

   if (agx_chip_gen1_mesh(dev->dev.chip) &&
       s->info.stage == MESA_SHADER_MESH) {
      if (root_uniform < 4 || !dev->rodata.mesh_launch_indices ||
          cmd->state.gfx.mesh.launch >= HK_MESH_LAUNCHES_MAX ||
          count >= HK_AGX3_G17P_GRAPHICS_MAX_RANGES)
         return hk_g17p_graphics_ranges_refused(range_count, count);
      sources[count] = HK_IOTO_RANGE_SOURCE_MESH_LAUNCH;
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = root_uniform - 4,
         .size_halfs = 2,
         .address = dev->rodata.mesh_launch_indices +
                    4u * cmd->state.gfx.mesh.launch,
      };
   }

   bool effective_uses_root = s->info.agx3_uses_root;
   uint8_t live_set_count = s->info.set_count;
   if (s->info.stage == MESA_SHADER_VERTEX ||
       (s->info.stage == MESA_SHADER_FRAGMENT &&
        !s->info.agx3_gen1_fragment_rq &&
        !linked->g17p_unrecorded_reads)) {
      if (s->b.info.agx3_root_uniform_usage_valid) {
         const bool hoisted = s->info.stage == MESA_SHADER_VERTEX &&
                              cmd->state.gfx.g17p_hoisted_preamble_va != 0;
         effective_uses_root =
            s->b.info.agx3_main_uses_root_uniform ||
            (!hoisted && s->b.info.has_preamble &&
             s->b.info.agx3_preamble_uses_root_uniform);
      }
      /* Trim dead set-pointer slots whenever agx3_uniform_halfs is valid
       * (including HAL200 native-preamble shaders where root-pointer usage
       * tracking is off), keeping range emission consistent with the launch
       * record's per-set dependency mask. */
      live_set_count = hk_agx3_g17p_graphics_live_set_count(
         s->b.info.agx3_uniform_halfs,
         ARRAY_SIZE(s->b.info.agx3_uniform_halfs),
         s->b.info.agx3_uniform_halfs_valid, root_uniform, s->info.set_count);
   }

   if (hk_agx3_g17p_graphics_needs_root(
          effective_uses_root, linked->g17p_prolog_uses_root,
          live_set_count)) {
      if (!root_ptr)
         return hk_g17p_graphics_ranges_refused(range_count, count);

      if (!hk_agx3_g17p_root_range(root_uniform, live_set_count, root_ptr,
                                   hk_shader_root_size(s), &ranges[count]))
         return hk_g17p_graphics_ranges_refused(range_count, count);
      sources[count] = HK_IOTO_RANGE_SOURCE_ROOT;
      count++;
   }

   /*
    * Promoted constants. agx_opt_promote_constants() parks a shader's
    * constant pool in the binary's rodata section and addresses it through a
    * uniform, so the driver has to publish that address as a uniform range --
    * exactly as the compute path does (hk_cmd_dispatch.c). Without it a
    * fragment shader as simple as a constant colour is refused, because the
    * compiler promotes its three floats.
    *
    * The data is read through the uniform, not the program counter, so it is
    * addressed in the shader's own BO even though graphics executes from the
    * linked binary. Same bounds checks as compute: the range must lie inside
    * that BO. G17P loads dwords; an odd final half is covered by the zeroed
    * alignment padding before the shader code.
    */
   if (count < HK_AGX3_G17P_GRAPHICS_MAX_RANGES && s->b.info.rodata.size_16 != 0) {
      const struct agx_rodata *rodata = &s->b.info.rodata;
      if (!s->bo || !s->bo->va ||
          !hk_agx3_g17p_rodata_range(
             rodata->base_uniform, rodata->size_16, hk_shader_rodata_base_va(s),
             hk_shader_rodata_offset(s), hk_shader_rodata_alloc_size(s),
             &ranges[count]))
         return hk_g17p_graphics_ranges_refused(range_count, count);
      sources[count] = HK_IOTO_RANGE_SOURCE_CONSTANT;
      count++;
   } else if (s->b.info.rodata.size_16 != 0) {
      /* No room left in the program's range budget. */
      return hk_g17p_graphics_ranges_refused(range_count, count);
   }

   /* Uniform DMA: the compiler replaced constant-index loads with reads of
    * uniform spans (agx_shader_info::agx3_uniform_dma). Publish each from the
    * address this draw gives it; the launch reads the memory when it runs,
    * as the loads did. */
   if (!hk_g17p_dma_ranges(&cmd->state.gfx.descriptors, s, root_ptr, ranges,
                           HK_AGX3_G17P_GRAPHICS_MAX_RANGES, &count, sources))
      return hk_g17p_graphics_ranges_refused(range_count, count);

   if (s->info.stage == MESA_SHADER_VERTEX &&
       cmd->state.gfx.g17p_hoisted_preamble_va) {
      if (count >= HK_AGX3_G17P_GRAPHICS_MAX_RANGES ||
          !s->b.info.agx3_preamble_out_size_halfs)
         return hk_g17p_graphics_ranges_refused(range_count, count);
      sources[count] = HK_IOTO_RANGE_SOURCE_PREAMBLE_OUT;
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = s->b.info.agx3_preamble_out_start_half,
         .size_halfs = s->b.info.agx3_preamble_out_size_halfs,
         .address = cmd->state.gfx.g17p_hoisted_preamble_va,
      };
   }

   *range_count = count;
   return count <= HK_AGX3_G17P_GRAPHICS_MAX_RANGES;
}

/* A G17P graphics stage program of one linked executable for one uniform
 * layout and address shape (hk_ioto_patch.h). A draw copies it with its own
 * range base immediates. */
#define HK_IOTO_GFX_LOADER_MAX_SHAPES 4

struct hk_ioto_gfx_loader {
   /* Must stay at offset 0 (linked-list teardown in hk_shader.c and tests). */
   struct hk_ioto_gfx_loader *next;
   const struct hk_shader *s;
   uint64_t independent_mask;
   uint64_t reloc_range_mask;
   uint64_t short_range_mask;
   uint64_t inline_imm_mask;
   uint64_t inline_imm_va_mask;
   uint16_t length;
   uint16_t bytes_offset;
   uint16_t cold_offset;
   uint8_t range_count;
   uint8_t reloc_count;
   /* Number of non-self-leader (child, leader, delta) cluster constraints. */
   uint8_t shared_pair_count;
   uint8_t short_count;
   bool has_constant_program;
   uint32_t threadgroup_memory_size_B;
   struct agx_ioto_g17p_imageblock imageblock;
   /* Non-AGX3D loader with no short-lo (short_mask & 1) relocs:
    * relocs[0 .. short_count) all have short_mask == 2 (short-hi) and
    * relocs[short_count .. reloc_count) all have short_mask == 0 (long),
    * omitting short_relocs[] so fits() and apply() run branchlessly. */
   bool partitioned_long_hi;
   uint8_t _pad[3];
   /* Tightly packed variable-length trailing storage (8-byte aligned):
    *  Hot emit region:
    *   [0 .. bytes_offset)             struct hk_ioto_patch_reloc[reloc_count]
    *   [bytes_offset .. +length)       template program bytes[length]
    *  Fits region (starting at 8-byte aligned cold_offset):
    *   if (shared_pair_count):         struct hk_ioto_patch_shared_pair[shared_pair_count]
    *   if (!partitioned_long_hi && short_count):
    *                                   uint8_t short_relocs[short_count]
    *  Cold lookup region (2-byte aligned after fits region):
    *                                   uint16_t range_start[range_count]
    *                                   uint16_t range_size[range_count]
    */
   uint8_t data[];
};

static_assert((offsetof(struct hk_ioto_gfx_loader, data) % 8u) == 0,
              "hk_ioto_gfx_loader::data must be 8-byte aligned for relocs/addresses");

static inline const struct hk_ioto_patch_reloc *
hk_ioto_gfx_loader_relocs(const struct hk_ioto_gfx_loader *l)
{
   return (const struct hk_ioto_patch_reloc *)l->data;
}

static inline const uint8_t *
hk_ioto_gfx_loader_bytes(const struct hk_ioto_gfx_loader *l)
{
   return l->data + l->bytes_offset;
}

static inline const struct hk_ioto_patch_shared_pair *
hk_ioto_gfx_loader_shared_pairs(const struct hk_ioto_gfx_loader *l)
{
   return l->shared_pair_count
             ? (const struct hk_ioto_patch_shared_pair *)(l->data +
                                                          l->cold_offset)
             : NULL;
}

static inline const uint8_t *
hk_ioto_gfx_loader_short_relocs(const struct hk_ioto_gfx_loader *l)
{
   if (!l->short_count || l->partitioned_long_hi)
      return NULL;
   const size_t off =
      l->cold_offset +
      (size_t)l->shared_pair_count * sizeof(struct hk_ioto_patch_shared_pair);
   return l->data + off;
}

static inline const uint16_t *
hk_ioto_gfx_loader_range_starts(const struct hk_ioto_gfx_loader *l)
{
   const size_t fits_end =
      l->cold_offset +
      (size_t)l->shared_pair_count * sizeof(struct hk_ioto_patch_shared_pair) +
      (l->partitioned_long_hi ? 0 : (size_t)l->short_count);
   return (const uint16_t *)(l->data + align(fits_end, 2u));
}

static inline const uint16_t *
hk_ioto_gfx_loader_range_sizes(const struct hk_ioto_gfx_loader *l)
{
   return hk_ioto_gfx_loader_range_starts(l) + l->range_count;
}

static ALWAYS_INLINE bool
hk_ioto_gfx_loader_fits(const struct hk_ioto_gfx_loader *l,
                        const struct agx3_ioto_uniform_range *ranges)
{
   if (unlikely(l->shared_pair_count) &&
       !hk_ioto_patch_shared_pairs_fit(
          l->shared_pair_count, hk_ioto_gfx_loader_shared_pairs(l), ranges))
      return false;

   if (likely(l->partitioned_long_hi)) {
      if (!l->short_count)
         return true;
      return hk_ioto_patch_compact_fits_all_short_hi(
         false, l->range_count, NULL, NULL, l->short_count,
         hk_ioto_gfx_loader_relocs(l), ranges);
   }
   return hk_ioto_patch_compact_fits(
      false, l->range_count, NULL, NULL, l->short_count,
      hk_ioto_gfx_loader_short_relocs(l), hk_ioto_gfx_loader_relocs(l), ranges);
}

static ALWAYS_INLINE bool
hk_ioto_gfx_loader_fits_delta(const struct hk_ioto_gfx_loader *l,
                              const struct agx3_ioto_uniform_range *ranges,
                              uint64_t changed_mask)
{
   if (unlikely(l->shared_pair_count) &&
       !hk_ioto_patch_shared_pairs_fit(
          l->shared_pair_count, hk_ioto_gfx_loader_shared_pairs(l), ranges))
      return false;

   const uint64_t check_mask = changed_mask & l->short_range_mask;
   if (!check_mask)
      return true;

   const struct hk_ioto_patch_reloc *relocs = hk_ioto_gfx_loader_relocs(l);
   if (likely(l->partitioned_long_hi)) {
      if (check_mask == l->short_range_mask) {
         return hk_ioto_patch_compact_fits_all_short_hi(
            false, l->range_count, NULL, NULL, l->short_count, relocs, ranges);
      }
      uint64_t hi_or = 0;
      for (unsigned r = 0; r < l->short_count; ++r) {
         const struct hk_ioto_patch_reloc *rel = &relocs[r];
         if (check_mask & BITFIELD64_BIT(rel->range))
            hi_or |= ranges[rel->range].address + rel->delta;
      }
      return (hi_or >> 39) == 0;
   }

   const uint8_t *short_relocs = hk_ioto_gfx_loader_short_relocs(l);
   for (unsigned k = 0; k < l->short_count; ++k) {
      const struct hk_ioto_patch_reloc *rel = &relocs[short_relocs[k]];
      if (!(check_mask & BITFIELD64_BIT(rel->range)))
         continue;
      const uint64_t base = ranges[rel->range].address + rel->delta;
      if (!hk_ioto_patch_reloc_fits(rel->short_mask, base))
         return false;
   }
   return true;
}

static inline void
hk_ioto_gfx_loader_apply(const struct hk_ioto_gfx_loader *restrict l,
                         const struct agx3_ioto_uniform_range *restrict ranges,
                         uint8_t *restrict dst)
{
   const struct hk_ioto_patch_reloc *relocs = hk_ioto_gfx_loader_relocs(l);
   if (likely(l->partitioned_long_hi)) {
      const unsigned short_n = l->short_count;
      if (short_n)
         hk_ioto_patch_relocs_apply_short_hi(relocs, short_n, ranges, dst);
      const unsigned long_n = l->reloc_count - short_n;
      if (long_n)
         hk_ioto_patch_relocs_apply_long(relocs + short_n, long_n, ranges, dst);
      return;
   }
   hk_ioto_patch_relocs_apply(relocs, l->reloc_count, ranges, dst);
}

static inline void
hk_ioto_gfx_loader_apply_delta(
   const struct hk_ioto_gfx_loader *restrict l,
   const struct agx3_ioto_uniform_range *restrict ranges,
   uint64_t changed_mask, uint8_t *restrict dst)
{
   const uint64_t patch_mask = changed_mask & l->reloc_range_mask;
   if (unlikely(!patch_mask))
      return;
   if (patch_mask == l->reloc_range_mask) {
      hk_ioto_gfx_loader_apply(l, ranges, dst);
      return;
   }

   const struct hk_ioto_patch_reloc *relocs = hk_ioto_gfx_loader_relocs(l);
   if (likely(l->partitioned_long_hi)) {
      const unsigned short_n = l->short_count;
      if (patch_mask & l->short_range_mask) {
         for (unsigned r = 0; r < short_n; ++r) {
            const struct hk_ioto_patch_reloc *rel = &relocs[r];
            if (!(patch_mask & BITFIELD64_BIT(rel->range)))
               continue;
            const uint64_t base = ranges[rel->range].address + rel->delta;
            uint8_t *out = dst + rel->offset;
            hk_ioto_patch_ldimm_long(out, rel->dest[0], (uint32_t)base);
            out[9] = (uint8_t)(base >> 32);
         }
      }
      const unsigned long_n = l->reloc_count - short_n;
      if (unlikely(long_n)) {
         const struct hk_ioto_patch_reloc *lrels = relocs + short_n;
         for (unsigned r = 0; r < long_n; ++r) {
            const struct hk_ioto_patch_reloc *rel = &lrels[r];
            if (!(patch_mask & BITFIELD64_BIT(rel->range)))
               continue;
            const uint64_t base = ranges[rel->range].address + rel->delta;
            uint8_t *out = dst + rel->offset;
            hk_ioto_patch_ldimm_long(out, rel->dest[0], (uint32_t)base);
            hk_ioto_patch_ldimm_long(out + 8, rel->dest[1],
                                     (uint32_t)(base >> 32));
         }
      }
      return;
   }

   for (unsigned r = 0; r < l->reloc_count; ++r) {
      const struct hk_ioto_patch_reloc *rel = &relocs[r];
      if (!(patch_mask & BITFIELD64_BIT(rel->range)))
         continue;
      const uint64_t base = ranges[rel->range].address + rel->delta;
      hk_ioto_patch_reloc_apply(dst, rel->offset, rel->short_mask,
                                rel->dest[0], rel->dest[1], base);
   }
}

static inline bool
hk_ioto_gfx_loader_matches_ex(const struct hk_ioto_gfx_loader *l,
                              const struct hk_shader *s,
                              const struct agx_ioto_g17p_imageblock *imageblock,
                              const struct agx3_ioto_uniform_range *ranges,
                              size_t range_count, bool has_constant_program,
                              uint32_t threadgroup_memory_size_B,
                              uint64_t inline_imm_mask,
                              uint64_t inline_imm_va_mask)
{
   if (l->s != s || l->range_count != range_count ||
       l->inline_imm_mask != inline_imm_mask ||
       l->inline_imm_va_mask != inline_imm_va_mask ||
       l->has_constant_program != has_constant_program ||
       l->threadgroup_memory_size_B != threadgroup_memory_size_B ||
       l->imageblock.tile_size_px != imageblock->tile_size_px ||
       l->imageblock.sample_size_B != imageblock->sample_size_B ||
       l->imageblock.nr_samples != imageblock->nr_samples)
      return false;

   const uint16_t *range_start = hk_ioto_gfx_loader_range_starts(l);
   const uint16_t *range_size = hk_ioto_gfx_loader_range_sizes(l);
   for (unsigned i = 0; i < range_count; ++i) {
      if (range_start[i] != ranges[i].start_halfs ||
          range_size[i] != ranges[i].size_halfs)
         return false;
   }
   return true;
}

static inline bool
hk_ioto_gfx_loader_matches(const struct hk_ioto_gfx_loader *l,
                           const struct hk_shader *s,
                           const struct agx_ioto_g17p_imageblock *imageblock,
                           const struct agx3_ioto_uniform_range *ranges,
                           size_t range_count, bool has_constant_program,
                           uint32_t threadgroup_memory_size_B)
{
   return hk_ioto_gfx_loader_matches_ex(l, s, imageblock, ranges, range_count,
                                        has_constant_program,
                                        threadgroup_memory_size_B, 0, 0);
}

bool
hk_ioto_compute_base_groups(const struct hk_shader *s, const uint8_t *sources,
                            const struct agx3_ioto_uniform_range *ranges,
                            size_t range_count,
                            uint8_t base_groups[HK_IOTO_PATCH_MAX_RANGES])
{
   if (!s || !sources || !ranges || !base_groups || !range_count ||
       range_count > HK_IOTO_PATCH_MAX_RANGES)
      return false;

   const unsigned root_uniform = s->info.agx3_root_uniform;
   uint8_t next_group = 1;
   uint8_t root_group = 0;
   uint8_t push_group = 0;
   uint8_t set_group[HK_MAX_SETS] = {0};
   uint16_t buf_pointer[HK_IOTO_PATCH_MAX_RANGES];
   uint32_t buf_desc_B[HK_IOTO_PATCH_MAX_RANGES];
   uint8_t buf_group[HK_IOTO_PATCH_MAX_RANGES];
   unsigned buf_count = 0;

   for (unsigned i = 0; i < range_count; ++i) {
      switch (sources[i]) {
      case HK_IOTO_RANGE_SOURCE_ROOT:
         if (!root_group)
            root_group = next_group++;
         base_groups[i] = root_group;
         break;
      case HK_IOTO_RANGE_SOURCE_PUSH:
         if (!push_group)
            push_group = next_group++;
         base_groups[i] = push_group;
         break;
      case HK_IOTO_RANGE_SOURCE_SET: {
         if (ranges[i].address == AGX_ZERO_PAGE_ADDRESS) {
            base_groups[i] = next_group++;
            break;
         }
         const struct agx3_uniform_dma_span *span = NULL;
         for (unsigned j = 0; j < s->b.info.agx3_uniform_dma_count; ++j) {
            if (s->b.info.agx3_uniform_dma[j].dest == ranges[i].start_halfs) {
               span = &s->b.info.agx3_uniform_dma[j];
               break;
            }
         }
         if (span && span->source == AGX3_UNIFORM_DMA_POINTER &&
             span->pointer >= root_uniform + 4 &&
             (span->pointer - root_uniform - 4) % 4 == 0) {
            const unsigned set = (span->pointer - root_uniform - 4) / 4;
            if (set < HK_MAX_SETS) {
               if (!set_group[set])
                  set_group[set] = next_group++;
               base_groups[i] = set_group[set];
               break;
            }
         }
         base_groups[i] = next_group++;
         break;
      }
      case HK_IOTO_RANGE_SOURCE_BUFFER:
      case HK_IOTO_RANGE_SOURCE_BUFFER_PREFIX: {
         const struct agx3_uniform_dma_span *span = NULL;
         for (unsigned j = 0; j < s->b.info.agx3_uniform_dma_count; ++j) {
            if (s->b.info.agx3_uniform_dma[j].dest == ranges[i].start_halfs) {
               span = &s->b.info.agx3_uniform_dma[j];
               break;
            }
         }
         if (span && span->source == AGX3_UNIFORM_DMA_BUFFER) {
            uint8_t grp = 0;
            for (unsigned k = 0; k < buf_count; ++k) {
               if (buf_pointer[k] == span->pointer &&
                   buf_desc_B[k] == span->descriptor_B) {
                  grp = buf_group[k];
                  break;
               }
            }
            if (!grp) {
               grp = next_group++;
               buf_pointer[buf_count] = span->pointer;
               buf_desc_B[buf_count] = span->descriptor_B;
               buf_group[buf_count] = grp;
               buf_count++;
            }
            base_groups[i] = grp;
         } else {
            base_groups[i] = next_group++;
         }
         break;
      }
      default:
         /* Constants (rodata/heap pointers), draw params/ID, split-out VB
          * base/clamp, blend constants, zero-page buffer tails, indexed spans,
          * hoisted preamble output, combined samplers, spilled RTs, and ad-hoc
          * uploads each get their own group so they neither cluster with
          * unrelated buffers nor block immutable relocation elision. */
         base_groups[i] = next_group++;
         break;
      }
   }
   return true;
}

static bool
hk_ioto_compute_launch_base_groups(
   const struct hk_ioto_launch *launch,
   const struct agx3_ioto_uniform_range *ranges,
   uint8_t base_groups[HK_IOTO_PATCH_MAX_RANGES])
{
   if (!launch || !ranges || !base_groups || !launch->count ||
       launch->count > HK_IOTO_PATCH_MAX_RANGES)
      return false;

   uint8_t next_group = 1;
   uint8_t root_group = 0;
   uint8_t push_group = 0;
   uint8_t set_group[HK_MAX_SETS] = {0};
   uint8_t buf_set[HK_IOTO_PATCH_MAX_RANGES];
   uint16_t buf_desc_B[HK_IOTO_PATCH_MAX_RANGES];
   uint8_t buf_group[HK_IOTO_PATCH_MAX_RANGES];
   unsigned buf_count = 0;

   for (unsigned i = 0; i < launch->count; ++i) {
      switch (launch->source[i]) {
      case HK_IOTO_RANGE_SOURCE_ROOT:
         if (!root_group)
            root_group = next_group++;
         base_groups[i] = root_group;
         break;
      case HK_IOTO_RANGE_SOURCE_PUSH:
         if (!push_group)
            push_group = next_group++;
         base_groups[i] = push_group;
         break;
      case HK_IOTO_RANGE_SOURCE_SET:
         if (ranges[i].address == AGX_ZERO_PAGE_ADDRESS ||
             launch->set[i] >= HK_MAX_SETS) {
            base_groups[i] = next_group++;
         } else {
            const uint8_t set = launch->set[i];
            if (!set_group[set])
               set_group[set] = next_group++;
            base_groups[i] = set_group[set];
         }
         break;
      case HK_IOTO_RANGE_SOURCE_BUFFER:
      case HK_IOTO_RANGE_SOURCE_BUFFER_PREFIX: {
         uint8_t grp = 0;
         for (unsigned k = 0; k < buf_count; ++k) {
            if (buf_set[k] == launch->set[i] &&
                buf_desc_B[k] == launch->descriptor_B[i]) {
               grp = buf_group[k];
               break;
            }
         }
         if (!grp) {
            grp = next_group++;
            buf_set[buf_count] = launch->set[i];
            buf_desc_B[buf_count] = launch->descriptor_B[i];
            buf_group[buf_count] = grp;
            buf_count++;
         }
         base_groups[i] = grp;
         break;
      }
      default:
         base_groups[i] = next_group++;
         break;
      }
   }
   return true;
}

bool
hk_ioto_compute_compute_base_groups(
   const struct hk_shader *s, const struct agx3_ioto_uniform_range *ranges,
   size_t range_count, uint8_t base_groups[HK_IOTO_PATCH_MAX_RANGES])
{
   if (!s || !ranges || !base_groups || !range_count ||
       range_count > HK_IOTO_PATCH_MAX_RANGES)
      return false;

   const unsigned root_uniform = s->info.agx3_root_uniform;
   const size_t push_lo = hk_root_descriptor_offset(push);
   const size_t push_hi = push_lo + HK_MAX_PUSH_SIZE;
   uint8_t next_group = 1;
   uint8_t root_group = 0;
   uint8_t push_group = 0;
   uint8_t set_group[HK_MAX_SETS] = {0};
   uint16_t buf_pointer[HK_IOTO_PATCH_MAX_RANGES];
   uint32_t buf_desc_B[HK_IOTO_PATCH_MAX_RANGES];
   uint8_t buf_group[HK_IOTO_PATCH_MAX_RANGES];
   unsigned buf_count = 0;

   for (unsigned i = 0; i < range_count; ++i) {
      /* Range 0 is always the compute root descriptor header when present. */
      if (i == 0) {
         if (!root_group)
            root_group = next_group++;
         base_groups[i] = root_group;
         continue;
      }

      const struct agx3_uniform_dma_span *span = NULL;
      for (unsigned j = 0; j < s->b.info.agx3_uniform_dma_count; ++j) {
         if (s->b.info.agx3_uniform_dma[j].dest == ranges[i].start_halfs) {
            span = &s->b.info.agx3_uniform_dma[j];
            break;
         }
      }

      if (!span) {
         /* Texture/sampler heap pointers, promoted rodata, RT tables, RQ
          * context, or split-buffer zero-page tails: singleton group. */
         base_groups[i] = next_group++;
         continue;
      }

      if (span->source == AGX3_UNIFORM_DMA_POINTER) {
         if (span->pointer == root_uniform) {
            const bool in_push =
               span->offset_B >= push_lo && span->offset_B <= push_hi &&
               2u * span->halfs <= push_hi - span->offset_B;
            if (in_push) {
               if (!push_group)
                  push_group = next_group++;
               base_groups[i] = push_group;
            } else {
               if (!root_group)
                  root_group = next_group++;
               base_groups[i] = root_group;
            }
            continue;
         }
         if (ranges[i].address != AGX_ZERO_PAGE_ADDRESS &&
             span->pointer >= root_uniform + 4 &&
             (span->pointer - root_uniform - 4) % 4 == 0) {
            const unsigned set = (span->pointer - root_uniform - 4) / 4;
            if (set < HK_MAX_SETS) {
               if (!set_group[set])
                  set_group[set] = next_group++;
               base_groups[i] = set_group[set];
               continue;
            }
         }
         base_groups[i] = next_group++;
      } else if (span->source == AGX3_UNIFORM_DMA_BUFFER) {
         if (ranges[i].address == AGX_ZERO_PAGE_ADDRESS) {
            base_groups[i] = next_group++;
            continue;
         }
         uint8_t grp = 0;
         for (unsigned k = 0; k < buf_count; ++k) {
            if (buf_pointer[k] == span->pointer &&
                buf_desc_B[k] == span->descriptor_B) {
               grp = buf_group[k];
               break;
            }
         }
         if (!grp) {
            grp = next_group++;
            buf_pointer[buf_count] = span->pointer;
            buf_desc_B[buf_count] = span->descriptor_B;
            buf_group[buf_count] = grp;
            buf_count++;
         }
         base_groups[i] = grp;
      } else {
         base_groups[i] = next_group++;
      }
   }
   return true;
}

static struct hk_ioto_gfx_loader *
hk_ioto_gfx_loader_create_ex(struct hk_device *dev, const struct hk_shader *s,
                             const struct hk_agx3_g17p_graphics_program_desc *desc,
                             uint64_t independent_mask,
                             const uint8_t *base_groups, bool force_long_ldimm,
                             uint64_t inline_imm_mask,
                             uint64_t inline_imm_va_mask)
{
   const bool is_agx3d = agx_chip_is_agx3d(dev->dev.chip);
   if (desc->uniform_range_count > HK_IOTO_PATCH_MAX_RANGES)
      return NULL;
   if (is_agx3d &&
       (desc->scratch_size != 0 || desc->cprog_inputs != NULL ||
        desc->constant_program.code_size != 0))
      return NULL;

   const uint64_t valid_mask = BITFIELD64_MASK(desc->uniform_range_count);
   inline_imm_mask &= valid_mask;
   inline_imm_va_mask &= valid_mask;
   if (inline_imm_mask &&
       (!is_agx3d || (inline_imm_va_mask & ~inline_imm_mask) != 0))
      return NULL;
   uint64_t ind_mask = (independent_mask & valid_mask) | inline_imm_mask;
   bool all_independent =
      desc->uniform_range_count > 0 && ind_mask == valid_mask;
   const uint8_t *eff_groups = all_independent ? NULL : base_groups;

   struct hk_agx3_g17p_graphics_program_desc composed = *desc;
   /* Any aligned address inside the USC window: with absolute constant
    * program branches the bytes do not depend on it. */
   composed.program_va = dev->dev.shader_base + 0x10000;
   composed.long_ldimm = force_long_ldimm;
   composed.base_groups = eff_groups;
   composed.inline_imm_mask = inline_imm_mask;
   composed.inline_imm_va_mask = inline_imm_va_mask;

   struct agx3_ioto_uniform_range synth_ranges[HK_IOTO_PATCH_MAX_RANGES];
   const struct agx3_ioto_uniform_range *gen_ranges = desc->uniform_ranges;
   uint64_t agx3d_synth_mask = 0;
   if (is_agx3d && (ind_mask || force_long_ldimm)) {
      /* Synthetic disjoint 48-bit addresses with lo > 0xffff and 1 <= hi <= 0xffff
       * guarantee 32-bit verbatim low and 16-bit verbatim high AGX3D ldimms,
       * so each synthesized base fits every 48-bit GPU VA. When
       * force_long_ldimm is requested alongside base_groups, synthesize one
       * disjoint base per group preserving exact intra-group deltas. */
      uint8_t grp_ids[HK_IOTO_PATCH_MAX_RANGES];
      uint64_t grp_min[HK_IOTO_PATCH_MAX_RANGES];
      uint64_t grp_max[HK_IOTO_PATCH_MAX_RANGES];
      unsigned grp_count = 0;
      if (force_long_ldimm && eff_groups) {
         for (unsigned i = 0; i < desc->uniform_range_count; ++i) {
            if (ind_mask & BITFIELD64_BIT(i))
               continue;
            const uint8_t g = eff_groups[i];
            const uint64_t addr = desc->uniform_ranges[i].address;
            unsigned slot = grp_count;
            for (unsigned k = 0; k < grp_count; ++k) {
               if (grp_ids[k] == g) {
                  slot = k;
                  break;
               }
            }
            if (slot == grp_count) {
               grp_ids[grp_count] = g;
               grp_min[grp_count] = addr;
               grp_max[grp_count] = addr;
               grp_count++;
            } else {
               grp_min[slot] = MIN2(grp_min[slot], addr);
               grp_max[slot] = MAX2(grp_max[slot], addr);
            }
         }
      }
      for (unsigned i = 0; i < desc->uniform_range_count; ++i) {
         synth_ranges[i] = desc->uniform_ranges[i];
         if ((inline_imm_mask & BITFIELD64_BIT(i)) &&
             !(inline_imm_va_mask & BITFIELD64_BIT(i))) {
            /* Arbitrary 32-bit immediate dwords: synthesize both halves > 0xffff
             * so AGX3D emits full 4-byte verbatim immediates for every dword. */
            synth_ranges[i].address =
               (UINT64_C(0x00100000) << 32) | (UINT64_C(0x00100000) * (i + 1u));
            agx3d_synth_mask |= BITFIELD64_BIT(i);
         } else if (ind_mask & BITFIELD64_BIT(i)) {
            synth_ranges[i].address =
               (UINT64_C(0x10) << 32) | (UINT64_C(0x00100000) * (i + 1u));
            agx3d_synth_mask |= BITFIELD64_BIT(i);
         } else if (force_long_ldimm) {
            bool grouped = false;
            if (eff_groups) {
               const uint8_t g = eff_groups[i];
               for (unsigned k = 0; k < grp_count; ++k) {
                  if (grp_ids[k] == g &&
                      grp_max[k] - grp_min[k] < UINT64_C(0x80000)) {
                     const uint64_t base =
                        (UINT64_C(0x10) << 32) |
                        (UINT64_C(0x00100000) * (65u + k));
                     synth_ranges[i].address =
                        base + (desc->uniform_ranges[i].address - grp_min[k]);
                     grouped = true;
                     break;
                  }
               }
            }
            if (!grouped) {
               synth_ranges[i].address =
                  (UINT64_C(0x10) << 32) | (UINT64_C(0x00100000) * (i + 1u));
               ind_mask |= BITFIELD64_BIT(i);
            }
            agx3d_synth_mask |= BITFIELD64_BIT(i);
         }
      }
      all_independent =
         desc->uniform_range_count > 0 && ind_mask == valid_mask;
      if (all_independent) {
         eff_groups = NULL;
         composed.base_groups = NULL;
      }
      composed.uniform_ranges = synth_ranges;
      gen_ranges = synth_ranges;
   }
   composed.patchable = all_independent;
   composed.patchable_mask = all_independent ? 0 : ind_mask;

   struct agx3_g17p_graphics_program_template *t = malloc(sizeof(*t));
   if (!t)
      return NULL;

   struct util_dynarray agx3d_code;
   util_dynarray_init(&agx3d_code, NULL);
   struct hk_ioto_gfx_loader *l = NULL;
   const bool generated = is_agx3d
      ? hk_agx3_g18g_graphics_program_template_generate(&composed, t)
      : hk_agx3_g17p_graphics_program_template_generate(dev->dev.chip,
                                                        &composed, t);
   if (!generated ||
       (desc->constant_program.code_size &&
        !desc->constant_program.absolute_branch))
      goto out;

   struct hk_ioto_patch_plan plan;
   if (!hk_ioto_patch_plan_init_groups(&plan, gen_ranges,
                                       desc->uniform_range_count,
                                       t->relocations, t->relocation_count,
                                       t->program.length, ind_mask, eff_groups))
      goto out;

   const uint8_t *prog_bytes = t->program.bytes;
   size_t prog_len = t->program.length;
   if (is_agx3d) {
      memcpy(util_dynarray_grow_bytes(&agx3d_code, 1, t->program.length),
             t->program.bytes, t->program.length);
      unsigned tr_offsets[2u * HK_IOTO_PATCH_MAX_RELOCS];
      uint16_t tr_lo_idx[HK_IOTO_PATCH_MAX_RELOCS];
      uint16_t tr_hi_idx[HK_IOTO_PATCH_MAX_RELOCS];
      unsigned tr_count = 0;
      for (unsigned r = 0; r < t->relocation_count; ++r) {
         tr_lo_idx[r] = (uint16_t)tr_count;
         tr_offsets[tr_count++] = t->relocations[r].offset;
         if (t->relocations[r].high_length) {
            tr_hi_idx[r] = (uint16_t)tr_count;
            tr_offsets[tr_count++] =
               t->relocations[r].offset + t->relocations[r].low_length;
         } else {
            tr_hi_idx[r] = UINT16_MAX;
         }
      }
      const struct agx3_transcode_ioto ioto = {
         .api_program = true,
         .shader_gprs = desc->nr_gprs,
      };
      const char *why = NULL;
      unsigned at = 0;
      if (!agx3_transcode_agx3d_ioto_with_offsets(
             &agx3d_code, 0, &ioto, tr_offsets, tr_count, &why, &at) ||
          agx3d_code.size > HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE ||
          agx3d_code.size > UINT16_MAX)
         goto out;

      plan.short_count = 0;
      for (unsigned r = 0; r < t->relocation_count; ++r) {
         const uint64_t addr = t->relocations[r].address;
         uint16_t lo_off = 0, hi_off = 0;
         uint8_t lo_bytes = 0, hi_bytes = 0;
         if (!agx3d_ioto_classify_ldimm(agx3d_code.data, agx3d_code.size,
                                        tr_offsets[tr_lo_idx[r]],
                                        (uint32_t)addr, &lo_off, &lo_bytes))
            goto out;
         if (tr_hi_idx[r] != UINT16_MAX) {
            if (!agx3d_ioto_classify_ldimm(agx3d_code.data, agx3d_code.size,
                                           tr_offsets[tr_hi_idx[r]],
                                           (uint32_t)(addr >> 32), &hi_off,
                                           &hi_bytes))
               goto out;
         }

         uint8_t sm = HK_IOTO_RELOC_AGX3D;
         if (lo_bytes == 0)
            sm |= HK_IOTO_RELOC_AGX3D_LO_ZERO;
         else if (lo_bytes == 2)
            sm |= HK_IOTO_RELOC_AGX3D_LO_16;
         if (hi_bytes == 0)
            sm |= HK_IOTO_RELOC_AGX3D_HI_ZERO;
         else if (hi_bytes == 2)
            sm |= HK_IOTO_RELOC_AGX3D_HI_16;

         plan.relocs[r].offset = lo_off;
         plan.relocs[r].dest[0] =
            tr_hi_idx[r] != UINT16_MAX ? hi_off : UINT32_MAX;
         plan.relocs[r].dest[1] = 0;
         plan.relocs[r].short_mask = sm;
         if (sm & HK_IOTO_RELOC_AGX3D_CONSTRAINED)
            plan.short_relocs[plan.short_count++] = (uint8_t)r;
      }
      prog_bytes = agx3d_code.data;
      prog_len = agx3d_code.size;
   }

   /* Elide relocations for immutable shader/device constant ranges whose real
    * GPU VA is already baked into the template bytes and does not share a
    * cluster with any other range:
    * - shader promoted-constant rodata (lives in s->bo at AGX_M5_SHADER_BASE,
    *   whose hi >= 128 would otherwise force long-LDIMM patching every draw),
    * - device indexed texture/sampler heap pointer pair (immutable for dev). */
   uint8_t cluster_size[HK_IOTO_PATCH_MAX_RANGES] = {0};
   for (unsigned i = 0; i < plan.range_count; ++i)
      cluster_size[plan.leader[i]]++;

   struct agx3_ioto_uniform_range rodata_range = {0};
   bool rodata_valid = false;
   if (s && s->b.info.rodata.size_16 != 0 && s->bo && s->bo->va) {
      const struct agx_rodata *rodata = &s->b.info.rodata;
      rodata_valid = hk_agx3_g17p_rodata_range(
         rodata->base_uniform, rodata->size_16, hk_shader_rodata_base_va(s),
         hk_shader_rodata_offset(s), hk_shader_rodata_alloc_size(s),
         &rodata_range);
   }
   const unsigned texture_uniform_base =
      (s && s->info.agx3_gen1_fragment_rq) ? HK_NATIVE_QUERY_STATE_HALFS : 0;
   const bool indexed_heap_valid =
      s && s->info.agx3_indexed_sampler_valid &&
      !s->info.agx3_combined_sampler_valid &&
      dev->rodata.indexed_heap_pointers != 0;

   uint64_t immutable_mask = 0;
   for (unsigned i = 0; i < plan.range_count; ++i) {
      if (cluster_size[plan.leader[i]] != 1)
         continue;
      if (agx3d_synth_mask & BITFIELD64_BIT(i))
         continue;
      const struct agx3_ioto_uniform_range *r = &desc->uniform_ranges[i];
      if ((rodata_valid && r->address == rodata_range.address &&
           r->start_halfs == rodata_range.start_halfs &&
           r->size_halfs == rodata_range.size_halfs) ||
          (indexed_heap_valid &&
           r->address == dev->rodata.indexed_heap_pointers &&
           r->start_halfs == texture_uniform_base && r->size_halfs == 8u)) {
         immutable_mask |= BITFIELD64_BIT(i);
      }
   }

   if (immutable_mask) {
      unsigned out_r = 0;
      plan.short_count = 0;
      for (unsigned r = 0; r < plan.reloc_count; ++r) {
         if (immutable_mask & BITFIELD64_BIT(plan.relocs[r].range))
            continue;
         plan.relocs[out_r] = plan.relocs[r];
         const uint8_t sm = plan.relocs[out_r].short_mask;
         const bool is_short =
            is_agx3d ? (sm & HK_IOTO_RELOC_AGX3D_CONSTRAINED) != 0 : sm != 0;
         if (is_short)
            plan.short_relocs[plan.short_count++] = (uint8_t)out_r;
         out_r++;
      }
      plan.reloc_count = (uint8_t)out_r;
   }

   /* Partition non-AGX3D relocations with no short-lo entries into
    * [0..short_count) short_hi (short_mask == 2) followed by
    * [short_count..reloc_count) full long (short_mask == 0), dropping
    * short_relocs[] so fits() and apply() run completely branchlessly. */
   bool partitioned_long_hi = !is_agx3d;
   for (unsigned r = 0; partitioned_long_hi && r < plan.reloc_count; ++r) {
      if (plan.relocs[r].short_mask != 0u && plan.relocs[r].short_mask != 2u)
         partitioned_long_hi = false;
   }
   if (partitioned_long_hi && plan.reloc_count) {
      struct hk_ioto_patch_reloc ordered[HK_IOTO_PATCH_MAX_RELOCS];
      unsigned s_out = 0;
      for (unsigned r = 0; r < plan.reloc_count; ++r) {
         if (plan.relocs[r].short_mask == 2u)
            ordered[s_out++] = plan.relocs[r];
      }
      assert(s_out == plan.short_count);
      unsigned l_out = s_out;
      for (unsigned r = 0; r < plan.reloc_count; ++r) {
         if (plan.relocs[r].short_mask == 0u)
            ordered[l_out++] = plan.relocs[r];
      }
      assert(l_out == plan.reloc_count);
      memcpy(plan.relocs, ordered, plan.reloc_count * sizeof(plan.relocs[0]));
   }

   struct hk_ioto_patch_shared_pair shared_pairs[HK_IOTO_PATCH_MAX_RANGES];
   uint8_t shared_pair_count = 0;
   if (plan.shared) {
      for (unsigned i = 0; i < plan.range_count; ++i) {
         const uint8_t leader = plan.leader[i];
         if (leader == i)
            continue;
         const uint64_t diff = plan.address[i] - plan.address[leader];
         if (diff > UINT32_MAX)
            goto out;
         shared_pairs[shared_pair_count++] = (struct hk_ioto_patch_shared_pair){
            .delta = (uint32_t)diff,
            .child = (uint8_t)i,
            .leader = leader,
         };
      }
   }

   const size_t relocs_bytes =
      (size_t)plan.reloc_count * sizeof(struct hk_ioto_patch_reloc);
   const size_t bytes_offset = relocs_bytes;
   const size_t cold_offset = align(bytes_offset + prog_len, 8u);
   if (prog_len > UINT16_MAX || bytes_offset > UINT16_MAX ||
       cold_offset > UINT16_MAX)
      goto out;

   const size_t shared_pair_bytes =
      (size_t)shared_pair_count * sizeof(struct hk_ioto_patch_shared_pair);
   const size_t short_bytes =
      partitioned_long_hi ? 0 : (size_t)plan.short_count;
   const size_t range_meta_off =
      align(cold_offset + shared_pair_bytes + short_bytes, 2u);
   const size_t range_meta_bytes =
      (size_t)plan.range_count * 2u * sizeof(uint16_t);
   const size_t data_size = range_meta_off + range_meta_bytes;

   l = calloc(1, sizeof(*l) + data_size);
   if (!l)
      goto out;

   l->s = s;
   l->independent_mask = ind_mask;
   l->inline_imm_mask = inline_imm_mask;
   l->inline_imm_va_mask = inline_imm_va_mask;
   uint64_t reloc_range_mask = 0;
   uint64_t short_range_mask = 0;
   for (unsigned r = 0; r < plan.reloc_count; ++r) {
      const uint64_t bit = BITFIELD64_BIT(plan.relocs[r].range);
      reloc_range_mask |= bit;
      const uint8_t sm = plan.relocs[r].short_mask;
      const bool is_short =
         is_agx3d ? (sm & HK_IOTO_RELOC_AGX3D_CONSTRAINED) != 0 : sm != 0;
      if (is_short)
         short_range_mask |= bit;
   }
   l->reloc_range_mask = reloc_range_mask;
   l->short_range_mask = short_range_mask;
   l->imageblock = desc->imageblock;
   l->threadgroup_memory_size_B = desc->threadgroup_memory_size_B;
   l->range_count = plan.range_count;
   l->reloc_count = plan.reloc_count;
   l->shared_pair_count = shared_pair_count;
   l->short_count = plan.short_count;
   l->has_constant_program = desc->constant_program.code_size != 0;
   l->partitioned_long_hi = partitioned_long_hi;
   l->length = (uint16_t)prog_len;
   l->bytes_offset = (uint16_t)bytes_offset;
   l->cold_offset = (uint16_t)cold_offset;

   if (relocs_bytes)
      memcpy(l->data, plan.relocs, relocs_bytes);
   if (prog_len)
      memcpy(l->data + bytes_offset, prog_bytes, prog_len);

   size_t off = cold_offset;
   if (shared_pair_bytes) {
      memcpy(l->data + off, shared_pairs, shared_pair_bytes);
      off += shared_pair_bytes;
   }
   if (short_bytes) {
      memcpy(l->data + off, plan.short_relocs, short_bytes);
   }
   uint16_t *range_start = (uint16_t *)(l->data + range_meta_off);
   uint16_t *range_size = range_start + plan.range_count;
   for (unsigned i = 0; i < plan.range_count; ++i) {
      range_start[i] = desc->uniform_ranges[i].start_halfs;
      range_size[i] = desc->uniform_ranges[i].size_halfs;
   }

out:
   util_dynarray_fini(&agx3d_code);
   free(t);
   return l;
}

static struct hk_ioto_gfx_loader *
hk_ioto_gfx_loader_create(struct hk_device *dev, const struct hk_shader *s,
                          const struct hk_agx3_g17p_graphics_program_desc *desc,
                          uint64_t independent_mask,
                          const uint8_t *base_groups, bool force_long_ldimm)
{
   return hk_ioto_gfx_loader_create_ex(dev, s, desc, independent_mask,
                                       base_groups, force_long_ldimm, 0, 0);
}

static uint64_t
hk_ioto_gfx_loader_emit(struct hk_cmd_buffer *cmd,
                        const struct hk_ioto_gfx_loader *l,
                        const struct agx3_ioto_uniform_range *ranges)
{
   struct hk_ioto_arena *arena = &cmd->ioto;
   const uint32_t len = l->length;
   const uint32_t mask = HK_IOTO_PROGRAM_ALIGNMENT - 1;
   const uint8_t *src_bytes = hk_ioto_gfx_loader_bytes(l);

   if (likely(len != 0 && arena->map && arena->cursor <= arena->capacity &&
              arena->cursor <= UINT32_MAX - mask)) {
      const uint32_t offset = (arena->cursor + mask) & ~mask;
      if (likely(offset <= arena->capacity && len <= arena->capacity - offset)) {
         uint8_t *dst = arena->map + offset;
         const uint64_t va = arena->base + offset;
         arena->cursor = offset + len;
         arena->programs++;
         arena->program_bytes += len;
         if (unlikely(!hk_g17p_cached_cmd_memory(&hk_cmd_buffer_device(cmd)->dev)))
            agx_bo_assert_range(arena->bo, offset, len);
         if (likely(len <= 512))
            hk_copy_small_inline(dst, src_bytes, len);
         else
            memcpy(dst, src_bytes, len);
         hk_ioto_gfx_loader_apply(l, ranges, dst);
         return va;
      }
   }

   struct hk_ioto_reservation r;
   if (!hk_cmd_reserve_ioto_program_slow(cmd, len, "G17P graphics loader", &r))
      return 0;

   if (likely(len <= 512))
      hk_copy_small_inline(r.map, src_bytes, len);
   else
      memcpy(r.map, src_bytes, len);
   hk_ioto_gfx_loader_apply(l, ranges, r.map);

   return hk_cmd_publish_ioto_program(cmd, &r, len);
}

/* Same-primary delta emit: when command memory is CPU-cached and prev_program
 * lives in the active ioto arena BO, copy from the L1-hot previous program and
 * patch only the relocations whose ranges changed. Falls back to full template
 * emit across BO growth, uncached memory, or out-of-arena prev_program. */
static uint64_t
hk_ioto_gfx_loader_emit_delta(struct hk_cmd_buffer *cmd,
                              const struct hk_ioto_gfx_loader *l,
                              const struct agx3_ioto_uniform_range *ranges,
                              uint64_t prev_program, uint64_t changed_mask)
{
   struct hk_ioto_arena *arena = &cmd->ioto;
   const uint32_t len = l->length;
   const uint32_t mask = HK_IOTO_PROGRAM_ALIGNMENT - 1;
   const bool cached_mem =
      hk_g17p_cached_cmd_memory(&hk_cmd_buffer_device(cmd)->dev);

   if (likely(len != 0 && arena->map && arena->cursor <= arena->capacity &&
              arena->cursor <= UINT32_MAX - mask)) {
      const uint32_t offset = (arena->cursor + mask) & ~mask;
      if (likely(offset <= arena->capacity && len <= arena->capacity - offset)) {
         uint8_t *dst = arena->map + offset;
         const uint64_t va = arena->base + offset;
         const uint32_t prev_cursor = arena->cursor;
         arena->cursor = offset + len;
         arena->programs++;
         arena->program_bytes += len;
         if (unlikely(!cached_mem))
            agx_bo_assert_range(arena->bo, offset, len);

         if (likely(cached_mem && prev_program >= arena->base &&
                    prev_program - arena->base <= prev_cursor &&
                    len <= prev_cursor - (prev_program - arena->base))) {
            const uint8_t *prev_bytes =
               arena->map + (size_t)(prev_program - arena->base);
            if (likely(len <= 512))
               hk_copy_small_inline(dst, prev_bytes, len);
            else
               memcpy(dst, prev_bytes, len);
            hk_ioto_gfx_loader_apply_delta(l, ranges, changed_mask, dst);
            return va;
         }

         const uint8_t *src_bytes = hk_ioto_gfx_loader_bytes(l);
         if (likely(len <= 512))
            hk_copy_small_inline(dst, src_bytes, len);
         else
            memcpy(dst, src_bytes, len);
         hk_ioto_gfx_loader_apply(l, ranges, dst);
         return va;
      }
   }

   return hk_ioto_gfx_loader_emit(cmd, l, ranges);
}

static bool
hk_g17p_graphics_program_desc_init(
   struct hk_cmd_buffer *cmd, struct hk_shader *s,
   struct hk_linked_shader *linked, const struct agx3_ioto_uniform_range *ranges,
   size_t range_count, struct hk_agx3_g17p_graphics_program_desc *desc);

struct hk_ioto_inline_push_loader {
   struct hk_ioto_inline_push_loader *next;
   const struct hk_shader *s;
   uint16_t uniform_half[AGX3_INLINE_IMM_MAX_DWORDS];
   uint32_t static_value[AGX3_INLINE_IMM_MAX_DWORDS];
   uint8_t is_push_mask;
   uint8_t draw_params_mask;
   uint8_t total_dwords;
   uint8_t push_count;
   bool has_draw_params;
   bool is_agx3d;
   uint16_t push_byte_off[AGX3_INLINE_IMM_MAX_PUSH_DWORDS];
   uint32_t ldimm_dest[AGX3_INLINE_IMM_MAX_PUSH_DWORDS];
   uint16_t ldimm_offset[AGX3_INLINE_IMM_MAX_PUSH_DWORDS];
   uint32_t draw_params_ldimm_dest[2];
   uint16_t draw_params_ldimm_offset[2];
   uint16_t length;
   uint8_t bytes[];
};

static bool
hk_ioto_inline_push_loader_matches(const struct hk_ioto_inline_push_loader *il,
                                   const struct hk_shader *s,
                                   const uint16_t *uniform_halfs,
                                   const uint32_t *initial_values,
                                   uint8_t is_push_mask,
                                   uint8_t draw_params_mask,
                                   unsigned total_dwords,
                                   const uint16_t *push_byte_offs,
                                   unsigned push_count, bool has_draw_params)
{
   if (il->s != s || il->total_dwords != total_dwords ||
       il->push_count != push_count || il->is_push_mask != is_push_mask ||
       il->draw_params_mask != draw_params_mask ||
       il->has_draw_params != has_draw_params)
      return false;

   const uint8_t dyn_mask = is_push_mask | draw_params_mask;
   for (unsigned i = 0; i < total_dwords; ++i) {
      if (il->uniform_half[i] != uniform_halfs[i] ||
          (!(dyn_mask & BITFIELD_BIT(i)) &&
           il->static_value[i] != initial_values[i]))
         return false;
   }
   for (unsigned i = 0; i < push_count; ++i) {
      if (il->push_byte_off[i] != push_byte_offs[i])
         return false;
   }
   return true;
}

static const struct hk_ioto_inline_push_loader *
hk_ioto_inline_push_loader_get(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                               struct hk_linked_shader *linked,
                               const uint16_t *uniform_halfs,
                               const uint32_t *initial_values,
                               uint8_t is_push_mask, uint8_t draw_params_mask,
                               unsigned total_dwords,
                               const uint16_t *push_byte_offs,
                               unsigned push_count, bool has_draw_params)
{
   for (struct hk_ioto_inline_push_loader *it =
           p_atomic_read(&linked->g17p_inline_push_loaders);
        it; it = it->next) {
      if (hk_ioto_inline_push_loader_matches(
             it, s, uniform_halfs, initial_values, is_push_mask,
             draw_params_mask, total_dwords, push_byte_offs, push_count,
             has_draw_params))
         return it;
   }

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool is_agx3d = agx_chip_is_agx3d(dev->dev.chip);
   struct hk_agx3_g17p_graphics_program_desc desc;
   if (!hk_g17p_graphics_program_desc_init(cmd, s, linked, NULL, 0, &desc))
      return NULL;
   desc.program_va = dev->dev.shader_base + 0x10000;

   struct agx3_inline_imm_program *gen = malloc(sizeof(*gen));
   if (!gen)
      return NULL;

   const uint32_t *gen_initial = initial_values;
   uint32_t agx3d_initial[AGX3_INLINE_IMM_MAX_DWORDS];
   if (is_agx3d) {
      const uint8_t dyn_mask = is_push_mask | draw_params_mask;
      for (unsigned i = 0; i < total_dwords; ++i) {
         agx3d_initial[i] =
            (dyn_mask & BITFIELD_BIT(i)) ? 0x00010000u : initial_values[i];
      }
      gen_initial = agx3d_initial;
   }

   struct util_dynarray agx3d_code;
   util_dynarray_init(&agx3d_code, NULL);
   struct hk_ioto_inline_push_loader *il = NULL;
   if (!hk_agx3_vertex_inline_imm_program_generate(
          dev->dev.chip, &desc, uniform_halfs, gen_initial, total_dwords, gen))
      goto out;

   const uint8_t *prog_bytes = gen->program.bytes;
   size_t prog_len = gen->program.length;
   uint16_t agx3d_imm_offs[AGX3_INLINE_IMM_MAX_DWORDS] = {0};
   if (is_agx3d) {
      memcpy(util_dynarray_grow_bytes(&agx3d_code, 1, gen->program.length),
             gen->program.bytes, gen->program.length);
      unsigned tr_offsets[AGX3_INLINE_IMM_MAX_DWORDS];
      for (unsigned i = 0; i < total_dwords; ++i)
         tr_offsets[i] = gen->ldimm_offset[i];
      const struct agx3_transcode_ioto ioto = {
         .api_program = true,
         .shader_gprs = desc.nr_gprs,
      };
      const char *why = NULL;
      unsigned at = 0;
      if (!agx3_transcode_agx3d_ioto_with_offsets(
             &agx3d_code, 0, &ioto, tr_offsets, total_dwords, &why, &at) ||
          agx3d_code.size > HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE ||
          agx3d_code.size > UINT16_MAX)
         goto out;

      const uint8_t dyn_mask = is_push_mask | draw_params_mask;
      for (unsigned i = 0; i < total_dwords; ++i) {
         if (!(dyn_mask & BITFIELD_BIT(i)))
            continue;
         uint16_t imm_off = 0;
         uint8_t imm_bytes = 0;
         if (!agx3d_ioto_classify_ldimm(agx3d_code.data, agx3d_code.size,
                                        tr_offsets[i], 0x00010000u, &imm_off,
                                        &imm_bytes) ||
             imm_bytes != 4)
            goto out;
         agx3d_imm_offs[i] = imm_off;
      }
      prog_bytes = agx3d_code.data;
      prog_len = agx3d_code.size;
   }

   il = calloc(1, sizeof(*il) + prog_len);
   if (!il)
      goto out;

   il->s = s;
   il->total_dwords = gen->dword_count;
   il->push_count = (uint8_t)push_count;
   il->is_push_mask = is_push_mask;
   il->draw_params_mask = draw_params_mask;
   il->has_draw_params = has_draw_params;
   il->is_agx3d = is_agx3d;
   il->length = (uint16_t)prog_len;
   memcpy(il->bytes, prog_bytes, prog_len);
   unsigned p = 0;
   unsigned dp = 0;
   for (unsigned i = 0; i < total_dwords; ++i) {
      il->uniform_half[i] = uniform_halfs[i];
      il->static_value[i] = initial_values[i];
      if (is_push_mask & BITFIELD_BIT(i)) {
         assert(p < push_count);
         il->push_byte_off[p] = push_byte_offs[p];
         il->ldimm_offset[p] =
            is_agx3d ? agx3d_imm_offs[i] : gen->ldimm_offset[i];
         il->ldimm_dest[p] =
            is_agx3d ? 0 : agx_ioto_load_ldimm_long_dest(gen->ldimm_dest_half[i]);
         p++;
      } else if (draw_params_mask & BITFIELD_BIT(i)) {
         assert(dp < 2);
         il->draw_params_ldimm_offset[dp] =
            is_agx3d ? agx3d_imm_offs[i] : gen->ldimm_offset[i];
         il->draw_params_ldimm_dest[dp] =
            is_agx3d ? 0 : agx_ioto_load_ldimm_long_dest(gen->ldimm_dest_half[i]);
         dp++;
      }
   }
   assert(p == push_count);
   assert(dp == (has_draw_params ? 2u : 0u));

   while (true) {
      struct hk_ioto_inline_push_loader *head =
         p_atomic_read(&linked->g17p_inline_push_loaders);
      il->next = head;
      if (p_atomic_cmpxchg_ptr(&linked->g17p_inline_push_loaders, head, il) ==
          head)
         break;
   }

out:
   util_dynarray_fini(&agx3d_code);
   free(gen);
   return il;
}

static inline void
hk_ioto_cache_snapshot_mru(
   const struct hk_graphics_ioto_cache_entry *cached,
   struct hk_ioto_history_entry *dst)
{
   dst->loader = cached->loader;
   dst->inline_push_loader = cached->inline_push_loader;
   dst->loader_linked = cached->loader_linked;
   dst->loader_program = cached->loader_program;
   if (cached->loader) {
      const uint8_t range_count = cached->loader->range_count;
      assert(range_count <= HK_AGX3_G17P_GRAPHICS_MAX_RANGES);
      dst->range_count = range_count;
      dst->push_count = 0;
      dst->has_draw_params = false;
      if (range_count) {
         hk_copy_small_inline(dst->loader_ranges, cached->loader_ranges,
                              range_count * sizeof(dst->loader_ranges[0]));
      }
   } else if (cached->inline_push_loader) {
      const uint8_t push_count = cached->inline_push_loader->push_count;
      const bool has_draw_params = cached->inline_push_loader->has_draw_params;
      assert(push_count <= AGX3_INLINE_IMM_MAX_PUSH_DWORDS);
      dst->range_count = 0;
      dst->push_count = push_count;
      dst->has_draw_params = has_draw_params;
      if (push_count) {
         hk_copy_small_inline(dst->inline_push_values,
                              cached->inline_push_values,
                              push_count * sizeof(dst->inline_push_values[0]));
      }
      if (has_draw_params) {
         dst->inline_draw_params[0] = cached->inline_draw_params[0];
         dst->inline_draw_params[1] = cached->inline_draw_params[1];
      }
   } else {
      dst->range_count = 0;
      dst->push_count = 0;
      dst->has_draw_params = false;
   }
}

static inline void
hk_ioto_cache_restore_mru(
   struct hk_graphics_ioto_cache_entry *cached,
   const struct hk_ioto_history_entry *src)
{
   cached->loader = src->loader;
   cached->inline_push_loader = src->inline_push_loader;
   cached->loader_linked = src->loader_linked;
   cached->loader_program = src->loader_program;
   cached->loader_range_count = src->range_count;
   cached->inline_push_count = src->push_count;
   cached->inline_has_draw_params = src->has_draw_params;
   if (src->loader && src->range_count) {
      hk_copy_small_inline(cached->loader_ranges, src->loader_ranges,
                           src->range_count * sizeof(cached->loader_ranges[0]));
   } else if (src->inline_push_loader) {
      if (src->push_count) {
         hk_copy_small_inline(cached->inline_push_values,
                              src->inline_push_values,
                              src->push_count *
                                 sizeof(cached->inline_push_values[0]));
      }
      if (src->has_draw_params) {
         cached->inline_draw_params[0] = src->inline_draw_params[0];
         cached->inline_draw_params[1] = src->inline_draw_params[1];
      }
   }
}

static inline bool
hk_ioto_cache_mru_valid(
   const struct hk_graphics_ioto_cache_entry *cached)
{
   return cached->loader_program != 0 &&
          ((cached->loader &&
            cached->loader->range_count <= HK_AGX3_G17P_GRAPHICS_MAX_RANGES) ||
           (cached->inline_push_loader &&
            cached->inline_push_loader->push_count <=
               AGX3_INLINE_IMM_MAX_PUSH_DWORDS));
}

/* Digests of the inputs of a published program, to skip history entries that
 * cannot match. Equal digests do not prove a match. */
static inline uint32_t
hk_ioto_digest_add(uint32_t digest, uint64_t value)
{
   const uint64_t mixed = (digest ^ value) * UINT64_C(0x9e3779b97f4a7c15);
   return (uint32_t)(mixed >> 32);
}

static inline uint32_t
hk_ioto_loader_digest(const struct hk_ioto_gfx_loader *l,
                           const struct agx3_ioto_uniform_range *ranges,
                           size_t range_count)
{
   uint32_t digest = hk_ioto_digest_add(0, (uintptr_t)l);
   for (size_t i = 0; i < range_count; ++i)
      digest = hk_ioto_digest_add(digest, ranges[i].address);
   return digest;
}

static inline uint32_t
hk_ioto_inline_push_digest(const struct hk_ioto_inline_push_loader *il,
                                const uint32_t *values,
                                const uint32_t draw_params[2])
{
   uint32_t digest = hk_ioto_digest_add(0, (uintptr_t)il);
   for (unsigned i = 0; i < il->push_count; ++i)
      digest = hk_ioto_digest_add(digest, values[i]);
   if (il->has_draw_params) {
      digest = hk_ioto_digest_add(
         digest, ((uint64_t)draw_params[1] << 32) | draw_params[0]);
   }
   return digest;
}

/* Store the valid MRU entry in slot, over what was there. */
static inline void
hk_ioto_cache_store_mru(struct hk_graphics_ioto_cache_entry *cached,
                             unsigned slot)
{
   hk_ioto_cache_snapshot_mru(cached, &cached->history[slot]);
   if (likely(cached->mru_digest_program == cached->loader_program)) {
      cached->history_digest[slot] = cached->mru_digest;
   } else {
      cached->history_digest[slot] =
         cached->loader
            ? hk_ioto_loader_digest(cached->loader, cached->loader_ranges,
                                         cached->loader->range_count)
            : hk_ioto_inline_push_digest(cached->inline_push_loader,
                                              cached->inline_push_values,
                                              cached->inline_draw_params);
   }
}

static inline void
hk_ioto_cache_demote_mru(struct hk_graphics_ioto_cache_entry *cached)
{
   if (!hk_ioto_cache_mru_valid(cached))
      return;
   if (!cached->history_count) {
      for (unsigned i = 0; i < HK_IOTO_HISTORY_SLOTS; ++i)
         cached->history_order[i] = (uint8_t)i;
   }
   /* Take a free slot, else that of the least recently used entry. */
   const unsigned keep =
      MIN2((unsigned)cached->history_count, HK_IOTO_HISTORY_SLOTS - 1u);
   const uint8_t slot = cached->history_order[keep];
   for (unsigned i = keep; i > 0; --i)
      cached->history_order[i] = cached->history_order[i - 1];
   cached->history_order[0] = slot;
   hk_ioto_cache_store_mru(cached, slot);
   cached->history_count = (uint8_t)(keep + 1u);
}

/* Make the entry at position pos of history_order[] the MRU one. */
static inline void
hk_ioto_cache_promote_history(
   struct hk_graphics_ioto_cache_entry *cached, unsigned pos)
{
   const uint8_t slot = cached->history_order[pos];
   const uint32_t hit_digest = cached->history_digest[slot];
   const struct hk_ioto_history_entry *src = &cached->history[slot];
   const struct hk_ioto_gfx_loader *hit_loader = src->loader;
   const struct hk_ioto_inline_push_loader *hit_inline_loader =
      src->inline_push_loader;
   const struct hk_linked_shader *hit_linked = src->loader_linked;
   const uint64_t hit_program = src->loader_program;
   const uint8_t hit_range_count = src->range_count;
   const uint8_t hit_push_count = src->push_count;
   const bool hit_has_draw_params = src->has_draw_params;
   struct agx3_ioto_uniform_range
      hit_ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint32_t hit_push_values[AGX3_INLINE_IMM_MAX_PUSH_DWORDS];
   uint32_t hit_draw_params[2];

   if (hit_loader && hit_range_count) {
      hk_copy_small_inline(hit_ranges, src->loader_ranges,
                           hit_range_count * sizeof(hit_ranges[0]));
   } else if (hit_inline_loader) {
      if (hit_push_count)
         memcpy(hit_push_values, src->inline_push_values,
                sizeof(hit_push_values));
      if (hit_has_draw_params) {
         hit_draw_params[0] = src->inline_draw_params[0];
         hit_draw_params[1] = src->inline_draw_params[1];
      }
   }

   if (hk_ioto_cache_mru_valid(cached)) {
      /* The two entries swap places. */
      for (unsigned i = pos; i > 0; --i)
         cached->history_order[i] = cached->history_order[i - 1];
      cached->history_order[0] = slot;
      hk_ioto_cache_store_mru(cached, slot);
   } else {
      /* The slot becomes the first free one. */
      for (unsigned i = pos; i + 1u < cached->history_count; ++i)
         cached->history_order[i] = cached->history_order[i + 1];
      cached->history_count--;
      cached->history_order[cached->history_count] = slot;
   }
   cached->loader = hit_loader;
   cached->inline_push_loader = hit_inline_loader;
   cached->loader_linked = hit_linked;
   cached->loader_program = hit_program;
   cached->loader_range_count = hit_range_count;
   cached->inline_push_count = hit_push_count;
   cached->inline_has_draw_params = hit_has_draw_params;
   if (hit_loader && hit_range_count) {
      hk_copy_small_inline(cached->loader_ranges, hit_ranges,
                           hit_range_count * sizeof(cached->loader_ranges[0]));
   } else if (hit_inline_loader) {
      if (hit_push_count)
         memcpy(cached->inline_push_values, hit_push_values,
                sizeof(cached->inline_push_values));
      if (hit_has_draw_params) {
         cached->inline_draw_params[0] = hit_draw_params[0];
         cached->inline_draw_params[1] = hit_draw_params[1];
      }
   }
   cached->mru_digest = hit_digest;
   cached->mru_digest_program = cached->loader_program;
}

static inline bool
hk_ioto_gfx_loader_addrs_equal(const struct agx3_ioto_uniform_range *a,
                               const struct agx3_ioto_uniform_range *b,
                               size_t range_count)
{
   for (size_t i = 0; i < range_count; ++i) {
      if (a[i].address != b[i].address)
         return false;
   }
   return true;
}

static inline uint64_t
hk_ioto_cache_hit_gfx_history(
   struct hk_graphics_ioto_cache_entry *cached,
   const struct hk_linked_shader *linked, const struct hk_ioto_gfx_loader *l,
   const struct agx3_ioto_uniform_range *ranges, size_t range_count,
   uint32_t *digest_out, bool *digest_valid_out)
{
   const unsigned count = cached->history_count;
   if (!count) {
      *digest_valid_out = false;
      return 0;
   }
   const uint32_t digest = hk_ioto_loader_digest(l, ranges, range_count);
   *digest_out = digest;
   *digest_valid_out = true;
   for (unsigned h = 0; h < count; ++h) {
      const unsigned slot = cached->history_order[h];
      if (likely(cached->history_digest[slot] != digest))
         continue;
      const struct hk_ioto_history_entry *e = &cached->history[slot];
      if (e->loader == l && e->loader_linked == linked && e->loader_program &&
          e->range_count == range_count &&
          hk_ioto_gfx_loader_addrs_equal(e->loader_ranges, ranges,
                                         range_count)) {
         const uint64_t published = e->loader_program;
         hk_ioto_cache_promote_history(cached, h);
         return published;
      }
   }
   return 0;
}

static uint64_t
hk_ioto_inline_push_loader_publish(
   struct hk_cmd_buffer *cmd, struct hk_linked_shader *linked,
   struct hk_graphics_ioto_cache_entry *cached,
   const struct hk_ioto_inline_push_loader *il, const uint8_t *push_data,
   const uint32_t draw_params[2])
{
   uint32_t values[AGX3_INLINE_IMM_MAX_PUSH_DWORDS];
   for (unsigned i = 0; i < il->push_count; ++i)
      memcpy(&values[i], push_data + il->push_byte_off[i], sizeof(values[i]));

   if (cached->inline_push_loader == il && cached->loader_linked == linked &&
       cached->loader_program &&
       (il->push_count == 0 ||
        memcmp(cached->inline_push_values, values,
               il->push_count * sizeof(values[0])) == 0) &&
       (!il->has_draw_params ||
        (cached->inline_draw_params[0] == draw_params[0] &&
         cached->inline_draw_params[1] == draw_params[1]))) {
      cached->history_miss_streak = 0;
      return cached->loader_program;
   }

   const bool had_history = cached->history_count != 0;
   const uint32_t digest =
      had_history ? hk_ioto_inline_push_digest(il, values, draw_params)
                  : 0;
   for (unsigned h = 0; h < cached->history_count; ++h) {
      const unsigned slot = cached->history_order[h];
      if (likely(cached->history_digest[slot] != digest))
         continue;
      const struct hk_ioto_history_entry *e = &cached->history[slot];
      if (e->inline_push_loader == il && e->loader_linked == linked &&
          e->loader_program && e->push_count == il->push_count &&
          e->has_draw_params == il->has_draw_params &&
          (il->push_count == 0 ||
           memcmp(e->inline_push_values, values,
                  il->push_count * sizeof(values[0])) == 0) &&
          (!il->has_draw_params ||
           (e->inline_draw_params[0] == draw_params[0] &&
            e->inline_draw_params[1] == draw_params[1]))) {
         const uint64_t published = e->loader_program;
         hk_ioto_cache_promote_history(cached, h);
         cached->history_miss_streak = 0;
         return published;
      }
   }

   struct hk_ioto_arena *arena = &cmd->ioto;
   const uint32_t len = il->length;
   const uint32_t mask = HK_IOTO_PROGRAM_ALIGNMENT - 1;
   uint8_t *dst = NULL;
   uint64_t published = 0;
   struct hk_ioto_reservation r;
   bool slow = false;

   if (likely(len != 0 && arena->map && arena->cursor <= arena->capacity &&
              arena->cursor <= UINT32_MAX - mask)) {
      const uint32_t offset = (arena->cursor + mask) & ~mask;
      if (likely(offset <= arena->capacity && len <= arena->capacity - offset)) {
         dst = arena->map + offset;
         published = arena->base + offset;
         arena->cursor = offset + len;
         arena->programs++;
         arena->program_bytes += len;
         if (unlikely(!hk_g17p_cached_cmd_memory(&hk_cmd_buffer_device(cmd)->dev)))
            agx_bo_assert_range(arena->bo, offset, len);
      }
   }

   if (unlikely(!dst)) {
      if (!hk_cmd_reserve_ioto_program_slow(cmd, len,
                                            "G17P inline push loader", &r))
         return 0;
      dst = r.map;
      slow = true;
   }

   if (likely(len <= 512))
      hk_copy_small_inline(dst, il->bytes, len);
   else
      memcpy(dst, il->bytes, len);
   for (unsigned i = 0; i < il->push_count; ++i)
      hk_ioto_patch_inline_u32(dst, il->is_agx3d, il->ldimm_offset[i],
                               il->ldimm_dest[i], values[i]);
   if (il->has_draw_params) {
      hk_ioto_patch_inline_u32(dst, il->is_agx3d,
                               il->draw_params_ldimm_offset[0],
                               il->draw_params_ldimm_dest[0], draw_params[0]);
      hk_ioto_patch_inline_u32(dst, il->is_agx3d,
                               il->draw_params_ldimm_offset[1],
                               il->draw_params_ldimm_dest[1], draw_params[1]);
   }

   if (unlikely(slow)) {
      published = hk_cmd_publish_ioto_program(cmd, &r, len);
      if (!published)
         return 0;
   }

   hk_ioto_cache_demote_mru(cached);
   cached->loader = NULL;
   cached->inline_push_loader = il;
   cached->loader_linked = linked;
   cached->loader_program = published;
   cached->mru_digest = digest;
   cached->mru_digest_program = had_history ? published : 0;
   cached->loader_range_count = 0;
   cached->inline_push_count = il->push_count;
   cached->inline_has_draw_params = il->has_draw_params;
   if (il->push_count)
      memcpy(cached->inline_push_values, values,
             il->push_count * sizeof(values[0]));
   if (il->has_draw_params) {
      cached->inline_draw_params[0] = draw_params[0];
      cached->inline_draw_params[1] = draw_params[1];
   }
   return published;
}

static inline bool
hk_ioto_gfx_loader_ranges_diff(const struct agx3_ioto_uniform_range *a,
                               const struct agx3_ioto_uniform_range *b,
                               size_t range_count, uint64_t *changed_mask_out)
{
   uint64_t changed_mask = 0;
   for (size_t i = 0; i < range_count; ++i) {
      if (unlikely(a[i].start_halfs != b[i].start_halfs ||
                   a[i].size_halfs != b[i].size_halfs))
         return false;
      changed_mask |= (uint64_t)(a[i].address != b[i].address) << i;
   }
   *changed_mask_out = changed_mask;
   return true;
}

static inline void
hk_superset_capture_agx3_fs_ranges(
   struct hk_cmd_buffer *cmd,
   const struct agx3_ioto_uniform_range *ranges, size_t range_count,
   uint64_t prog)
{
   if (unlikely(cmd->m5_superset.tracking && prog &&
                range_count <= HK_AGX3_G17P_GRAPHICS_MAX_RANGES)) {
      memcpy(cmd->m5_superset.last_ranges, ranges,
             range_count * sizeof(ranges[0]));
      cmd->m5_superset.last_range_count = (uint8_t)range_count;
      cmd->m5_superset.last_fs_program = prog;
      cmd->m5_superset.last_ranges_valid = true;
   }
}

static inline void
hk_superset_capture_agx3_fs_launch_ranges(
   struct hk_cmd_buffer *cmd, const struct hk_ioto_launch *launch,
   const struct agx3_ioto_uniform_range *ranges, size_t count, uint64_t prog)
{
   if (unlikely(cmd->m5_superset.tracking && prog &&
                count <= HK_AGX3_G17P_GRAPHICS_MAX_RANGES)) {
      for (unsigned i = 0; i < count; ++i) {
         cmd->m5_superset.last_ranges[i] = (struct agx3_ioto_uniform_range){
            .address = ranges[i].address,
            .start_halfs = launch->start_halfs[i],
            .size_halfs = launch->size_halfs[i],
         };
      }
      cmd->m5_superset.last_range_count = (uint8_t)count;
      cmd->m5_superset.last_fs_program = prog;
      cmd->m5_superset.last_ranges_valid = true;
   }
}

static inline int
hk_ioto_prog_cache_stage(const struct hk_graphics_state *gfx,
                         const struct hk_graphics_ioto_cache_entry *cached)
{
   if (cached == &gfx->g17p_ioto[0])
      return 0;
   if (cached == &gfx->g17p_ioto[1])
      return 1;
   return -1;
}

static inline uint64_t
hk_ioto_prog_cache_ranges_hash(const struct agx3_ioto_uniform_range *ranges,
                               size_t count)
{
   uint64_t h = (uint64_t)count * UINT64_C(0x9e3779b97f4a7c15);
   for (unsigned i = 0; i < count; ++i)
      h = (h ^ ranges[i].address) * UINT64_C(0x9e3779b97f4a7c15);
   h ^= h >> 30;
   h *= UINT64_C(0xbf58476d1ce4e5b9);
   h ^= h >> 27;
   return h;
}

static inline unsigned
hk_ioto_prog_cache_set_for_hash(const struct hk_linked_shader *linked,
                                uint64_t addrs_h)
{
   return (hk_ioto_prog_cache_set_index(linked) ^
           (unsigned)(addrs_h >> 28)) &
          (HK_IOTO_PROG_CACHE_SETS - 1u);
}

static inline uint32_t
hk_ioto_prog_cache_tag(const struct hk_linked_shader *linked,
                       const struct hk_ioto_gfx_loader *l, uint64_t addrs_h)
{
   const uint64_t ptr_mix =
      (((uint64_t)(uintptr_t)linked * UINT64_C(0x9e3779b97f4a7c15)) >> 32) ^
      (((uint64_t)(uintptr_t)l * UINT64_C(0xbf58476d1ce4e5b9)) >> 32);
   return (uint32_t)(addrs_h ^ ptr_mix);
}

static inline void
hk_ioto_prog_cache_promote_way(struct hk_ioto_prog_cache_set *set, unsigned w)
{
   if (set->order[0] == w)
      return;
   uint8_t prev = set->order[0];
   set->order[0] = (uint8_t)w;
   for (unsigned k = 1; k < HK_IOTO_PROG_CACHE_WAYS; ++k) {
      const uint8_t cur = set->order[k];
      set->order[k] = prev;
      if (cur == w)
         break;
      prev = cur;
   }
}

uint64_t
hk_ioto_prog_cache_lookup(struct hk_graphics_state *gfx, unsigned stage,
                          const struct hk_linked_shader *linked,
                          const struct hk_ioto_gfx_loader *l,
                          const struct agx3_ioto_uniform_range *ranges,
                          size_t count, uint64_t *addrs_hash_out)
{
   if (unlikely(count > HK_IOTO_PROG_CACHE_MAX_RANGES))
      return 0;

   const uint64_t addrs_h = hk_ioto_prog_cache_ranges_hash(ranges, count);
   if (addrs_hash_out)
      *addrs_hash_out = addrs_h;

   const uint32_t cur_gen = gfx->g17p_ioto_prog_cache_gen[stage];
   if (unlikely(!cur_gen || !gfx->g17p_ioto_prog_cache))
      return 0;

   const unsigned set_idx = hk_ioto_prog_cache_set_for_hash(linked, addrs_h);
   const uint32_t tag = hk_ioto_prog_cache_tag(linked, l, addrs_h);
   struct hk_ioto_prog_cache_set *set =
      &gfx->g17p_ioto_prog_cache[stage][set_idx];

   for (unsigned w = 0; w < HK_IOTO_PROG_CACHE_WAYS; ++w) {
      if (set->gen[w] != cur_gen || set->tag[w] != tag ||
          set->count[w] != count)
         continue;
      const struct hk_ioto_prog_cache_way *way = &set->ways[w];
      if (way->linked != linked || way->loader != l)
         continue;
      uint64_t diff = 0;
      for (unsigned i = 0; i < count; ++i)
         diff |= way->addrs[i] ^ ranges[i].address;
      if (diff != 0)
         continue;
      if (likely(set->order_gen == cur_gen))
         hk_ioto_prog_cache_promote_way(set, w);
      return way->program;
   }
   return 0;
}

void
hk_ioto_prog_cache_insert(struct hk_cmd_buffer *cmd, unsigned stage,
                          const struct hk_linked_shader *linked,
                          const struct hk_ioto_gfx_loader *l, uint64_t program,
                          const struct agx3_ioto_uniform_range *ranges,
                          size_t count, bool have_hash, uint64_t addrs_h)
{
   if (unlikely(!program || count > HK_IOTO_PROG_CACHE_MAX_RANGES))
      return;

   struct hk_graphics_state *gfx = &cmd->state.gfx;
   if (unlikely(!gfx->g17p_ioto_prog_cache)) {
      gfx->g17p_ioto_prog_cache =
         calloc(2, sizeof(*gfx->g17p_ioto_prog_cache));
      if (unlikely(!gfx->g17p_ioto_prog_cache))
         return;
      gfx->g17p_ioto_prog_cache_gen[0] = 1;
      gfx->g17p_ioto_prog_cache_gen[1] = 1;
   }
   uint32_t cur_gen = gfx->g17p_ioto_prog_cache_gen[stage];
   if (unlikely(!cur_gen)) {
      cur_gen = 1;
      gfx->g17p_ioto_prog_cache_gen[stage] = cur_gen;
      for (unsigned s = 0; s < HK_IOTO_PROG_CACHE_SETS; ++s) {
         struct hk_ioto_prog_cache_set *zset =
            &gfx->g17p_ioto_prog_cache[stage][s];
         for (unsigned w = 0; w < HK_IOTO_PROG_CACHE_WAYS; ++w)
            zset->gen[w] = 0;
         zset->order_gen = 0;
      }
   }

   if (!have_hash)
      addrs_h = hk_ioto_prog_cache_ranges_hash(ranges, count);

   const unsigned set_idx = hk_ioto_prog_cache_set_for_hash(linked, addrs_h);
   const uint32_t tag = hk_ioto_prog_cache_tag(linked, l, addrs_h);
   struct hk_ioto_prog_cache_set *set =
      &gfx->g17p_ioto_prog_cache[stage][set_idx];

   if (unlikely(set->order_gen != cur_gen)) {
      set->order_gen = cur_gen;
      for (unsigned w = 0; w < HK_IOTO_PROG_CACHE_WAYS; ++w)
         set->order[w] = (uint8_t)w;
   }

   unsigned victim = HK_IOTO_PROG_CACHE_WAYS;
   unsigned free_way = HK_IOTO_PROG_CACHE_WAYS;
   for (unsigned w = 0; w < HK_IOTO_PROG_CACHE_WAYS; ++w) {
      if (set->gen[w] != cur_gen) {
         if (free_way == HK_IOTO_PROG_CACHE_WAYS)
            free_way = w;
         continue;
      }
      if (set->tag[w] == tag && set->count[w] == count &&
          set->ways[w].linked == linked && set->ways[w].loader == l) {
         uint64_t diff = 0;
         for (unsigned i = 0; i < count; ++i)
            diff |= set->ways[w].addrs[i] ^ ranges[i].address;
         if (diff == 0) {
            victim = w;
            break;
         }
      }
   }

   if (victim == HK_IOTO_PROG_CACHE_WAYS) {
      victim = free_way < HK_IOTO_PROG_CACHE_WAYS
                  ? free_way
                  : set->order[HK_IOTO_PROG_CACHE_WAYS - 1u];
   }

   set->gen[victim] = cur_gen;
   set->tag[victim] = tag;
   set->count[victim] = (uint8_t)count;
   struct hk_ioto_prog_cache_way *way = &set->ways[victim];
   way->linked = linked;
   way->loader = l;
   way->program = program;
   for (unsigned i = 0; i < count; ++i)
      way->addrs[i] = ranges[i].address;
   hk_ioto_prog_cache_promote_way(set, victim);

   cmd->used_gfx = true;
   cmd->g17p_gfx_caches_used = true;
}

static ALWAYS_INLINE bool
hk_ioto_cache_should_skip_backoff(const struct hk_graphics_ioto_cache_entry *c)
{
   const uint16_t streak = c->history_miss_streak;
   return streak >= HK_IOTO_CACHE_BACKOFF_THRESHOLD && (streak & 15u) != 0;
}

static ALWAYS_INLINE void
hk_ioto_cache_note_miss(struct hk_graphics_ioto_cache_entry *c)
{
   if (c->history_miss_streak < UINT16_MAX - 16u)
      c->history_miss_streak++;
   else
      c->history_miss_streak = HK_IOTO_CACHE_BACKOFF_THRESHOLD;
}

/* Publish l with the draw's range addresses, or a cached program when they
 * match an entry already emitted into cmd->ioto. */
static uint64_t
hk_ioto_gfx_loader_publish_ex(struct hk_cmd_buffer *cmd,
                              struct hk_linked_shader *linked,
                              struct hk_graphics_ioto_cache_entry *cached,
                              const struct hk_ioto_gfx_loader *l,
                              const struct agx3_ioto_uniform_range *ranges,
                              size_t range_count, bool *cache_hit_out)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const int prog_stage = hk_ioto_prog_cache_stage(gfx, cached);
   const bool capture_fs =
      unlikely(cmd->m5_superset.tracking &&
               cached == &gfx->g17p_ioto[1]);
   const bool same_primary = cached->loader == l &&
                             cached->loader_linked == linked &&
                             cached->loader_program != 0;

   /* The program is a function of the loader and the range addresses.
    * Compare fields explicitly rather than with memcmp():
    * struct agx3_ioto_uniform_range has 4 bytes of internal padding that
    * compilers leave indeterminate on struct assignment. */
   uint64_t changed_mask = 0;
   const bool ranges_layout_match =
      same_primary && cached->loader_range_count == range_count &&
      hk_ioto_gfx_loader_ranges_diff(cached->loader_ranges, ranges, range_count,
                                     &changed_mask);
   if (ranges_layout_match && changed_mask == 0) {
      cached->history_miss_streak = 0;
      if (unlikely(capture_fs))
         hk_superset_capture_agx3_fs_ranges(cmd, ranges, range_count,
                                            cached->loader_program);
      if (cache_hit_out)
         *cache_hit_out = true;
      return cached->loader_program;
   }

   const bool skip_cache = hk_ioto_cache_should_skip_backoff(cached);
   uint32_t digest = 0;
   bool digest_valid = false;
   if (!skip_cache && cached->history_count) {
      const uint64_t history_hit = hk_ioto_cache_hit_gfx_history(
         cached, linked, l, ranges, range_count, &digest, &digest_valid);
      if (history_hit) {
         cached->history_miss_streak = 0;
         if (prog_stage >= 0) {
            hk_ioto_prog_cache_insert(cmd, (unsigned)prog_stage, linked, l,
                                      history_hit, ranges, range_count, false,
                                      0);
         }
         if (unlikely(capture_fs))
            hk_superset_capture_agx3_fs_ranges(cmd, ranges, range_count,
                                               history_hit);
         if (cache_hit_out)
            *cache_hit_out = true;
         return history_hit;
      }
   }

   uint64_t prog_addrs_h = 0;
   if (prog_stage >= 0 && !skip_cache) {
      const uint64_t prog_hit = hk_ioto_prog_cache_lookup(
         gfx, (unsigned)prog_stage, linked, l, ranges, range_count,
         &prog_addrs_h);
      if (prog_hit) {
         cached->history_miss_streak = 0;
         if (cached->loader_program &&
             (cached->inline_push_loader != NULL ||
              cached->loader_range_count > HK_IOTO_PROG_CACHE_MAX_RANGES))
            hk_ioto_cache_demote_mru(cached);
         cached->loader = l;
         cached->inline_push_loader = NULL;
         cached->loader_linked = linked;
         cached->loader_program = prog_hit;
         cached->mru_digest = digest;
         cached->mru_digest_program = digest_valid ? prog_hit : 0;
         cached->loader_range_count = (uint8_t)range_count;
         cached->inline_push_count = 0;
         cached->inline_has_draw_params = false;
         memcpy(cached->loader_ranges, ranges,
                range_count * sizeof(ranges[0]));
         if (unlikely(capture_fs))
            hk_superset_capture_agx3_fs_ranges(cmd, ranges, range_count,
                                               prog_hit);
         if (cache_hit_out)
            *cache_hit_out = true;
         return prog_hit;
      }
   }

   if (cache_hit_out)
      *cache_hit_out = false;

   const uint64_t published =
      ranges_layout_match
         ? hk_ioto_gfx_loader_emit_delta(cmd, l, ranges, cached->loader_program,
                                         changed_mask)
         : hk_ioto_gfx_loader_emit(cmd, l, ranges);
   if (!published)
      return 0;

   /* Skip demoting the previous MRU into history[] on pipeline switches when
    * g17p_ioto_prog_cache already owns it (or while streaming-miss backoff is
    * active); keep history[] for same-pipeline multi-root cycles, inline push
    * loaders, >16-range loaders, and stages without prog_cache. */
   if (!skip_cache &&
       (prog_stage < 0 || same_primary ||
        cached->inline_push_loader != NULL ||
        cached->loader_range_count > HK_IOTO_PROG_CACHE_MAX_RANGES))
      hk_ioto_cache_demote_mru(cached);
   cached->loader = l;
   cached->inline_push_loader = NULL;
   cached->loader_linked = linked;
   cached->loader_program = published;
   cached->mru_digest = digest;
   cached->mru_digest_program = digest_valid ? published : 0;
   cached->loader_range_count = (uint8_t)range_count;
   cached->inline_push_count = 0;
   cached->inline_has_draw_params = false;
   memcpy(cached->loader_ranges, ranges, range_count * sizeof(ranges[0]));
   if (prog_stage >= 0 && !skip_cache) {
      hk_ioto_prog_cache_insert(cmd, (unsigned)prog_stage, linked, l, published,
                                ranges, range_count, true, prog_addrs_h);
   }
   hk_ioto_cache_note_miss(cached);
   if (unlikely(capture_fs))
      hk_superset_capture_agx3_fs_ranges(cmd, ranges, range_count, published);
   return published;
}

static inline uint64_t
hk_ioto_gfx_loader_publish(struct hk_cmd_buffer *cmd,
                           struct hk_linked_shader *linked,
                           struct hk_graphics_ioto_cache_entry *cached,
                           const struct hk_ioto_gfx_loader *l,
                           const struct agx3_ioto_uniform_range *ranges,
                           size_t range_count)
{
   return hk_ioto_gfx_loader_publish_ex(cmd, linked, cached, l, ranges,
                                        range_count, NULL);
}

/* The draw state that selects which ranges hk_g17p_graphics_uniform_ranges()
 * collects for a shader; everything else in their layout is the shader's. */
static inline uint8_t
hk_ioto_launch_flags(const struct hk_cmd_buffer *cmd, const struct hk_shader *s)
{
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   uint8_t flags = gfx->root ? 1 : 0;
   if (s->info.stage == MESA_SHADER_VERTEX) {
      flags |= (gfx->draw_params ? 2 : 0) | (gfx->draw_id_ptr ? 4 : 0) |
               (gfx->g17p_hoisted_preamble_va ? 32 : 0);
   } else if (s->info.stage == MESA_SHADER_FRAGMENT) {
      flags |= (hk_cmd_uses_blend_constant(cmd) ? 8 : 0) |
               (agx_tilebuffer_spills(&gfx->render.tilebuffer) ? 16 : 0);
   }
   return flags;
}

/* Whether a draw can replay the fragment launch over a copy of the root bytes
 * the shader reads, and which those are (hk_ioto_launch::fs_root_copy).
 * root_header_B is the size of the only ROOT range if it loads the header, else
 * 0. Every uniform the program may read comes from the header, so it does not
 * matter here which of them the compiler recorded as read; root_desc_addr
 * must lead to the bytes the shader reads and no others. */
static void
hk_ioto_launch_record_fs_root_copy(struct hk_ioto_launch *launch,
                                   const struct hk_shader *s,
                                   const struct hk_linked_shader *linked,
                                   uint8_t root_header_B)
{
   struct hk_root_spans copy = {0};
   if (launch->has_general_root) {
      copy = s->info.agx3_root_spans;
      if (!root_header_B || linked->g17p_prolog_uses_root ||
          hk_root_spans_empty(&copy))
         return;
   }
   if (launch->push_size_B) {
      const uint16_t start_B =
         hk_root_descriptor_offset(push) + launch->push_min_B;
      const uint16_t end_B = start_B + launch->push_size_B;
      copy.start_B[1] =
         copy.end_B[1] ? MIN2(copy.start_B[1], start_B) : start_B;
      copy.end_B[1] = MAX2(copy.end_B[1], end_B);
   }
   /* A load through an address may be wider than what the shader uses. */
   unsigned size_B = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(copy.end_B); ++i) {
      if (launch->has_general_root) {
         copy.start_B[i] = ROUND_DOWN_TO(copy.start_B[i], 16);
         copy.end_B[i] = MIN2(align(copy.end_B[i], 16),
                              sizeof(struct hk_root_descriptor_table));
      }
      size_B += copy.end_B[i] - copy.start_B[i];
   }
   if (size_B > HK_FS_ROOT_COPY_MAX_B)
      return;
   launch->fs_root_copy = copy;
   launch->fs_root_header_B = launch->has_general_root ? root_header_B : 0;
   launch->root_bypass_ok = true;
}

/* Remember how ranges, just collected with sources and published with l,
 * derive from the draw state. */
static void
hk_ioto_launch_record(struct hk_cmd_buffer *cmd, unsigned stage, unsigned slot,
                      struct hk_shader *s, struct hk_linked_shader *linked,
                      const struct hk_ioto_gfx_loader *l, uint8_t flags,
                      const struct hk_shader *hw_vs, uint64_t root,
                      const struct agx3_ioto_uniform_range *ranges,
                      size_t count, const uint8_t *sources)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_ioto_launch *launch = &gfx->g17p_launch[stage][slot];
   const struct agx_tilebuffer_layout *tib = &gfx->render.tilebuffer;

   hk_ioto_launch_slot_set_valid(gfx, stage, slot, false);
   launch->bypass_loader = NULL;
   launch->inline_push_loader = NULL;
   launch->root_bypass_ok = false;
   launch->has_general_root = false;
   launch->set_mask = 0;
   launch->root_dirty_deps = 0;
   launch->root_sets_only_bytes = 0;
   launch->reads_dynbuf = false;
   launch->recheck_ranges = false;
   launch->root_sets_only = false;
   launch->blend_const_bypass_ok = false;
   launch->simple_buffer_sources = false;
   launch->buf_root_static_check = false;
   launch->buf_set_mask = 0;
   launch->buf_static_check_mask = 0;
   launch->push_min_B = 0;
   launch->push_size_B = 0;
   launch->fs_root_copy = (struct hk_root_spans){0};
   launch->fs_root_header_B = 0;
   if (count > ARRAY_SIZE(launch->source))
      return;

   bool has_push = false;
   bool has_general_root = false;
   bool has_blend_const = false;
   bool has_root_blend_overlap = false;
   bool has_root_range = false;
   bool root_sets_only = false;
   uint8_t root_sets_only_bytes = 0;
   uint8_t root_header_B = 0;
   uint16_t set_mask = 0;
   uint8_t root_dirty_deps = 0;
   bool reads_dynbuf = false;
   uint16_t push_min_B = HK_MAX_PUSH_SIZE;
   uint16_t push_max_B = 0;
   bool all_inline_push =
      agx_chip_agx3_path(dev->dev.chip) &&
      s->info.stage == MESA_SHADER_VERTEX && !s->b.info.has_preamble &&
      !s->info.agx3_gen1_fragment_rq && !gfx->g17p_hoisted_preamble_va &&
      (!agx_chip_is_agx3d(dev->dev.chip) ||
       MAX2(linked->b.scratch_size, linked->b.agx3_spectpr_scratch_size) == 0) &&
      count > 0;
   uint16_t inline_uniform_halfs[AGX3_INLINE_IMM_MAX_DWORDS];
   uint32_t inline_init_vals[AGX3_INLINE_IMM_MAX_DWORDS];
   uint16_t inline_push_offs[AGX3_INLINE_IMM_MAX_PUSH_DWORDS];
   uint8_t inline_is_push_mask = 0;
   uint8_t inline_draw_params_mask = 0;
   bool inline_has_draw_params = false;
   unsigned inline_total_dwords = 0;
   unsigned inline_push_dwords = 0;

   for (unsigned i = 0; i < count; ++i) {
      uint64_t offset = 0;
      uint8_t set = 0;
      uint8_t span_index = 0;
      uint16_t descriptor_B = 0;
      switch (sources[i]) {
      case HK_IOTO_RANGE_SOURCE_CONSTANT:
         offset = ranges[i].address;
         if (all_inline_push) {
            const struct agx_rodata *rodata = &s->b.info.rodata;
            const unsigned dwords = ranges[i].size_halfs / 2u;
            if (rodata->size_16 != 0 && s->bo && s->bo->va && s->code_ptr &&
                s->code_size == s->b.info.binary_size &&
                ranges[i].address == hk_shader_rodata_va(s) &&
                ranges[i].start_halfs == rodata->base_uniform &&
                (rodata->offset & 3u) == 0 &&
                (ranges[i].start_halfs & 1u) == 0 &&
                (ranges[i].size_halfs & 1u) == 0 && dwords >= 1 &&
                dwords <= 4 &&
                ranges[i].start_halfs + ranges[i].size_halfs <= 512u &&
                rodata->offset <= s->code_size &&
                2u * ranges[i].size_halfs <= s->code_size - rodata->offset &&
                inline_total_dwords + dwords <= AGX3_INLINE_IMM_MAX_DWORDS) {
               const uint8_t *ro_bytes =
                  (const uint8_t *)s->code_ptr + rodata->offset;
               for (unsigned d = 0; d < dwords; ++d) {
                  uint32_t cval = 0;
                  memcpy(&cval, ro_bytes + 4u * d, sizeof(cval));
                  inline_uniform_halfs[inline_total_dwords] =
                     (uint16_t)(ranges[i].start_halfs + 2u * d);
                  inline_init_vals[inline_total_dwords] = cval;
                  inline_total_dwords++;
               }
            } else {
               all_inline_push = false;
            }
         }
         break;
      case HK_IOTO_RANGE_SOURCE_ROOT: {
         offset = ranges[i].address - root;
         const uint64_t end = offset + 2u * ranges[i].size_halfs;
         const uint64_t blend_lo =
            hk_root_descriptor_offset(draw.blend_constant);
         const uint64_t blend_hi =
            blend_lo + sizeof(gfx->descriptors.root.draw.blend_constant);
         if (offset < blend_hi && end > blend_lo)
            has_root_blend_overlap = true;
         const bool uses_root_ptr =
            linked->g17p_prolog_uses_root || linked->g17p_unrecorded_reads ||
            (s->b.info.agx3_root_uniform_usage_valid
                ? (s->b.info.agx3_main_uses_root_uniform ||
                   (s->b.info.has_preamble &&
                    s->b.info.agx3_preamble_uses_root_uniform))
                : s->info.agx3_uses_root);
         if (!has_root_range && offset == 0 && !uses_root_ptr &&
             s->info.set_count > 0 &&
             2u * ranges[i].size_halfs <= 8u * (1u + HK_MAX_SETS) &&
             !hk_root_span_overlaps_bypassable(offset, end)) {
            root_sets_only = true;
            root_sets_only_bytes = (uint8_t)(2u * ranges[i].size_halfs);
            const unsigned nsets = MIN2(s->info.set_count, HK_MAX_SETS);
            if (s->b.info.agx3_uniform_halfs_valid) {
               for (unsigned si = 0; si < nsets; ++si) {
                  const unsigned base = s->info.agx3_root_uniform + 4u + 4u * si;
                  if (base + 4u > ARRAY_SIZE(s->b.info.agx3_uniform_halfs) * 64u) {
                     set_mask |= (uint16_t)BITFIELD_BIT(si);
                     continue;
                  }
                  for (unsigned h = base; h < base + 4u; ++h) {
                     if (s->b.info.agx3_uniform_halfs[h / 64u] &
                         BITFIELD64_BIT(h % 64u)) {
                        set_mask |= (uint16_t)BITFIELD_BIT(si);
                        break;
                     }
                  }
               }
            } else {
               set_mask |= (uint16_t)BITFIELD_MASK(nsets);
            }
         } else {
            root_sets_only = false;
            root_sets_only_bytes = 0;
            root_dirty_deps = 0xff;
         }
         root_header_B =
            !has_root_range && offset == 0 && end <= 8u * (1u + HK_MAX_SETS)
               ? (uint8_t)end
               : 0;
         has_root_range = true;
         /* Offset 0 is the root/set header: it exposes root_desc_addr only
          * when the main body, preamble, or prolog reads it; otherwise it only
          * supplies root.sets[], which never change on bypassable updates.
          * Non-zero root uniform-DMA spans (e.g. draw.attrib_strides[]) read
          * only [offset, end), so they remain up to date in gfx->root whenever
          * disjoint from the four bypass-dirtyable regions. */
         if (offset == 0) {
            if (!s->b.info.agx3_root_uniform_usage_valid ||
                s->b.info.agx3_main_uses_root_uniform ||
                (s->b.info.has_preamble &&
                 s->b.info.agx3_preamble_uses_root_uniform) ||
                linked->g17p_prolog_uses_root ||
                linked->g17p_unrecorded_reads ||
                hk_root_span_overlaps_bypassable(offset, end))
               has_general_root = true;
         } else if (hk_root_span_overlaps_bypassable(offset, end)) {
            has_general_root = true;
         }
         break;
      }
      case HK_IOTO_RANGE_SOURCE_BLEND_CONST:
         root_dirty_deps |= HK_ROOT_DIRTY_BLEND_CONST;
         offset = ranges[i].address - root;
         if (offset != hk_root_descriptor_offset(draw.blend_constant) ||
             2u * ranges[i].size_halfs !=
                sizeof(gfx->descriptors.root.draw.blend_constant))
            return;
         has_blend_const = true;
         break;
      case HK_IOTO_RANGE_SOURCE_ATTRIB_BASE:
         root_dirty_deps |= HK_ROOT_DIRTY_VB_BASE;
         offset = ranges[i].address - root;
         if (offset != hk_root_descriptor_offset(draw.attrib_base) ||
             2u * ranges[i].size_halfs >
                sizeof(gfx->descriptors.root.draw.attrib_base))
            return;
         break;
      case HK_IOTO_RANGE_SOURCE_ATTRIB_CLAMP:
         root_dirty_deps |= HK_ROOT_DIRTY_VB_CLAMP;
         offset = ranges[i].address - root;
         if (offset != hk_root_descriptor_offset(draw.attrib_clamps) ||
             2u * ranges[i].size_halfs >
                sizeof(gfx->descriptors.root.draw.attrib_clamps))
            return;
         break;
      case HK_IOTO_RANGE_SOURCE_PUSH: {
         root_dirty_deps |= HK_ROOT_DIRTY_PUSH;
         const uint64_t push_off = hk_root_descriptor_offset(push);
         offset = ranges[i].address - root;
         if (offset < push_off ||
             offset - push_off + 2u * ranges[i].size_halfs > HK_MAX_PUSH_SIZE)
            return;
         const uint16_t rel = (uint16_t)(offset - push_off);
         const uint16_t end = (uint16_t)(rel + 2u * ranges[i].size_halfs);
         push_min_B = MIN2(push_min_B, rel);
         push_max_B = MAX2(push_max_B, end);
         has_push = true;
         if (all_inline_push) {
            const unsigned dwords = ranges[i].size_halfs / 2u;
            if ((rel & 3u) != 0 || (ranges[i].start_halfs & 1u) != 0 ||
                (ranges[i].size_halfs & 1u) != 0 || dwords == 0 ||
                ranges[i].start_halfs + ranges[i].size_halfs > 512u ||
                inline_push_dwords + dwords > AGX3_INLINE_IMM_MAX_PUSH_DWORDS ||
                inline_total_dwords + dwords > AGX3_INLINE_IMM_MAX_DWORDS) {
               all_inline_push = false;
            } else {
               for (unsigned d = 0; d < dwords; ++d) {
                  inline_uniform_halfs[inline_total_dwords] =
                     (uint16_t)(ranges[i].start_halfs + 2u * d);
                  inline_init_vals[inline_total_dwords] = 0u;
                  inline_is_push_mask |= BITFIELD_BIT(inline_total_dwords);
                  inline_push_offs[inline_push_dwords++] =
                     (uint16_t)(rel + 4u * d);
                  inline_total_dwords++;
               }
            }
         }
         break;
      }
      case HK_IOTO_RANGE_SOURCE_DRAW_PARAMS:
         if (all_inline_push) {
            if (inline_has_draw_params ||
                (ranges[i].start_halfs & 1u) != 0 ||
                ranges[i].size_halfs != 4u ||
                ranges[i].start_halfs + 4u > 512u ||
                inline_total_dwords + 2u > AGX3_INLINE_IMM_MAX_DWORDS) {
               all_inline_push = false;
            } else {
               inline_has_draw_params = true;
               for (unsigned d = 0; d < 2u; ++d) {
                  inline_uniform_halfs[inline_total_dwords] =
                     (uint16_t)(ranges[i].start_halfs + 2u * d);
                  inline_init_vals[inline_total_dwords] = 0u;
                  inline_draw_params_mask |= BITFIELD_BIT(inline_total_dwords);
                  inline_total_dwords++;
               }
            }
         }
         break;
      case HK_IOTO_RANGE_SOURCE_DRAW_ID:
      case HK_IOTO_RANGE_SOURCE_PREAMBLE_OUT:
         break;
      case HK_IOTO_RANGE_SOURCE_MESH_LAUNCH:
         offset = dev->rodata.mesh_launch_indices;
         break;
      case HK_IOTO_RANGE_SOURCE_SET: {
         /* The set-pointer span the range was collected from: the one
          * copied to its first uniform. */
         const struct agx3_uniform_dma_span *span = NULL;
         for (unsigned j = 0; j < s->b.info.agx3_uniform_dma_count; ++j) {
            if (s->b.info.agx3_uniform_dma[j].dest == ranges[i].start_halfs)
               span = &s->b.info.agx3_uniform_dma[j];
         }
         if (!span || span->source != AGX3_UNIFORM_DMA_POINTER)
            return;
         set = (span->pointer - s->info.agx3_root_uniform - 4) / 4;
         if (set < HK_MAX_SETS)
            set_mask |= (uint16_t)BITFIELD_BIT(set);
         offset = span->offset_B;
         break;
      }
      case HK_IOTO_RANGE_SOURCE_INDEXED: {
         /* The indexed span the range was collected from, as above. */
         const struct agx3_uniform_dma_span *span = NULL;
         for (unsigned j = 0; j < s->b.info.agx3_uniform_dma_count; ++j) {
            if (s->b.info.agx3_uniform_dma[j].dest == ranges[i].start_halfs) {
               span = &s->b.info.agx3_uniform_dma[j];
               span_index = j;
            }
         }
         if (!span || span->source != AGX3_UNIFORM_DMA_INDEXED)
            return;
         set = (span->pointer - s->info.agx3_root_uniform - 4) / 4;
         if (set >= HK_MAX_SETS)
            return;
         set_mask |= (uint16_t)BITFIELD_BIT(set);
         root_dirty_deps |= HK_ROOT_DIRTY_PUSH;

         /* A lazy twin reads the push constant from what the launch copies of
          * a root that was not uploaded again. */
         const uint16_t rel =
            span->descriptor_B - hk_root_descriptor_offset(push);
         push_min_B = MIN2(push_min_B, rel);
         push_max_B = MAX2(push_max_B, rel + 4);
         has_push = true;
         break;
      }
      case HK_IOTO_RANGE_SOURCE_COMBINED_SAMPLER:
         launch->sampler_set = gfx->descriptors.sets[0];
         launch->sampler_set_addr = hk_descriptor_set_addr(launch->sampler_set);
         launch->sampler_update_seq =
            p_atomic_read(&launch->sampler_set->update_seq);
         launch->sampler_heap_addr = dev->samplers.table.bo->va->addr;
         launch->sampler_count = dev->samplers.table.alloc;
         offset = ranges[i].address;
         set_mask |= BITFIELD_BIT(0);
         launch->recheck_ranges = true;
         break;
      case HK_IOTO_RANGE_SOURCE_SPILLED_RTS:
         launch->recheck_ranges = true;
         break;
      case HK_IOTO_RANGE_SOURCE_BUFFER_PREFIX:
      case HK_IOTO_RANGE_SOURCE_BUFFER_ZERO:
      case HK_IOTO_RANGE_SOURCE_BUFFER: {
         /* The buffer span the range was collected from, as above. */
         const struct agx3_uniform_dma_span *span = NULL;
         for (unsigned j = 0; j < s->b.info.agx3_uniform_dma_count; ++j) {
            if (s->b.info.agx3_uniform_dma[j].dest == ranges[i].start_halfs)
               span = &s->b.info.agx3_uniform_dma[j];
         }
         if (!span || span->source != AGX3_UNIFORM_DMA_BUFFER ||
             (sources[i] == HK_IOTO_RANGE_SOURCE_BUFFER_PREFIX
                 ? span->halfs <= ranges[i].size_halfs
                 : span->halfs != ranges[i].size_halfs) ||
             span->descriptor_B > UINT16_MAX)
            return;
         set = span->pointer == s->info.agx3_root_uniform
                  ? HK_IOTO_LAUNCH_ROOT_SET
                  : (span->pointer - s->info.agx3_root_uniform - 4) / 4;
         if (set != HK_IOTO_LAUNCH_ROOT_SET && set >= HK_MAX_SETS)
            return;
         if (set == HK_IOTO_LAUNCH_ROOT_SET)
            reads_dynbuf = true;
         else
            set_mask |= (uint16_t)BITFIELD_BIT(set);
         if (sources[i] != HK_IOTO_RANGE_SOURCE_BUFFER) {
            if (!hk_g17p_static_binding(&gfx->descriptors, set))
               return;
            launch->recheck_ranges = true;
         }
         descriptor_B = span->descriptor_B;
         offset = span->offset_B;
         break;
      }
      default:
         return;
      }
      launch->source[i] = sources[i];
      if (sources[i] != HK_IOTO_RANGE_SOURCE_PUSH &&
          sources[i] != HK_IOTO_RANGE_SOURCE_CONSTANT &&
          sources[i] != HK_IOTO_RANGE_SOURCE_DRAW_PARAMS)
         all_inline_push = false;
      launch->set[i] = set;
      launch->span[i] = span_index;
      launch->descriptor_B[i] = descriptor_B;
      launch->offset[i] = offset;
      launch->start_halfs[i] = ranges[i].start_halfs;
      launch->size_halfs[i] = ranges[i].size_halfs;
   }

   const bool is_mesh = s->info.stage == MESA_SHADER_MESH;
   launch->s = s;
   launch->linked = linked;
   launch->loader = l;
   launch->hw_vs = hw_vs;
   launch->tile_size_px = is_mesh ? 0 : tib->tile_size;
   launch->sample_size_B =
      is_mesh ? 0
      : s->info.stage == MESA_SHADER_FRAGMENT
         ? hk_agx3_fs_speclm_sample_size_B(hk_cmd_buffer_device(cmd), tib)
         : tib->sample_size_B;
   launch->nr_samples = is_mesh ? 0 : tib->nr_samples;
   launch->topology = gfx->topology;
   launch->provoking = gfx->provoking;
   launch->flags = flags;
   launch->count = count;
   uint64_t root_src_mask = 0;
   bool simple_sources = true;
   bool simple_buffer_sources = true;
   uint16_t buf_set_mask = 0;
   uint16_t buf_static_check_mask = 0;
   bool buf_root_static_check = false;
   for (unsigned i = 0; i < count; ++i) {
      switch (launch->source[i]) {
      case HK_IOTO_RANGE_SOURCE_ROOT:
      case HK_IOTO_RANGE_SOURCE_PUSH:
      case HK_IOTO_RANGE_SOURCE_ATTRIB_BASE:
      case HK_IOTO_RANGE_SOURCE_ATTRIB_CLAMP:
      case HK_IOTO_RANGE_SOURCE_BLEND_CONST:
         root_src_mask |= BITFIELD64_BIT(i);
         break;
      case HK_IOTO_RANGE_SOURCE_DRAW_PARAMS:
      case HK_IOTO_RANGE_SOURCE_MESH_LAUNCH:
      case HK_IOTO_RANGE_SOURCE_SET:
      case HK_IOTO_RANGE_SOURCE_CONSTANT:
         break;
      case HK_IOTO_RANGE_SOURCE_BUFFER:
      case HK_IOTO_RANGE_SOURCE_BUFFER_PREFIX:
      case HK_IOTO_RANGE_SOURCE_BUFFER_ZERO:
         simple_sources = false;
         if (launch->set[i] == HK_IOTO_LAUNCH_ROOT_SET) {
            if (launch->source[i] != HK_IOTO_RANGE_SOURCE_BUFFER)
               buf_root_static_check = true;
         } else {
            buf_set_mask |= (uint16_t)BITFIELD_BIT(launch->set[i]);
            if (launch->source[i] != HK_IOTO_RANGE_SOURCE_BUFFER)
               buf_static_check_mask |= (uint16_t)BITFIELD_BIT(launch->set[i]);
         }
         break;
      default:
         simple_sources = false;
         simple_buffer_sources = false;
         break;
      }
   }
   launch->root_src_mask = root_src_mask;
   launch->simple_sources = simple_sources;
   launch->simple_buffer_sources = simple_buffer_sources;
   launch->buf_set_mask = buf_set_mask;
   launch->buf_static_check_mask = buf_static_check_mask;
   launch->buf_root_static_check = buf_root_static_check;
   launch->has_general_root = has_general_root;
   launch->set_mask = set_mask;
   launch->root_dirty_deps = root_dirty_deps;
   launch->root_sets_only_bytes = root_sets_only_bytes;
   launch->reads_dynbuf = reads_dynbuf;
   launch->root_sets_only = root_sets_only;
   launch->root_bypass_ok =
      s->info.stage == MESA_SHADER_VERTEX &&
      (!has_general_root || !(s->info.agx3_root_reads & HK_ROOT_READS_ADDRESS));
   launch->blend_const_bypass_ok =
      s->info.stage == MESA_SHADER_FRAGMENT && has_blend_const &&
      !has_root_blend_overlap;
   if (has_push && push_max_B > push_min_B) {
      launch->push_min_B = push_min_B;
      launch->push_size_B = (uint16_t)(push_max_B - push_min_B);
   }
   if (s->info.stage == MESA_SHADER_FRAGMENT)
      hk_ioto_launch_record_fs_root_copy(launch, s, linked, root_header_B);
   if (all_inline_push && (inline_push_dwords > 0 || inline_has_draw_params) &&
       inline_total_dwords > 0) {
      launch->inline_push_loader = hk_ioto_inline_push_loader_get(
         cmd, s, linked, inline_uniform_halfs, inline_init_vals,
         inline_is_push_mask, inline_draw_params_mask, inline_total_dwords,
         inline_push_offs, inline_push_dwords, inline_has_draw_params);
   }
   hk_ioto_launch_slot_set_valid(gfx, stage, slot, true);
   cmd->g17p_gfx_caches_used = true;
}

/* Whether the recorded launch applies to this draw, admission included: the
 * admission of a vertex program depends only on the program, that of a
 * fragment program also on the spill state (in the flags), the native RT0
 * layout and the varying-coefficient inputs (hk_g17p_basic_graphics_
 * program_supported()). */
static inline bool
hk_ioto_launch_matches(const struct hk_device *dev,
                       const struct hk_cmd_buffer *cmd,
                       unsigned stage, unsigned slot,
                       const struct hk_shader *s,
                       const struct hk_linked_shader *linked, uint8_t flags,
                       const struct hk_shader *hw_vs)
{
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct agx_tilebuffer_layout *tib = &gfx->render.tilebuffer;

   if (!hk_ioto_launch_slot_valid(gfx, stage, slot))
      return false;

   const bool is_mesh = s->info.stage == MESA_SHADER_MESH;
   const uint16_t eff_tile_size = is_mesh ? 0 : tib->tile_size;
   const uint8_t eff_sample_size_B =
      is_mesh ? 0
      : s->info.stage == MESA_SHADER_FRAGMENT
         ? hk_agx3_fs_speclm_sample_size_B(dev, tib)
         : tib->sample_size_B;
   const uint8_t eff_nr_samples = is_mesh ? 0 : tib->nr_samples;
   const struct hk_ioto_launch *launch = &gfx->g17p_launch[stage][slot];
   if (launch->s != s || launch->linked != linked ||
       launch->flags != flags || launch->tile_size_px != eff_tile_size ||
       launch->sample_size_B != eff_sample_size_B ||
       launch->nr_samples != eff_nr_samples)
      return false;

   return s->info.stage != MESA_SHADER_FRAGMENT ||
          (hk_g17p_basic_fragment_layout(dev, cmd) && hw_vs &&
           launch->hw_vs == hw_vs && launch->topology == gfx->topology &&
           launch->provoking == gfx->provoking);
}

static const struct hk_ioto_gfx_loader *
hk_ioto_gfx_loader_get_independent(struct hk_cmd_buffer *cmd,
                                   struct hk_shader *s,
                                   struct hk_linked_shader *linked,
                                   const struct agx3_ioto_uniform_range *ranges,
                                   size_t count, uint64_t required_mask,
                                   const uint8_t *base_groups);

static inline uint64_t
hk_ioto_launch_indexed_address(const struct hk_descriptor_state *desc,
                               const struct hk_ioto_launch *launch, unsigned i)
{
   const unsigned set = launch->set[i];
   return hk_g17p_dma_indexed_address(
      &launch->s->b.info.agx3_uniform_dma[launch->span[i]],
      desc->root.sets[set], desc->set_sizes[set], desc->root.push);
}

/* Whether a replay may put the push constants and draw parameters it knows
 * into the loader as immediates. */
static inline bool
hk_ioto_launch_inlines_push(const struct hk_cmd_buffer *cmd,
                            const struct hk_ioto_launch *launch)
{
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_api_shader *vs = gfx->shaders[MESA_SHADER_VERTEX];
   return launch->inline_push_loader &&
          !hk_cmd_generated_push(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) &&
          !(vs && vs->late_desc_lazy_twin) &&
          (!launch->inline_push_loader->has_draw_params ||
           gfx->g17p_draw_params_host_valid);
}

/* The stage program of s from a matching recorded launch: the ranges
 * hk_g17p_graphics_uniform_ranges() would collect for root, published with the
 * loader of the recording. 0 when they do not fit that loader. Push constants
 * are read as if the root were at push_root. header, if not 0, is the address
 * for the only ROOT range, which loads [root_desc_addr, sets[]]. */
static inline uint64_t
hk_ioto_launch_replay_ex(struct hk_cmd_buffer *cmd,
                         struct hk_ioto_launch *launch,
                         struct hk_linked_shader *linked,
                         struct hk_graphics_ioto_cache_entry *cached,
                         uint64_t root, uint64_t push_root, uint64_t header)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const bool capture_fs =
      unlikely(cmd->m5_superset.tracking && cached == &gfx->g17p_ioto[1]);
   if (!capture_fs && hk_ioto_launch_inlines_push(cmd, launch)) {
      return hk_ioto_inline_push_loader_publish(
         cmd, linked, cached, launch->inline_push_loader,
         gfx->descriptors.root.push, gfx->g17p_draw_params_value);
   }
   const unsigned count = launch->count;
   /* Push constants outside the root do not fit a loader that reaches them
    * from another root range's base; start with the one that split them. */
   const bool split_push = push_root != root;
   const struct hk_ioto_gfx_loader *l =
      (split_push || header) && launch->bypass_loader ? launch->bypass_loader
                                                      : launch->loader;
   const bool same_primary = cached->loader == l &&
                             cached->loader_linked == linked &&
                             cached->loader_program != 0;
   uint64_t changed_mask = 0;
   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];

   if (likely(launch->simple_sources)) {
      const uint64_t root_mask = launch->root_src_mask;
      if (likely(!split_push && !header)) {
         if (root_mask == BITFIELD64_MASK(count)) {
            uint64_t diff = 0;
            for (unsigned i = 0; i < count; ++i) {
               const uint64_t address = root + launch->offset[i];
               if (same_primary)
                  diff |= cached->loader_ranges[i].address ^ address;
               ranges[i].address = address;
            }
            if (likely(same_primary && diff == 0)) {
               cached->history_miss_streak = 0;
               if (unlikely(capture_fs)) {
                  hk_superset_capture_agx3_fs_launch_ranges(
                     cmd, launch, ranges, count, cached->loader_program);
               }
               return cached->loader_program;
            }
            changed_mask = BITFIELD64_MASK(count);
         } else {
            for (unsigned i = 0; i < count; ++i) {
               uint64_t address;
               if (likely(root_mask & BITFIELD64_BIT(i))) {
                  address = root + launch->offset[i];
               } else if (launch->source[i] == HK_IOTO_RANGE_SOURCE_SET) {
                  const uint64_t base =
                     gfx->descriptors.root.sets[launch->set[i]];
                  address =
                     base ? base + launch->offset[i] : AGX_ZERO_PAGE_ADDRESS;
                  if (unlikely(address & 3))
                     return 0;
               } else if (launch->source[i] ==
                          HK_IOTO_RANGE_SOURCE_DRAW_PARAMS) {
                  address = gfx->draw_params;
               } else if (launch->source[i] ==
                          HK_IOTO_RANGE_SOURCE_MESH_LAUNCH) {
                  address = launch->offset[i] + 4u * gfx->mesh.launch;
               } else {
                  address = launch->offset[i];
               }
               if (same_primary) {
                  changed_mask |=
                     (uint64_t)(cached->loader_ranges[i].address != address)
                     << i;
               }
               ranges[i].address = address;
            }
         }
      } else {
         for (unsigned i = 0; i < count; ++i) {
            uint64_t address;
            if (root_mask & BITFIELD64_BIT(i)) {
               const uint8_t source = launch->source[i];
               address =
                  source == HK_IOTO_RANGE_SOURCE_ROOT && header
                     ? header
                     : (source == HK_IOTO_RANGE_SOURCE_PUSH ? push_root : root) +
                          launch->offset[i];
            } else if (launch->source[i] == HK_IOTO_RANGE_SOURCE_DRAW_PARAMS) {
               /* A separate upload, even when the rest of the vertex ranges
                * use the graphics root. Resolve it again on every draw.
                */
               address = gfx->draw_params;
            } else if (launch->source[i] == HK_IOTO_RANGE_SOURCE_MESH_LAUNCH) {
               address = launch->offset[i] + 4u * gfx->mesh.launch;
            } else if (launch->source[i] == HK_IOTO_RANGE_SOURCE_SET) {
               const uint64_t base = gfx->descriptors.root.sets[launch->set[i]];
               address = base ? base + launch->offset[i] : AGX_ZERO_PAGE_ADDRESS;
               if (unlikely(address & 3))
                  return 0;
            } else {
               address = launch->offset[i];
            }
            if (same_primary) {
               changed_mask |=
                  (uint64_t)(cached->loader_ranges[i].address != address) << i;
            }
            ranges[i].address = address;
         }
      }
   } else if (likely(launch->simple_buffer_sources)) {
      const struct hk_descriptor_state *desc = &gfx->descriptors;
      if (unlikely((launch->buf_static_check_mask &
                    (desc->uab_sets_mask | desc->push_active |
                     desc->buffer_active)) ||
                   (launch->buf_root_static_check && desc->uab_sets_mask) ||
                   (launch->buf_set_mask & desc->buffer_active)))
         return 0;

      const uint8_t *buf_tables[HK_MAX_SETS];
      size_t buf_table_B[HK_MAX_SETS];
      u_foreach_bit(s, launch->buf_set_mask) {
         if (unlikely(desc->push_active & BITFIELD_BIT(s))) {
            if (unlikely(!desc->push[s]))
               return 0;
            buf_tables[s] = (const uint8_t *)desc->push[s]->data;
            buf_table_B[s] = sizeof(desc->push[s]->data);
         } else if (likely(desc->sets[s])) {
            if (unlikely(!desc->sets[s]->mapped_ptr))
               return 0;
            buf_tables[s] = (const uint8_t *)desc->sets[s]->mapped_ptr;
            buf_table_B[s] = desc->sets[s]->size;
         } else {
            buf_tables[s] = NULL;
            buf_table_B[s] = 0;
         }
      }

      const uint64_t root_mask = launch->root_src_mask;
      const unsigned buffers_B = hk_root_descriptor_offset(dynamic_buffers);
      const unsigned buffers_end_B =
         buffers_B + sizeof(desc->root.dynamic_buffers);
      for (unsigned i = 0; i < count; ++i) {
         uint64_t address;
         const uint8_t src = launch->source[i];
         if (likely(src == HK_IOTO_RANGE_SOURCE_BUFFER)) {
            const uint8_t set = launch->set[i];
            const unsigned descriptor_B = launch->descriptor_B[i];
            struct hk_buffer_address buffer;
            if (set == HK_IOTO_LAUNCH_ROOT_SET) {
               if (unlikely(descriptor_B < buffers_B ||
                            descriptor_B + sizeof(buffer) > buffers_end_B))
                  return 0;
               memcpy(&buffer, (const uint8_t *)&desc->root + descriptor_B,
                      sizeof(buffer));
            } else {
               const uint8_t *table = buf_tables[set];
               if (likely(table != NULL)) {
                  if (unlikely((size_t)descriptor_B + sizeof(buffer) >
                               buf_table_B[set]))
                     return 0;
                  memcpy(&buffer, table + descriptor_B, sizeof(buffer));
               } else {
                  buffer = (struct hk_buffer_address){0};
               }
            }
            const uint64_t size_B = ALIGN_POT((uint64_t)buffer.size, 4);
            const uint64_t offset = launch->offset[i];
            const uint64_t end = offset + 2u * launch->size_halfs[i];
            if (unlikely(size_B < end))
               return 0;
            address = buffer.base_addr + offset;
            if (unlikely(address & 3))
               return 0;
         } else if (root_mask & BITFIELD64_BIT(i)) {
            if (likely(!split_push && !header)) {
               address = root + launch->offset[i];
            } else {
               address =
                  src == HK_IOTO_RANGE_SOURCE_ROOT && header
                     ? header
                     : (src == HK_IOTO_RANGE_SOURCE_PUSH ? push_root : root) +
                          launch->offset[i];
            }
         } else if (src == HK_IOTO_RANGE_SOURCE_SET) {
            const uint64_t base = desc->root.sets[launch->set[i]];
            address = base ? base + launch->offset[i] : AGX_ZERO_PAGE_ADDRESS;
            if (unlikely(address & 3))
               return 0;
         } else if (src == HK_IOTO_RANGE_SOURCE_DRAW_PARAMS) {
            address = gfx->draw_params;
         } else if (src == HK_IOTO_RANGE_SOURCE_MESH_LAUNCH) {
            address = launch->offset[i] + 4u * gfx->mesh.launch;
         } else if (src == HK_IOTO_RANGE_SOURCE_CONSTANT) {
            address = launch->offset[i];
         } else {
            /* HK_IOTO_RANGE_SOURCE_BUFFER_PREFIX or BUFFER_ZERO. */
            const uint8_t set = launch->set[i];
            const unsigned descriptor_B = launch->descriptor_B[i];
            struct hk_buffer_address buffer;
            if (set == HK_IOTO_LAUNCH_ROOT_SET) {
               if (unlikely(descriptor_B < buffers_B ||
                            descriptor_B + sizeof(buffer) > buffers_end_B))
                  return 0;
               memcpy(&buffer, (const uint8_t *)&desc->root + descriptor_B,
                      sizeof(buffer));
            } else {
               const uint8_t *table = buf_tables[set];
               if (likely(table != NULL)) {
                  if (unlikely((size_t)descriptor_B + sizeof(buffer) >
                               buf_table_B[set]))
                     return 0;
                  memcpy(&buffer, table + descriptor_B, sizeof(buffer));
               } else {
                  buffer = (struct hk_buffer_address){0};
               }
            }
            const uint64_t size_B = ALIGN_POT((uint64_t)buffer.size, 4);
            const uint64_t offset = launch->offset[i];
            if (src == HK_IOTO_RANGE_SOURCE_BUFFER_ZERO) {
               if (size_B > offset)
                  return 0;
               address = AGX_ZERO_PAGE_ADDRESS;
            } else {
               const uint64_t end = offset + 2u * launch->size_halfs[i];
               if (size_B != end)
                  return 0;
               address = buffer.base_addr + offset;
               if (unlikely(address & 3))
                  return 0;
            }
         }
         if (same_primary) {
            changed_mask |=
               (uint64_t)(cached->loader_ranges[i].address != address) << i;
         }
         ranges[i].address = address;
      }
   } else {
      for (unsigned i = 0; i < count; ++i) {
         uint64_t address;
         switch (launch->source[i]) {
         case HK_IOTO_RANGE_SOURCE_ROOT:
            address = header ? header : root + launch->offset[i];
            break;
         case HK_IOTO_RANGE_SOURCE_PUSH:
            address = push_root + launch->offset[i];
            break;
         case HK_IOTO_RANGE_SOURCE_ATTRIB_BASE:
         case HK_IOTO_RANGE_SOURCE_ATTRIB_CLAMP:
         case HK_IOTO_RANGE_SOURCE_BLEND_CONST:
            address = root + launch->offset[i];
            break;
         case HK_IOTO_RANGE_SOURCE_DRAW_PARAMS:
            address = gfx->draw_params;
            break;
         case HK_IOTO_RANGE_SOURCE_DRAW_ID:
            address = gfx->draw_id_ptr;
            break;
         case HK_IOTO_RANGE_SOURCE_MESH_LAUNCH:
            address = launch->offset[i] + 4u * gfx->mesh.launch;
            break;
         case HK_IOTO_RANGE_SOURCE_PREAMBLE_OUT:
            address = gfx->g17p_hoisted_preamble_va;
            break;
         case HK_IOTO_RANGE_SOURCE_SET: {
            const uint64_t base = gfx->descriptors.root.sets[launch->set[i]];
            address = base ? base + launch->offset[i] : AGX_ZERO_PAGE_ADDRESS;
            if (unlikely(address & 3))
               return 0;
            break;
         }
         case HK_IOTO_RANGE_SOURCE_INDEXED:
            address = hk_ioto_launch_indexed_address(&gfx->descriptors, launch,
                                                     i);
            if (unlikely(address & 3))
               return 0;
            break;
         case HK_IOTO_RANGE_SOURCE_COMBINED_SAMPLER: {
            const struct hk_descriptor_set *set = gfx->descriptors.sets[0];
            const struct hk_device *dev = hk_cmd_buffer_device(cmd);
            if (!hk_g17p_static_binding(&gfx->descriptors, 0) ||
                set != launch->sampler_set ||
                hk_descriptor_set_addr(set) != launch->sampler_set_addr ||
                p_atomic_read(&set->update_seq) != launch->sampler_update_seq ||
                !dev->samplers.table.bo || !dev->samplers.table.bo->va ||
                dev->samplers.table.bo->va->addr != launch->sampler_heap_addr ||
                dev->samplers.table.alloc != launch->sampler_count)
               return 0;
            address = launch->offset[i];
            break;
         }
         case HK_IOTO_RANGE_SOURCE_SPILLED_RTS:
            /* This checks the complete current attachment table, including
             * spill selection, and refreshes the lazy draw's cached pointer. */
            address = hk_upload_native_spilled_rt_descs(cmd);
            if (!address)
               return 0;
            break;
         case HK_IOTO_RANGE_SOURCE_BUFFER_PREFIX:
         case HK_IOTO_RANGE_SOURCE_BUFFER_ZERO:
         case HK_IOTO_RANGE_SOURCE_BUFFER: {
            const int set = launch->set[i] == HK_IOTO_LAUNCH_ROOT_SET
                               ? -1 : launch->set[i];
            struct hk_buffer_address buffer;
            if ((launch->source[i] != HK_IOTO_RANGE_SOURCE_BUFFER &&
                 !hk_g17p_static_binding(&gfx->descriptors, launch->set[i])) ||
                !hk_g17p_dma_buffer_in_inline(&gfx->descriptors, set,
                                              launch->descriptor_B[i], &buffer))
               return 0;
            const uint64_t size_B = ALIGN_POT((uint64_t)buffer.size, 4);
            const uint64_t offset = launch->offset[i];
            if (launch->source[i] == HK_IOTO_RANGE_SOURCE_BUFFER_ZERO) {
               if (size_B > offset)
                  return 0;
               address = AGX_ZERO_PAGE_ADDRESS;
               break;
            }
            const uint64_t end = offset + 2u * launch->size_halfs[i];
            if (launch->source[i] == HK_IOTO_RANGE_SOURCE_BUFFER_PREFIX
                   ? size_B != end
                   : size_B < end)
               return 0;
            address = buffer.base_addr + offset;
            if (unlikely(address & 3))
               return 0;
            break;
         }
         default:
            address = launch->offset[i];
            break;
         }
         if (same_primary) {
            changed_mask |=
               (uint64_t)(cached->loader_ranges[i].address != address) << i;
         }
         ranges[i].address = address;
      }
   }

   if (likely(same_primary && changed_mask == 0)) {
      cached->history_miss_streak = 0;
      if (unlikely(capture_fs)) {
         hk_superset_capture_agx3_fs_launch_ranges(cmd, launch, ranges, count,
                                                   cached->loader_program);
      }
      return cached->loader_program;
   }

   /* Per-stage 4-way set-associative program cache hit: when cycling across
    * > 8 pipelines with stable range addresses, reuse the command-buffer-owned
    * program without re-emitting or thrashing the 7-slot shared history ring.
    * For same-pipeline multi-root cycles, check the 7-slot L1 history ring
    * first (matching hk_ioto_gfx_loader_publish()) so LRU recency stays
    * exact before consulting the wider L2 program cache. */
   const int prog_stage = hk_ioto_prog_cache_stage(gfx, cached);
   const bool skip_cache = hk_ioto_cache_should_skip_backoff(cached);
   uint32_t digest = 0;
   bool digest_valid = false;
   uint64_t prog_addrs_h = 0;
   bool checked_history = false;
   if ((same_primary || !cached->loader_program) && !skip_cache &&
       cached->history_count && likely(hk_ioto_gfx_loader_fits(l, ranges))) {
      checked_history = true;
      const uint64_t history_hit = hk_ioto_cache_hit_gfx_history(
         cached, linked, l, ranges, count, &digest, &digest_valid);
      if (history_hit) {
         cached->history_miss_streak = 0;
         if (prog_stage >= 0) {
            hk_ioto_prog_cache_insert(cmd, (unsigned)prog_stage, linked, l,
                                      history_hit, ranges, count, false, 0);
         }
         if (unlikely(capture_fs)) {
            hk_superset_capture_agx3_fs_launch_ranges(cmd, launch, ranges, count,
                                                      history_hit);
         }
         return history_hit;
      }
   }
   if (likely(prog_stage >= 0 && !skip_cache)) {
      const uint64_t prog_hit = hk_ioto_prog_cache_lookup(
         gfx, (unsigned)prog_stage, linked, l, ranges, count, &prog_addrs_h);
      if (likely(prog_hit)) {
         cached->history_miss_streak = 0;
         if (cached->loader_program &&
             (cached->inline_push_loader != NULL ||
              cached->loader_range_count > HK_IOTO_PROG_CACHE_MAX_RANGES))
            hk_ioto_cache_demote_mru(cached);
         cached->loader = l;
         cached->inline_push_loader = NULL;
         cached->loader_linked = linked;
         cached->loader_program = prog_hit;
         cached->mru_digest_program = 0;
         cached->loader_range_count = (uint8_t)count;
         cached->inline_push_count = 0;
         cached->inline_has_draw_params = false;
         for (unsigned i = 0; i < count; ++i) {
            cached->loader_ranges[i] = (struct agx3_ioto_uniform_range){
               .start_halfs = launch->start_halfs[i],
               .size_halfs = launch->size_halfs[i],
               .address = ranges[i].address,
            };
         }
         if (unlikely(capture_fs)) {
            hk_superset_capture_agx3_fs_launch_ranges(
               cmd, launch, ranges, count, prog_hit);
         }
         return prog_hit;
      }
   }

   const bool fits =
      same_primary ? hk_ioto_gfx_loader_fits_delta(l, ranges, changed_mask)
                   : hk_ioto_gfx_loader_fits(l, ranges);
   if (unlikely(!fits)) {
      for (unsigned i = 0; i < count; ++i) {
         ranges[i].start_halfs = launch->start_halfs[i];
         ranges[i].size_halfs = launch->size_halfs[i];
      }
      if (launch->bypass_loader &&
          hk_ioto_gfx_loader_fits(launch->bypass_loader, ranges)) {
         l = launch->bypass_loader;
      } else if (header || split_push) {
         uint64_t ind_mask = 0;
         for (unsigned i = 0; i < count; ++i) {
            if ((header && launch->source[i] == HK_IOTO_RANGE_SOURCE_ROOT) ||
                (split_push && launch->source[i] == HK_IOTO_RANGE_SOURCE_PUSH) ||
                launch->source[i] == HK_IOTO_RANGE_SOURCE_INDEXED)
               ind_mask |= BITFIELD64_BIT(i);
         }
         if (!ind_mask)
            ind_mask = ~UINT64_C(0);
         uint8_t launch_groups[HK_IOTO_PATCH_MAX_RANGES];
         const uint8_t *groups =
            hk_ioto_compute_launch_base_groups(launch, ranges, launch_groups)
               ? launch_groups
               : NULL;
         const struct hk_ioto_gfx_loader *ind =
            hk_ioto_gfx_loader_get_independent(cmd, (struct hk_shader *)launch->s,
                                               linked, ranges, count, ind_mask,
                                               groups);
         if (!ind || !hk_ioto_gfx_loader_fits(ind, ranges))
            return 0;
         launch->bypass_loader = ind;
         l = ind;
      } else {
         return 0;
      }
      return hk_ioto_gfx_loader_publish(cmd, linked, cached, l, ranges, count);
   }

   if (!checked_history && !skip_cache && cached->history_count) {
      const uint64_t history_hit = hk_ioto_cache_hit_gfx_history(
         cached, linked, l, ranges, count, &digest, &digest_valid);
      if (history_hit) {
         cached->history_miss_streak = 0;
         if (prog_stage >= 0) {
            hk_ioto_prog_cache_insert(cmd, (unsigned)prog_stage, linked, l,
                                      history_hit, ranges, count, true,
                                      prog_addrs_h);
         }
         if (unlikely(capture_fs)) {
            hk_superset_capture_agx3_fs_launch_ranges(cmd, launch, ranges, count,
                                                      history_hit);
         }
         return history_hit;
      }
   }

   const uint64_t published =
      same_primary
         ? hk_ioto_gfx_loader_emit_delta(cmd, l, ranges, cached->loader_program,
                                         changed_mask)
         : hk_ioto_gfx_loader_emit(cmd, l, ranges);
   if (unlikely(!published))
      return 0;

   if (!skip_cache &&
       (prog_stage < 0 || same_primary ||
        cached->inline_push_loader != NULL ||
        cached->loader_range_count > HK_IOTO_PROG_CACHE_MAX_RANGES))
      hk_ioto_cache_demote_mru(cached);
   cached->loader_program = published;
   cached->mru_digest = digest;
   cached->mru_digest_program = digest_valid ? published : 0;
   cached->loader_range_count = (uint8_t)count;
   cached->inline_push_count = 0;
   cached->inline_has_draw_params = false;
   if (likely(same_primary)) {
      for (unsigned i = 0; i < count; ++i)
         cached->loader_ranges[i].address = ranges[i].address;
   } else {
      cached->loader = l;
      cached->inline_push_loader = NULL;
      cached->loader_linked = linked;
      for (unsigned i = 0; i < count; ++i) {
         cached->loader_ranges[i] = (struct agx3_ioto_uniform_range){
            .start_halfs = launch->start_halfs[i],
            .size_halfs = launch->size_halfs[i],
            .address = ranges[i].address,
         };
      }
   }
   if (prog_stage >= 0 && !skip_cache) {
      hk_ioto_prog_cache_insert(cmd, (unsigned)prog_stage, linked, l, published,
                                ranges, count, true, prog_addrs_h);
   }
   hk_ioto_cache_note_miss(cached);
   if (unlikely(capture_fs)) {
      hk_superset_capture_agx3_fs_launch_ranges(cmd, launch, ranges, count,
                                                published);
   }
   return published;
}

static inline uint64_t
hk_ioto_launch_replay(struct hk_cmd_buffer *cmd,
                      struct hk_ioto_launch *launch,
                      struct hk_linked_shader *linked,
                      struct hk_graphics_ioto_cache_entry *cached,
                      uint64_t root)
{
   return hk_ioto_launch_replay_ex(cmd, launch, linked, cached, root, root, 0);
}

/* The stage program of s for the current draw: the loader of its range
 * layout, copied with the draw's range addresses. 0 if the layout has no
 * loader (or on error, which is then set on the command buffer). */
static uint64_t
hk_ioto_publish_gfx_loader(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                           struct hk_linked_shader *linked,
                           struct hk_graphics_ioto_cache_entry *cached,
                           const struct agx3_ioto_uniform_range *ranges,
                           size_t range_count, const uint8_t *sources)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct agx_tilebuffer_layout *tib = &cmd->state.gfx.render.tilebuffer;
   const uint8_t eff_ss =
      s->info.stage == MESA_SHADER_FRAGMENT
         ? hk_agx3_fs_speclm_sample_size_B(dev, tib)
         : tib->sample_size_B;
   const struct agx_ioto_g17p_imageblock imageblock = {
      .sample_size_B = eff_ss,
      /* Empty HAL300 fragment programs use the single-sample loader form. */
      .nr_samples = agx_chip_hal300_path(dev->dev.chip) &&
                       s->info.stage == MESA_SHADER_FRAGMENT &&
                       !tib->sample_size_B && !tib->nr_samples
                       ? 1 : tib->nr_samples,
      .tile_size_px = tib->tile_size,
   };

   const bool has_constant_program =
      s->b.info.has_preamble &&
      !(s->info.stage == MESA_SHADER_VERTEX &&
        cmd->state.gfx.g17p_hoisted_preamble_va != 0);
   const struct hk_ioto_gfx_loader *l = cached->loader;
   unsigned shapes = 0;
   if (!l || cached->loader_linked != linked ||
       !hk_ioto_gfx_loader_matches(l, s, &imageblock, ranges, range_count,
                                   has_constant_program, 0) ||
       !hk_ioto_gfx_loader_fits(l, ranges)) {
      l = NULL;
      for (struct hk_ioto_gfx_loader *it =
              p_atomic_read(&linked->g17p_gfx_loaders);
           it; it = it->next) {
         if (!hk_ioto_gfx_loader_matches(it, s, &imageblock, ranges,
                                         range_count, has_constant_program, 0))
            continue;
         if (hk_ioto_gfx_loader_fits(it, ranges)) {
            l = it;
            break;
         }
         ++shapes;
      }
   }

   if (!l) {
      struct hk_agx3_g17p_graphics_program_desc desc;
      if (!hk_g17p_graphics_program_desc_init(cmd, s, linked, ranges,
                                              range_count, &desc))
         return 0;

      /* Partition static ranges by lockstep source group so unrelated buffers
       * (e.g. root vs draw params vs distinct UBOs) never share a base register
       * when they happen to land within 32 KiB on the first draw, while spans
       * within the same root/push/set/buffer still share one LDIMM pair. If
       * short-immediate constraints still miss after HK_IOTO_GFX_LOADER_MAX_SHAPES,
       * widen LDIMMs in place before falling back to full per-range isolation. */
      uint8_t base_groups[HK_IOTO_PATCH_MAX_RANGES];
      const uint8_t *groups =
         hk_ioto_compute_base_groups(s, sources, ranges, range_count,
                                     base_groups)
            ? base_groups
            : NULL;
      uint64_t independent_mask = 0;
      bool force_long_ldimm = false;
      if (groups) {
         if (shapes > HK_IOTO_GFX_LOADER_MAX_SHAPES) {
            independent_mask = ~UINT64_C(0);
            groups = NULL;
            force_long_ldimm = shapes > HK_IOTO_GFX_LOADER_MAX_SHAPES + 1;
         } else {
            force_long_ldimm = shapes == HK_IOTO_GFX_LOADER_MAX_SHAPES;
         }
      } else if (shapes >= HK_IOTO_GFX_LOADER_MAX_SHAPES) {
         independent_mask = ~UINT64_C(0);
         force_long_ldimm = shapes > HK_IOTO_GFX_LOADER_MAX_SHAPES;
      }
      if (independent_mask != ~UINT64_C(0) && sources &&
          range_count <= HK_IOTO_PATCH_MAX_RANGES) {
         for (unsigned i = 0; i < range_count; ++i) {
            if (sources[i] == HK_IOTO_RANGE_SOURCE_INDEXED)
               independent_mask |= BITFIELD64_BIT(i);
         }
      }
      struct hk_ioto_gfx_loader *created = hk_ioto_gfx_loader_create(
         dev, s, &desc, independent_mask, groups, force_long_ldimm);
      if (!created)
         return 0;

      while (true) {
         struct hk_ioto_gfx_loader *head =
            p_atomic_read(&linked->g17p_gfx_loaders);
         created->next = head;
         if (p_atomic_cmpxchg_ptr(&linked->g17p_gfx_loaders, head, created) ==
             head)
            break;
      }
      l = created;
   }

   bool cache_hit = false;
   const uint64_t published = hk_ioto_gfx_loader_publish_ex(
      cmd, linked, cached, l, ranges, range_count, &cache_hit);
   if (!published)
      return 0;

   /* The program names the linked executable, and promoted constants and the
    * constant program live with the shader's code. A cache hit in cached
    * means an earlier publish in this command buffer already retained them. */
   if (!cache_hit) {
      hk_cmd_buffer_retain_bo(cmd, linked->b.bo);
      if (s->b.info.rodata.size_16 != 0 || s->b.info.has_preamble)
         hk_cmd_buffer_retain_bo(cmd, s->bo);
   }
   return published;
}

void
hk_g17p_linked_graphics_cache_finish(struct hk_device *dev,
                                     struct hk_linked_shader *linked)
{
   struct hk_ioto_gfx_loader *loader = p_atomic_read(&linked->g17p_gfx_loaders);
   while (loader) {
      struct hk_ioto_gfx_loader *next = loader->next;
      free(loader);
      loader = next;
   }
   linked->g17p_gfx_loaders = NULL;

   struct hk_ioto_inline_push_loader *il =
      p_atomic_read(&linked->g17p_inline_push_loaders);
   while (il) {
      struct hk_ioto_inline_push_loader *next = il->next;
      free(il);
      il = next;
   }
   linked->g17p_inline_push_loaders = NULL;
}

/* agx_usc_uniform() publishes at most 64 halves per record. */
static void
hk_usc_uniform_split(struct agx_usc_builder *b, unsigned start_halfs,
                     unsigned size_halfs, uint64_t buffer)
{
   for (unsigned offset = 0; offset < size_halfs; offset += 64) {
      agx_usc_uniform(b, start_halfs + offset, MIN2(64, size_halfs - offset),
                      buffer + offset * 2);
   }
}

static bool
hk_g17p_graphics_program_desc_init(
   struct hk_cmd_buffer *cmd, struct hk_shader *s,
   struct hk_linked_shader *linked, const struct agx3_ioto_uniform_range *ranges,
   size_t range_count, struct hk_agx3_g17p_graphics_program_desc *desc)
{
   const bool fragment = s->info.stage == MESA_SHADER_FRAGMENT;
   const uint32_t pass_type = linked->b.fragment_control.opaque[0] >> 29;
   *desc = (struct hk_agx3_g17p_graphics_program_desc){
      .usc_clusters =
         hk_cmd_buffer_device(cmd)->dev.params.num_clusters_total,
      /* The container's entry point, not the allocation base: the shader
       * loader reads the block-size dword at entry - 0x80. */
      .shader_va = linked->b.bo->va->addr + linked->b.entry_offset,
      .uniform_ranges = ranges,
      .uniform_range_count = range_count,
      .shader_binary_size = linked->b.size,
      .scratch_size =
         MAX2(linked->b.scratch_size, linked->b.agx3_spectpr_scratch_size),
      .nr_gprs = linked->b.nr_gprs,
      .compiler_d_valid = linked->b.g17p_compiler_d_valid,
      .compiler_d = linked->b.g17p_compiler_d,
      .fragment = fragment,
      .writes_sample_mask =
         fragment && (pass_type == AGX_PASS_TYPE_PUNCH_THROUGH ||
                      pass_type == AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH),
      .colour_classes = linked->b.g17p_colour_classes,
      .imageblock = {
         .sample_size_B =
            fragment
               ? hk_agx3_fs_speclm_sample_size_B(
                    hk_cmd_buffer_device(cmd), &cmd->state.gfx.render.tilebuffer)
               : cmd->state.gfx.render.tilebuffer.sample_size_B,
         .nr_samples = cmd->state.gfx.render.tilebuffer.nr_samples,
         .tile_size_px = cmd->state.gfx.render.tilebuffer.tile_size,
      },
   };

   /* Attachmentless discard never resolves a raster sample count. Its inert
    * fragment loader uses the native empty single-sample imageblock without
    * changing the render state's deferred sample count. */
   if (agx_chip_hal300_path(hk_cmd_buffer_device(cmd)->dev.chip) && fragment &&
       desc->imageblock.nr_samples == 0 && desc->imageblock.sample_size_B == 0)
      desc->imageblock.nr_samples = 1;

   const bool use_cprog =
      s->b.info.has_preamble &&
      !(s->info.stage == MESA_SHADER_VERTEX &&
        cmd->state.gfx.g17p_hoisted_preamble_va != 0);

   if (use_cprog &&
       (!s->bo || !s->bo->va || s->code_size != s->b.info.binary_size ||
        !hk_shader_constant_program(s, &desc->constant_program))) {
      mesa_loge_once("G17P graphics constant-program extent refused");
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   if (use_cprog) {
      desc->constant_program.request_prelude =
         s->b.info.agx3_preamble_uniform_inputs;
      if (s->b.info.agx3_preamble_tps_inputs) {
         if (!s->b.info.has_preamble ||
             s->b.info.preamble_scratch_size <
                s->b.info.agx3_preamble_inputs.storage_bytes) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return false;
         }
         desc->cprog_inputs = &s->b.info.agx3_preamble_inputs;
      }
   }
   return true;
}

static uint64_t
hk_g17p_publish_mesh_loader(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                            struct hk_linked_shader *linked,
                            struct hk_graphics_ioto_cache_entry *cached,
                            const struct agx3_ioto_uniform_range *ranges,
                            size_t range_count, const uint8_t *sources,
                            bool object)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct agx_ioto_g17p_imageblock imageblock = {0};
   const uint32_t tg_mem = object ? 0 : s->b.info.local_size;
   const bool use_cprog = !object && s->b.info.has_preamble;

   const struct hk_ioto_gfx_loader *l = cached->loader;
   unsigned shapes = 0;
   if (!l || cached->loader_linked != linked ||
       !hk_ioto_gfx_loader_matches(l, s, &imageblock, ranges, range_count,
                                   use_cprog, tg_mem) ||
       !hk_ioto_gfx_loader_fits(l, ranges)) {
      l = NULL;
      for (struct hk_ioto_gfx_loader *it =
              p_atomic_read(&linked->g17p_gfx_loaders);
           it; it = it->next) {
         if (!hk_ioto_gfx_loader_matches(it, s, &imageblock, ranges,
                                         range_count, use_cprog, tg_mem))
            continue;
         if (hk_ioto_gfx_loader_fits(it, ranges)) {
            l = it;
            break;
         }
         ++shapes;
      }
   }

   if (!l) {
      struct hk_agx3_g17p_graphics_program_desc desc = {
         .usc_clusters = dev->dev.params.num_clusters_total,
         .shader_va = linked->b.bo->va->addr + linked->b.entry_offset,
         .uniform_ranges = ranges,
         .uniform_range_count = range_count,
         .shader_binary_size = linked->b.size,
         .scratch_size = MAX3(linked->b.scratch_size, s->b.info.scratch_size,
                              linked->b.agx3_spectpr_scratch_size),
         .nr_gprs = linked->b.nr_gprs,
         .compiler_d_valid = linked->b.g17p_compiler_d_valid,
         .compiler_d = linked->b.g17p_compiler_d,
         .threadgroup_memory_size_B = tg_mem,
      };
      if (use_cprog) {
         if (!s->bo || !s->bo->va || s->code_size != s->b.info.binary_size ||
             !hk_shader_constant_program(s, &desc.constant_program)) {
            mesa_loge_once("G17P mesh constant-program extent refused");
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return 0;
         }
         desc.constant_program.request_prelude =
            s->b.info.agx3_preamble_uniform_inputs;
         if (s->b.info.agx3_preamble_tps_inputs) {
            if (s->b.info.preamble_scratch_size <
                s->b.info.agx3_preamble_inputs.storage_bytes) {
               vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
               return 0;
            }
            desc.cprog_inputs = &s->b.info.agx3_preamble_inputs;
         }
      }
      uint8_t base_groups[HK_IOTO_PATCH_MAX_RANGES];
      const uint8_t *groups =
         hk_ioto_compute_base_groups(s, sources, ranges, range_count,
                                     base_groups)
            ? base_groups
            : NULL;
      uint64_t ind_mask = 0;
      bool force_long_ldimm = false;
      if (groups) {
         if (shapes > HK_IOTO_GFX_LOADER_MAX_SHAPES) {
            ind_mask = ~UINT64_C(0);
            groups = NULL;
            force_long_ldimm = shapes > HK_IOTO_GFX_LOADER_MAX_SHAPES + 1;
         } else {
            force_long_ldimm = shapes == HK_IOTO_GFX_LOADER_MAX_SHAPES;
         }
      } else if (shapes >= HK_IOTO_GFX_LOADER_MAX_SHAPES) {
         ind_mask = ~UINT64_C(0);
         force_long_ldimm = shapes > HK_IOTO_GFX_LOADER_MAX_SHAPES;
      }
      if (ind_mask != ~UINT64_C(0) && sources &&
          range_count <= HK_IOTO_PATCH_MAX_RANGES) {
         for (unsigned i = 0; i < range_count; ++i) {
            if (sources[i] == HK_IOTO_RANGE_SOURCE_INDEXED)
               ind_mask |= BITFIELD64_BIT(i);
         }
      }
      struct hk_ioto_gfx_loader *created = hk_ioto_gfx_loader_create(
         dev, s, &desc, ind_mask, groups, force_long_ldimm);
      if (!created)
         return 0;

      while (true) {
         struct hk_ioto_gfx_loader *head =
            p_atomic_read(&linked->g17p_gfx_loaders);
         created->next = head;
         if (p_atomic_cmpxchg_ptr(&linked->g17p_gfx_loaders, head, created) ==
             head)
            break;
      }
      l = created;
   }

   bool cache_hit = false;
   const uint64_t published = hk_ioto_gfx_loader_publish_ex(
      cmd, linked, cached, l, ranges, range_count, &cache_hit);
   if (!published)
      return 0;

   cmd->used_gfx = true;
   cmd->g17p_gfx_caches_used = true;
   if (!cache_hit) {
      hk_cmd_buffer_retain_bo(cmd, linked->b.bo);
      if (s->b.info.rodata.size_16 != 0 || use_cprog)
         hk_cmd_buffer_retain_bo(cmd, s->bo);
   }
   return published;
}

/* The native mesh or object program of an M5 draw, but for its address. */
static struct agx3_g17p_graphics_program_desc
hk_m5_mesh_program_desc(const struct hk_device *dev, const struct hk_shader *s,
                        const struct hk_linked_shader *linked,
                        const struct agx3_ioto_uniform_range *ranges,
                        size_t count)
{
   return (struct agx3_g17p_graphics_program_desc){
      .usc_clusters = dev->dev.params.num_clusters_total,
      .shader_va = linked->b.bo->va->addr + linked->b.entry_offset,
      .uniform_ranges = ranges, .uniform_range_count = count,
      .shader_binary_size = linked->b.size,
      /* The thread-private frame also holds returned atomic words
       * (agx3_spectpr_scratch_size), as for the vertex and fragment programs. */
      .scratch_size = MAX2(linked->b.scratch_size,
                           linked->b.agx3_spectpr_scratch_size),
      .nr_gprs = linked->b.nr_gprs,
      .compiler_d_valid = linked->b.g17p_compiler_d_valid,
      .compiler_d = linked->b.g17p_compiler_d,
      .threadgroup_memory_size_B = s->b.info.local_size,
   };
}

static uint64_t
hk_upload_native_mesh_object_program_ptr_ex(struct hk_cmd_buffer *cmd,
                                            struct hk_shader *s,
                                            struct hk_linked_shader *linked,
                                            uint64_t ptr_va, bool cache_result)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!s || !linked || !ptr_va || !agx_chip_gen1_mesh(dev->dev.chip) ||
       !linked->b.g17p_compiler_d_valid)
      goto refused;

   struct hk_graphics_ioto_cache_entry *cached = &cmd->state.gfx.g17p_ioto[2];
   if (likely(cached->loader && cached->loader_linked == linked &&
              cached->loader->s == s && cached->loader_program)) {
      if (cached->loader_ranges[0].address == ptr_va) {
         cmd->used_gfx = true;
         cmd->g17p_gfx_caches_used = true;
         return cached->loader_program;
      }
      const size_t rc = cached->loader_range_count;
      if (likely(rc == 1 || rc == 2)) {
         struct agx3_ioto_uniform_range fast_ranges[2];
         fast_ranges[0] = (struct agx3_ioto_uniform_range){
            .start_halfs = 0,
            .size_halfs = 4,
            .address = ptr_va,
         };
         if (rc == 2)
            fast_ranges[1] = cached->loader_ranges[1];
         if (likely(hk_ioto_gfx_loader_fits(cached->loader, fast_ranges))) {
            const uint64_t published =
               cache_result
                  ? hk_ioto_gfx_loader_publish(cmd, linked, cached,
                                               cached->loader, fast_ranges, rc)
                  : hk_ioto_gfx_loader_emit(cmd, cached->loader, fast_ranges);
            if (likely(published)) {
               cmd->used_gfx = true;
               cmd->g17p_gfx_caches_used = true;
               return published;
            }
            if (vk_command_buffer_has_error(&cmd->vk))
               return 0;
         }
      }
   }

   struct agx3_ioto_uniform_range ranges[2];
   size_t count = 0;
   ranges[count++] = (struct agx3_ioto_uniform_range){
      .start_halfs = 0,
      .size_halfs = 4,
      .address = ptr_va,
   };
   /* Promoted constants, as for the other graphics programs
    * (hk_g17p_graphics_uniform_ranges()). */
   const struct agx_rodata *rodata = &s->b.info.rodata;
   if (rodata->size_16 != 0 &&
       (!s->bo || !s->bo->va ||
        !hk_agx3_g17p_rodata_range(rodata->base_uniform, rodata->size_16,
                                   hk_shader_rodata_base_va(s),
                                   hk_shader_rodata_offset(s),
                                   hk_shader_rodata_alloc_size(s),
                                   &ranges[count++])))
      goto refused;

   const uint64_t published = hk_g17p_publish_mesh_loader(
      cmd, s, linked, cached, ranges, count, NULL, true);
   if (published)
      return published;
   if (vk_command_buffer_has_error(&cmd->vk))
      return 0;
refused:
   mesa_loge("native mesh/object program refused: object=1");
   vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
   return 0;
}

uint64_t
hk_upload_native_mesh_object_program_ptr(struct hk_cmd_buffer *cmd,
                                         struct hk_shader *s,
                                         struct hk_linked_shader *linked,
                                         uint64_t ptr_va)
{
   return hk_upload_native_mesh_object_program_ptr_ex(cmd, s, linked, ptr_va,
                                                      true);
}

/* Batch-emit continuation launches 1..launches-1 for a G17P native mesh draw
 * directly from Launch 0's warm mesh/object loaders in one contiguous Ioto
 * reservation, patching only the per-launch index and object-pointer relocs
 * without scanning or demoting g17p_ioto[0]/[2] MRU/history. Returns false to
 * fall back to the general per-launch path when preconditions do not hold. */
bool
hk_upload_native_mesh_continuations(
   struct hk_cmd_buffer *cmd, struct hk_shader *hw_vs,
   struct hk_linked_shader *linked_hw_vs, struct hk_shader *object,
   struct hk_linked_shader *linked_object, uint32_t launches,
   uint64_t obj_ptrs_gpu, uint64_t *mesh_progs_out, uint64_t *obj_progs_out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   if (!agx_chip_gen1_mesh(dev->dev.chip) || launches <= 1 ||
       launches > HK_MESH_LAUNCHES_MAX || !obj_ptrs_gpu || !hw_vs ||
       !linked_hw_vs || !object || !linked_object ||
       hw_vs->info.stage != MESA_SHADER_MESH ||
       hw_vs->info.agx3_gen1_fragment_rq || hw_vs->info.agx3_root_uniform < 4 ||
       !dev->rodata.mesh_launch_indices)
      return false;

   const struct hk_graphics_ioto_cache_entry *m_cached = &gfx->g17p_ioto[0];
   const struct hk_graphics_ioto_cache_entry *o_cached = &gfx->g17p_ioto[2];
   const struct hk_ioto_gfx_loader *ml = m_cached->loader;
   const struct hk_ioto_gfx_loader *ol = o_cached->loader;
   if (!ml || m_cached->loader_linked != linked_hw_vs || ml->s != hw_vs ||
       !m_cached->loader_program || !ml->length || ml->length > 512 ||
       m_cached->loader_range_count != ml->range_count ||
       ml->range_count > HK_AGX3_G17P_GRAPHICS_MAX_RANGES)
      return false;
   if (!ol || o_cached->loader_linked != linked_object || ol->s != object ||
       !o_cached->loader_program || !ol->length || ol->length > 512 ||
       o_cached->loader_range_count != ol->range_count ||
       (ol->range_count != 1 && ol->range_count != 2))
      return false;
   const uint16_t *o_starts = hk_ioto_gfx_loader_range_starts(ol);
   const uint16_t *o_sizes = hk_ioto_gfx_loader_range_sizes(ol);
   if (o_starts[0] != 0 || o_sizes[0] != 4)
      return false;

   const uint32_t tail_count = launches - 1u;
   const uint64_t launch_base = dev->rodata.mesh_launch_indices;
   const uint64_t launch_first = launch_base + 4u;
   const uint64_t launch_last = launch_base + 4u * tail_count;
   if (unlikely((uint32_t)launch_last < (uint32_t)launch_first))
      return false;

   const uint64_t ptr_last =
      obj_ptrs_gpu + (uint64_t)(tail_count - 1u) * sizeof(uint64_t);
   if (unlikely((uint32_t)ptr_last < (uint32_t)obj_ptrs_gpu))
      return false;

   const uint16_t launch_start_halfs = hw_vs->info.agx3_root_uniform - 4u;
   const uint16_t *m_starts = hk_ioto_gfx_loader_range_starts(ml);
   const uint16_t *m_sizes = hk_ioto_gfx_loader_range_sizes(ml);
   unsigned mesh_launch_idx = ml->range_count;
   struct agx3_ioto_uniform_range m_ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   for (unsigned i = 0; i < ml->range_count; ++i) {
      m_ranges[i] = (struct agx3_ioto_uniform_range){
         .start_halfs = m_starts[i],
         .size_halfs = m_sizes[i],
         .address = m_cached->loader_ranges[i].address,
      };
      if (m_starts[i] == launch_start_halfs && m_sizes[i] == 2u &&
          m_ranges[i].address == launch_base)
         mesh_launch_idx = i;
   }
   if (mesh_launch_idx == ml->range_count)
      return false;

   m_ranges[mesh_launch_idx].address = launch_first;
   if (unlikely(!hk_ioto_gfx_loader_fits(ml, m_ranges)))
      return false;
   m_ranges[mesh_launch_idx].address = launch_last;
   if (unlikely(!hk_ioto_gfx_loader_fits(ml, m_ranges)))
      return false;

   struct agx3_ioto_uniform_range o_ranges[2];
   o_ranges[0] = (struct agx3_ioto_uniform_range){
      .start_halfs = 0,
      .size_halfs = 4,
      .address = obj_ptrs_gpu,
   };
   if (ol->range_count == 2)
      o_ranges[1] = o_cached->loader_ranges[1];
   if (unlikely(!hk_ioto_gfx_loader_fits(ol, o_ranges)))
      return false;
   o_ranges[0].address = ptr_last;
   if (unlikely(!hk_ioto_gfx_loader_fits(ol, o_ranges)))
      return false;

   const struct hk_ioto_patch_reloc *m_relocs = hk_ioto_gfx_loader_relocs(ml);
   uint8_t m_launch_relocs[8];
   unsigned m_launch_reloc_count = 0;
   for (unsigned r = 0; r < ml->reloc_count; ++r) {
      if (m_relocs[r].range == mesh_launch_idx) {
         if (unlikely(m_launch_reloc_count >= ARRAY_SIZE(m_launch_relocs)))
            return false;
         m_launch_relocs[m_launch_reloc_count++] = (uint8_t)r;
      }
   }

   const struct hk_ioto_patch_reloc *o_relocs = hk_ioto_gfx_loader_relocs(ol);
   uint8_t o_ptr_relocs[8];
   unsigned o_ptr_reloc_count = 0;
   for (unsigned r = 0; r < ol->reloc_count; ++r) {
      if (o_relocs[r].range == 0) {
         if (unlikely(o_ptr_reloc_count >= ARRAY_SIZE(o_ptr_relocs)))
            return false;
         o_ptr_relocs[o_ptr_reloc_count++] = (uint8_t)r;
      }
   }
   if (unlikely(!m_launch_reloc_count || !o_ptr_reloc_count))
      return false;

   uint8_t mesh_base[512];
   m_ranges[mesh_launch_idx].address = launch_first;
   hk_copy_small_inline(mesh_base, hk_ioto_gfx_loader_bytes(ml), ml->length);
   hk_ioto_gfx_loader_apply(ml, m_ranges, mesh_base);

   uint8_t obj_base[512];
   o_ranges[0].address = obj_ptrs_gpu;
   hk_copy_small_inline(obj_base, hk_ioto_gfx_loader_bytes(ol), ol->length);
   hk_ioto_gfx_loader_apply(ol, o_ranges, obj_base);

   const uint32_t m_len = ml->length;
   const uint32_t o_len = ol->length;
   const uint32_t m_stride = ALIGN_POT(m_len, HK_IOTO_PROGRAM_ALIGNMENT);
   const uint32_t o_stride = ALIGN_POT(o_len, HK_IOTO_PROGRAM_ALIGNMENT);
   const uint32_t total_len =
      (tail_count - 1u) * (m_stride + o_stride) + m_stride + o_len;

   struct hk_ioto_arena *arena = &cmd->ioto;
   const uint32_t mask = HK_IOTO_PROGRAM_ALIGNMENT - 1u;
   uint8_t *dst = NULL;
   uint64_t va = 0;
   struct hk_ioto_reservation resv;
   bool slow = false;

   if (likely(arena->map && arena->cursor <= arena->capacity &&
              arena->cursor <= UINT32_MAX - mask)) {
      const uint32_t offset = (arena->cursor + mask) & ~mask;
      if (likely(offset <= arena->capacity &&
                 total_len <= arena->capacity - offset)) {
         dst = arena->map + offset;
         va = arena->base + offset;
         arena->cursor = offset + total_len;
         arena->programs += 2u * tail_count;
         arena->program_bytes += (uint64_t)tail_count * (m_len + o_len);
         if (unlikely(!hk_g17p_cached_cmd_memory(&dev->dev)))
            agx_bo_assert_range(arena->bo, offset, total_len);
      }
   }

   if (unlikely(!dst)) {
      if (!hk_cmd_reserve_ioto_program_slow(cmd, total_len,
                                            "G17P mesh continuations", &resv))
         return false;
      dst = resv.map;
      va = resv.va;
      slow = true;
   }

   for (uint32_t i = 0; i < tail_count; ++i) {
      hk_copy_small_inline(dst, mesh_base, m_len);
      if (i > 0) {
         const uint64_t launch_addr = launch_base + 4u * (i + 1u);
         for (unsigned k = 0; k < m_launch_reloc_count; ++k) {
            const struct hk_ioto_patch_reloc *rel = &m_relocs[m_launch_relocs[k]];
            hk_ioto_patch_reloc_apply(dst, rel->offset, rel->short_mask,
                                      rel->dest[0], rel->dest[1],
                                      launch_addr + rel->delta);
         }
      }
      mesh_progs_out[i] = va;
      dst += m_stride;
      va += m_stride;

      hk_copy_small_inline(dst, obj_base, o_len);
      if (i > 0) {
         const uint64_t ptr_addr =
            obj_ptrs_gpu + (uint64_t)i * sizeof(uint64_t);
         for (unsigned k = 0; k < o_ptr_reloc_count; ++k) {
            const struct hk_ioto_patch_reloc *rel = &o_relocs[o_ptr_relocs[k]];
            hk_ioto_patch_reloc_apply(dst, rel->offset, rel->short_mask,
                                      rel->dest[0], rel->dest[1],
                                      ptr_addr + rel->delta);
         }
      }
      obj_progs_out[i] = va;
      dst += o_stride;
      va += o_stride;
   }

   if (unlikely(slow)) {
      if (!hk_cmd_publish_ioto_program(cmd, &resv, total_len))
         return false;
      arena->programs += 2u * tail_count - 1u;
      arena->program_bytes = arena->program_bytes - total_len +
                             (uint64_t)tail_count * (m_len + o_len);
   }

   cmd->used_gfx = true;
   cmd->g17p_gfx_caches_used = true;
   return true;
}

uint64_t
hk_upload_native_mesh_program(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                              struct hk_linked_shader *linked, bool object,
                              bool task)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!s || !linked ||
       (agx_chip_gen1_mesh(dev->dev.chip)
          ? !linked->b.g17p_compiler_d_valid
          : (!agx_chip_g17_m5(dev->dev.chip) ||
             !(dev->dev.params.features & DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2))))
      goto refused;

   const bool gen1_mesh = agx_chip_gen1_mesh(dev->dev.chip);
   /* An API task shader is a compiled object program with the ordinary
    * driver-root/descriptor ranges and its own threadgroup memory. */
   const bool task_object = object && task && agx_chip_g17_m5(dev->dev.chip) &&
                            s->info.stage == MESA_SHADER_TASK;

   if (gen1_mesh && object && !task_object) {
      const uint64_t grid =
         cmd->state.gfx.mesh.object_params ?: cmd->state.gfx.mesh.grid;
      if (!grid)
         goto refused;
      const bool one_shot = cmd->state.gfx.mesh.object_params_one_shot;
      uint64_t ptr_va;
      if (!one_shot && cmd->state.gfx.mesh.last_object_ptr_va &&
          cmd->state.gfx.mesh.last_object_ptr_src == grid) {
         ptr_va = cmd->state.gfx.mesh.last_object_ptr_va;
      } else {
         ptr_va = hk_pool_upload(cmd, &grid, sizeof(grid), 8);
         if (!ptr_va)
            return 0;
         if (!one_shot) {
            cmd->state.gfx.mesh.last_object_ptr_src = grid;
            cmd->state.gfx.mesh.last_object_ptr_va = ptr_va;
         }
      }
      return hk_upload_native_mesh_object_program_ptr_ex(cmd, s, linked, ptr_va,
                                                         !one_shot);
   }

   if (gen1_mesh && !object && s->info.stage == MESA_SHADER_MESH &&
       !s->info.agx3_gen1_fragment_rq) {
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      if (unlikely(gfx->mesh.launch >= HK_MESH_LAUNCHES_MAX))
         goto refused;
      const uint8_t flags = hk_ioto_launch_flags(cmd, s);
      const unsigned slot = hk_ioto_launch_slot_index(linked, NULL);
      struct hk_ioto_launch *launch = &gfx->g17p_launch[0][slot];
      struct hk_graphics_ioto_cache_entry *cached = &gfx->g17p_ioto[0];
      if (likely(hk_ioto_launch_matches(dev, cmd, 0, slot, s, linked, flags,
                                        NULL))) {
         const uint64_t published =
            hk_ioto_launch_replay(cmd, launch, linked, cached, gfx->root);
         if (likely(published)) {
            cmd->used_gfx = true;
            cmd->g17p_gfx_caches_used = true;
            return published;
         }
         if (vk_command_buffer_has_error(&cmd->vk))
            return 0;
      }
   }

   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   const uint8_t *sources_ptr = NULL;
   size_t count = 0;
   if (task_object) {
      if (!hk_g17p_graphics_uniform_ranges(cmd, s, linked,
                                           cmd->state.gfx.root, ranges, &count,
                                           sources))
         goto refused;
      sources_ptr = sources;
   } else if (object) {
      const uint64_t grid = cmd->state.gfx.mesh.object_params ?: cmd->state.gfx.mesh.grid;
      if (!grid)
         goto refused;
      uint64_t ptr_va;
      if (cmd->state.gfx.mesh.last_object_ptr_va &&
          cmd->state.gfx.mesh.last_object_ptr_src == grid) {
         ptr_va = cmd->state.gfx.mesh.last_object_ptr_va;
      } else {
         ptr_va = hk_pool_upload(cmd, &grid, sizeof(grid), 8);
         if (!ptr_va)
            return 0;
         cmd->state.gfx.mesh.last_object_ptr_src = grid;
         cmd->state.gfx.mesh.last_object_ptr_va = ptr_va;
      }
      ranges[count++] = (struct agx3_ioto_uniform_range) {
         .start_halfs = 0, .size_halfs = 4,
         .address = ptr_va,
      };
   } else if (!hk_g17p_graphics_uniform_ranges(cmd, s, linked,
                                               cmd->state.gfx.root, ranges,
                                               &count, sources)) {
      goto refused;
   } else {
      sources_ptr = sources;
   }
   if (gen1_mesh) {
      struct hk_graphics_ioto_cache_entry *cached =
         &cmd->state.gfx.g17p_ioto[object ? 2 : 0];
      const uint64_t published = hk_g17p_publish_mesh_loader(
         cmd, s, linked, cached, ranges, count, sources_ptr, object);
      if (published) {
         if (!object && s->info.stage == MESA_SHADER_MESH &&
             !s->info.agx3_gen1_fragment_rq && cached->loader) {
            const uint8_t flags = hk_ioto_launch_flags(cmd, s);
            const unsigned slot = hk_ioto_launch_slot_index(linked, NULL);
            hk_ioto_launch_record(cmd, 0, slot, s, linked, cached->loader,
                                  flags, NULL, cmd->state.gfx.root, ranges,
                                  count, sources);
         }
         return published;
      }
      if (vk_command_buffer_has_error(&cmd->vk))
         return 0;
      goto refused;
   }
   const struct agx_bo *bo = linked->b.bo;
   const uint32_t entry = linked->b.entry_offset;
   if (!bo || !bo->va || entry > bo->size ||
       linked->b.size > bo->size - entry || linked->b.size > UINT32_MAX ||
       bo->va->addr > UINT64_MAX - entry)
      goto refused;

   struct agx3_g17p_graphics_program_desc d =
      hk_m5_mesh_program_desc(dev, s, linked, ranges, count);
   size_t bound;
   if (!agx3_g17g_graphics_program_bound(dev->dev.chip, ranges, count, &bound))
      goto refused;
   struct agx_ptr allocation =
      hk_pool_usc_alloc(cmd, bound, AGX_IOTO_PROGRAM_ALIGNMENT);
   if (!allocation.cpu)
      return 0;
   d.program_va = allocation.gpu;
   size_t written;
   struct hk_cmd_pool *pool = hk_cmd_buffer_pool(cmd);
   if (!pool->mesh_bodies)
      pool->mesh_bodies = vk_zalloc(&pool->vk.alloc,
                                    2 * sizeof(*pool->mesh_bodies), 8,
                                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   struct agx3_g17g_mesh_body_cache *cache =
      pool->mesh_bodies ? &pool->mesh_bodies[object] : NULL;
   if (!agx3_g17g_mesh_program_upload(dev->dev.chip, &d, object, cache,
                                      allocation.cpu, bound, &written))
      goto refused;

   return allocation.gpu;
refused:
   mesa_loge("native mesh/object program refused: object=%u", object);
   vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
   return 0;
}

/* Read the uncached mappings only for this validation oracle
 * (ASAHI_MESA_DEBUG=verify). Keep its temporary snapshot and checks out of
 * the normal recording path. */
__attribute__((cold, noinline)) static void
hk_agx3_verify_fragment_root_shadow(const struct hk_graphics_state *gfx)
{
   struct hk_root_fragment_snapshot reference;
   if (gfx->root_cpu) {
      hk_root_fragment_snapshot_store(&reference, gfx->root_cpu,
                                      gfx->root_size);
      if (gfx->root_fragment_snapshot_cpu != gfx->root_cpu ||
          memcmp(&reference, &gfx->root_fragment_snapshot, sizeof(reference))) {
         mesa_loge("AGX3 current root snapshot mismatch");
         abort();
      }
   }
   if (gfx->fs_root_cpu) {
      hk_root_fragment_snapshot_store(&reference, gfx->fs_root_cpu,
                                      gfx->fs_root_size);
      if (gfx->fs_root_fragment_snapshot_cpu != gfx->fs_root_cpu ||
          memcmp(&reference, &gfx->fs_root_fragment_snapshot,
                 sizeof(reference))) {
         mesa_loge("AGX3 prior root snapshot mismatch");
         abort();
      }
   }
}

/* The root the AGX3 fragment program of s follows. A root republished only
 * for bytes the fragment shader cannot read -- a per-draw dynamic offset of a
 * vertex-stage uniform buffer, a vertex-only push constant update, a vertex
 * buffer bind -- keeps the program the stage last published, and with it the
 * whole PPP state: that root stays valid for the command buffer and holds the
 * same bytes wherever the shader reads. */
static uint64_t
hk_agx3_fragment_root(struct hk_cmd_buffer *cmd, const struct hk_shader *s)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const bool verify = unlikely(dev->dev.debug & AGX_DBG_VERIFY);

   if (verify)
      hk_agx3_verify_fragment_root_shadow(gfx);

   const bool use_shadow =
      verify || !gfx->root_cpu_cached || !gfx->fs_root_cpu_cached;
   return hk_agx3_fragment_root_select(gfx, s->info.agx3_root_reads,
                                       s->info.agx3_dynbuf_reads,
                                       s->info.agx3_push_read_dwords,
                                       s->root_descriptor_size, true,
                                       use_shadow);
}

static inline void
hk_g18_note_graphics_stage_program(struct hk_cmd_buffer *cmd,
                                   const struct hk_device *dev,
                                   const struct hk_shader *s,
                                   const struct hk_linked_shader *linked)
{
   if (agx_chip_is_agx3d(dev->dev.chip) && cmd->current_cs.gfx && linked) {
      hk_g18_note_render_stage_resources(
         &cmd->current_cs.gfx->g18_render_resources,
         s->info.stage == MESA_SHADER_FRAGMENT, linked->b.nr_gprs,
         MAX2(linked->b.scratch_size, linked->b.agx3_spectpr_scratch_size),
         DIV_ROUND_UP(linked->b.g17p_compiler_d, 2u));
   }
}

static inline uint64_t
hk_upload_usc_words_internal(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                             struct hk_linked_shader *linked);

uint64_t
hk_m5_multi_draw_vertex_program(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                                struct hk_linked_shader *linked)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_graphics_ioto_cache_entry *cached = &gfx->g17p_ioto[0];
   const unsigned slot = hk_ioto_launch_find_slot(gfx, 0, linked, NULL);
   const struct hk_ioto_launch *launch = &gfx->g17p_launch[0][slot];

   /* No command was recorded between the records of one multi-draw, so
    * every range the previous record's launch replay derived from the root,
    * the descriptor sets and their buffers (hk_ioto_launch_replay()) is
    * unchanged; only the draw-parameter and draw-index ranges follow the
    * record. The previous record left that launch's loader and ranges as the
    * stage's last publication. Anything else takes the general path. */
   if (s->info.stage == MESA_SHADER_VERTEX && !s->info.agx3_gen1_fragment_rq &&
       hk_ioto_launch_slot_valid(gfx, 0, slot) && launch->s == s &&
       launch->linked == linked && launch->loader &&
       cached->loader == launch->loader &&
       cached->loader_linked == linked && cached->loader_program &&
       launch->flags == hk_ioto_launch_flags(cmd, s)) {
      struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
      const unsigned count = launch->count;
      memcpy(ranges, cached->loader_ranges, count * sizeof(ranges[0]));
      for (unsigned i = 0; i < count; ++i) {
         if (launch->source[i] == HK_IOTO_RANGE_SOURCE_DRAW_PARAMS)
            ranges[i].address = gfx->draw_params;
         else if (launch->source[i] == HK_IOTO_RANGE_SOURCE_DRAW_ID)
            ranges[i].address = gfx->draw_id_ptr;
      }

      if (hk_ioto_gfx_loader_fits(launch->loader, ranges)) {
         const uint64_t published = hk_ioto_gfx_loader_publish(
            cmd, linked, cached, launch->loader, ranges, count);
         if (published)
            hk_g18_note_graphics_stage_program(cmd, dev, s, linked);
         return published;
      }
   }

   return hk_upload_usc_words_internal(cmd, s, linked);
}

bool
hk_agx3_multi_draw_ioto_prepare(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                                struct hk_linked_shader *linked,
                                bool uses_base_param, bool uses_draw_id,
                                struct hk_agx3_multi_draw_ioto_tpl *tpl)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_graphics_ioto_cache_entry *cached = &gfx->g17p_ioto[0];
   const unsigned slot = hk_ioto_launch_find_slot(gfx, 0, linked, NULL);
   const struct hk_ioto_launch *launch = &gfx->g17p_launch[0][slot];

   const uint8_t expected_flags =
      (gfx->root ? 1 : 0) | (uses_base_param ? 2 : 0) |
      (uses_draw_id ? 4 : 0) | (gfx->g17p_hoisted_preamble_va ? 32 : 0);

   if (s->info.stage != MESA_SHADER_VERTEX || s->info.agx3_gen1_fragment_rq ||
       !hk_ioto_launch_slot_valid(gfx, 0, slot) || launch->s != s ||
       launch->linked != linked || !launch->loader ||
       cached->loader != launch->loader ||
       cached->loader_linked != linked || !cached->loader_program ||
       launch->flags != expected_flags)
      return false;

   const struct hk_ioto_gfx_loader *l = launch->loader;
   if (!l->length || l->length > sizeof(tpl->bytes) ||
       launch->count != l->range_count ||
       launch->count > HK_IOTO_PATCH_MAX_RANGES)
      return false;

   uint64_t draw_params_mask = 0;
   uint64_t draw_id_mask = 0;
   for (unsigned i = 0; i < launch->count; ++i) {
      if (launch->source[i] == HK_IOTO_RANGE_SOURCE_DRAW_PARAMS)
         draw_params_mask |= BITFIELD64_BIT(i);
      else if (launch->source[i] == HK_IOTO_RANGE_SOURCE_DRAW_ID)
         draw_id_mask |= BITFIELD64_BIT(i);
   }
   const uint64_t dyn_mask = draw_params_mask | draw_id_mask;

   /* Static ranges stay at cached->loader_ranges; require that no dynamic
    * range shares a cluster with any other range so moving DRAW_PARAMS or
    * DRAW_ID cannot invalidate cluster sharing. */
   if (l->shared_pair_count) {
      const struct hk_ioto_patch_shared_pair *pairs =
         hk_ioto_gfx_loader_shared_pairs(l);
      for (unsigned k = 0; k < l->shared_pair_count; ++k) {
         if (dyn_mask & (BITFIELD64_BIT(pairs[k].child) |
                         BITFIELD64_BIT(pairs[k].leader)))
            return false;
      }
   }

   if (!hk_ioto_gfx_loader_fits(l, cached->loader_ranges))
      return false;

   /* Bake all static relocations into the template once. */
   memcpy(tpl->bytes, hk_ioto_gfx_loader_bytes(l), l->length);
   hk_ioto_gfx_loader_apply(l, cached->loader_ranges, tpl->bytes);

   const struct hk_ioto_patch_reloc *relocs = hk_ioto_gfx_loader_relocs(l);
   unsigned dyn_reloc_count = 0;
   for (unsigned r = 0; r < l->reloc_count; ++r) {
      const struct hk_ioto_patch_reloc *rel = &relocs[r];
      if (!(dyn_mask & BITFIELD64_BIT(rel->range)))
         continue;
      tpl->dyn_relocs[dyn_reloc_count++] = (struct hk_agx3_multi_draw_ioto_reloc){
         .dest = {rel->dest[0], rel->dest[1]},
         .delta = rel->delta,
         .offset = rel->offset,
         .short_mask = rel->short_mask,
         .is_draw_id = (draw_id_mask & BITFIELD64_BIT(rel->range)) != 0,
      };
   }

   if ((dyn_mask != 0) != (dyn_reloc_count != 0))
      return false;

   tpl->length = l->length;
   tpl->cached_cmd_mem = hk_g17p_cached_cmd_memory(&dev->dev);
   tpl->dyn_reloc_count = dyn_reloc_count;
   tpl->draw_params_mask = draw_params_mask;
   tpl->draw_id_mask = draw_id_mask;
   return true;
}

void
hk_agx3_multi_draw_ioto_finish(struct hk_cmd_buffer *cmd,
                               const struct hk_agx3_multi_draw_ioto_tpl *tpl,
                               uint64_t pipeline_program, uint64_t draw_params,
                               uint64_t draw_id_ptr)
{
   struct hk_graphics_ioto_cache_entry *cached =
      &cmd->state.gfx.g17p_ioto[0];
   u_foreach_bit64(r, tpl->draw_params_mask)
      cached->loader_ranges[r].address = draw_params;
   u_foreach_bit64(r, tpl->draw_id_mask)
      cached->loader_ranges[r].address = draw_id_ptr;
   cached->loader_program = pipeline_program;
   cached->loader_range_count = cached->loader ? cached->loader->range_count : 0;
   cached->inline_push_count = 0;
   cached->inline_has_draw_params = false;
}

static inline bool
hk_ioto_gfx_loader_agx3d_unconstrained(const struct hk_ioto_gfx_loader *l,
                                       uint64_t mask)
{
   const struct hk_ioto_patch_reloc *relocs = hk_ioto_gfx_loader_relocs(l);
   for (unsigned r = 0; r < l->reloc_count; ++r) {
      if (!(mask & BITFIELD64_BIT(relocs[r].range)))
         continue;
      if (relocs[r].short_mask & (HK_IOTO_RELOC_AGX3D_LO_16 |
                                  HK_IOTO_RELOC_AGX3D_LO_ZERO |
                                  HK_IOTO_RELOC_AGX3D_HI_ZERO))
         return false;
   }
   return true;
}

static const struct hk_ioto_gfx_loader *
hk_ioto_gfx_loader_get_independent(struct hk_cmd_buffer *cmd,
                                   struct hk_shader *s,
                                   struct hk_linked_shader *linked,
                                   const struct agx3_ioto_uniform_range *ranges,
                                   size_t count, uint64_t required_mask,
                                   const uint8_t *base_groups)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool is_agx3d = agx_chip_is_agx3d(dev->dev.chip);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct agx_tilebuffer_layout *tib = &gfx->render.tilebuffer;
   const uint8_t eff_ss =
      s->info.stage == MESA_SHADER_FRAGMENT
         ? hk_agx3_fs_speclm_sample_size_B(dev, tib)
         : tib->sample_size_B;
   const struct agx_ioto_g17p_imageblock imageblock = {
      .sample_size_B = eff_ss,
      .nr_samples = tib->nr_samples,
      .tile_size_px = tib->tile_size,
   };
   const bool has_constant_program =
      s->b.info.has_preamble && gfx->g17p_hoisted_preamble_va == 0;
   const uint64_t want_mask = required_mask & BITFIELD64_MASK(count);

   unsigned shapes = 0;
   for (struct hk_ioto_gfx_loader *it =
           p_atomic_read(&linked->g17p_gfx_loaders);
        it; it = it->next) {
      if ((it->independent_mask & want_mask) != want_mask ||
          (is_agx3d && !hk_ioto_gfx_loader_agx3d_unconstrained(it, want_mask)) ||
          !hk_ioto_gfx_loader_matches(it, s, &imageblock, ranges, count,
                                      has_constant_program, 0) ||
          !it->length ||
          it->length > HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE)
         continue;
      if (hk_ioto_gfx_loader_fits(it, ranges))
         return it;
      ++shapes;
   }

   struct hk_agx3_g17p_graphics_program_desc desc;
   if (!hk_g17p_graphics_program_desc_init(cmd, s, linked, ranges, count,
                                           &desc))
      return NULL;

   uint64_t create_mask = want_mask;
   const uint8_t *groups = base_groups;
   bool force_long_ldimm = false;
   if (groups) {
      if (shapes > HK_IOTO_GFX_LOADER_MAX_SHAPES) {
         create_mask = ~UINT64_C(0);
         groups = NULL;
         force_long_ldimm = shapes > HK_IOTO_GFX_LOADER_MAX_SHAPES + 1;
      } else {
         force_long_ldimm = shapes == HK_IOTO_GFX_LOADER_MAX_SHAPES;
      }
   } else if (shapes >= HK_IOTO_GFX_LOADER_MAX_SHAPES) {
      create_mask = ~UINT64_C(0);
      force_long_ldimm = shapes > HK_IOTO_GFX_LOADER_MAX_SHAPES;
   } else if (!is_agx3d && create_mask == BITFIELD64_MASK(count) &&
              shapes > 0) {
      force_long_ldimm = true;
   }
   struct hk_ioto_gfx_loader *created = hk_ioto_gfx_loader_create(
      dev, s, &desc, create_mask, groups, force_long_ldimm);
   if (!created)
      return NULL;

   while (true) {
      struct hk_ioto_gfx_loader *head =
         p_atomic_read(&linked->g17p_gfx_loaders);
      created->next = head;
      if (p_atomic_cmpxchg_ptr(&linked->g17p_gfx_loaders, head, created) ==
          head)
         break;
   }

   if ((created->independent_mask & want_mask) != want_mask ||
       !created->length ||
       created->length > HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE ||
       !hk_ioto_gfx_loader_fits(created, ranges))
      return NULL;

   return created;
}

static const struct hk_ioto_gfx_loader *
hk_ioto_gfx_loader_get_inline_imm(
   struct hk_cmd_buffer *cmd, struct hk_shader *s,
   struct hk_linked_shader *linked,
   const struct agx3_ioto_uniform_range *ranges, size_t count,
   uint64_t required_mask, uint64_t inline_imm_mask,
   uint64_t inline_imm_va_mask, const uint8_t *base_groups)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!agx_chip_is_agx3d(dev->dev.chip) || !inline_imm_mask || !count ||
       count > HK_IOTO_PATCH_MAX_RANGES)
      return NULL;

   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct agx_tilebuffer_layout *tib = &gfx->render.tilebuffer;
   const struct agx_ioto_g17p_imageblock imageblock = {
      .sample_size_B = tib->sample_size_B,
      .nr_samples = tib->nr_samples,
      .tile_size_px = tib->tile_size,
   };
   const uint64_t valid_mask = BITFIELD64_MASK(count);
   inline_imm_mask &= valid_mask;
   inline_imm_va_mask &= valid_mask;
   if (!inline_imm_mask || (inline_imm_va_mask & ~inline_imm_mask) != 0)
      return NULL;

   const uint64_t want_mask = (required_mask & valid_mask) | inline_imm_mask;
   const uint64_t non_inline_mask = valid_mask & ~inline_imm_mask;

   for (struct hk_ioto_gfx_loader *it =
           p_atomic_read(&linked->g17p_gfx_loaders);
        it; it = it->next) {
      if (it->inline_imm_mask != inline_imm_mask ||
          it->inline_imm_va_mask != inline_imm_va_mask ||
          (it->independent_mask & want_mask) != want_mask ||
          !hk_ioto_gfx_loader_agx3d_unconstrained(
             it, want_mask & ~inline_imm_mask) ||
          !hk_ioto_gfx_loader_matches_ex(it, s, &imageblock, ranges, count,
                                         false, 0, inline_imm_mask,
                                         inline_imm_va_mask) ||
          !it->length ||
          it->length > HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE)
         continue;
      if (hk_ioto_gfx_loader_fits_delta(it, ranges, non_inline_mask))
         return it;
   }

   struct hk_agx3_g17p_graphics_program_desc desc;
   if (!hk_g17p_graphics_program_desc_init(cmd, s, linked, ranges, count,
                                           &desc))
      return NULL;

   struct hk_ioto_gfx_loader *created = hk_ioto_gfx_loader_create_ex(
      dev, s, &desc, want_mask, base_groups, false, inline_imm_mask,
      inline_imm_va_mask);
   if (!created)
      return NULL;

   while (true) {
      struct hk_ioto_gfx_loader *head =
         p_atomic_read(&linked->g17p_gfx_loaders);
      created->next = head;
      if (p_atomic_cmpxchg_ptr(&linked->g17p_gfx_loaders, head, created) ==
          head)
         break;
   }

   if ((created->independent_mask & want_mask) != want_mask ||
       !created->length ||
       created->length > HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE ||
       !hk_ioto_gfx_loader_fits_delta(created, ranges, non_inline_mask))
      return NULL;

   return created;
}

static bool
hk_agx3_fast_bake_mixed_inline(const struct hk_descriptor_state *desc,
                               struct hk_agx3_direct_draw_fast *fast)
{
   if (fast->vb_base_inline_imm) {
      for (unsigned r = 0; r < fast->vb_base_reloc_count; ++r) {
         const struct hk_agx3_push_ioto_reloc *rel = &fast->vb_base_relocs[r];
         const uint64_t val = desc->root.draw.attrib_base[r];
         if (!hk_ioto_patch_reloc_fits(rel->short_mask, val))
            return false;
         hk_ioto_patch_reloc_apply(fast->ioto_bytes, rel->offset,
                                   rel->short_mask, rel->dest[0], rel->dest[1],
                                   val);
      }
   }
   if (fast->push_mixed_inline_imm) {
      for (unsigned i = 0; i < fast->push_inline_count; ++i) {
         uint32_t imm;
         memcpy(&imm, desc->root.push + fast->push_inline_byte_off[i],
                sizeof(imm));
         const uint32_t le = util_cpu_to_le32(imm);
         memcpy(fast->ioto_bytes + fast->push_inline_offset[i], &le,
                sizeof(le));
      }
   }
   return true;
}

bool
hk_agx3_push_bypass_ioto_prepare(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                                 struct hk_linked_shader *linked,
                                 struct hk_agx3_direct_draw_fast *fast)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_graphics_ioto_cache_entry *cached = &gfx->g17p_ioto[0];

   fast->push_bypass_ready = false;
   fast->dynbuf_bypass_ready = false;
   fast->vb_has_base_source = false;
   fast->vb_has_clamp_source = false;
   fast->vb_base_bypass_ready = false;
   fast->vb_clamp_bypass_ready = false;
   fast->push_inline_imm = false;
   fast->loader_has_inline_imm = false;
   fast->vb_base_inline_imm = false;
   fast->push_mixed_inline_imm = false;
   fast->draw_params_inline_imm = false;
   fast->draw_params_ready = false;
   fast->arm_loader = NULL;
   fast->inline_push_loader = NULL;
   fast->push_reloc_count = 0;
   fast->push_range_count = 0;
   fast->push_inline_count = 0;
   fast->loader_range_count = 0;
   fast->draw_params_reloc_count = 0;
   fast->draw_params_range = 0;
   fast->dynbuf_reloc_count = 0;
   fast->dynbuf_range_count = 0;
   fast->indexed_reloc_count = 0;
   fast->indexed_range_count = 0;
   fast->vb_base_reloc_count = 0;
   fast->vb_clamp_reloc_count = 0;
   fast->vb_base_range = 0;
   fast->vb_clamp_range = 0;
   fast->vb_base_size_B = 0;
   fast->vb_clamp_size_B = 0;
   fast->push_min_B = 0;
   fast->push_size_B = 0;
   fast->vs_has_general_root = false;
   fast->vs_sync_template = false;
   fast->vs_root_reads = 0;
   fast->vs_dynbuf_reads = 0;
   fast->vs_push_read_dwords = 0;

   s = hk_linked_shader_source(s, linked);
   if (!agx_chip_agx3_path(dev->dev.chip) ||
       s->info.stage != MESA_SHADER_VERTEX || s->info.agx3_gen1_fragment_rq ||
       !gfx->root || gfx->g17p_hoisted_preamble_va)
      return false;

   const unsigned slot = hk_ioto_launch_find_slot(gfx, 0, linked, NULL);
   struct hk_ioto_launch *launch = &gfx->g17p_launch[0][slot];
   const uint8_t flags = hk_ioto_launch_flags(cmd, s);
   /* A baked vertex template cannot recheck partial DMA bounds. */
   if (!hk_ioto_launch_matches(dev, cmd, 0, slot, s, linked, flags, NULL) ||
       launch->recheck_ranges)
      return false;

   const bool root_bypass_ok =
      launch->root_bypass_ok &&
      !(launch->has_general_root &&
        (s->info.agx3_root_reads & HK_ROOT_READS_ADDRESS));

   const bool vs_general_allows_push =
      root_bypass_ok &&
      (!launch->has_general_root ||
       !(s->info.agx3_root_reads & HK_ROOT_READS_PUSH) ||
       s->info.agx3_push_read_dwords != 0);
   const bool vs_general_allows_dynbuf =
      root_bypass_ok &&
      (!launch->has_general_root ||
       !(s->info.agx3_root_reads & HK_ROOT_READS_DYNAMIC_BUFFERS));
   const bool vs_general_allows_vb =
      root_bypass_ok &&
      (!launch->has_general_root ||
       !(s->info.agx3_root_reads & HK_ROOT_READS_VERTEX_INPUT));

   if (hk_ioto_launch_inlines_push(cmd, launch)) {
      const struct hk_ioto_inline_push_loader *il = launch->inline_push_loader;
      const bool push_ok =
         il->push_count == 0 ||
         (vs_general_allows_push && launch->push_size_B &&
          (unsigned)launch->push_min_B + launch->push_size_B <=
             HK_MAX_PUSH_SIZE);
      if (push_ok && (il->push_count > 0 || il->has_draw_params) &&
          il->length && il->length <= sizeof(fast->ioto_bytes) &&
          cached->loader_linked == linked && cached->loader_program) {
         memcpy(fast->ioto_bytes, il->bytes, il->length);
         fast->loader = NULL;
         fast->arm_loader = NULL;
         fast->inline_push_loader = il;
         fast->linked_vs = linked;
         fast->ioto_length = il->length;
         fast->push_min_B = launch->push_min_B;
         fast->push_size_B = launch->push_size_B;
         fast->vs_has_general_root = launch->has_general_root;
         fast->vs_root_reads = s->info.agx3_root_reads;
         fast->vs_dynbuf_reads = s->info.agx3_dynbuf_reads;
         fast->vs_push_read_dwords = s->info.agx3_push_read_dwords;
         fast->push_inline_count = il->push_count;
         for (unsigned i = 0; i < il->push_count; ++i) {
            fast->push_inline_dest[i] = il->ldimm_dest[i];
            fast->push_inline_offset[i] = il->ldimm_offset[i];
            fast->push_inline_byte_off[i] = il->push_byte_off[i];
            uint32_t imm;
            memcpy(&imm, gfx->descriptors.root.push + il->push_byte_off[i],
                   sizeof(imm));
            fast->inline_push_values[i] = imm;
            hk_ioto_patch_inline_u32(fast->ioto_bytes, il->is_agx3d,
                                     il->ldimm_offset[i], il->ldimm_dest[i],
                                     imm);
         }
         if (il->has_draw_params) {
            for (unsigned d = 0; d < 2u; ++d) {
               fast->draw_params_inline_dest[d] = il->draw_params_ldimm_dest[d];
               fast->draw_params_inline_offset[d] =
                  il->draw_params_ldimm_offset[d];
               hk_ioto_patch_inline_u32(fast->ioto_bytes, il->is_agx3d,
                                        il->draw_params_ldimm_offset[d],
                                        il->draw_params_ldimm_dest[d],
                                        gfx->g17p_draw_params_value[d]);
            }
            fast->draw_params_inline_imm = true;
            fast->draw_params_ready = true;
         }
         fast->is_agx3d = il->is_agx3d;
         fast->push_bypass_ready = vs_general_allows_push;
         fast->dynbuf_bypass_ready = vs_general_allows_dynbuf;
         fast->vb_base_bypass_ready = vs_general_allows_vb;
         fast->vb_clamp_bypass_ready = vs_general_allows_vb;
         fast->cached_cmd_mem = hk_g17p_cached_cmd_memory(&dev->dev);
         fast->push_inline_imm = true;
         return true;
      }
   }

   const struct hk_ioto_gfx_loader *const arm_loader = cached->loader;
   const struct hk_ioto_gfx_loader *l = arm_loader;
   if (!l || (l != launch->loader && l != launch->bypass_loader) ||
       !l->length || l->length > sizeof(fast->ioto_bytes) ||
       launch->count != l->range_count ||
       launch->count > HK_IOTO_PATCH_MAX_RANGES ||
       cached->loader_linked != linked || !cached->loader_program)
      return false;

   const unsigned dyn_buffers_lo = hk_root_descriptor_offset(dynamic_buffers);
   const unsigned dyn_buffers_hi =
      dyn_buffers_lo + sizeof(gfx->descriptors.root.dynamic_buffers);
   const uint64_t slice_origin =
      hk_root_descriptor_offset(push) + launch->push_min_B;

   bool has_push_source = false;
   bool has_dynbuf_source = false;
   bool has_draw_params_source = false;
   bool has_vb_base_source = false;
   bool has_vb_clamp_source = false;
   bool push_ranges_ok =
      launch->push_size_B != 0 &&
      (unsigned)launch->push_min_B + launch->push_size_B <= HK_MAX_PUSH_SIZE;
   bool dynbuf_ranges_ok = true;
   bool draw_params_ranges_ok = true;
   bool vb_base_ranges_ok = true;
   bool vb_clamp_ranges_ok = true;
   uint64_t push_mask = 0;
   uint64_t dynbuf_mask = 0;
   uint64_t indexed_mask = 0;
   uint64_t draw_params_mask = 0;
   uint64_t vb_base_mask = 0;
   uint64_t vb_clamp_mask = 0;
   uint8_t push_range_count = 0;
   uint8_t dynbuf_range_count = 0;
   uint8_t indexed_range_count = 0;
   uint8_t draw_params_range = 0;
   uint8_t vb_base_range = 0;
   uint8_t vb_clamp_range = 0;
   uint16_t vb_base_size_B = 0;
   uint16_t vb_clamp_size_B = 0;
   int8_t range_to_dynbuf[HK_IOTO_PATCH_MAX_RANGES];
   memset(range_to_dynbuf, -1, sizeof(range_to_dynbuf));
   uint8_t range_to_indexed[HK_IOTO_PATCH_MAX_RANGES] = {0};

   for (unsigned i = 0; i < launch->count; ++i) {
      if (launch->source[i] == HK_IOTO_RANGE_SOURCE_PUSH) {
         has_push_source = true;
         if (!push_ranges_ok || launch->offset[i] < slice_origin ||
             launch->offset[i] - slice_origin > UINT16_MAX) {
            push_ranges_ok = false;
            continue;
         }
         push_mask |= BITFIELD64_BIT(i);
         fast->push_ranges[push_range_count++] =
            (struct hk_agx3_push_range_sync){
               .range = (uint8_t)i,
               .rel_offset = (uint16_t)(launch->offset[i] - slice_origin),
            };
      } else if (launch->source[i] == HK_IOTO_RANGE_SOURCE_BUFFER &&
                 launch->set[i] == HK_IOTO_LAUNCH_ROOT_SET) {
         has_dynbuf_source = true;
         const uint64_t span_B = (uint64_t)launch->size_halfs[i] * 2u;
         if (!launch->size_halfs[i] ||
             launch->descriptor_B[i] < dyn_buffers_lo ||
             launch->descriptor_B[i] + sizeof(struct hk_buffer_address) >
                dyn_buffers_hi ||
             (launch->offset[i] & 3u) != 0 ||
             launch->offset[i] > UINT64_MAX - span_B) {
            dynbuf_ranges_ok = false;
            continue;
         }
         dynbuf_mask |= BITFIELD64_BIT(i);
         range_to_dynbuf[i] = (int8_t)dynbuf_range_count;
         fast->dynbuf_ranges[dynbuf_range_count++] =
            (struct hk_agx3_dynbuf_range_sync){
               .offset = launch->offset[i],
               .descriptor_B = launch->descriptor_B[i],
               .size_halfs = launch->size_halfs[i],
               .range = (uint8_t)i,
            };
      } else if (launch->source[i] == HK_IOTO_RANGE_SOURCE_INDEXED) {
         indexed_mask |= BITFIELD64_BIT(i);
         range_to_indexed[i] = indexed_range_count;
         fast->indexed_ranges[indexed_range_count++] =
            (struct hk_agx3_indexed_range_sync){
               .span = &s->b.info.agx3_uniform_dma[launch->span[i]],
               .set = launch->set[i],
               .range = (uint8_t)i,
            };
      } else if (launch->source[i] == HK_IOTO_RANGE_SOURCE_DRAW_PARAMS) {
         if (has_draw_params_source) {
            draw_params_ranges_ok = false;
            continue;
         }
         has_draw_params_source = true;
         draw_params_mask = BITFIELD64_BIT(i);
         draw_params_range = (uint8_t)i;
      } else if (launch->source[i] == HK_IOTO_RANGE_SOURCE_ATTRIB_BASE) {
         const uint32_t size_B = 2u * launch->size_halfs[i];
         if (has_vb_base_source || !size_B ||
             size_B > sizeof(gfx->descriptors.root.draw.attrib_base) ||
             launch->offset[i] != hk_root_descriptor_offset(draw.attrib_base)) {
            vb_base_ranges_ok = false;
            has_vb_base_source = true;
            continue;
         }
         has_vb_base_source = true;
         vb_base_mask = BITFIELD64_BIT(i);
         vb_base_range = (uint8_t)i;
         vb_base_size_B = (uint16_t)size_B;
      } else if (launch->source[i] == HK_IOTO_RANGE_SOURCE_ATTRIB_CLAMP) {
         const uint32_t size_B = 2u * launch->size_halfs[i];
         if (has_vb_clamp_source || !size_B ||
             size_B > sizeof(gfx->descriptors.root.draw.attrib_clamps) ||
             launch->offset[i] !=
                hk_root_descriptor_offset(draw.attrib_clamps)) {
            vb_clamp_ranges_ok = false;
            has_vb_clamp_source = true;
            continue;
         }
         has_vb_clamp_source = true;
         vb_clamp_mask = BITFIELD64_BIT(i);
         vb_clamp_range = (uint8_t)i;
         vb_clamp_size_B = (uint16_t)size_B;
      }
   }

   const bool want_push =
      has_push_source && push_ranges_ok && vs_general_allows_push;
   const bool want_dynbuf =
      has_dynbuf_source && dynbuf_ranges_ok && vs_general_allows_dynbuf;
   const bool want_indexed = indexed_mask != 0 && vs_general_allows_push;
   const bool want_draw_params = has_draw_params_source && draw_params_ranges_ok;
   const bool want_vb_base =
      has_vb_base_source && vb_base_ranges_ok && vs_general_allows_vb;
   const bool want_vb_clamp =
      has_vb_clamp_source && vb_clamp_ranges_ok && vs_general_allows_vb;
   bool can_push = want_push;
   bool can_dynbuf = want_dynbuf;
   bool can_indexed = want_indexed;
   bool can_draw_params = want_draw_params;
   bool can_vb_base = want_vb_base;
   bool can_vb_clamp = want_vb_clamp;
   if (!can_push && !can_dynbuf && !can_indexed && !can_draw_params &&
       !can_vb_base && !can_vb_clamp)
      return false;

   /* Static ranges remain at cached->loader_ranges[]. Require that no bypass
    * range shares a patch-plan cluster with any range outside its lockstep
    * group: push ranges move together inside the contiguous push slice,
    * dynamic-buffer ranges move together only when they reference the same
    * root dynamic_buffers[] descriptor, and indexed / draw_params /
    * attrib_base / attrib_clamps each move independently. */
   const uint64_t bypass_ind_mask =
      (want_push ? push_mask : 0) | (want_dynbuf ? dynbuf_mask : 0) |
      (want_indexed ? indexed_mask : 0) |
      (want_draw_params ? draw_params_mask : 0) |
      (want_vb_base ? vb_base_mask : 0) | (want_vb_clamp ? vb_clamp_mask : 0);
   if (l->shared_pair_count) {
      const struct hk_ioto_patch_shared_pair *pairs =
         hk_ioto_gfx_loader_shared_pairs(l);
      for (unsigned k = 0; k < l->shared_pair_count; ++k) {
         const unsigned child = pairs[k].child;
         const unsigned leader = pairs[k].leader;
         const uint64_t pair_bits =
            BITFIELD64_BIT(child) | BITFIELD64_BIT(leader);
         if (can_indexed && (indexed_mask & pair_bits))
            can_indexed = false;
         if (can_push) {
            const bool c_push = (push_mask & BITFIELD64_BIT(child)) != 0;
            const bool l_push = (push_mask & BITFIELD64_BIT(leader)) != 0;
            if (c_push != l_push ||
                (c_push &&
                 (launch->offset[child] < launch->offset[leader] ||
                  (launch->offset[child] - launch->offset[leader]) !=
                     pairs[k].delta)))
               can_push = false;
         }
         if (can_dynbuf) {
            const bool c_dyn = (dynbuf_mask & BITFIELD64_BIT(child)) != 0;
            const bool l_dyn = (dynbuf_mask & BITFIELD64_BIT(leader)) != 0;
            if (c_dyn != l_dyn ||
                (c_dyn &&
                 (launch->descriptor_B[child] != launch->descriptor_B[leader] ||
                  launch->offset[child] < launch->offset[leader] ||
                  (launch->offset[child] - launch->offset[leader]) !=
                     pairs[k].delta)))
               can_dynbuf = false;
         }
         if (can_draw_params && (draw_params_mask & pair_bits))
            can_draw_params = false;
         if (can_vb_base && (vb_base_mask & pair_bits))
            can_vb_base = false;
         if (can_vb_clamp && (vb_clamp_mask & pair_bits))
            can_vb_clamp = false;
      }
   }

   /* If the initial full-root loader clustered any bypassable range with
    * root or another bypass source (or AGX3D constrained a bypass range's
    * immediate width), promote to a cached loader where only the dynamic
    * bypass ranges are independent so static ranges remain shared. */
   if ((want_push && !can_push) || (want_dynbuf && !can_dynbuf) ||
       (want_indexed && !can_indexed) ||
       (want_draw_params && !can_draw_params) ||
       (want_vb_base && !can_vb_base) || (want_vb_clamp && !can_vb_clamp) ||
       (agx_chip_is_agx3d(dev->dev.chip) &&
        !hk_ioto_gfx_loader_agx3d_unconstrained(l, bypass_ind_mask))) {
      uint8_t launch_groups[HK_IOTO_PATCH_MAX_RANGES];
      const uint8_t *groups =
         hk_ioto_compute_launch_base_groups(launch, cached->loader_ranges,
                                            launch_groups)
            ? launch_groups
            : NULL;
      const struct hk_ioto_gfx_loader *ind =
         hk_ioto_gfx_loader_get_independent(cmd, s, linked,
                                            cached->loader_ranges,
                                            launch->count, bypass_ind_mask,
                                            groups);
      if (ind) {
         l = ind;
         launch->bypass_loader = ind;
         can_push = want_push;
         can_dynbuf = want_dynbuf;
         can_indexed = want_indexed;
         can_draw_params = want_draw_params;
         can_vb_base = want_vb_base;
         can_vb_clamp = want_vb_clamp;
      }
   }

   if (!can_push && !can_dynbuf && !can_indexed && !can_draw_params &&
       !can_vb_base && !can_vb_clamp)
      return false;

   if (!hk_ioto_gfx_loader_fits(l, cached->loader_ranges))
      return false;

   /* On AGX3D, try promoting 1-2 VB base pointers (8/16 B) and/or a small
    * contiguous push-constant slice (4..16 B) to inline LDIMMs inside the
    * mixed bypass loader, eliminating per-draw uploader.main allocations and
    * LDDEV reads while refusing any promotion that adds a 64 B Ioto cache
    * line over the memory-loaded bypass loader. */
   bool vb_base_inline_imm = false;
   bool push_mixed_inline_imm = false;
   const struct hk_ioto_gfx_loader *const mem_loader = l;
   if (agx_chip_is_agx3d(dev->dev.chip) && !s->b.info.has_preamble &&
       MAX2(linked->b.scratch_size, linked->b.agx3_spectpr_scratch_size) == 0 &&
       (can_vb_base || can_push)) {
      const bool try_vb =
         can_vb_base && (vb_base_size_B == 8u || vb_base_size_B == 16u);
      const bool try_push =
         can_push && push_range_count == 1 && launch->push_size_B >= 4u &&
         launch->push_size_B <= 16u && (launch->push_size_B & 3u) == 0 &&
         (launch->push_min_B & 3u) == 0 &&
         !hk_cmd_generated_push(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) &&
         !(gfx->shaders[MESA_SHADER_VERTEX] &&
           gfx->shaders[MESA_SHADER_VERTEX]->late_desc_lazy_twin);
      if (try_vb || try_push) {
         const uint32_t base_aligned =
            ALIGN_POT(mem_loader->length, HK_IOTO_PROGRAM_ALIGNMENT);
         uint8_t launch_groups[HK_IOTO_PATCH_MAX_RANGES];
         const uint8_t *groups =
            hk_ioto_compute_launch_base_groups(launch, cached->loader_ranges,
                                               launch_groups)
               ? launch_groups
               : NULL;
         const struct hk_ioto_gfx_loader *inl = NULL;
         if (try_vb && try_push) {
            const struct hk_ioto_gfx_loader *cand =
               hk_ioto_gfx_loader_get_inline_imm(
                  cmd, s, linked, cached->loader_ranges, launch->count,
                  bypass_ind_mask, vb_base_mask | push_mask, vb_base_mask,
                  groups);
            if (cand &&
                ALIGN_POT(cand->length, HK_IOTO_PROGRAM_ALIGNMENT) <=
                   base_aligned) {
               inl = cand;
               vb_base_inline_imm = true;
               push_mixed_inline_imm = true;
            }
         }
         if (!inl && try_vb) {
            const struct hk_ioto_gfx_loader *cand =
               hk_ioto_gfx_loader_get_inline_imm(
                  cmd, s, linked, cached->loader_ranges, launch->count,
                  bypass_ind_mask, vb_base_mask, vb_base_mask, groups);
            if (cand &&
                ALIGN_POT(cand->length, HK_IOTO_PROGRAM_ALIGNMENT) <=
                   base_aligned) {
               inl = cand;
               vb_base_inline_imm = true;
            }
         }
         if (!inl && try_push) {
            const struct hk_ioto_gfx_loader *cand =
               hk_ioto_gfx_loader_get_inline_imm(
                  cmd, s, linked, cached->loader_ranges, launch->count,
                  bypass_ind_mask, push_mask, 0, groups);
            if (cand &&
                ALIGN_POT(cand->length, HK_IOTO_PROGRAM_ALIGNMENT) <=
                   base_aligned) {
               inl = cand;
               push_mixed_inline_imm = true;
            }
         }
         if (inl)
            l = inl;
      }
   }

   const struct hk_ioto_patch_reloc *relocs = hk_ioto_gfx_loader_relocs(l);
   uint8_t push_reloc_count = 0;
   uint8_t push_inline_count = 0;
   uint8_t dynbuf_reloc_count = 0;
   uint8_t indexed_reloc_count = 0;
   uint8_t draw_params_reloc_count = 0;
   uint8_t vb_base_reloc_count = 0;
   uint8_t vb_clamp_reloc_count = 0;
   bool inline_extract_ok = true;
   for (unsigned r = 0; r < l->reloc_count; ++r) {
      const struct hk_ioto_patch_reloc *rel = &relocs[r];
      if (can_push && (push_mask & BITFIELD64_BIT(rel->range))) {
         if (push_mixed_inline_imm) {
            const uint32_t d0 = rel->delta / 4u;
            const bool lo_u32 =
               (rel->short_mask & (HK_IOTO_RELOC_AGX3D |
                                   HK_IOTO_RELOC_AGX3D_LO_16 |
                                   HK_IOTO_RELOC_AGX3D_LO_ZERO)) ==
               HK_IOTO_RELOC_AGX3D;
            if (!lo_u32 || (rel->delta & 3u) != 0 ||
                d0 >= AGX3_INLINE_IMM_MAX_PUSH_DWORDS ||
                rel->offset + sizeof(uint32_t) > l->length) {
               inline_extract_ok = false;
               continue;
            }
            fast->push_inline_offset[d0] = rel->offset;
            fast->push_inline_byte_off[d0] =
               (uint16_t)(launch->push_min_B + rel->delta);
            push_inline_count++;
            if (rel->dest[0] != UINT32_MAX) {
               const bool hi_u32 =
                  (rel->short_mask & (HK_IOTO_RELOC_AGX3D |
                                      HK_IOTO_RELOC_AGX3D_HI_16 |
                                      HK_IOTO_RELOC_AGX3D_HI_ZERO)) ==
                  HK_IOTO_RELOC_AGX3D;
               if (!hi_u32 || d0 + 1u >= AGX3_INLINE_IMM_MAX_PUSH_DWORDS ||
                   rel->dest[0] + sizeof(uint32_t) > l->length) {
                  inline_extract_ok = false;
                  continue;
               }
               fast->push_inline_offset[d0 + 1u] = (uint16_t)rel->dest[0];
               fast->push_inline_byte_off[d0 + 1u] =
                  (uint16_t)(launch->push_min_B + rel->delta + 4u);
               push_inline_count++;
            }
            continue;
         }
         const uint64_t rel_off =
            (launch->offset[rel->range] - slice_origin) + rel->delta;
         if (rel_off > UINT32_MAX) {
            can_push = false;
            continue;
         }
         fast->push_relocs[push_reloc_count++] =
            (struct hk_agx3_push_ioto_reloc){
               .dest = {rel->dest[0], rel->dest[1]},
               .delta = (uint32_t)rel_off,
               .offset = rel->offset,
               .short_mask = rel->short_mask,
            };
      } else if (can_dynbuf && (dynbuf_mask & BITFIELD64_BIT(rel->range))) {
         assert(range_to_dynbuf[rel->range] >= 0);
         fast->dynbuf_relocs[dynbuf_reloc_count++] =
            (struct hk_agx3_dynbuf_ioto_reloc){
               .dest = {rel->dest[0], rel->dest[1]},
               .delta = rel->delta,
               .offset = rel->offset,
               .dynbuf_idx = (uint8_t)range_to_dynbuf[rel->range],
               .short_mask = rel->short_mask,
            };
      } else if (can_indexed && (indexed_mask & BITFIELD64_BIT(rel->range))) {
         fast->indexed_relocs[indexed_reloc_count++] =
            (struct hk_agx3_dynbuf_ioto_reloc){
               .dest = {rel->dest[0], rel->dest[1]},
               .delta = rel->delta,
               .offset = rel->offset,
               .dynbuf_idx = range_to_indexed[rel->range],
               .short_mask = rel->short_mask,
            };
      } else if (can_draw_params &&
                 (draw_params_mask & BITFIELD64_BIT(rel->range))) {
         fast->draw_params_relocs[draw_params_reloc_count++] =
            (struct hk_agx3_push_ioto_reloc){
               .dest = {rel->dest[0], rel->dest[1]},
               .delta = rel->delta,
               .offset = rel->offset,
               .short_mask = rel->short_mask,
            };
      } else if (can_vb_base && (vb_base_mask & BITFIELD64_BIT(rel->range))) {
         if (vb_base_reloc_count >= ARRAY_SIZE(fast->vb_base_relocs)) {
            can_vb_base = false;
            continue;
         }
         fast->vb_base_relocs[vb_base_reloc_count++] =
            (struct hk_agx3_push_ioto_reloc){
               .dest = {rel->dest[0], rel->dest[1]},
               .delta = rel->delta,
               .offset = rel->offset,
               .short_mask = rel->short_mask,
            };
      } else if (can_vb_clamp && (vb_clamp_mask & BITFIELD64_BIT(rel->range))) {
         if (vb_clamp_reloc_count >= ARRAY_SIZE(fast->vb_clamp_relocs)) {
            can_vb_clamp = false;
            continue;
         }
         fast->vb_clamp_relocs[vb_clamp_reloc_count++] =
            (struct hk_agx3_push_ioto_reloc){
               .dest = {rel->dest[0], rel->dest[1]},
               .delta = rel->delta,
               .offset = rel->offset,
               .short_mask = rel->short_mask,
            };
      }
   }
   if ((push_mixed_inline_imm &&
        (!inline_extract_ok ||
         push_inline_count != launch->push_size_B / 4u)) ||
       (vb_base_inline_imm &&
        vb_base_reloc_count != vb_base_size_B / sizeof(uint64_t)))
      return false;
   if (can_push && !push_reloc_count && !push_mixed_inline_imm)
      can_push = false;
   if (can_dynbuf && !dynbuf_reloc_count)
      can_dynbuf = false;
   if (can_indexed && !indexed_reloc_count)
      can_indexed = false;
   if (can_draw_params && !draw_params_reloc_count)
      can_draw_params = false;
   if (can_vb_base && !vb_base_reloc_count)
      can_vb_base = false;
   if (can_vb_clamp && !vb_clamp_reloc_count)
      can_vb_clamp = false;

   if (!can_push && !can_dynbuf && !can_indexed && !can_draw_params &&
       !can_vb_base && !can_vb_clamp)
      return false;

   /* Bake all static relocations once into the template bytes. */
   memcpy(fast->ioto_bytes, hk_ioto_gfx_loader_bytes(l), l->length);
   if (l->inline_imm_mask) {
      const uint64_t non_inline_mask =
         BITFIELD64_MASK(l->range_count) & ~l->inline_imm_mask;
      hk_ioto_gfx_loader_apply_delta(l, cached->loader_ranges, non_inline_mask,
                                     fast->ioto_bytes);
   } else {
      hk_ioto_gfx_loader_apply(l, cached->loader_ranges, fast->ioto_bytes);
   }

   fast->loader = l;
   fast->arm_loader = arm_loader;
   fast->loader_range_count = l->range_count;
   fast->linked_vs = linked;
   fast->ioto_length = l->length;
   fast->loader_has_inline_imm = l->inline_imm_mask != 0;
   fast->vb_base_inline_imm = vb_base_inline_imm;
   fast->push_mixed_inline_imm = push_mixed_inline_imm;
   fast->vs_has_general_root = launch->has_general_root;
   fast->vs_root_reads = s->info.agx3_root_reads;
   fast->vs_dynbuf_reads = s->info.agx3_dynbuf_reads;
   fast->vs_push_read_dwords = s->info.agx3_push_read_dwords;
   if (can_push) {
      fast->push_min_B = launch->push_min_B;
      fast->push_size_B = launch->push_size_B;
      fast->push_reloc_count = push_reloc_count;
      fast->push_range_count = push_range_count;
      if (push_mixed_inline_imm)
         fast->push_inline_count = push_inline_count;
   }
   if (can_dynbuf) {
      fast->dynbuf_reloc_count = dynbuf_reloc_count;
      fast->dynbuf_range_count = dynbuf_range_count;
   }
   if (can_indexed) {
      fast->indexed_reloc_count = indexed_reloc_count;
      fast->indexed_range_count = indexed_range_count;
   }
   if (can_draw_params) {
      fast->draw_params_reloc_count = draw_params_reloc_count;
      fast->draw_params_range = draw_params_range;
      fast->draw_params_ready = true;
   }
   if (can_vb_base) {
      fast->vb_base_reloc_count = vb_base_reloc_count;
      fast->vb_base_range = vb_base_range;
      fast->vb_base_size_B = vb_base_size_B;
   }
   if (can_vb_clamp) {
      fast->vb_clamp_reloc_count = vb_clamp_reloc_count;
      fast->vb_clamp_range = vb_clamp_range;
      fast->vb_clamp_size_B = vb_clamp_size_B;
   }
   if (fast->loader_has_inline_imm &&
       !hk_agx3_fast_bake_mixed_inline(&gfx->descriptors, fast))
      return false;
   fast->vb_has_base_source = has_vb_base_source;
   fast->vb_has_clamp_source = has_vb_clamp_source;
   fast->push_bypass_ready =
      vs_general_allows_push && (has_push_source ? can_push : true) &&
      (indexed_mask ? can_indexed : true);
   fast->dynbuf_bypass_ready =
      vs_general_allows_dynbuf && (has_dynbuf_source ? can_dynbuf : true);
   fast->vb_base_bypass_ready =
      vs_general_allows_vb && (has_vb_base_source ? can_vb_base : true);
   fast->vb_clamp_bypass_ready =
      vs_general_allows_vb && (has_vb_clamp_source ? can_vb_clamp : true);
   fast->vs_sync_template =
      ((unsigned)fast->vb_has_base_source +
       (unsigned)fast->vb_has_clamp_source +
       (unsigned)(fast->push_reloc_count != 0 || fast->push_mixed_inline_imm) +
       (unsigned)(fast->dynbuf_reloc_count != 0) +
       (unsigned)(fast->indexed_reloc_count != 0) +
       (unsigned)(fast->draw_params_reloc_count != 0)) > 1u;
   fast->is_agx3d = agx_chip_is_agx3d(dev->dev.chip);
   fast->cached_cmd_mem = hk_g17p_cached_cmd_memory(&dev->dev);
   return true;
}

void
hk_agx3_fast_sync_vs_template(struct hk_cmd_buffer *cmd,
                              struct hk_agx3_direct_draw_fast *fast)
{
   struct hk_graphics_ioto_cache_entry *cached = &cmd->state.gfx.g17p_ioto[0];
   if (fast->push_inline_imm) {
      if (cached->inline_push_loader != fast->inline_push_loader) {
         fast->push_bypass_ready = false;
         fast->draw_params_ready = false;
         return;
      }
      for (unsigned i = 0; i < fast->push_inline_count; ++i) {
         const uint32_t imm = cached->inline_push_values[i];
         fast->inline_push_values[i] = imm;
         if (fast->draw_params_inline_imm)
            hk_ioto_patch_inline_u32(fast->ioto_bytes, fast->is_agx3d,
                                     fast->push_inline_offset[i],
                                     fast->push_inline_dest[i], imm);
      }
      return;
   }

   const struct hk_ioto_gfx_loader *l = fast->loader;
   /* A changed buffer bound can move a split without changing the range
    * count. Never bake the new addresses into the old layout. */
   const struct hk_ioto_gfx_loader *current = cached->loader;
   if (!l || cached->loader_linked != fast->linked_vs || !current ||
       (current != l &&
        !hk_ioto_gfx_loader_matches_ex(
           l, current->s, &current->imageblock, cached->loader_ranges,
           current->range_count, current->has_constant_program,
           current->threadgroup_memory_size_B, l->inline_imm_mask,
           l->inline_imm_va_mask))) {
      fast->push_bypass_ready = false;
      fast->dynbuf_bypass_ready = false;
      fast->vb_base_bypass_ready = false;
      fast->vb_clamp_bypass_ready = false;
      fast->draw_params_ready = false;
      fast->arm_loader = cached->loader;
      return;
   }

   if (fast->loader_has_inline_imm) {
      const uint64_t non_inline_mask =
         BITFIELD64_MASK(l->range_count) & ~l->inline_imm_mask;
      if (!hk_ioto_gfx_loader_fits_delta(l, cached->loader_ranges,
                                         non_inline_mask)) {
         fast->push_bypass_ready = false;
         fast->dynbuf_bypass_ready = false;
         fast->vb_base_bypass_ready = false;
         fast->vb_clamp_bypass_ready = false;
         fast->draw_params_ready = false;
         fast->arm_loader = cached->loader;
         return;
      }
      memcpy(fast->ioto_bytes, hk_ioto_gfx_loader_bytes(l), fast->ioto_length);
      hk_ioto_gfx_loader_apply_delta(l, cached->loader_ranges, non_inline_mask,
                                     fast->ioto_bytes);
      if (!hk_agx3_fast_bake_mixed_inline(&cmd->state.gfx.descriptors, fast)) {
         fast->push_bypass_ready = false;
         fast->dynbuf_bypass_ready = false;
         fast->vb_base_bypass_ready = false;
         fast->vb_clamp_bypass_ready = false;
         fast->draw_params_ready = false;
      }
      fast->arm_loader = cached->loader;
      return;
   }

   if (!hk_ioto_gfx_loader_fits(l, cached->loader_ranges)) {
      fast->push_bypass_ready = false;
      fast->dynbuf_bypass_ready = false;
      fast->vb_base_bypass_ready = false;
      fast->vb_clamp_bypass_ready = false;
      fast->draw_params_ready = false;
      fast->arm_loader = cached->loader;
      return;
   }

   memcpy(fast->ioto_bytes, hk_ioto_gfx_loader_bytes(l), fast->ioto_length);
   hk_ioto_gfx_loader_apply(l, cached->loader_ranges, fast->ioto_bytes);
   fast->arm_loader = cached->loader;
}

bool
hk_agx3_fs_root_slice_upload_slow(struct hk_cmd_buffer *cmd,
                                  const struct hk_root_spans *spans,
                                  unsigned header_B)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_root_descriptor_table *table = &gfx->descriptors.root;
   const uint8_t *root = (const uint8_t *)table;
   const unsigned start0 = spans->start_B[0], start1 = spans->start_B[1];
   const unsigned size0 = spans->end_B[0] - start0;
   const unsigned size1 = spans->end_B[1] - start1;
   const unsigned sets_B = header_B ? header_B - sizeof(uint64_t) : 0;
   uint8_t *bytes = gfx->fs_root_slice.bytes;
   assert(sets_B + size0 + size1 <= sizeof(gfx->fs_root_slice.bytes));

   const unsigned start_B = size0 ? start0 : start1;
   const unsigned end_B = MAX2(spans->end_B[0], spans->end_B[1]);
   const unsigned payload_B = align(header_B, 16);
   const struct agx_ptr up =
      hk_pool_alloc(cmd, payload_B + end_B - start_B, header_B ? 16 : 4);
   if (unlikely(!up.cpu))
      return false;

   uint8_t *cpu = (uint8_t *)up.cpu + payload_B;
   const uint64_t copy_root = up.gpu + payload_B - start_B;
   if (header_B) {
      memcpy(up.cpu, &copy_root, sizeof(copy_root));
      memcpy((uint8_t *)up.cpu + sizeof(copy_root), table->sets, sets_B);
   }
   if (size0)
      memcpy(cpu, root + start0, size0);
   if (size1)
      memcpy(cpu + (start1 - start_B), root + start1, size1);

   if (sets_B)
      memcpy(bytes, table->sets, sets_B);
   if (size0)
      memcpy(bytes + sets_B, root + start0, size0);
   if (size1)
      memcpy(bytes + sets_B + size0, root + start1, size1);
   gfx->fs_root_slice.cpu = cpu;
   gfx->fs_root_slice.root = copy_root;
   gfx->fs_root_slice.header = header_B ? up.gpu : 0;
   gfx->fs_root_slice.spans = *spans;
   gfx->fs_root_slice.header_B = (uint8_t)header_B;
   return true;
}

bool
hk_agx3_fs_bypass_ioto_prepare(struct hk_cmd_buffer *cmd,
                               struct hk_shader *s,
                               struct hk_linked_shader *linked,
                               const struct hk_shader *hw_vs,
                               struct hk_agx3_direct_draw_fast *fast)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_graphics_ioto_cache_entry *cached = &gfx->g17p_ioto[1];

   fast->fs_template_ready = false;
   fast->fs_sync_template = false;
   fast->fs_loader = NULL;
   fast->fs_arm_loader = NULL;
   fast->fs_loader_range_count = 0;
   fast->fs_ioto_length = 0;
   fast->fs_dynbuf_reloc_count = 0;
   fast->fs_dynbuf_range_count = 0;
   fast->fs_push_reloc_count = 0;
   fast->fs_push_range_count = 0;
   fast->fs_header_reloc_count = 0;
   fast->fs_header_range = 0;
   fast->fs_header_root_offset = 0;
   fast->fs_has_header_range = false;
   fast->fs_root_header_B = 0;
   fast->fs_root_copy = (struct hk_root_spans){0};
   fast->fs_buf_set_mask = 0;
   fast->fs_buf_static_check_mask = 0;
   fast->fs_buf_root_static_check = false;

   if (!s || !linked)
      return false;
   if (linked->g17p_layout)
      s = linked->g17p_layout;
   s = hk_linked_shader_source(s, linked);
   if (!agx_chip_agx3_path(dev->dev.chip) ||
       s->info.stage != MESA_SHADER_FRAGMENT ||
       s->info.agx3_gen1_fragment_rq ||
       s->info.agx3_combined_sampler_valid || !gfx->root)
      return false;

   const unsigned slot = hk_ioto_launch_find_slot(gfx, 1, linked, hw_vs);
   struct hk_ioto_launch *launch = &gfx->g17p_launch[1][slot];
   const uint8_t flags = hk_ioto_launch_flags(cmd, s);
   if (!hk_ioto_launch_matches(dev, cmd, 1, slot, s, linked, flags, hw_vs) ||
       !launch->root_bypass_ok || !launch->loader || launch->recheck_ranges ||
       hk_ioto_launch_inlines_push(cmd, launch))
      return false;

   if ((launch->buf_static_check_mask &
        (desc->uab_sets_mask | desc->push_active | desc->buffer_active)) ||
       (launch->buf_root_static_check && desc->uab_sets_mask) ||
       (launch->buf_set_mask &
        (desc->uab_sets_mask | desc->push_active | desc->buffer_active)))
      return false;

   const struct hk_ioto_gfx_loader *const arm_loader = cached->loader;
   const struct hk_ioto_gfx_loader *l = arm_loader;
   if (!l || (l != launch->loader && l != launch->bypass_loader) ||
       !l->length || l->length > sizeof(fast->fs_ioto_bytes) ||
       launch->count != l->range_count ||
       launch->count > HK_IOTO_PATCH_MAX_RANGES ||
       cached->loader_linked != linked || !cached->loader_program)
      return false;

   const unsigned dyn_buffers_lo = hk_root_descriptor_offset(dynamic_buffers);
   const unsigned dyn_buffers_hi =
      dyn_buffers_lo + sizeof(desc->root.dynamic_buffers);
   const bool has_header_slice =
      launch->fs_root_header_B != 0 &&
      !hk_root_spans_empty(&launch->fs_root_copy);

   uint64_t dynbuf_mask = 0;
   uint64_t push_mask = 0;
   uint64_t header_mask = 0;
   uint8_t dynbuf_range_count = 0;
   uint8_t push_range_count = 0;
   uint8_t header_range = 0;
   uint16_t header_root_offset = 0;
   bool has_header_range = false;
   int8_t range_to_dynbuf[HK_IOTO_PATCH_MAX_RANGES];
   memset(range_to_dynbuf, -1, sizeof(range_to_dynbuf));

   for (unsigned i = 0; i < launch->count; ++i) {
      const uint8_t src = launch->source[i];
      if (src == HK_IOTO_RANGE_SOURCE_BUFFER &&
          launch->set[i] == HK_IOTO_LAUNCH_ROOT_SET) {
         const uint64_t span_B = (uint64_t)launch->size_halfs[i] * 2u;
         if (!launch->size_halfs[i] ||
             launch->descriptor_B[i] < dyn_buffers_lo ||
             launch->descriptor_B[i] + sizeof(struct hk_buffer_address) >
                dyn_buffers_hi ||
             (launch->offset[i] & 3u) != 0 ||
             launch->offset[i] > UINT64_MAX - span_B)
            return false;
         dynbuf_mask |= BITFIELD64_BIT(i);
         range_to_dynbuf[i] = (int8_t)dynbuf_range_count;
         fast->fs_dynbuf_ranges[dynbuf_range_count++] =
            (struct hk_agx3_dynbuf_range_sync){
               .offset = launch->offset[i],
               .descriptor_B = launch->descriptor_B[i],
               .size_halfs = launch->size_halfs[i],
               .range = (uint8_t)i,
            };
      } else if (src == HK_IOTO_RANGE_SOURCE_PUSH) {
         if (launch->offset[i] > UINT16_MAX)
            return false;
         push_mask |= BITFIELD64_BIT(i);
         fast->fs_push_ranges[push_range_count++] =
            (struct hk_agx3_push_range_sync){
               .range = (uint8_t)i,
               .rel_offset = (uint16_t)launch->offset[i],
            };
      } else if (src == HK_IOTO_RANGE_SOURCE_ROOT && has_header_slice) {
         if (has_header_range || launch->offset[i] > UINT16_MAX)
            return false;
         has_header_range = true;
         header_mask = BITFIELD64_BIT(i);
         header_range = (uint8_t)i;
         header_root_offset = (uint16_t)launch->offset[i];
      } else if (src == HK_IOTO_RANGE_SOURCE_CONSTANT ||
                 src == HK_IOTO_RANGE_SOURCE_ROOT ||
                 src == HK_IOTO_RANGE_SOURCE_SET ||
                 src == HK_IOTO_RANGE_SOURCE_BUFFER ||
                 src == HK_IOTO_RANGE_SOURCE_BLEND_CONST ||
                 src == HK_IOTO_RANGE_SOURCE_ATTRIB_BASE ||
                 src == HK_IOTO_RANGE_SOURCE_ATTRIB_CLAMP) {
         continue;
      } else {
         return false;
      }
   }

   const uint64_t fs_ind_mask = dynbuf_mask | push_mask | header_mask;
   if (!fs_ind_mask)
      return false;

   bool need_promote =
      agx_chip_is_agx3d(dev->dev.chip) &&
      !hk_ioto_gfx_loader_agx3d_unconstrained(l, fs_ind_mask);
   if (!need_promote && l->shared_pair_count) {
      const struct hk_ioto_patch_shared_pair *pairs =
         hk_ioto_gfx_loader_shared_pairs(l);
      for (unsigned k = 0; k < l->shared_pair_count; ++k) {
         const unsigned child = pairs[k].child;
         const unsigned leader = pairs[k].leader;
         const uint64_t pair_bits =
            BITFIELD64_BIT(child) | BITFIELD64_BIT(leader);
         if (header_mask & pair_bits) {
            need_promote = true;
            break;
         }
         if (push_mask & pair_bits) {
            const bool c_push = (push_mask & BITFIELD64_BIT(child)) != 0;
            const bool l_push = (push_mask & BITFIELD64_BIT(leader)) != 0;
            if (c_push != l_push ||
                launch->offset[child] < launch->offset[leader] ||
                (launch->offset[child] - launch->offset[leader]) !=
                   pairs[k].delta) {
               need_promote = true;
               break;
            }
         }
         if (dynbuf_mask & pair_bits) {
            const bool c_dyn = (dynbuf_mask & BITFIELD64_BIT(child)) != 0;
            const bool l_dyn = (dynbuf_mask & BITFIELD64_BIT(leader)) != 0;
            if (c_dyn != l_dyn ||
                launch->descriptor_B[child] != launch->descriptor_B[leader] ||
                launch->offset[child] < launch->offset[leader] ||
                (launch->offset[child] - launch->offset[leader]) !=
                   pairs[k].delta) {
               need_promote = true;
               break;
            }
         }
      }
   }

   if (need_promote) {
      uint8_t launch_groups[HK_IOTO_PATCH_MAX_RANGES];
      const uint8_t *groups =
         hk_ioto_compute_launch_base_groups(launch, cached->loader_ranges,
                                            launch_groups)
            ? launch_groups
            : NULL;
      const struct hk_ioto_gfx_loader *ind =
         hk_ioto_gfx_loader_get_independent(cmd, s, linked,
                                            cached->loader_ranges,
                                            launch->count, fs_ind_mask, groups);
      if (!ind || !ind->length || ind->length > sizeof(fast->fs_ioto_bytes))
         return false;
      l = ind;
      launch->bypass_loader = ind;
   }

   if (!hk_ioto_gfx_loader_fits(l, cached->loader_ranges))
      return false;

   const struct hk_ioto_patch_reloc *relocs = hk_ioto_gfx_loader_relocs(l);
   uint8_t dynbuf_reloc_count = 0;
   uint8_t push_reloc_count = 0;
   uint8_t header_reloc_count = 0;
   for (unsigned r = 0; r < l->reloc_count; ++r) {
      const struct hk_ioto_patch_reloc *rel = &relocs[r];
      if (dynbuf_mask & BITFIELD64_BIT(rel->range)) {
         assert(range_to_dynbuf[rel->range] >= 0);
         fast->fs_dynbuf_relocs[dynbuf_reloc_count++] =
            (struct hk_agx3_dynbuf_ioto_reloc){
               .dest = {rel->dest[0], rel->dest[1]},
               .delta = rel->delta,
               .offset = rel->offset,
               .dynbuf_idx = (uint8_t)range_to_dynbuf[rel->range],
               .short_mask = rel->short_mask,
            };
      } else if (push_mask & BITFIELD64_BIT(rel->range)) {
         const uint64_t rel_off = launch->offset[rel->range] + rel->delta;
         if (rel_off > UINT32_MAX)
            return false;
         fast->fs_push_relocs[push_reloc_count++] =
            (struct hk_agx3_push_ioto_reloc){
               .dest = {rel->dest[0], rel->dest[1]},
               .delta = (uint32_t)rel_off,
               .offset = rel->offset,
               .short_mask = rel->short_mask,
            };
      } else if (header_mask & BITFIELD64_BIT(rel->range)) {
         if (header_reloc_count >= ARRAY_SIZE(fast->fs_header_relocs))
            return false;
         fast->fs_header_relocs[header_reloc_count++] =
            (struct hk_agx3_push_ioto_reloc){
               .dest = {rel->dest[0], rel->dest[1]},
               .delta = rel->delta,
               .offset = rel->offset,
               .short_mask = rel->short_mask,
            };
      }
   }

   if ((dynbuf_mask && !dynbuf_reloc_count) ||
       (push_mask && !push_reloc_count) ||
       (header_mask && !header_reloc_count))
      return false;

   memcpy(fast->fs_ioto_bytes, hk_ioto_gfx_loader_bytes(l), l->length);
   hk_ioto_gfx_loader_apply(l, cached->loader_ranges, fast->fs_ioto_bytes);

   fast->fs_loader = l;
   fast->fs_arm_loader = arm_loader;
   fast->fs_loader_range_count = l->range_count;
   fast->fs_ioto_length = l->length;
   fast->fs_root_copy = launch->fs_root_copy;
   fast->fs_root_header_B = launch->fs_root_header_B;
   fast->fs_buf_set_mask = launch->buf_set_mask;
   fast->fs_buf_static_check_mask = launch->buf_static_check_mask;
   fast->fs_buf_root_static_check = launch->buf_root_static_check;
   fast->fs_dynbuf_reloc_count = dynbuf_reloc_count;
   fast->fs_dynbuf_range_count = dynbuf_range_count;
   fast->fs_push_reloc_count = push_reloc_count;
   fast->fs_push_range_count = push_range_count;
   fast->fs_header_reloc_count = header_reloc_count;
   fast->fs_header_range = header_range;
   fast->fs_header_root_offset = header_root_offset;
   fast->fs_has_header_range = has_header_range;
   fast->fs_sync_template =
      ((unsigned)(dynbuf_reloc_count != 0) +
       (unsigned)(push_reloc_count != 0) +
       (unsigned)(header_reloc_count != 0)) > 1u;
   fast->is_agx3d = agx_chip_is_agx3d(dev->dev.chip);
   fast->cached_cmd_mem = hk_g17p_cached_cmd_memory(&dev->dev);
   fast->fs_template_ready = true;
   return true;
}

void
hk_agx3_fast_sync_fs_template(struct hk_cmd_buffer *cmd,
                              struct hk_agx3_direct_draw_fast *fast)
{
   const struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   struct hk_graphics_ioto_cache_entry *cached = &cmd->state.gfx.g17p_ioto[1];
   const struct hk_ioto_gfx_loader *l = fast->fs_loader;
   const struct hk_ioto_gfx_loader *current = cached->loader;

   if (!fast->fs_template_ready || !l ||
       cached->loader_linked != fast->linked_fs || !current ||
       (fast->fs_buf_static_check_mask &
        (desc->uab_sets_mask | desc->push_active | desc->buffer_active)) ||
       (fast->fs_buf_root_static_check && desc->uab_sets_mask) ||
       (fast->fs_buf_set_mask &
        (desc->uab_sets_mask | desc->push_active | desc->buffer_active)) ||
       (current != l &&
        !hk_ioto_gfx_loader_matches(l, current->s, &current->imageblock,
                                    cached->loader_ranges, current->range_count,
                                    current->has_constant_program,
                                    current->threadgroup_memory_size_B)) ||
       !hk_ioto_gfx_loader_fits(l, cached->loader_ranges)) {
      fast->fs_template_ready = false;
      fast->fs_arm_loader = cached->loader;
      return;
   }

   memcpy(fast->fs_ioto_bytes, hk_ioto_gfx_loader_bytes(l),
          fast->fs_ioto_length);
   hk_ioto_gfx_loader_apply(l, cached->loader_ranges, fast->fs_ioto_bytes);
   fast->fs_arm_loader = cached->loader;
}

static bool
hk_agx3_indirect_loader_fits(const struct hk_ioto_gfx_loader *l,
                             const struct hk_ioto_launch *launch,
                             const struct agx3_ioto_uniform_range *first,
                             const struct agx3_ioto_uniform_range *last)
{
   if (!l || l->length == 0 || l->length > AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE)
      return false;

   if (!hk_ioto_gfx_loader_fits(l, first) ||
       !hk_ioto_gfx_loader_fits(l, last))
      return false;

   const struct hk_ioto_patch_reloc *relocs = hk_ioto_gfx_loader_relocs(l);
   unsigned varying = 0;
   for (unsigned r = 0; r < l->reloc_count; ++r) {
      const struct hk_ioto_patch_reloc *rel = &relocs[r];
      const uint8_t src = launch->source[rel->range];
      if (src != HK_IOTO_RANGE_SOURCE_DRAW_PARAMS &&
          src != HK_IOTO_RANGE_SOURCE_DRAW_ID)
         continue;

      if ((rel->offset & 1u) != 0)
         return false;

      const uint64_t base_first = first[rel->range].address + rel->delta;
      const uint64_t base_last = last[rel->range].address + rel->delta;
      if (base_last < base_first)
         return false;

      /* A 2-byte low LDIMM requires every intermediate draw's low 32 bits to
       * remain < 128; forbid crossing a 4 GiB wrap boundary. */
      if ((rel->short_mask & 1u) && (base_first >> 32) != (base_last >> 32))
         return false;

      if (++varying > LIBAGX_INDIRECT_VDM_MAX_RELOCS)
         return false;
   }

   return true;
}

static bool hk_agx3d_indirect_ioto_prepare(
   struct hk_cmd_buffer *cmd, struct hk_shader *s,
   struct hk_linked_shader *linked, uint64_t in_va, uint32_t stride_B,
   uint32_t param_offset_B, uint64_t draw_ids_va, uint32_t max_draw_count,
   uint64_t *ioto_template_gpu, uint32_t *ioto_copy_dwords,
   uint32_t *ioto_stride_B, struct libagx_indirect_ioto_reloc *relocs,
   uint32_t *reloc_count);

bool
hk_agx3_indirect_ioto_prepare(
   struct hk_cmd_buffer *cmd, struct hk_shader *s,
   struct hk_linked_shader *linked, uint64_t in_va, uint32_t stride_B,
   uint32_t param_offset_B, uint64_t draw_ids_va, uint32_t max_draw_count,
   uint64_t *ioto_template_gpu, uint32_t *ioto_copy_dwords,
   uint32_t *ioto_stride_B, struct libagx_indirect_ioto_reloc *relocs,
   uint32_t *reloc_count)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (agx_chip_is_agx3d(dev->dev.chip)) {
      return hk_agx3d_indirect_ioto_prepare(
         cmd, s, linked, in_va, stride_B, param_offset_B, draw_ids_va,
         max_draw_count, ioto_template_gpu, ioto_copy_dwords, ioto_stride_B,
         relocs, reloc_count);
   }
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_graphics_ioto_cache_entry *cached = &gfx->g17p_ioto[0];
   const unsigned slot = hk_ioto_launch_find_slot(gfx, 0, linked, NULL);
   const struct hk_ioto_launch *launch = &gfx->g17p_launch[0][slot];

   if (!max_draw_count || s->info.stage != MESA_SHADER_VERTEX ||
       s->info.agx3_gen1_fragment_rq ||
       !hk_ioto_launch_slot_valid(gfx, 0, slot) || launch->s != s ||
       launch->linked != linked || !launch->loader ||
       cached->loader != launch->loader || cached->loader_linked != linked ||
       !cached->loader_program ||
       launch->flags != hk_ioto_launch_flags(cmd, s))
      return false;

   const unsigned count = launch->count;
   struct agx3_ioto_uniform_range first[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   struct agx3_ioto_uniform_range last[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   memcpy(first, cached->loader_ranges, count * sizeof(first[0]));
   memcpy(last, cached->loader_ranges, count * sizeof(last[0]));

   const uint64_t last_idx = max_draw_count - 1;
   for (unsigned i = 0; i < count; ++i) {
      if (launch->source[i] == HK_IOTO_RANGE_SOURCE_DRAW_PARAMS) {
         first[i].address = in_va + param_offset_B;
         last[i].address = in_va + last_idx * stride_B + param_offset_B;
      } else if (launch->source[i] == HK_IOTO_RANGE_SOURCE_DRAW_ID) {
         if (!draw_ids_va)
            return false;
         first[i].address = draw_ids_va;
         last[i].address = draw_ids_va + last_idx * sizeof(uint32_t);
      }
   }

   const struct hk_ioto_gfx_loader *l = launch->loader;
   if (!hk_agx3_indirect_loader_fits(l, launch, first, last)) {
      const struct agx_tilebuffer_layout *tib = &gfx->render.tilebuffer;
      const struct agx_ioto_g17p_imageblock imageblock = {
         .sample_size_B =
            s->info.stage == MESA_SHADER_FRAGMENT
               ? hk_agx3_fs_speclm_sample_size_B(hk_cmd_buffer_device(cmd), tib)
               : tib->sample_size_B,
         .nr_samples = tib->nr_samples,
         .tile_size_px = tib->tile_size,
      };

      const bool has_constant_program =
         s->b.info.has_preamble && gfx->g17p_hoisted_preamble_va == 0;

      l = NULL;
      unsigned shapes = 0;
      for (struct hk_ioto_gfx_loader *it =
              p_atomic_read(&linked->g17p_gfx_loaders);
           it; it = it->next) {
         if (!hk_ioto_gfx_loader_matches(it, s, &imageblock, first, count,
                                         has_constant_program, 0))
            continue;
         if (hk_agx3_indirect_loader_fits(it, launch, first, last)) {
            l = it;
            break;
         }
         ++shapes;
      }

      if (!l) {
         struct hk_agx3_g17p_graphics_program_desc desc;
         if (!hk_g17p_graphics_program_desc_init(cmd, s, linked, first, count,
                                                 &desc))
            return false;

         uint8_t launch_groups[HK_IOTO_PATCH_MAX_RANGES];
         const uint8_t *groups =
            hk_ioto_compute_launch_base_groups(launch, first, launch_groups)
               ? launch_groups
               : NULL;
         uint64_t ind_mask = 0;
         bool force_long_ldimm = false;
         if (groups) {
            if (shapes > HK_IOTO_GFX_LOADER_MAX_SHAPES) {
               ind_mask = ~UINT64_C(0);
               groups = NULL;
               force_long_ldimm = shapes > HK_IOTO_GFX_LOADER_MAX_SHAPES + 1;
            } else {
               force_long_ldimm = shapes == HK_IOTO_GFX_LOADER_MAX_SHAPES;
            }
         } else if (shapes >= HK_IOTO_GFX_LOADER_MAX_SHAPES) {
            ind_mask = ~UINT64_C(0);
            force_long_ldimm = shapes > HK_IOTO_GFX_LOADER_MAX_SHAPES;
         }
         for (unsigned i = 0; i < count && !force_long_ldimm; ++i) {
            if ((last[i].address >> 39) != 0)
               force_long_ldimm = true;
         }
         if (ind_mask != ~UINT64_C(0)) {
            for (unsigned i = 0; i < count; ++i) {
               if (launch->source[i] == HK_IOTO_RANGE_SOURCE_DRAW_PARAMS ||
                   launch->source[i] == HK_IOTO_RANGE_SOURCE_DRAW_ID ||
                   launch->source[i] == HK_IOTO_RANGE_SOURCE_INDEXED)
                  ind_mask |= BITFIELD64_BIT(i);
            }
            if (!ind_mask)
               ind_mask = ~UINT64_C(0);
         }
         struct hk_ioto_gfx_loader *created = hk_ioto_gfx_loader_create(
            dev, s, &desc, ind_mask, groups, force_long_ldimm);
         if (!created)
            return false;

         while (true) {
            struct hk_ioto_gfx_loader *head =
               p_atomic_read(&linked->g17p_gfx_loaders);
            created->next = head;
            if (p_atomic_cmpxchg_ptr(&linked->g17p_gfx_loaders, head,
                                     created) == head)
               break;
         }

         if (!hk_agx3_indirect_loader_fits(created, launch, first, last))
            return false;
         l = created;
      }
   }

   static_assert((AGX_IOTO_PROGRAM_ALIGNMENT % 16) == 0,
                 "Ioto program stride must remain 16-byte aligned");
   const uint32_t copy_B = ALIGN_POT(l->length, 16);
   struct agx_ptr tmpl = hk_pool_alloc(cmd, copy_B, 16);
   if (!tmpl.cpu)
      return false;

   if (copy_B > l->length)
      memset((uint8_t *)tmpl.cpu + l->length, 0, copy_B - l->length);
   memcpy(tmpl.cpu, hk_ioto_gfx_loader_bytes(l), l->length);
   hk_ioto_gfx_loader_apply(l, first, tmpl.cpu);

   const struct hk_ioto_patch_reloc *plan_relocs = hk_ioto_gfx_loader_relocs(l);
   uint32_t nrelocs = 0;
   for (unsigned r = 0; r < l->reloc_count; ++r) {
      const struct hk_ioto_patch_reloc *rel = &plan_relocs[r];
      const uint8_t src = launch->source[rel->range];
      if (src != HK_IOTO_RANGE_SOURCE_DRAW_PARAMS &&
          src != HK_IOTO_RANGE_SOURCE_DRAW_ID)
         continue;

      assert(nrelocs < LIBAGX_INDIRECT_VDM_MAX_RELOCS);
      relocs[nrelocs++] = (struct libagx_indirect_ioto_reloc){
         .dest_lo = rel->dest[0],
         .dest_hi = rel->dest[1],
         .delta = rel->delta,
         .offset = rel->offset,
         .kind = src == HK_IOTO_RANGE_SOURCE_DRAW_PARAMS ? 0u : 1u,
         .short_mask = rel->short_mask,
      };
   }

   *ioto_template_gpu = tmpl.gpu;
   *ioto_copy_dwords = copy_B / 4u;
   *ioto_stride_B = ALIGN_POT(l->length, AGX_IOTO_PROGRAM_ALIGNMENT);
   *reloc_count = nrelocs;
   return true;
}

/* Per-thread storage for the G18G graphics program cache (about 26 KiB).
 * Only a pointer lives in static TLS; the cache is allocated on first use and
 * freed on thread exit through tss_t. libvulkan_asahi builds with the
 * initial-exec TLS model, and a dlopen() only gets glibc's small static TLS
 * surplus, so a large _Thread_local array makes loading fail with "cannot
 * allocate memory in static TLS block". Same scheme as agx3_binder.c. */
static tss_t hk_g18_gfx_cache_key;
static once_flag hk_g18_gfx_cache_once = ONCE_FLAG_INIT;
static bool hk_g18_gfx_cache_key_valid;
static _Thread_local void *hk_g18_gfx_cache_tls;

static void
hk_g18_gfx_cache_key_init(void)
{
   hk_g18_gfx_cache_key_valid =
      tss_create(&hk_g18_gfx_cache_key, free) == thrd_success;
}

static void *
hk_g18_gfx_cache_get(size_t size)
{
   void *cache = hk_g18_gfx_cache_tls;
   if (cache)
      return cache;
   call_once(&hk_g18_gfx_cache_once, hk_g18_gfx_cache_key_init);
   if (!hk_g18_gfx_cache_key_valid)
      return NULL;
   cache = calloc(1, size);
   if (cache && tss_set(hk_g18_gfx_cache_key, cache) != thrd_success) {
      free(cache);
      cache = NULL;
   }
   hk_g18_gfx_cache_tls = cache;
   return cache;
}

struct g18_gfx_cache_key {
   uint64_t shader_va;
   uint32_t shader_binary_size;
   uint32_t scratch_size;
   uint32_t compiler_d;
   uint32_t tib_sample_size_B;
   uint32_t tib_nr_samples;
   uint32_t tib_tile_size;
   uint32_t usc_clusters;
   uint16_t nr_gprs;
   uint8_t flags;
   uint8_t colour_classes;
   uint8_t range_count;
   uint16_t start_halfs[AGX3D_IOTO_PATCH_MAX_RANGES];
   uint16_t size_halfs[AGX3D_IOTO_PATCH_MAX_RANGES];
   uint32_t hi[AGX3D_IOTO_PATCH_MAX_RANGES];
};

struct g18_gfx_cache_entry {
   struct g18_gfx_cache_key key;
   struct agx3d_ioto_range_patch patch;
   uint16_t len;
   uint8_t valid;
};

struct g18_gfx_cache {
   struct g18_gfx_cache_entry entries[32];
   uint8_t bytes[32][4096];
   unsigned next;
   uint8_t last[2];
};

static uint8_t
hk_g18_gfx_key_flags(const struct hk_agx3_g17p_graphics_program_desc *desc)
{
   return (desc->compiler_d_valid ? 1u : 0u) |
          (desc->fragment ? 2u : 0u) |
          (desc->writes_sample_mask ? 4u : 0u) |
          (desc->preloaded_root ? 8u : 0u) |
          (desc->patchable ? 16u : 0u);
}

static int
hk_g18_gfx_cache_find(struct g18_gfx_cache *cache,
                      const struct hk_agx3_g17p_graphics_program_desc *desc,
                      const struct agx3_ioto_uniform_range *ranges,
                      const uint64_t *range_addrs, const uint16_t *range_sizes,
                      size_t range_count, uint8_t gkey_flags,
                      size_t max_len)
{
   const unsigned start = cache->last[desc->fragment] & 31u;
   for (unsigned step = 0; step < 32; ++step) {
      const unsigned e = (start + step) & 31u;
      const struct g18_gfx_cache_entry *ce = &cache->entries[e];
      if (!ce->valid || ce->len > max_len ||
          ce->key.shader_va != desc->shader_va ||
          ce->key.range_count != (uint8_t)range_count ||
          ce->key.shader_binary_size != desc->shader_binary_size ||
          ce->key.scratch_size != desc->scratch_size ||
          ce->key.compiler_d != desc->compiler_d ||
          ce->key.tib_sample_size_B != desc->imageblock.sample_size_B ||
          ce->key.tib_nr_samples != desc->imageblock.nr_samples ||
          ce->key.tib_tile_size != desc->imageblock.tile_size_px ||
          ce->key.usc_clusters != desc->usc_clusters ||
          ce->key.nr_gprs != desc->nr_gprs ||
          ce->key.flags != gkey_flags ||
          ce->key.colour_classes != desc->colour_classes)
         continue;
      bool ranges_match = true;
      for (unsigned r = 0; r < range_count; ++r) {
         if (ce->key.start_halfs[r] != ranges[r].start_halfs ||
             ce->key.size_halfs[r] != range_sizes[r] ||
             ce->key.hi[r] != (uint32_t)(range_addrs[r] >> 32)) {
            ranges_match = false;
            break;
         }
      }
      if (!ranges_match ||
          !agx3d_ioto_ranges_match_patch(&ce->patch, range_addrs, range_count))
         continue;
      cache->last[desc->fragment] = (uint8_t)e;
      return (int)e;
   }
   return -1;
}

static unsigned
hk_g18_gfx_cache_store(struct g18_gfx_cache *cache,
                       const struct hk_agx3_g17p_graphics_program_desc *desc,
                       const struct agx3_ioto_uniform_range *ranges,
                       const uint64_t *range_addrs,
                       const uint16_t *range_sizes, size_t range_count,
                       uint8_t gkey_flags, const void *code, size_t code_len,
                       const struct agx3d_ioto_range_patch *patch)
{
   const unsigned slot = cache->next++ & 31u;
   struct g18_gfx_cache_entry *ce = &cache->entries[slot];
   memset(&ce->key, 0, sizeof(ce->key));
   ce->key.shader_va = desc->shader_va;
   ce->key.shader_binary_size = desc->shader_binary_size;
   ce->key.scratch_size = desc->scratch_size;
   ce->key.compiler_d = desc->compiler_d;
   ce->key.tib_sample_size_B = desc->imageblock.sample_size_B;
   ce->key.tib_nr_samples = desc->imageblock.nr_samples;
   ce->key.tib_tile_size = desc->imageblock.tile_size_px;
   ce->key.usc_clusters = desc->usc_clusters;
   ce->key.nr_gprs = desc->nr_gprs;
   ce->key.flags = gkey_flags;
   ce->key.colour_classes = desc->colour_classes;
   ce->key.range_count = (uint8_t)range_count;
   for (unsigned r = 0; r < range_count; ++r) {
      ce->key.start_halfs[r] = ranges[r].start_halfs;
      ce->key.size_halfs[r] = range_sizes[r];
      ce->key.hi[r] = (uint32_t)(range_addrs[r] >> 32);
   }
   ce->patch = *patch;
   ce->len = (uint16_t)code_len;
   memcpy(cache->bytes[slot], code, code_len);
   ce->valid = 1;
   cache->last[desc->fragment] = (uint8_t)slot;
   return slot;
}

static bool
hk_agx3d_indirect_ioto_prepare(
   struct hk_cmd_buffer *cmd, struct hk_shader *s,
   struct hk_linked_shader *linked, uint64_t in_va, uint32_t stride_B,
   uint32_t param_offset_B, uint64_t draw_ids_va, uint32_t max_draw_count,
   uint64_t *ioto_template_gpu, uint32_t *ioto_copy_dwords,
   uint32_t *ioto_stride_B, struct libagx_indirect_ioto_reloc *relocs,
   uint32_t *reloc_count)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   if (!max_draw_count || s->info.stage != MESA_SHADER_VERTEX ||
       s->info.agx3_gen1_fragment_rq ||
       !hk_g17p_basic_graphics_program_supported(cmd, s, linked))
      return false;

   struct agx3_ioto_uniform_range first[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   size_t range_count = 0;
   if (!hk_g17p_graphics_uniform_ranges(cmd, s, linked, gfx->root, first,
                                        &range_count, sources) ||
       range_count > AGX3D_IOTO_PATCH_MAX_RANGES)
      return false;

   uint64_t first_addrs[AGX3D_IOTO_PATCH_MAX_RANGES];
   uint64_t last_addrs[AGX3D_IOTO_PATCH_MAX_RANGES];
   uint16_t range_sizes[AGX3D_IOTO_PATCH_MAX_RANGES];
   const uint64_t last_idx = max_draw_count - 1;
   bool has_dyn = false;

   for (unsigned r = 0; r < range_count; ++r) {
      uint64_t a0 = first[r].address;
      uint64_t a1 = a0;
      if (sources[r] == HK_IOTO_RANGE_SOURCE_DRAW_PARAMS) {
         a0 = in_va + param_offset_B;
         a1 = in_va + last_idx * stride_B + param_offset_B;
         first[r].address = a0;
         has_dyn = true;
      } else if (sources[r] == HK_IOTO_RANGE_SOURCE_DRAW_ID) {
         if (!draw_ids_va)
            return false;
         a0 = draw_ids_va;
         a1 = draw_ids_va + last_idx * sizeof(uint32_t);
         first[r].address = a0;
         has_dyn = true;
      }
      /* AGX3D range patching updates the low 32-bit immediate only; require
       * every range to stay monotonic and within one 4 GiB high-word page
       * across all draws. */
      if (a1 < a0 || (a0 >> 32) != (a1 >> 32))
         return false;
      first_addrs[r] = a0;
      last_addrs[r] = a1;
      range_sizes[r] = first[r].size_halfs;
   }

   if (!agx3d_ioto_ranges_patch_eligible(first_addrs, range_sizes, range_count) ||
       !agx3d_ioto_ranges_patch_eligible(last_addrs, range_sizes, range_count))
      return false;

   struct hk_agx3_g17p_graphics_program_desc desc;
   size_t capacity = 0;
   if (!hk_g17p_graphics_program_desc_init(cmd, s, linked, first, range_count,
                                           &desc) ||
       desc.cprog_inputs || desc.constant_program.code_size != 0 ||
       desc.scratch_size != 0 ||
       !agx_va_in_usc_window(&dev->dev, desc.shader_va) ||
       !hk_agx3_g17g_graphics_program_bound(AGX_CHIP_G17G, first, range_count,
                                            &capacity))
      return false;

   desc.program_va =
      desc.shader_va & ~(uint64_t)(AGX_IOTO_PROGRAM_ALIGNMENT - 1);
   const size_t reserve_capacity = 2 * capacity;

   struct g18_gfx_cache *cache = hk_g18_gfx_cache_get(sizeof(*cache));
   if (!cache)
      return false;

   const uint8_t gkey_flags = hk_g18_gfx_key_flags(&desc);
   int slot = hk_g18_gfx_cache_find(cache, &desc, first, first_addrs,
                                    range_sizes, range_count, gkey_flags,
                                    MIN2(reserve_capacity,
                                         sizeof(cache->bytes[0])));
   if (slot >= 0 && !cache->entries[slot].patch.reloc_mode)
      slot = -1;

   if (slot < 0) {
      struct agx3_g17p_graphics_program_template *g18_tmpl =
         malloc(sizeof(*g18_tmpl));
      if (!g18_tmpl)
         return false;
      struct hk_agx3_g17p_graphics_program_desc tmpl_desc = desc;
      tmpl_desc.patchable = true;
      const bool generated =
         hk_agx3_g18g_graphics_program_template_generate(&tmpl_desc, g18_tmpl);
      if (!generated || g18_tmpl->program.length > capacity ||
          g18_tmpl->relocation_count > AGX3D_IOTO_PATCH_MAX_SITES) {
         free(g18_tmpl);
         return false;
      }

      unsigned reloc_offsets[AGX3D_IOTO_PATCH_MAX_SITES];
      for (unsigned k = 0; k < g18_tmpl->relocation_count; ++k)
         reloc_offsets[k] = (unsigned)g18_tmpl->relocations[k].offset;

      struct util_dynarray code;
      util_dynarray_init(&code, NULL);
      memcpy(util_dynarray_grow_bytes(&code, 1, g18_tmpl->program.length),
             g18_tmpl->program.bytes, g18_tmpl->program.length);
      const struct agx3_transcode_ioto ioto = {
         .api_program = true,
         .shader_gprs = desc.nr_gprs,
      };
      const bool transcoded = agx3_transcode_agx3d_ioto_with_offsets(
         &code, 0, &ioto, reloc_offsets, g18_tmpl->relocation_count, NULL,
         NULL);
      struct agx3d_ioto_range_patch patch;
      const bool ok =
         transcoded && code.size <= reserve_capacity &&
         code.size <= sizeof(cache->bytes[0]) &&
         agx3d_ioto_build_reloc_patch(
            code.data, code.size, reloc_offsets, g18_tmpl->relocations,
            g18_tmpl->relocation_count, first_addrs, range_sizes, range_count,
            &patch) &&
         patch.reloc_mode;
      free(g18_tmpl);
      if (!ok) {
         util_dynarray_fini(&code);
         return false;
      }
      slot = (int)hk_g18_gfx_cache_store(cache, &desc, first, first_addrs,
                                         range_sizes, range_count, gkey_flags,
                                         code.data, code.size, &patch);
      util_dynarray_fini(&code);
   }

   const struct g18_gfx_cache_entry *ce = &cache->entries[slot];
   if (!agx3d_ioto_ranges_match_patch(&ce->patch, first_addrs, range_count) ||
       !agx3d_ioto_ranges_match_patch(&ce->patch, last_addrs, range_count))
      return false;

   uint32_t nrelocs = 0;
   for (unsigned k = 0; k < ce->patch.site_count; ++k) {
      const struct agx3d_ioto_patch_site *site = &ce->patch.sites[k];
      if (site->range >= range_count ||
          (uint32_t)site->lo_off + 4u > ce->len)
         return false;
      const uint8_t src = sources[site->range];
      if (src != HK_IOTO_RANGE_SOURCE_DRAW_PARAMS &&
          src != HK_IOTO_RANGE_SOURCE_DRAW_ID)
         continue;
      if (nrelocs >= LIBAGX_INDIRECT_VDM_MAX_RELOCS)
         return false;
      relocs[nrelocs++] = (struct libagx_indirect_ioto_reloc){
         .delta = site->delta_B,
         .offset = site->lo_off,
         .kind = src == HK_IOTO_RANGE_SOURCE_DRAW_PARAMS ? 0u : 1u,
         .short_mask = LIBAGX_INDIRECT_IOTO_RELOC_RAW32,
      };
   }
   if (has_dyn && nrelocs == 0)
      return false;

   static_assert((AGX_IOTO_PROGRAM_ALIGNMENT % 16) == 0,
                 "Ioto program stride must remain 16-byte aligned");
   const uint32_t copy_B = ALIGN_POT(ce->len, 16);
   struct agx_ptr tmpl = hk_pool_alloc(cmd, copy_B, 16);
   if (!tmpl.cpu)
      return false;

   if (copy_B > ce->len)
      memset((uint8_t *)tmpl.cpu + ce->len, 0, copy_B - ce->len);
   memcpy(tmpl.cpu, cache->bytes[slot], ce->len);
   agx3d_ioto_apply_range_patch((uint8_t *)tmpl.cpu, &ce->patch, first_addrs);

   *ioto_template_gpu = tmpl.gpu;
   *ioto_copy_dwords = copy_B / 4u;
   *ioto_stride_B = ALIGN_POT(ce->len, AGX_IOTO_PROGRAM_ALIGNMENT);
   *reloc_count = nrelocs;
   return true;
}

struct hk_agx3_dgc_range_plan {
   struct agx3_ioto_uniform_range first[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   struct agx3_ioto_uniform_range last[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t kind[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint32_t base_delta[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint64_t dyn_mask;
   size_t count;
   bool has_dynamic;
   bool needs_roots;
};

static bool
hk_agx3_dgc_classify_ranges(
   const struct hk_shader *s, const struct hk_linked_shader *linked,
   const struct agx3_ioto_uniform_range *ranges, const uint8_t *sources,
   size_t range_count, const struct hk_agx3_dgc_ioto_stage_in *in,
   struct hk_agx3_dgc_range_plan *plan)
{
   memset(plan, 0, sizeof(*plan));
   if (!in->max_count || range_count > HK_AGX3_G17P_GRAPHICS_MAX_RANGES)
      return false;
   if (linked->host_unif.n_out && in->push_dwords)
      return false;

   /* Reject any AGX3_UNIFORM_DMA_INDEXED span whose index comes from a push
    * constant modified by a DGC token (its target descriptor address varies
    * unpredictably with the runtime push value). */
   const uint64_t push_off = hk_root_descriptor_offset(push);
   const uint64_t push_end = push_off + HK_MAX_PUSH_SIZE;
   for (unsigned i = 0; i < s->b.info.agx3_uniform_dma_count; ++i) {
      const struct agx3_uniform_dma_span *span = &s->b.info.agx3_uniform_dma[i];
      if (span->source != AGX3_UNIFORM_DMA_INDEXED)
         continue;
      if (span->descriptor_B < push_off || span->descriptor_B + 4u > push_end ||
          (span->descriptor_B & 3u) != 0)
         return false;
      const uint32_t push_dw = (uint32_t)((span->descriptor_B - push_off) >> 2);
      if (in->push_dwords & BITFIELD64_BIT(push_dw))
         return false;
   }

   /* Map each push-constant dword to its latest DGC source dword (or -1). */
   int32_t dst_to_src[LIBAGX_DGC_PUSH_DWORDS];
   for (unsigned d = 0; d < LIBAGX_DGC_PUSH_DWORDS; ++d)
      dst_to_src[d] = -1;
   if (in->dgc_desc) {
      for (uint32_t i = 0; i < in->dgc_desc->push_count; ++i) {
         const uint16_t dst_dw = in->dgc_desc->push[i].dst_dw;
         const uint16_t src_dw = in->dgc_desc->push[i].src_dw;
         if (dst_dw < LIBAGX_DGC_PUSH_DWORDS)
            dst_to_src[dst_dw] =
               src_dw == LIBAGX_DGC_SEQUENCE_INDEX ? -2 : (int32_t)src_dw;
      }
   }

   memcpy(plan->first, ranges, range_count * sizeof(ranges[0]));
   memcpy(plan->last, ranges, range_count * sizeof(ranges[0]));
   plan->count = range_count;

   const uint64_t last_idx = in->max_count - 1u;
   const uint64_t seq0_va =
      in->in_buffer + (uint64_t)in->seq_offset * in->in_stride_B;
   const bool root_ptr_sees_push =
      in->push_dwords != 0 &&
      ((s->info.agx3_root_reads & HK_ROOT_READS_ADDRESS) ||
       ((s->info.agx3_root_reads & HK_ROOT_READS_PUSH) &&
        (!s->info.agx3_push_read_dwords ||
         (s->info.agx3_push_read_dwords & in->push_dwords))));

   for (size_t r = 0; r < range_count; ++r) {
      const uint8_t src = sources[r];
      switch (src) {
      case HK_IOTO_RANGE_SOURCE_PREAMBLE_OUT:
         return false;

      case HK_IOTO_RANGE_SOURCE_DRAW_PARAMS: {
         const uint64_t a0 = seq0_va + in->action_offset_B + in->param_offset_B;
         const uint64_t a1 = a0 + last_idx * in->in_stride_B;
         if (a1 < a0)
            return false;
         plan->first[r].address = a0;
         plan->last[r].address = a1;
         plan->kind[r] = LIBAGX_DGC_IOTO_RELOC_DRAW_PARAMS;
         plan->base_delta[r] = 0u;
         plan->dyn_mask |= BITFIELD64_BIT(r);
         plan->has_dynamic = true;
         break;
      }

      case HK_IOTO_RANGE_SOURCE_PUSH: {
         if (ranges[r].address < in->base_root)
            return false;
         const uint64_t off = ranges[r].address - in->base_root;
         const uint64_t len_B = 2u * (uint64_t)ranges[r].size_halfs;
         if (off < push_off || off > push_end || len_B > push_end - off ||
             ((off - push_off) & 3u) != 0 || (len_B & 3u) != 0)
            return false;

         const uint32_t first_dw = (uint32_t)((off - push_off) >> 2);
         const uint32_t ndw = (uint32_t)(len_B >> 2);
         if (first_dw + ndw > LIBAGX_DGC_PUSH_DWORDS)
            return false;

         uint64_t span_mask = 0;
         for (uint32_t d = 0; d < ndw; ++d)
            span_mask |= BITFIELD64_BIT(first_dw + d);
         if ((span_mask & in->push_dwords) == 0)
            break; /* Static push constants unaffected by DGC tokens. */

         plan->has_dynamic = true;
         plan->dyn_mask |= BITFIELD64_BIT(r);

         bool direct_ok = !in->has_vb &&
                          in->dgc_desc != NULL && ndw > 0 &&
                          dst_to_src[first_dw] >= 0;
         const int32_t base_src_dw = direct_ok ? dst_to_src[first_dw] : -1;
         for (uint32_t d = 0; direct_ok && d < ndw; ++d) {
            if (dst_to_src[first_dw + d] != base_src_dw + (int32_t)d)
               direct_ok = false;
         }

         if (direct_ok && !in->roots_out) {
            const uint32_t src_off_B = (uint32_t)base_src_dw * 4u;
            const uint64_t a0 = seq0_va + src_off_B;
            const uint64_t a1 = a0 + last_idx * in->in_stride_B;
            if (a1 < a0)
               return false;
            plan->first[r].address = a0;
            plan->last[r].address = a1;
            plan->kind[r] = LIBAGX_DGC_IOTO_RELOC_DIRECT_PUSH;
            plan->base_delta[r] = src_off_B;
         } else {
            if (!direct_ok)
               plan->needs_roots = true;
            if (in->roots_out) {
               if (off + len_B > in->base_root_size_B)
                  return false;
               const uint64_t a0 = in->roots_out + off;
               const uint64_t a1 = a0 + last_idx * in->root_stride_B;
               if (a1 < a0)
                  return false;
               plan->first[r].address = a0;
               plan->last[r].address = a1;
               plan->kind[r] = LIBAGX_DGC_IOTO_RELOC_SEQ_ROOT;
               plan->base_delta[r] = (uint32_t)off;
            }
         }
         break;
      }

      case HK_IOTO_RANGE_SOURCE_ROOT: {
         if (ranges[r].address < in->base_root)
            return false;
         const uint64_t off = ranges[r].address - in->base_root;
         const uint64_t len_B = 2u * (uint64_t)ranges[r].size_halfs;
         const uint64_t end = off + len_B;
         if (end > in->base_root_size_B)
            return false;

         const bool reads_root_ptr =
            off == 0 &&
            (!s->b.info.agx3_root_uniform_usage_valid ||
             s->b.info.agx3_main_uses_root_uniform ||
             (s->b.info.has_preamble &&
              s->b.info.agx3_preamble_uses_root_uniform) ||
             linked->g17p_prolog_uses_root || linked->g17p_unrecorded_reads);
         const bool overlaps_push =
            in->push_dwords != 0 && off < push_end && end > push_off;
         const bool vb_affects_root =
            in->has_vb &&
            (s->info.stage != MESA_SHADER_FRAGMENT ||
             (hk_root_reads_of(off, end) & HK_ROOT_READS_VERTEX_INPUT) != 0 ||
             (reads_root_ptr &&
              (s->info.agx3_root_reads &
               (HK_ROOT_READS_ADDRESS | HK_ROOT_READS_VERTEX_INPUT)) != 0));
         const bool root_affected =
            vb_affects_root || overlaps_push ||
            (reads_root_ptr && root_ptr_sees_push);
         if (!root_affected)
            break;

         plan->has_dynamic = true;
         plan->needs_roots = true;
         plan->dyn_mask |= BITFIELD64_BIT(r);
         if (in->roots_out) {
            const uint64_t a0 = in->roots_out + off;
            const uint64_t a1 = a0 + last_idx * in->root_stride_B;
            if (a1 < a0)
               return false;
            plan->first[r].address = a0;
            plan->last[r].address = a1;
            plan->kind[r] = LIBAGX_DGC_IOTO_RELOC_SEQ_ROOT;
            plan->base_delta[r] = (uint32_t)off;
         }
         break;
      }

      case HK_IOTO_RANGE_SOURCE_ATTRIB_BASE:
      case HK_IOTO_RANGE_SOURCE_ATTRIB_CLAMP: {
         if (!in->has_vb)
            break;
         if (ranges[r].address < in->base_root)
            return false;
         const uint64_t off = ranges[r].address - in->base_root;
         const uint64_t len_B = 2u * (uint64_t)ranges[r].size_halfs;
         if (off + len_B > in->base_root_size_B)
            return false;

         plan->has_dynamic = true;
         plan->needs_roots = true;
         plan->dyn_mask |= BITFIELD64_BIT(r);
         if (in->roots_out) {
            const uint64_t a0 = in->roots_out + off;
            const uint64_t a1 = a0 + last_idx * in->root_stride_B;
            if (a1 < a0)
               return false;
            plan->first[r].address = a0;
            plan->last[r].address = a1;
            plan->kind[r] = LIBAGX_DGC_IOTO_RELOC_SEQ_ROOT;
            plan->base_delta[r] = (uint32_t)off;
         }
         break;
      }

      default:
         break;
      }
   }

   return true;
}

static bool
hk_agx3_dgc_loader_fits(const struct hk_ioto_gfx_loader *l,
                        const struct hk_agx3_dgc_range_plan *plan)
{
   if (!l || l->length == 0 || l->length > AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE)
      return false;

   if (!hk_ioto_gfx_loader_fits(l, plan->first) ||
       !hk_ioto_gfx_loader_fits(l, plan->last))
      return false;

   /* Dynamic ranges must never share a base register with another range (even
    * when max_count == 1). */
   if (l->shared_pair_count && plan->dyn_mask) {
      const struct hk_ioto_patch_shared_pair *pairs =
         hk_ioto_gfx_loader_shared_pairs(l);
      for (unsigned k = 0; k < l->shared_pair_count; ++k) {
         if (plan->dyn_mask & (BITFIELD64_BIT(pairs[k].child) |
                               BITFIELD64_BIT(pairs[k].leader)))
            return false;
      }
   }

   const struct hk_ioto_patch_reloc *relocs = hk_ioto_gfx_loader_relocs(l);
   unsigned varying = 0;
   for (unsigned r = 0; r < l->reloc_count; ++r) {
      const struct hk_ioto_patch_reloc *rel = &relocs[r];
      if (!(plan->dyn_mask & BITFIELD64_BIT(rel->range)))
         continue;

      if ((rel->offset & 1u) != 0)
         return false;

      const uint64_t base_first = plan->first[rel->range].address + rel->delta;
      const uint64_t base_last = plan->last[rel->range].address + rel->delta;
      if (base_last < base_first)
         return false;

      if ((rel->short_mask & 1u) && (base_first >> 32) != (base_last >> 32))
         return false;

      if (plan->base_delta[rel->range] > UINT32_MAX - rel->delta)
         return false;

      if (++varying > LIBAGX_DGC_IOTO_MAX_RELOCS)
         return false;
   }

   return true;
}

static bool
hk_agx3_dgc_build_ioto_template(
   struct hk_device *dev, struct hk_cmd_buffer *cmd,
   struct hk_lazy_twin_patch_alloc *alloc, struct hk_shader *s,
   struct hk_linked_shader *linked,
   const struct hk_agx3_g17p_graphics_program_desc *desc_in,
   const struct hk_agx3_dgc_range_plan *plan,
   struct hk_agx3_dgc_ioto_stage_out *out)
{
   struct hk_agx3_g17p_graphics_program_desc desc = *desc_in;
   desc.uniform_ranges = plan->first;
   desc.uniform_range_count = plan->count;

   if (agx_chip_is_agx3d(dev->dev.chip)) {
      if (plan->count > AGX3D_IOTO_PATCH_MAX_RANGES || desc.cprog_inputs ||
          desc.constant_program.code_size != 0 || desc.scratch_size != 0 ||
          !agx_va_in_usc_window(&dev->dev, desc.shader_va))
         return false;

      uint64_t first_addrs[AGX3D_IOTO_PATCH_MAX_RANGES];
      uint64_t last_addrs[AGX3D_IOTO_PATCH_MAX_RANGES];
      uint16_t range_sizes[AGX3D_IOTO_PATCH_MAX_RANGES];
      for (size_t r = 0; r < plan->count; ++r) {
         const uint64_t a0 = plan->first[r].address;
         const uint64_t a1 = plan->last[r].address;
         if (a1 < a0 || (a0 >> 32) != (a1 >> 32))
            return false;
         first_addrs[r] = a0;
         last_addrs[r] = a1;
         range_sizes[r] = plan->first[r].size_halfs;
      }

      if (!agx3d_ioto_ranges_patch_eligible(first_addrs, range_sizes,
                                            plan->count) ||
          !agx3d_ioto_ranges_patch_eligible(last_addrs, range_sizes,
                                            plan->count))
         return false;

      size_t capacity = 0;
      if (!hk_agx3_g17g_graphics_program_bound(AGX_CHIP_G17G, plan->first,
                                               plan->count, &capacity))
         return false;
      desc.program_va =
         desc.shader_va & ~(uint64_t)(AGX_IOTO_PROGRAM_ALIGNMENT - 1);
      const size_t reserve_capacity = 2 * capacity;

      struct g18_gfx_cache *cache = hk_g18_gfx_cache_get(sizeof(*cache));
      if (!cache)
         return false;

      const uint8_t gkey_flags = hk_g18_gfx_key_flags(&desc);
      int slot = hk_g18_gfx_cache_find(
         cache, &desc, plan->first, first_addrs, range_sizes, plan->count,
         gkey_flags, MIN2(reserve_capacity, sizeof(cache->bytes[0])));
      if (slot >= 0 && !cache->entries[slot].patch.reloc_mode)
         slot = -1;

      if (slot < 0) {
         struct agx3_g17p_graphics_program_template *g18_tmpl =
            malloc(sizeof(*g18_tmpl));
         if (!g18_tmpl)
            return false;
         struct hk_agx3_g17p_graphics_program_desc tmpl_desc = desc;
         tmpl_desc.patchable = true;
         const bool generated =
            hk_agx3_g18g_graphics_program_template_generate(&tmpl_desc,
                                                            g18_tmpl);
         if (!generated || g18_tmpl->program.length > capacity ||
             g18_tmpl->relocation_count > AGX3D_IOTO_PATCH_MAX_SITES) {
            free(g18_tmpl);
            return false;
         }

         unsigned reloc_offsets[AGX3D_IOTO_PATCH_MAX_SITES];
         for (unsigned k = 0; k < g18_tmpl->relocation_count; ++k)
            reloc_offsets[k] = (unsigned)g18_tmpl->relocations[k].offset;

         struct util_dynarray code;
         util_dynarray_init(&code, NULL);
         memcpy(util_dynarray_grow_bytes(&code, 1, g18_tmpl->program.length),
                g18_tmpl->program.bytes, g18_tmpl->program.length);
         const struct agx3_transcode_ioto ioto = {
            .api_program = true,
            .shader_gprs = desc.nr_gprs,
         };
         const bool transcoded = agx3_transcode_agx3d_ioto_with_offsets(
            &code, 0, &ioto, reloc_offsets, g18_tmpl->relocation_count, NULL,
            NULL);
         struct agx3d_ioto_range_patch patch;
         const bool ok =
            transcoded && code.size <= reserve_capacity &&
            code.size <= sizeof(cache->bytes[0]) &&
            agx3d_ioto_build_reloc_patch(
               code.data, code.size, reloc_offsets, g18_tmpl->relocations,
               g18_tmpl->relocation_count, first_addrs, range_sizes,
               plan->count, &patch) &&
            patch.reloc_mode;
         free(g18_tmpl);
         if (!ok) {
            util_dynarray_fini(&code);
            return false;
         }
         slot = (int)hk_g18_gfx_cache_store(
            cache, &desc, plan->first, first_addrs, range_sizes, plan->count,
            gkey_flags, code.data, code.size, &patch);
         util_dynarray_fini(&code);
      }

      const struct g18_gfx_cache_entry *ce = &cache->entries[slot];
      if (!agx3d_ioto_ranges_match_patch(&ce->patch, first_addrs, plan->count) ||
          !agx3d_ioto_ranges_match_patch(&ce->patch, last_addrs, plan->count))
         return false;

      uint32_t nrelocs = 0;
      for (unsigned k = 0; k < ce->patch.site_count; ++k) {
         const struct agx3d_ioto_patch_site *ps = &ce->patch.sites[k];
         if (ps->range >= plan->count || (uint32_t)ps->lo_off + 4u > ce->len)
            return false;
         if (!(plan->dyn_mask & BITFIELD64_BIT(ps->range)))
            continue;
         if (plan->base_delta[ps->range] > UINT32_MAX - ps->delta_B ||
             nrelocs >= LIBAGX_DGC_IOTO_MAX_RELOCS)
            return false;
         out->relocs[nrelocs++] = (struct libagx_dgc_ioto_reloc){
            .delta = plan->base_delta[ps->range] + ps->delta_B,
            .offset = ps->lo_off,
            .kind = plan->kind[ps->range],
            .short_mask = LIBAGX_DGC_IOTO_RELOC_RAW32,
         };
      }
      if (plan->has_dynamic && nrelocs == 0)
         return false;

      const uint32_t copy_B = ALIGN_POT(ce->len, 16);
      struct agx_ptr tmpl = alloc
                               ? hk_lazy_twin_patch_alloc_bytes(alloc, copy_B, 16)
                               : hk_pool_alloc(cmd, copy_B, 16);
      if (!tmpl.cpu)
         return false;

      if (copy_B > ce->len)
         memset((uint8_t *)tmpl.cpu + ce->len, 0, copy_B - ce->len);
      memcpy(tmpl.cpu, cache->bytes[slot], ce->len);
      agx3d_ioto_apply_range_patch((uint8_t *)tmpl.cpu, &ce->patch,
                                   first_addrs);

      out->ioto_template_gpu = tmpl.gpu;
      out->ioto_copy_dwords = copy_B / 4u;
      out->ioto_stride_B = ALIGN_POT(ce->len, AGX_IOTO_PROGRAM_ALIGNMENT);
      out->reloc_count = nrelocs;
      out->has_dynamic = plan->has_dynamic;
      out->needs_roots = plan->needs_roots;
      return true;
   }

   /* HAL200 / M5 (non-AGX3D) loader lookup or creation. */
   const bool has_constant_program = desc.constant_program.code_size != 0;
   const struct hk_ioto_gfx_loader *l = NULL;
   unsigned shapes = 0;
   for (struct hk_ioto_gfx_loader *it = p_atomic_read(&linked->g17p_gfx_loaders);
        it; it = it->next) {
      if (!hk_ioto_gfx_loader_matches(it, s, &desc.imageblock, plan->first,
                                      plan->count, has_constant_program, 0))
         continue;
      if (hk_agx3_dgc_loader_fits(it, plan)) {
         l = it;
         break;
      }
      ++shapes;
   }

   if (!l) {
      uint64_t ind_mask =
         shapes >= HK_IOTO_GFX_LOADER_MAX_SHAPES ? ~UINT64_C(0) : plan->dyn_mask;
      if (!ind_mask)
         ind_mask = ~UINT64_C(0);
      bool force_long_ldimm = shapes > HK_IOTO_GFX_LOADER_MAX_SHAPES;
      for (size_t i = 0; i < plan->count && !force_long_ldimm; ++i) {
         if ((plan->last[i].address >> 39) != 0)
            force_long_ldimm = true;
      }
      struct hk_ioto_gfx_loader *created = hk_ioto_gfx_loader_create(
         dev, s, &desc, ind_mask, NULL, force_long_ldimm);
      if (!created)
         return false;

      while (true) {
         struct hk_ioto_gfx_loader *head =
            p_atomic_read(&linked->g17p_gfx_loaders);
         created->next = head;
         if (p_atomic_cmpxchg_ptr(&linked->g17p_gfx_loaders, head, created) ==
             head)
            break;
      }

      if (!hk_agx3_dgc_loader_fits(created, plan))
         return false;
      l = created;
   }

   const uint32_t copy_B = ALIGN_POT(l->length, 16);
   struct agx_ptr tmpl = alloc
                            ? hk_lazy_twin_patch_alloc_bytes(alloc, copy_B, 16)
                            : hk_pool_alloc(cmd, copy_B, 16);
   if (!tmpl.cpu)
      return false;

   if (copy_B > l->length)
      memset((uint8_t *)tmpl.cpu + l->length, 0, copy_B - l->length);
   memcpy(tmpl.cpu, hk_ioto_gfx_loader_bytes(l), l->length);
   hk_ioto_gfx_loader_apply(l, plan->first, tmpl.cpu);

   const struct hk_ioto_patch_reloc *plan_relocs = hk_ioto_gfx_loader_relocs(l);
   uint32_t nrelocs = 0;
   for (unsigned r = 0; r < l->reloc_count; ++r) {
      const struct hk_ioto_patch_reloc *rel = &plan_relocs[r];
      if (!(plan->dyn_mask & BITFIELD64_BIT(rel->range)))
         continue;
      assert(nrelocs < LIBAGX_DGC_IOTO_MAX_RELOCS);
      out->relocs[nrelocs++] = (struct libagx_dgc_ioto_reloc){
         .dest_lo = rel->dest[0],
         .dest_hi = rel->dest[1],
         .delta = plan->base_delta[rel->range] + rel->delta,
         .offset = rel->offset,
         .kind = plan->kind[rel->range],
         .short_mask = rel->short_mask,
      };
   }

   out->ioto_template_gpu = tmpl.gpu;
   out->ioto_copy_dwords = copy_B / 4u;
   out->ioto_stride_B = ALIGN_POT(l->length, AGX_IOTO_PROGRAM_ALIGNMENT);
   out->reloc_count = nrelocs;
   out->has_dynamic = plan->has_dynamic;
   out->needs_roots = plan->needs_roots;
   return true;
}

bool
hk_agx3_dgc_stage_probe(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                        struct hk_linked_shader *linked,
                        const struct hk_agx3_dgc_ioto_stage_in *in,
                        bool *has_dynamic_out, bool *needs_roots_out)
{
   if (linked && linked->g17p_layout)
      s = linked->g17p_layout;
   s = hk_linked_shader_source(s, linked);

   if (!s || !linked || s->info.agx3_gen1_fragment_rq ||
       !hk_g17p_basic_graphics_program_supported(cmd, s, linked))
      return false;

   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   size_t range_count = 0;
   if (!hk_g17p_graphics_uniform_ranges(cmd, s, linked, in->base_root, ranges,
                                        &range_count, sources))
      return false;

   struct hk_agx3_dgc_range_plan plan;
   if (!hk_agx3_dgc_classify_ranges(s, linked, ranges, sources, range_count, in,
                                    &plan))
      return false;

   *has_dynamic_out = plan.has_dynamic;
   *needs_roots_out = plan.needs_roots;
   return true;
}

bool
hk_agx3_dgc_ioto_prepare(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                         struct hk_linked_shader *linked,
                         const struct hk_agx3_dgc_ioto_stage_in *in,
                         struct hk_agx3_dgc_ioto_stage_out *out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (linked && linked->g17p_layout)
      s = linked->g17p_layout;
   s = hk_linked_shader_source(s, linked);

   if (!s || !linked || s->info.agx3_gen1_fragment_rq ||
       !hk_g17p_basic_graphics_program_supported(cmd, s, linked))
      return false;

   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   size_t range_count = 0;
   if (!hk_g17p_graphics_uniform_ranges(cmd, s, linked, in->base_root, ranges,
                                        &range_count, sources))
      return false;

   struct hk_agx3_dgc_range_plan plan;
   if (!hk_agx3_dgc_classify_ranges(s, linked, ranges, sources, range_count, in,
                                    &plan))
      return false;

   if (plan.needs_roots && !in->roots_out)
      return false;

   struct hk_agx3_g17p_graphics_program_desc desc;
   if (!hk_g17p_graphics_program_desc_init(cmd, s, linked, plan.first,
                                           plan.count, &desc))
      return false;

   return hk_agx3_dgc_build_ioto_template(dev, cmd, NULL, s, linked, &desc,
                                          &plan, out);
}

bool
hk_lazy_twin_dgc_fs_ioto_prepare(
   struct hk_device *dev, struct hk_lazy_twin_patch_alloc *alloc,
   struct hk_shader *s, struct hk_linked_shader *linked,
   const struct hk_lazy_twin_site *site, uint64_t twin_base_root,
   const struct hk_root_descriptor_table *twin_root_cpu,
   uint32_t twin_root_size_B, struct libagx_dgc_fs_desc *fs_desc_out)
{
   if (linked && linked->g17p_layout)
      s = linked->g17p_layout;
   s = hk_linked_shader_source(s, linked);
   if (!s || !linked || s->info.stage != MESA_SHADER_FRAGMENT ||
       s->info.agx3_combined_sampler_valid || s->info.agx3_gen1_fragment_rq)
      return false;

   const struct libagx_dgc_vdm_desc *vdm_desc = site->fs.dgc_vdm_desc_cpu;
   const struct libagx_dgc_fs_desc *orig_fs_desc =
      site->fs.dgc_orig_fs_desc_cpu;
   if (!vdm_desc || !orig_fs_desc || !site->fs.dgc_desc_cpu ||
       !vdm_desc->max_count)
      return false;

   const bool native_spills = agx_tilebuffer_spills(&site->fs.tilebuffer);
   const unsigned root_uniform = s->info.agx3_root_uniform;
   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   memset(sources, HK_IOTO_RANGE_SOURCE_UPLOADED, sizeof(sources));
   size_t count = 0;

   if (native_spills) {
      if (!site->fs.spilled_rt_descs_gpu || !linked->g17p_emrt_heap_base)
         return false;
      sources[count] = HK_IOTO_RANGE_SOURCE_SPILLED_RTS;
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = linked->g17p_emrt_heap_base,
         .size_halfs = 4,
         .address = site->fs.spilled_rt_descs_gpu,
      };
   }
   if (linked->host_unif.n_out) {
      if (native_spills || !twin_base_root || site->fs.dgc_push_dwords)
         return false;
      sources[count] = HK_IOTO_RANGE_SOURCE_ROOT;
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = 0,
         .size_halfs = 2 * linked->host_unif.n_out,
         .address = twin_base_root + hk_root_descriptor_offset(host_unif),
      };
   } else if (!linked->g17p_blend_const_from_root &&
              site->fs.uses_blend_constant) {
      const uint16_t blend_base = linked->g17p_blend_constant_base
                                     ? linked->g17p_blend_constant_base
                                     : AGX_ABI_FUNI_BLEND_R;
      if (!twin_base_root ||
          !hk_agx3_g17p_fragment_blend_constants_range(
             blend_base,
             twin_base_root + hk_root_descriptor_offset(draw.blend_constant),
             &ranges[count]))
         return false;
      sources[count++] = HK_IOTO_RANGE_SOURCE_BLEND_CONST;
   }

   if (s->info.agx3_indexed_sampler_valid || native_spills) {
      if (!dev->sampled_images.base_va || !dev->samplers.table.bo ||
          !dev->rodata.indexed_heap_pointers ||
          count >= HK_AGX3_G17P_GRAPHICS_MAX_RANGES)
         return false;
      sources[count] = HK_IOTO_RANGE_SOURCE_CONSTANT;
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = 0,
         .size_halfs = 8,
         .address = dev->rodata.indexed_heap_pointers,
      };
   }

   bool effective_uses_root = s->info.agx3_uses_root;
   uint8_t live_set_count = s->info.set_count;
   if (!linked->g17p_unrecorded_reads) {
      if (s->b.info.agx3_root_uniform_usage_valid) {
         effective_uses_root = s->b.info.agx3_main_uses_root_uniform ||
                               (s->b.info.has_preamble &&
                                s->b.info.agx3_preamble_uses_root_uniform);
      }
      live_set_count = hk_agx3_g17p_graphics_live_set_count(
         s->b.info.agx3_uniform_halfs, ARRAY_SIZE(s->b.info.agx3_uniform_halfs),
         s->b.info.agx3_uniform_halfs_valid, root_uniform, s->info.set_count);
   }
   if (hk_agx3_g17p_graphics_needs_root(
          effective_uses_root, linked->g17p_prolog_uses_root, live_set_count)) {
      if (!twin_base_root || count >= HK_AGX3_G17P_GRAPHICS_MAX_RANGES ||
          !hk_agx3_g17p_root_range(root_uniform, live_set_count, twin_base_root,
                                   hk_shader_root_size(s), &ranges[count]))
         return false;
      sources[count++] = HK_IOTO_RANGE_SOURCE_ROOT;
   }

   if (s->b.info.rodata.size_16 != 0) {
      const struct agx_rodata *rodata = &s->b.info.rodata;
      if (count >= HK_AGX3_G17P_GRAPHICS_MAX_RANGES || !s->bo || !s->bo->va ||
          !hk_agx3_g17p_rodata_range(
             rodata->base_uniform, rodata->size_16, hk_shader_rodata_base_va(s),
             hk_shader_rodata_offset(s), hk_shader_rodata_alloc_size(s),
             &ranges[count]))
         return false;
      sources[count++] = HK_IOTO_RANGE_SOURCE_CONSTANT;
   }

   if (!hk_lazy_twin_dma_ranges_ex(twin_root_cpu, site->fs.dgc_set_sizes, s,
                                   twin_base_root, ranges,
                                   HK_AGX3_G17P_GRAPHICS_MAX_RANGES, &count,
                                   sources))
      return false;

   /* Probe whether the twin FS can use direct-push or requires per-sequence
    * roots. */
   struct hk_agx3_dgc_ioto_stage_in in = {
      .dgc_desc = site->fs.dgc_desc_cpu,
      .push_dwords = site->fs.dgc_push_dwords,
      .has_vb = site->fs.dgc_has_vb,
      .has_seq_index = site->fs.dgc_has_seq_index,
      .in_buffer = vdm_desc->in_buffer,
      .in_stride_B = vdm_desc->in_stride_B,
      .action_offset_B = vdm_desc->action_offset_B,
      .param_offset_B = vdm_desc->param_offset_B,
      .max_count = vdm_desc->max_count,
      .seq_offset = vdm_desc->seq_offset,
      .base_root = twin_base_root,
      .base_root_size_B = twin_root_size_B,
      .roots_out = 0,
      .root_stride_B = 0,
   };

   struct hk_agx3_dgc_range_plan plan;
   if (!hk_agx3_dgc_classify_ranges(s, linked, ranges, sources, count, &in,
                                    &plan))
      return false;

   struct agx_bo *own_roots_bo = NULL;
   uint64_t own_base_root = 0;
   uint64_t own_roots_out = 0;
   uint32_t own_root_size_B = 0;
   uint32_t own_root_stride_B = 0;

   if (plan.needs_roots) {
      if (vdm_desc->roots_out && twin_base_root == site->root_gpu &&
          twin_root_size_B <= vdm_desc->base_root_size_B) {
         /* Shared per-sequence roots already cover this twin root. */
         in.roots_out = vdm_desc->roots_out;
         in.root_stride_B = vdm_desc->root_stride_B;
      } else {
         own_root_size_B = twin_root_size_B;
         own_root_stride_B = ALIGN_POT(own_root_size_B, 16u);
         const size_t own_roots_B =
            (size_t)vdm_desc->max_count * own_root_stride_B;
         own_roots_bo = agx_bo_create(&dev->dev, own_roots_B, 64,
                                      hk_device_gpu_only_bo_flags(dev),
                                      "DGC lazy twin FS roots");
         if (!own_roots_bo || !own_roots_bo->va) {
            if (own_roots_bo)
               agx_bo_unreference(&dev->dev, own_roots_bo);
            return false;
         }
         own_base_root = twin_base_root;
         own_roots_out = own_roots_bo->va->addr;
         in.roots_out = own_roots_out;
         in.root_stride_B = own_root_stride_B;
      }
      if (!hk_agx3_dgc_classify_ranges(s, linked, ranges, sources, count, &in,
                                       &plan)) {
         if (own_roots_bo)
            agx_bo_unreference(&dev->dev, own_roots_bo);
         return false;
      }
   }

   const uint32_t pass_type = linked->b.fragment_control.opaque[0] >> 29;
   struct hk_agx3_g17p_graphics_program_desc desc = {
      .usc_clusters = dev->dev.params.num_clusters_total,
      .shader_va = linked->b.bo->va->addr + linked->b.entry_offset,
      .uniform_ranges = plan.first,
      .uniform_range_count = plan.count,
      .shader_binary_size = linked->b.size,
      .scratch_size =
         MAX2(linked->b.scratch_size, linked->b.agx3_spectpr_scratch_size),
      .nr_gprs = linked->b.nr_gprs,
      .compiler_d_valid = linked->b.g17p_compiler_d_valid,
      .compiler_d = linked->b.g17p_compiler_d,
      .fragment = true,
      .writes_sample_mask =
         pass_type == AGX_PASS_TYPE_PUNCH_THROUGH ||
         pass_type == AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH,
      .colour_classes = linked->b.g17p_colour_classes,
      .imageblock = {
         .sample_size_B =
            hk_agx3_fs_speclm_sample_size_B(dev, &site->fs.tilebuffer),
         .nr_samples = site->fs.tilebuffer.nr_samples,
         .tile_size_px = site->fs.tilebuffer.tile_size,
      },
   };
   if (agx_chip_hal300_path(dev->dev.chip) && desc.imageblock.nr_samples == 0 &&
       desc.imageblock.sample_size_B == 0)
      desc.imageblock.nr_samples = 1;
   if (s->b.info.has_preamble) {
      if (!s->bo || !s->bo->va || s->code_size != s->b.info.binary_size ||
          !hk_shader_constant_program(s, &desc.constant_program)) {
         if (own_roots_bo)
            agx_bo_unreference(&dev->dev, own_roots_bo);
         return false;
      }
      desc.constant_program.request_prelude =
         s->b.info.agx3_preamble_uniform_inputs;
      if (s->b.info.agx3_preamble_tps_inputs) {
         if (s->b.info.preamble_scratch_size <
             s->b.info.agx3_preamble_inputs.storage_bytes) {
            if (own_roots_bo)
               agx_bo_unreference(&dev->dev, own_roots_bo);
            return false;
         }
         desc.cprog_inputs = &s->b.info.agx3_preamble_inputs;
      }
   }

   struct hk_agx3_dgc_ioto_stage_out stage_out = {
      .relocs = fs_desc_out->relocs,
   };
   if (!hk_agx3_dgc_build_ioto_template(dev, NULL, alloc, s, linked, &desc,
                                        &plan, &stage_out)) {
      if (own_roots_bo)
         agx_bo_unreference(&dev->dev, own_roots_bo);
      return false;
   }

   uint64_t fs_ioto_out = orig_fs_desc->ioto_out;
   struct agx_bo *twin_ioto_bo = NULL;
   if (stage_out.ioto_stride_B > orig_fs_desc->ioto_stride_B) {
      const size_t twin_ioto_B =
         (size_t)vdm_desc->max_count * stage_out.ioto_stride_B;
      twin_ioto_bo = agx_bo_create(
         &dev->dev, twin_ioto_B, AGX_IOTO_PROGRAM_ALIGNMENT,
         AGX_BO_EXEC | AGX_BO_LOW_VA | hk_device_gpu_only_bo_flags(dev),
         "DGC lazy twin FS Ioto");
      if (!twin_ioto_bo || !twin_ioto_bo->va ||
          (twin_ioto_bo->va->addr & 0x3fu) != 0 ||
          twin_ioto_bo->va->addr >= (UINT64_C(1) << 48) ||
          twin_ioto_B > (UINT64_C(1) << 48) - twin_ioto_bo->va->addr) {
         if (twin_ioto_bo)
            agx_bo_unreference(&dev->dev, twin_ioto_bo);
         if (own_roots_bo)
            agx_bo_unreference(&dev->dev, own_roots_bo);
         return false;
      }
      fs_ioto_out = twin_ioto_bo->va->addr;
   }

   if (own_roots_bo)
      util_dynarray_append(&alloc->cmd->lazy_twin_bos, own_roots_bo);
   if (twin_ioto_bo)
      util_dynarray_append(&alloc->cmd->lazy_twin_bos, twin_ioto_bo);
   hk_lazy_twin_patch_retain_bo(alloc, linked->b.bo);
   if (s->b.info.rodata.size_16 || s->b.info.has_preamble)
      hk_lazy_twin_patch_retain_bo(alloc, s->bo);

   fs_desc_out->ioto_out = fs_ioto_out;
   fs_desc_out->ioto_template = stage_out.ioto_template_gpu;
   fs_desc_out->own_base_root = own_base_root;
   fs_desc_out->own_roots_out = own_roots_out;
   fs_desc_out->own_root_size_B = own_root_size_B;
   fs_desc_out->own_root_stride_B = own_root_stride_B;
   fs_desc_out->ioto_copy_dwords = stage_out.ioto_copy_dwords;
   fs_desc_out->ioto_stride_B = stage_out.ioto_stride_B;
   fs_desc_out->reloc_count = stage_out.reloc_count;
   return true;
}

static inline bool
hk_g18_render_scratch_envelope_ok(const struct agx_device *dev,
                                  const struct agx_tilebuffer_layout *tib,
                                  unsigned layers)
{
   if (!agx_g18_graphics_scratch(dev))
      return false;

   /* Attachmentless renders can record nr_samples == 0 or layers == 0 before
    * hk_queue.c clamps them to 1 at submit time. */
   const unsigned samples = MAX2(tib->nr_samples, 1u);
   const unsigned eff_layers = MAX2(layers, 1u);

   if (!agx_g18_graphics_scratch_wide(dev)) {
      return samples == 1u && eff_layers == 1u &&
             tib->tile_size == 32u * 32u &&
             (tib->sample_size_B == 0u || tib->sample_size_B == 8u);
   }

   const bool samples_ok = samples == 1u || samples == 2u || samples == 4u;
   const bool tile_ok = tib->tile_size == 16u * 16u ||
                        tib->tile_size == 32u * 16u ||
                        tib->tile_size == 32u * 32u;
   if (!samples_ok || !tile_ok)
      return false;

   const uint32_t eff_sample_size_B =
      tib->sample_size_B ? tib->sample_size_B : 8u;
   const uint64_t tile_bytes =
      (uint64_t)tib->tile_size * samples * eff_sample_size_B;
   const uint64_t max_tile_bytes = samples > 1u ? 98304u : 131072u;
   return tile_bytes <= max_tile_bytes;
}

static ATTRIBUTE_NOINLINE uint64_t
hk_g18g_upload_graphics_program_ranges(
   struct hk_cmd_buffer *cmd, struct hk_device *dev, struct hk_shader *s,
   struct hk_linked_shader *linked,
   const struct agx3_ioto_uniform_range *ranges, size_t range_count,
   bool note_resources, bool set_cmd_error)
{
   struct hk_agx3_g17p_graphics_program_desc desc;
   size_t capacity;

   if (!hk_g17p_graphics_program_desc_init(cmd, s, linked, ranges,
                                           range_count, &desc) ||
       !hk_agx3_g17g_graphics_program_bound(
          agx_chip_is_agx3d(dev->dev.chip) ? AGX_CHIP_G17G : dev->dev.chip,
          ranges, range_count, &capacity)) {
      if (set_cmd_error)
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return 0;
   }

   /* Room for the agx3d re-encoding: twice the G17G bound covers every
    * witness (agx_ioto_capacity). Callers refuse a longer program. */
   const size_t reserve_capacity =
      agx_chip_is_agx3d(dev->dev.chip) ? 2 * capacity : capacity;
   hk_cmd_buffer_retain_bo(cmd, linked->b.bo);
   if (s->b.info.rodata.size_16 != 0 || s->b.info.has_preamble)
      hk_cmd_buffer_retain_bo(cmd, s->bo);

   struct hk_ioto_reservation reservation;
   if (!hk_cmd_reserve_ioto_program(cmd, reserve_capacity,
                                     "G17G Ioto program", &reservation))
      return 0;
   desc.program_va = reservation.va;
   if (!agx_va_in_usc_window(&dev->dev, desc.program_va) ||
       !agx_va_in_usc_window(&dev->dev, desc.shader_va)) {
      if (set_cmd_error)
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return 0;
   }

   if (agx_chip_is_agx3d(dev->dev.chip)) {
      if (desc.scratch_size) {
         desc.scratch_size = ALIGN_POT(desc.scratch_size, 16u);
         const struct agx_tilebuffer_layout *tib =
            &cmd->state.gfx.render.tilebuffer;
         const unsigned layers = cmd->state.gfx.render.cr.layers;
         /* Colour-free (0-byte) renders share Apple's 8-byte SPECLM spelling
          * and promote sample_size_B to 8 when packing the G18 scratch render
          * command. */
         const bool tps_envelope_ok =
            desc.scratch_size <= (uint32_t)UINT16_MAX * 4u &&
            hk_g18_render_scratch_envelope_ok(&dev->dev, tib, layers);
         if (!tps_envelope_ok) {
            mesa_loge("hk: G18G scratch refused: scratch=%u sample_B=%u "
                      "tile=%u samples=%u layers=%u wide=%u",
                      desc.scratch_size, tib->sample_size_B, tib->tile_size,
                      tib->nr_samples, layers,
                      agx_g18_graphics_scratch_wide(&dev->dev));
            if (set_cmd_error)
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_FEATURE_NOT_PRESENT);
            return 0;
         }
      }
      if (note_resources && cmd->current_cs.gfx) {
         hk_g18_note_render_stage_resources(
            &cmd->current_cs.gfx->g18_render_resources, desc.fragment,
            desc.nr_gprs, desc.scratch_size,
            DIV_ROUND_UP(desc.compiler_d, 2u));
      }

      struct g18_gfx_cache *g18_gfx_cache = NULL;

      uint64_t range_addrs[AGX3D_IOTO_PATCH_MAX_RANGES];
      uint16_t range_sizes[AGX3D_IOTO_PATCH_MAX_RANGES];
      bool gcache_eligible = !desc.cprog_inputs &&
                             desc.constant_program.code_size == 0 &&
                             range_count <= AGX3D_IOTO_PATCH_MAX_RANGES;
      if (gcache_eligible) {
         for (unsigned r = 0; r < range_count; ++r) {
            range_addrs[r] = ranges[r].address;
            range_sizes[r] = ranges[r].size_halfs;
         }
         gcache_eligible = agx3d_ioto_ranges_patch_eligible(
            range_addrs, range_sizes, range_count);
      }
      if (gcache_eligible) {
         g18_gfx_cache = hk_g18_gfx_cache_get(sizeof(*g18_gfx_cache));
         gcache_eligible = g18_gfx_cache != NULL;
      }
      const uint8_t gkey_flags = hk_g18_gfx_key_flags(&desc);
      if (gcache_eligible) {
         const int hit = hk_g18_gfx_cache_find(
            g18_gfx_cache, &desc, ranges, range_addrs, range_sizes, range_count,
            gkey_flags, reserve_capacity);
         if (hit >= 0) {
            const struct g18_gfx_cache_entry *ce =
               &g18_gfx_cache->entries[hit];
            memcpy(reservation.map, g18_gfx_cache->bytes[hit], ce->len);
            agx3d_ioto_apply_range_patch((uint8_t *)reservation.map,
                                         &ce->patch, range_addrs);
            return hk_cmd_publish_ioto_program(cmd, &reservation, ce->len);
         }
      }

      struct hk_agx3_g17p_graphics_program program;
      struct agx3_g17p_graphics_program_template *g18_tmpl =
         gcache_eligible ? malloc(sizeof(*g18_tmpl)) : NULL;
      bool generated;
      if (g18_tmpl) {
         struct hk_agx3_g17p_graphics_program_desc tmpl_desc = desc;
         tmpl_desc.patchable = true;
         generated = hk_agx3_g18g_graphics_program_template_generate(
            &tmpl_desc, g18_tmpl);
      } else {
         generated = desc.scratch_size
            ? hk_agx3_g18g_graphics_program_generate_tps(&desc, &program)
            : hk_agx3_g17g_basic_graphics_program_generate(dev->dev.chip, &desc,
                                                           &program);
      }
      const uint8_t *src_bytes =
         g18_tmpl ? g18_tmpl->program.bytes : program.bytes;
      const uint16_t src_len =
         g18_tmpl ? g18_tmpl->program.length : program.length;
      if (!generated || src_len > capacity) {
         free(g18_tmpl);
         if (set_cmd_error)
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
         return 0;
      }

      /* G18G consumes the canonical GPU1 record re-encoded as agx3d. The
       * G17G program embeds no address of its own, so the longer text
       * stays position-independent (agx_ioto_capacity). */
      struct util_dynarray code;
      util_dynarray_init(&code, NULL);
      memcpy(util_dynarray_grow_bytes(&code, 1, src_len), src_bytes, src_len);
      const struct agx3_transcode_ioto ioto = {
         .api_program = true,
         .shader_gprs = desc.nr_gprs,
      };
      const char *why = NULL;
      unsigned at = 0;
      unsigned reloc_offsets[AGX3D_IOTO_PATCH_MAX_SITES];
      const bool use_relocs =
         g18_tmpl && g18_tmpl->relocation_count <= AGX3D_IOTO_PATCH_MAX_SITES;
      if (use_relocs) {
         for (unsigned k = 0; k < g18_tmpl->relocation_count; ++k)
            reloc_offsets[k] = (unsigned)g18_tmpl->relocations[k].offset;
      }
      const bool transcoded = use_relocs
         ? agx3_transcode_agx3d_ioto_with_offsets(
              &code, 0, &ioto, reloc_offsets, g18_tmpl->relocation_count, &why,
              &at)
         : agx3_transcode_agx3d_ioto(&code, 0, &ioto, &why, &at);
      const bool ok = transcoded && code.size <= reserve_capacity;
      if (!ok) {
         mesa_loge("hk: G18G Ioto program not re-encoded: %s at +0x%x",
                   why ? why : "longer than the reservation", at);
         util_dynarray_fini(&code);
         free(g18_tmpl);
         if (set_cmd_error)
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
         return 0;
      }
      const size_t published_size = code.size;
      if (gcache_eligible &&
          published_size <= sizeof(g18_gfx_cache->bytes[0])) {
         struct agx3d_ioto_range_patch patch;
         const bool patch_ok = use_relocs
            ? agx3d_ioto_build_reloc_patch(
                 code.data, published_size, reloc_offsets,
                 g18_tmpl->relocations, g18_tmpl->relocation_count, range_addrs,
                 range_sizes, range_count, &patch)
            : agx3d_ioto_build_range_patch(code.data, published_size,
                                           range_addrs, range_sizes,
                                           range_count, &patch);
         if (patch_ok) {
            hk_g18_gfx_cache_store(g18_gfx_cache, &desc, ranges, range_addrs,
                                   range_sizes, range_count, gkey_flags,
                                   code.data, published_size, &patch);
         }
      }
      free(g18_tmpl);
      memcpy(reservation.map, code.data, code.size);
      util_dynarray_fini(&code);
      return hk_cmd_publish_ioto_program(cmd, &reservation,
                                         published_size);
   }

   struct hk_agx3_g17p_graphics_program program;
   if (!hk_agx3_g17g_basic_graphics_program_generate(dev->dev.chip, &desc,
                                                     &program)) {
      if (set_cmd_error)
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return 0;
   }
   if (program.length > capacity) {
      if (set_cmd_error)
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return 0;
   }
   memcpy(reservation.map, program.bytes, program.length);
   return hk_cmd_publish_ioto_program(cmd, &reservation, program.length);
}

static ATTRIBUTE_NOINLINE uint64_t
hk_g18g_upload_graphics_program(struct hk_cmd_buffer *cmd,
                                struct hk_device *dev, struct hk_shader *s,
                                struct hk_linked_shader *linked)
{
   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   size_t range_count = 0;

   /* G17G retains its native uncached composer. G17P's new loader and
    * replay records describe a different instruction encoding. */
   if (!hk_g17p_basic_graphics_program_supported(cmd, s, linked) ||
       !hk_g17p_graphics_uniform_ranges(cmd, s, linked, cmd->state.gfx.root,
                                        ranges, &range_count, sources)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return 0;
   }

   const uint64_t prog = hk_g18g_upload_graphics_program_ranges(
      cmd, dev, s, linked, ranges, range_count, true, true);
   if (unlikely(prog && cmd->m5_superset.tracking &&
                s->info.stage == MESA_SHADER_FRAGMENT))
      hk_superset_capture_agx3_fs_ranges(cmd, ranges, range_count, prog);
   return prog;
}

static ATTRIBUTE_NOINLINE uint64_t
hk_agx3_upload_graphics_program_slow(
   struct hk_cmd_buffer *cmd, struct hk_device *dev, struct hk_shader *s,
   struct hk_linked_shader *linked,
   struct hk_graphics_ioto_cache_entry *cached, unsigned stage,
   unsigned slot, uint64_t root, const struct hk_shader *hw_vs, uint8_t flags)
{
   struct hk_graphics_state *agfx = &cmd->state.gfx;

   /* The admission below depends only on the shader and its linked
    * program for a hardware vertex stage (API VS, GS raster, or TES
    * raster), plus the tile-buffer spill state, the admitted fragment
    * layout, and the varying-coefficient inputs (topology, provoking
    * vertex, hardware vertex/mesh shader) for a fragment shader. An
    * earlier compact publication in this recording with the same inputs
    * was already admitted. */
   const bool spills = agx_tilebuffer_spills(&agfx->render.tilebuffer);
   const bool same_program =
      cached->admit.s == s && cached->admit.linked == linked;
   const bool vertex_admitted =
      same_program &&
      (s->info.stage == MESA_SHADER_VERTEX ||
       ((s->info.stage == MESA_SHADER_GEOMETRY ||
         s->info.stage == MESA_SHADER_TESS_EVAL) &&
        s->b.info.stage == MESA_SHADER_VERTEX));
   const bool fragment_admitted =
      same_program && s->info.stage == MESA_SHADER_FRAGMENT &&
      hk_g17p_basic_fragment_layout(dev, cmd) &&
      cached->admit.spills == spills &&
      cached->admit.topology == agfx->topology &&
      cached->admit.provoking == agfx->provoking && hw_vs &&
      cached->admit.hw_vs == hw_vs;
   if (!vertex_admitted && !fragment_admitted) {
      if (!hk_g17p_basic_graphics_program_supported(cmd, s, linked)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return 0;
      }
      cached->admit.s = s;
      cached->admit.linked = linked;
      cached->admit.spills = spills;
      cached->admit.topology = agfx->topology;
      cached->admit.provoking = agfx->provoking;
      cached->admit.hw_vs = hw_vs;
   }

   struct agx3_ioto_uniform_range
      loader_ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   size_t loader_range_count = 0;
   if (hk_g17p_graphics_uniform_ranges(cmd, s, linked, root, loader_ranges,
                                       &loader_range_count, sources)) {
      const uint64_t published = hk_ioto_publish_gfx_loader(
         cmd, s, linked, cached, loader_ranges, loader_range_count, sources);
      if (published) {
         hk_ioto_launch_record(cmd, stage, slot, s, linked, cached->loader,
                               flags, hw_vs, root, loader_ranges,
                               loader_range_count, sources);
         hk_g18_note_graphics_stage_program(cmd, dev, s, linked);
         return published;
      }
   }

   if (agx_chip_is_agx3d(dev->dev.chip) && !vk_command_buffer_has_error(&cmd->vk))
      return hk_g18g_upload_graphics_program(cmd, dev, s, linked);

   /* The loader path above covers every admitted program; a refused
    * range layout or loader leaves nothing to launch. */
   if (!vk_command_buffer_has_error(&cmd->vk)) {
      mesa_loge_once("%s graphics stage program refused: stage=%u "
                     "sets=%u ranges",
                     agx_chip_name(dev->dev.chip), (unsigned)s->info.stage,
                     s->info.set_count);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
   }
   return 0;
}

size_t
hk_agx2_vs_usc_max_size(const struct hk_shader *s)
{
   unsigned constant_push_ranges = DIV_ROUND_UP(s->b.info.rodata.size_16, 64);
   unsigned push_ranges = 2;
   unsigned stage_ranges = 3;

   return agx_usc_size(constant_push_ranges + push_ranges + stage_ranges + 4);
}

size_t
hk_agx2_pack_vs_usc_into(uint8_t *dst, size_t dst_size,
                         const struct hk_shader *s,
                         const struct hk_linked_shader *linked,
                         uint64_t root_ptr, uint64_t draw_params,
                         uint64_t draw_id_ptr, size_t *draw_params_off_out,
                         size_t *draw_id_off_out, unsigned *vbo_count_out)
{
   struct agx_usc_builder b = agx_usc_builder(dst, dst_size);
   unsigned count =
      DIV_ROUND_UP(BITSET_LAST_BIT(s->info.vs.attrib_components_read), 4);

   if (vbo_count_out)
      *vbo_count_out = count;

   if (count) {
      /* One USC uniform record covers at most 64 halves: 16 attribute
       * bases or 32 clamps. Beyond 16 attributes, split like
       * agx_usc_immediates() does for rodata. */
      hk_usc_uniform_split(
         &b, AGX_ABI_VUNI_VBO_BASE(0), 4 * count,
         root_ptr + hk_root_descriptor_offset(draw.attrib_base));

      hk_usc_uniform_split(
         &b, AGX_ABI_VUNI_VBO_CLAMP(count, 0), 2 * count,
         root_ptr + hk_root_descriptor_offset(draw.attrib_clamps));
   }

   if (draw_params) {
      if (draw_params_off_out)
         *draw_params_off_out = (size_t)(b.head - dst);
      agx_usc_uniform(&b, AGX_ABI_VUNI_FIRST_VERTEX(count), 4, draw_params);
   }

   if (draw_id_ptr) {
      if (draw_id_off_out)
         *draw_id_off_out = (size_t)(b.head - dst);
      agx_usc_uniform(&b, AGX_ABI_VUNI_DRAW_ID(count), 1, draw_id_ptr);
   }

   if (linked->sw_indexing) {
      agx_usc_uniform(&b, AGX_ABI_VUNI_VERTEX_PARAMS(count), 4,
                      root_ptr + hk_root_descriptor_offset(draw.vertex_params));
   }

   unsigned root_unif = AGX_ABI_VUNI_COUNT_VK(count);
   agx_usc_uniform(&b, root_unif, 4 * (1 + s->info.set_count), root_ptr);
   agx_usc_push_blob(&b, linked->usc.data, linked->usc.size);
   return (size_t)(b.head - dst);
}

bool
hk_agx2_build_vs_usc_template(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                              struct hk_linked_shader *linked,
                              bool uses_base_param, bool uses_draw_id,
                              uint8_t *stack_buf, size_t stack_buf_size,
                              struct hk_agx2_vs_usc_template *out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (agx_chip_command_stream_generation(dev->dev.chip) !=
       AGX_CS_GENERATION_AGX2) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   assert(s->info.stage == MESA_SHADER_VERTEX);
   const size_t max_size = hk_agx2_vs_usc_max_size(s);
   uint8_t *buf = max_size <= stack_buf_size ? stack_buf : malloc(max_size);
   if (!buf) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return false;
   }

   *out = (struct hk_agx2_vs_usc_template){
      .buf = buf,
      .has_draw_params = uses_base_param,
      .has_draw_id = uses_draw_id,
   };

   /* Non-zero aligned placeholders force emission of the per-draw uniform
    * records at deterministic offsets; each draw overwrites them before
    * copying to WC USC memory. */
   out->size = hk_agx2_pack_vs_usc_into(
      buf, max_size, s, linked, cmd->state.gfx.root,
      uses_base_param ? 4 : 0, uses_draw_id ? 4 : 0,
      &out->draw_params_off, &out->draw_id_off, &out->vbo_count);
   return true;
}

static ATTRIBUTE_NOINLINE uint64_t
hk_agx2_upload_usc_words(struct hk_cmd_buffer *cmd, struct hk_device *dev,
                         struct hk_shader *s, struct hk_linked_shader *linked)
{
   if (agx_chip_command_stream_generation(dev->dev.chip) !=
       AGX_CS_GENERATION_AGX2) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return 0;
   }

   mesa_shader_stage sw_stage = s->info.stage;

   size_t usc_size = hk_agx2_vs_usc_max_size(s);
   struct agx_ptr t = hk_pool_usc_alloc(cmd, usc_size, 64);
   if (!t.cpu)
      return 0;

   static_assert(offsetof(struct hk_root_descriptor_table, root_desc_addr) == 0,
                 "self-reflective");

   if (sw_stage == MESA_SHADER_VERTEX) {
      hk_agx2_pack_vs_usc_into(t.cpu, usc_size, s, linked, cmd->state.gfx.root,
                               cmd->state.gfx.draw_params,
                               cmd->state.gfx.draw_id_ptr, NULL, NULL, NULL);
      return agx_usc_addr(&dev->dev, t.gpu);
   }

   struct agx_usc_builder b = agx_usc_builder(t.cpu, usc_size);
   uint64_t root_ptr;

   if (sw_stage == MESA_SHADER_COMPUTE) {
      cmd->used_cs = true;
      const uint64_t constant_data =
         hk_cmd_upload_constants(cmd, s, MESA_SHADER_COMPUTE);
      if (s->data_size && !constant_data)
         return 0;
      if (cmd->state.cs.descriptors.root.cs.constant_data_addr != constant_data) {
         cmd->state.cs.descriptors.root.cs.constant_data_addr = constant_data;
         hk_root_mark_dirty(&cmd->state.cs.descriptors);
      }
      root_ptr = hk_cmd_buffer_upload_compute_root(cmd, s);
   } else {
      root_ptr = cmd->state.gfx.root;
   }

   unsigned root_unif = 0;
   if (sw_stage == MESA_SHADER_FRAGMENT) {
      if (agx_tilebuffer_spills(&cmd->state.gfx.render.tilebuffer)) {
         hk_usc_upload_spilled_rt_descs(&b, cmd);
      }

      if (hk_cmd_uses_blend_constant(cmd)) {
         agx_usc_uniform(
            &b, 4, 8,
            root_ptr + hk_root_descriptor_offset(draw.blend_constant));
      }

      /* The SHARED state is baked into linked->usc for non-fragment shaders. We
       * don't pass around the information to bake the tilebuffer layout.
       *
       * TODO: We probably could with some refactor.
       */
      agx_usc_push_packed(&b, SHARED, &cmd->state.gfx.render.tilebuffer.usc);
      root_unif = AGX_ABI_FUNI_ROOT;
   }

   /* Address for the root and each set */
   agx_usc_uniform(&b, root_unif, 4 * (1 + s->info.set_count), root_ptr);

   agx_usc_push_blob(&b, linked->usc.data, linked->usc.size);
   const uint64_t addr = agx_usc_addr(&dev->dev, t.gpu);
   if (sw_stage == MESA_SHADER_FRAGMENT &&
       unlikely(cmd->m5_superset.tracking)) {
      cmd->m5_superset.last_root_ptr = root_ptr;
      cmd->m5_superset.last_uses_blend_constant =
         hk_cmd_uses_blend_constant(cmd);
      cmd->m5_superset.last_fs_program = addr;
      cmd->m5_superset.last_ranges_valid = true;
   }
   return addr;
}

static ATTRIBUTE_NOINLINE uint64_t
hk_agx3_upload_graphics_program(struct hk_cmd_buffer *cmd,
                                struct hk_device *dev, struct hk_shader *s,
                                struct hk_linked_shader *linked)
{
   if (unlikely(agx_chip_is_agx3d(dev->dev.chip))) {
      const uint32_t g18_scratch =
         linked ? MAX2(linked->b.scratch_size,
                       linked->b.agx3_spectpr_scratch_size)
                : 0;
      if (g18_scratch != 0 || s->b.info.has_preamble ||
          s->info.agx3_gen1_fragment_rq)
         return hk_g18g_upload_graphics_program(cmd, dev, s, linked);
   }
   if (s->info.stage == MESA_SHADER_VERTEX)
      cmd->state.gfx.lazy_vs_bypass.active = false;
   else if (s->info.stage == MESA_SHADER_FRAGMENT)
      hk_gfx_reset_fs_slices(&cmd->state.gfx);
   cmd->g17p_gfx_caches_used = true;
   s = hk_linked_shader_source(s, linked);
   const unsigned stage = s->info.stage == MESA_SHADER_FRAGMENT ? 1 : 0;
   struct hk_graphics_state *agfx = &cmd->state.gfx;
   struct hk_graphics_ioto_cache_entry *cached = &agfx->g17p_ioto[stage];
   const struct hk_shader *hw_vs =
      stage ? hk_bound_hw_vs_or_null(agfx) : NULL;
   const uint8_t flags = hk_ioto_launch_flags(cmd, s);
   const unsigned slot =
      hk_ioto_launch_find_slot(agfx, stage, linked, stage ? hw_vs : NULL);
   struct hk_ioto_launch *launch = &agfx->g17p_launch[stage][slot];
   if (likely(!s->info.agx3_gen1_fragment_rq &&
              hk_ioto_launch_matches(dev, cmd, stage, slot, s, linked, flags,
                                     hw_vs))) {
      const bool use_fs_root =
         stage && (launch->root_dirty_deps || launch->root_sets_only) &&
         agx_chip_agx3_path(dev->dev.chip);
      const uint64_t root =
         use_fs_root ? hk_agx3_fragment_root(cmd, s) : agfx->root;
      const uint64_t published =
         hk_ioto_launch_replay(cmd, launch, linked, cached, root);
      if (likely(published)) {
         if (stage) {
            if (!use_fs_root)
               hk_gfx_invalidate_fs_root(agfx);
            hk_gfx_note_lazy_fs_root(agfx, use_fs_root);
         }
         hk_g18_note_graphics_stage_program(cmd, dev, s, linked);
         return published;
      }
      if (vk_command_buffer_has_error(&cmd->vk))
         return 0;
   }

   const bool use_fs_root =
      stage && !s->info.agx3_gen1_fragment_rq &&
      agx_chip_agx3_path(dev->dev.chip);
   const uint64_t root =
      use_fs_root ? hk_agx3_fragment_root(cmd, s) : agfx->root;
   if (stage) {
      if (!use_fs_root)
         hk_gfx_invalidate_fs_root(agfx);
      hk_gfx_note_lazy_fs_root(agfx, use_fs_root);
   }
   const unsigned record_slot =
      hk_ioto_launch_select_record_slot(agfx, stage, linked,
                                        stage ? hw_vs : NULL);
   return hk_agx3_upload_graphics_program_slow(cmd, dev, s, linked, cached,
                                               stage, record_slot, root, hw_vs,
                                               flags);
}

/* Whether a lazy twin of the bound fragment shader may replace it at submit
 * (hk_cmd_note_fs_lazy_twin_site()). */
static bool
hk_gfx_fs_late_lazy(struct hk_cmd_buffer *cmd)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_api_shader *api = hk_bound_fs_obj(gfx);
   return !cmd->in_meta && api && api->late_desc_lazy_twin &&
          ((api->border_source &&
            hk_descriptor_state_may_need_late_border(&gfx->descriptors,
                                                     api->border_set_mask)) ||
           (api->minmax_source &&
            hk_descriptor_state_may_need_late_minmax(&gfx->descriptors,
                                                     api->minmax_set_mask)) ||
           api->min_lod_source || api->lod_bias_source ||
           api->long_texel_source || api->store_window_source);
}

bool
hk_agx3_fast_desc_rebind_programs(struct hk_cmd_buffer *cmd,
                                  struct hk_agx3_direct_draw_fast *fast,
                                  bool vb_base_changed, bool vb_clamp_changed,
                                  bool draw_params_changed,
                                  uint64_t current_fs_program,
                                  uint64_t *vs_prog_out, uint64_t *fs_prog_out,
                                  bool *uploaded_root_out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_shader *vs = hk_linked_shader_source(fast->hw_vs, fast->linked_vs);
   struct hk_shader *fs = hk_linked_shader_source(fast->fs, fast->linked_fs);
   const uint8_t vs_flags = hk_ioto_launch_flags(cmd, vs);
   const uint8_t fs_flags = hk_ioto_launch_flags(cmd, fs);
   const unsigned vs_slot =
      hk_ioto_launch_find_slot(gfx, 0, fast->linked_vs, NULL);
   const unsigned fs_slot =
      hk_ioto_launch_find_slot(gfx, 1, fast->linked_fs, fast->hw_vs);
   struct hk_ioto_launch *vs_launch = &gfx->g17p_launch[0][vs_slot];
   struct hk_ioto_launch *fs_launch = &gfx->g17p_launch[1][fs_slot];
   const bool launches_match =
      hk_ioto_launch_matches(dev, cmd, 0, vs_slot, vs, fast->linked_vs,
                             vs_flags, NULL) &&
      hk_ioto_launch_matches(dev, cmd, 1, fs_slot, fs, fast->linked_fs,
                             fs_flags, fast->hw_vs);

   const uint8_t eff_dirty = desc->root_change.dirty_mask;
   const bool other_non_sets = desc->root_change.other_non_sets_dirty;
   const bool sets_only_other =
      (eff_dirty & HK_ROOT_DIRTY_OTHER) != 0 && !other_non_sets;
   const uint8_t non_general_dirty =
      eff_dirty & (other_non_sets ? 0xffu : (uint8_t)~HK_ROOT_DIRTY_OTHER);
   bool need_root_upload;
   bool vs_need_update;
   bool fs_need_update;
   if (likely(launches_match)) {
      const bool vs_needs_root =
         vs_launch->root_dirty_deps == 0xff
            ? hk_root_dirty(desc)
            : (non_general_dirty & vs_launch->root_dirty_deps) != 0;
      const bool fs_needs_root =
         fs_launch->root_dirty_deps == 0xff
            ? hk_root_dirty(desc)
            : (non_general_dirty & fs_launch->root_dirty_deps) != 0;
      const struct hk_api_shader *vs_api =
         !cmd->in_meta && !gfx->shaders[MESA_SHADER_TESS_EVAL] &&
         !gfx->shaders[MESA_SHADER_GEOMETRY] && !gfx->shaders[MESA_SHADER_MESH]
            ? gfx->shaders[MESA_SHADER_VERTEX]
            : NULL;
      const bool vs_late_lazy =
         vs_api && vs_api->late_desc_lazy_twin &&
         ((vs_api->border_source &&
           hk_descriptor_state_may_need_late_border(desc, vs_api->border_set_mask)) ||
          (vs_api->minmax_source &&
           hk_descriptor_state_may_need_late_minmax(desc, vs_api->minmax_set_mask)) ||
          vs_api->min_lod_source || vs_api->lod_bias_source ||
          vs_api->long_texel_source || vs_api->store_window_source);
      const bool fs_late_lazy = hk_gfx_fs_late_lazy(cmd);
      need_root_upload = !fast->root_growth_ok || other_non_sets ||
                         vs_needs_root || fs_needs_root ||
                         ((vs_late_lazy || fs_late_lazy) && hk_root_dirty(desc));
      const uint16_t dirty_sets = desc->fast_sets_dirty | desc->uab_sets_mask;
      const bool dynbuf_may_change =
         (eff_dirty & HK_ROOT_DIRTY_DYNBUF) != 0 || sets_only_other ||
         other_non_sets;
      vs_need_update =
         vs_launch->recheck_ranges ||
         (need_root_upload && vs_launch->root_dirty_deps != 0) ||
         vs_needs_root || vb_base_changed || vb_clamp_changed ||
         draw_params_changed ||
         (vs_launch->reads_dynbuf && dynbuf_may_change) ||
         (vs_launch->set_mask & dirty_sets) != 0;
      fs_need_update =
         fs_launch->recheck_ranges ||
         (need_root_upload && fs_launch->root_dirty_deps != 0) ||
         fs_needs_root || (fs_launch->reads_dynbuf && dynbuf_may_change) ||
         (fs_launch->set_mask & dirty_sets) != 0;
   } else {
      need_root_upload = hk_root_dirty(desc) || !fast->root_growth_ok;
      vs_need_update = true;
      fs_need_update = true;
   }

   bool uploaded_root = false;
   uint64_t sets_slice_va = 0;
   if (need_root_upload &&
       (hk_root_dirty(desc) ||
        hk_root_upload_needs_growth(desc->uploaded_root_size,
                                    hk_gfx_root_descriptor_size(cmd)))) {
      const uint64_t new_root =
         hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      if (unlikely(!new_root))
         return false;
      gfx->root = new_root;
      hk_root_mark_clean(desc);
      uploaded_root = true;
   } else if (likely(launches_match)) {
      const unsigned sets_bytes = MAX2(
         vs_need_update && vs_launch->root_sets_only
            ? (unsigned)vs_launch->root_sets_only_bytes
            : 0u,
         fs_need_update && fs_launch->root_sets_only
            ? (unsigned)fs_launch->root_sets_only_bytes
            : 0u);
      if (sets_bytes) {
         const unsigned set_payload =
            sets_bytes > sizeof(uint64_t) ? sets_bytes - sizeof(uint64_t) : 0;
         const unsigned set_words = set_payload / sizeof(uint64_t);
         uint64_t slice_h =
            (gfx->root * UINT64_C(0x9e3779b97f4a7c15)) ^
            ((uint64_t)sets_bytes * UINT64_C(0xbf58476d1ce4e5b9));
         for (unsigned s = 0; s < set_words; ++s) {
            slice_h =
               (slice_h ^ (desc->root.sets[s] * UINT64_C(0xbf58476d1ce4e5b9))) *
               UINT64_C(0x94d049bb133111eb);
         }
         slice_h ^= slice_h >> 32;
         const unsigned set_idx =
            (unsigned)(slice_h >> 28) & (HK_AGX3_SETS_SLICE_CACHE_SETS - 1u);
         const uint32_t slice_tag = (uint32_t)slice_h;
         const unsigned base = set_idx * HK_AGX3_SETS_SLICE_CACHE_WAYS;
         uint32_t cur_gen = gfx->agx3_sets_slice_gen;
         if (likely(cur_gen != 0)) {
            for (unsigned w = 0; w < HK_AGX3_SETS_SLICE_CACHE_WAYS; ++w) {
               const unsigned slot = base + w;
               if (gfx->agx3_sets_slice[slot].gen == cur_gen &&
                   gfx->agx3_sets_slice[slot].tag == slice_tag &&
                   gfx->agx3_sets_slice[slot].root == gfx->root &&
                   gfx->agx3_sets_slice[slot].bytes == sets_bytes &&
                   (set_payload == 0 ||
                    memcmp(gfx->agx3_sets_slice[slot].sets, desc->root.sets,
                           set_payload) == 0)) {
                  sets_slice_va = gfx->agx3_sets_slice[slot].va;
                  if (w == 0)
                     gfx->agx3_sets_slice_lru |= (uint16_t)(1u << set_idx);
                  else
                     gfx->agx3_sets_slice_lru &= (uint16_t)~(1u << set_idx);
                  break;
               }
            }
         }
         if (!sets_slice_va) {
            struct agx_ptr sptr = hk_pool_alloc(cmd, sets_bytes, 8);
            if (unlikely(!sptr.cpu))
               return false;
            memcpy(sptr.cpu, &gfx->root, sizeof(uint64_t));
            if (set_payload)
               hk_copy_small_inline((uint8_t *)sptr.cpu + sizeof(uint64_t),
                                    desc->root.sets, set_payload);
            sets_slice_va = sptr.gpu;
            if (unlikely(!cur_gen)) {
               cur_gen = 1;
               gfx->agx3_sets_slice_gen = cur_gen;
               gfx->agx3_sets_slice_lru = 0;
               for (unsigned i = 0; i < HK_AGX3_SETS_SLICE_CACHE_SLOTS; ++i)
                  gfx->agx3_sets_slice[i].gen = 0;
            }
            unsigned way;
            if (gfx->agx3_sets_slice[base].gen != cur_gen)
               way = 0;
            else if (gfx->agx3_sets_slice[base + 1u].gen != cur_gen)
               way = 1;
            else
               way = (gfx->agx3_sets_slice_lru >> set_idx) & 1u;
            const unsigned slot = base + way;
            const bool was_empty = gfx->agx3_sets_slice[slot].gen != cur_gen;
            if (way == 0)
               gfx->agx3_sets_slice_lru |= (uint16_t)(1u << set_idx);
            else
               gfx->agx3_sets_slice_lru &= (uint16_t)~(1u << set_idx);
            if (was_empty &&
                gfx->agx3_sets_slice_count < HK_AGX3_SETS_SLICE_CACHE_SLOTS)
               gfx->agx3_sets_slice_count++;
            gfx->agx3_sets_slice[slot].gen = cur_gen;
            gfx->agx3_sets_slice[slot].tag = slice_tag;
            gfx->agx3_sets_slice[slot].va = sets_slice_va;
            gfx->agx3_sets_slice[slot].root = gfx->root;
            gfx->agx3_sets_slice[slot].bytes = (uint8_t)sets_bytes;
            if (set_payload)
               hk_copy_small_inline(gfx->agx3_sets_slice[slot].sets,
                                    desc->root.sets, set_payload);
            cmd->g17p_gfx_caches_used = true;
         }
      }
   }

   uint64_t vs_prog = fast->last_vs_program;
   if (vs_need_update) {
      vs_prog = likely(launches_match)
                   ? hk_ioto_launch_replay_ex(cmd, vs_launch, fast->linked_vs,
                                              &gfx->g17p_ioto[0], gfx->root,
                                              gfx->root,
                                              vs_launch->root_sets_only
                                                 ? sets_slice_va : 0)
                   : 0;
      if (unlikely(!vs_prog)) {
         if (vk_command_buffer_has_error(&cmd->vk))
            return false;
         if (!uploaded_root && hk_root_dirty(desc)) {
            const uint64_t new_root =
               hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
            if (unlikely(!new_root))
               return false;
            gfx->root = new_root;
            hk_root_mark_clean(desc);
            uploaded_root = true;
            sets_slice_va = 0;
            fs_need_update = true;
         }
         vs_prog = hk_upload_usc_words_internal(cmd, vs, fast->linked_vs);
      }
      if (unlikely(!vs_prog || (vs_prog & UINT64_C(0x3f)) != 0 ||
                   vs_prog >= (UINT64_C(1) << 48)))
         return false;
   }

   uint64_t fs_prog = current_fs_program;
   if (fs_need_update) {
      hk_gfx_reset_fs_slices(gfx);
      if (likely(launches_match)) {
         const bool use_fs_root =
            !sets_slice_va &&
            (fs_launch->root_dirty_deps || fs_launch->root_sets_only);
         const uint64_t fs_root =
            use_fs_root ? hk_agx3_fragment_root(cmd, fs) : gfx->root;
         fs_prog = hk_ioto_launch_replay_ex(
            cmd, fs_launch, fast->linked_fs, &gfx->g17p_ioto[1], fs_root,
            fs_root, fs_launch->root_sets_only ? sets_slice_va : 0);
         if (likely(fs_prog)) {
            if (!use_fs_root)
               hk_gfx_invalidate_fs_root(gfx);
            hk_gfx_note_lazy_fs_root(gfx, use_fs_root);
         }
      } else {
         fs_prog = 0;
      }
      if (unlikely(!fs_prog)) {
         if (vk_command_buffer_has_error(&cmd->vk))
            return false;
         if (!uploaded_root && hk_root_dirty(desc)) {
            const uint64_t new_root =
               hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
            if (unlikely(!new_root))
               return false;
            gfx->root = new_root;
            hk_root_mark_clean(desc);
            uploaded_root = true;
            sets_slice_va = 0;
            vs_prog = hk_upload_usc_words_internal(cmd, vs, fast->linked_vs);
            if (unlikely(!vs_prog || (vs_prog & UINT64_C(0x3f)) != 0 ||
                         vs_prog >= (UINT64_C(1) << 48)))
               return false;
         }
         fs_prog = hk_upload_usc_words_internal(cmd, fs, fast->linked_fs);
      }
      if (unlikely(!fs_prog || (fs_prog & UINT64_C(0x3f)) != 0 ||
                   fs_prog >= (UINT64_C(1) << 48)))
         return false;
   }

   hk_g18_note_graphics_stage_program(cmd, dev, vs, fast->linked_vs);
   hk_g18_note_graphics_stage_program(cmd, dev, fs, fast->linked_fs);
   *vs_prog_out = vs_prog;
   *fs_prog_out = fs_prog;
   *uploaded_root_out = uploaded_root;
   return true;
}

static inline uint64_t
hk_upload_usc_words_internal(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                             struct hk_linked_shader *linked)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (likely(agx_chip_agx3_path(dev->dev.chip)))
      return hk_agx3_upload_graphics_program(cmd, dev, s, linked);

   return hk_agx2_upload_usc_words(cmd, dev, s, linked);
}

uint64_t
hk_agx3_try_push_only_vs_program(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                                 struct hk_linked_shader *linked)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;

   s = hk_linked_shader_source(s, linked);
   if (!agx_chip_agx3_path(dev->dev.chip) ||
       s->info.stage != MESA_SHADER_VERTEX || s->info.agx3_gen1_fragment_rq ||
       !gfx->root || gfx->g17p_hoisted_preamble_va ||
       !hk_root_bypass_dirty(desc))
      return 0;

   const unsigned slot = hk_ioto_launch_find_slot(gfx, 0, linked, NULL);
   struct hk_ioto_launch *launch = &gfx->g17p_launch[0][slot];
   const uint8_t flags = hk_ioto_launch_flags(cmd, s);
   if (!hk_ioto_launch_matches(dev, cmd, 0, slot, s, linked, flags, NULL) ||
       !launch->root_bypass_ok || !launch->loader)
      return 0;

   if (launch->has_general_root &&
       !hk_root_reads_ignore_dirty(s->info.agx3_root_reads,
                                   s->info.agx3_dynbuf_reads,
                                   s->info.agx3_push_read_dwords, desc))
      return 0;

   if (hk_ioto_launch_inlines_push(cmd, launch)) {
      const uint64_t published = hk_ioto_inline_push_loader_publish(
         cmd, linked, &gfx->g17p_ioto[0], launch->inline_push_loader,
         desc->root.push, gfx->g17p_draw_params_value);
      if (published)
         hk_g18_note_graphics_stage_program(cmd, dev, s, linked);
      return published;
   }

   const uint8_t dirty_mask = desc->root_change.dirty_mask;
   const struct hk_api_shader *vs_api = gfx->shaders[MESA_SHADER_VERTEX];
   const bool vs_late_lazy =
      !cmd->in_meta && !gfx->shaders[MESA_SHADER_TESS_EVAL] &&
      !gfx->shaders[MESA_SHADER_GEOMETRY] && !gfx->shaders[MESA_SHADER_MESH] &&
      vs_api && vs_api->late_desc_lazy_twin &&
      ((vs_api->border_source &&
        hk_descriptor_state_may_need_late_border(desc, vs_api->border_set_mask)) ||
       (vs_api->minmax_source &&
        hk_descriptor_state_may_need_late_minmax(desc, vs_api->minmax_set_mask)) ||
       vs_api->min_lod_source || vs_api->lod_bias_source ||
       vs_api->long_texel_source || vs_api->store_window_source);
   if (vs_late_lazy &&
       (dirty_mask & ~(HK_ROOT_DIRTY_PUSH | HK_ROOT_DIRTY_VB_BASE |
                       HK_ROOT_DIRTY_VB_CLAMP)))
      return 0;
   const unsigned count = launch->count;
   uint32_t vb_base_B = 0;
   uint32_t vb_clamp_B = 0;
   if (dirty_mask & (HK_ROOT_DIRTY_VB_BASE | HK_ROOT_DIRTY_VB_CLAMP)) {
      for (unsigned i = 0; i < count; ++i) {
         if (launch->source[i] == HK_IOTO_RANGE_SOURCE_ATTRIB_BASE &&
             (dirty_mask & HK_ROOT_DIRTY_VB_BASE))
            vb_base_B = 2u * launch->size_halfs[i];
         else if (launch->source[i] == HK_IOTO_RANGE_SOURCE_ATTRIB_CLAMP &&
                  (dirty_mask & HK_ROOT_DIRTY_VB_CLAMP))
            vb_clamp_B = 2u * launch->size_halfs[i];
      }
   }

   const uint32_t push_B =
      (dirty_mask & HK_ROOT_DIRTY_PUSH) ? launch->push_size_B : 0;
   if (push_B && (unsigned)launch->push_min_B + push_B > HK_MAX_PUSH_SIZE)
      return 0;

   uint64_t vb_base_va = 0;
   uint64_t vb_clamp_va = 0;
   uint64_t push_slice_va = 0;
   const void *vb_base_cpu = NULL;
   const void *vb_clamp_cpu = NULL;
   const void *push_slice_cpu = NULL;
   const uint32_t total_upload_B = vb_base_B + vb_clamp_B + push_B;
   if (total_upload_B) {
      /* Pack all dirty narrow slices into one contiguous pool allocation so
       * they share a single base cluster in the Ioto patch plan. */
      struct agx_ptr up =
         hk_pool_alloc(cmd, total_upload_B, vb_base_B ? 8 : 4);
      if (!up.cpu)
         return 0;
      uint32_t off = 0;
      if (vb_base_B) {
         memcpy((uint8_t *)up.cpu + off, desc->root.draw.attrib_base, vb_base_B);
         vb_base_cpu = (uint8_t *)up.cpu + off;
         vb_base_va = up.gpu + off;
         off += vb_base_B;
      }
      if (vb_clamp_B) {
         memcpy((uint8_t *)up.cpu + off, desc->root.draw.attrib_clamps,
                vb_clamp_B);
         vb_clamp_cpu = (uint8_t *)up.cpu + off;
         vb_clamp_va = up.gpu + off;
         off += vb_clamp_B;
      }
      if (push_B) {
         memcpy((uint8_t *)up.cpu + off, desc->root.push + launch->push_min_B,
                push_B);
         push_slice_cpu = (uint8_t *)up.cpu + off;
         push_slice_va = up.gpu + off;
      }
   }

   const uint64_t slice_origin =
      hk_root_descriptor_offset(push) + launch->push_min_B;
   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   for (unsigned i = 0; i < count; ++i) {
      uint64_t address;
      switch (launch->source[i]) {
      case HK_IOTO_RANGE_SOURCE_ROOT:
         address = gfx->root + launch->offset[i];
         break;
      case HK_IOTO_RANGE_SOURCE_ATTRIB_BASE:
         address = vb_base_va ? vb_base_va : gfx->root + launch->offset[i];
         break;
      case HK_IOTO_RANGE_SOURCE_ATTRIB_CLAMP:
         address = vb_clamp_va ? vb_clamp_va : gfx->root + launch->offset[i];
         break;
      case HK_IOTO_RANGE_SOURCE_PUSH:
         address = push_slice_va
                      ? push_slice_va + (launch->offset[i] - slice_origin)
                      : gfx->root + launch->offset[i];
         break;
      case HK_IOTO_RANGE_SOURCE_DRAW_PARAMS:
         address = gfx->draw_params;
         break;
      case HK_IOTO_RANGE_SOURCE_DRAW_ID:
         address = gfx->draw_id_ptr;
         break;
      case HK_IOTO_RANGE_SOURCE_SET: {
         const uint64_t base = desc->root.sets[launch->set[i]];
         address = base ? base + launch->offset[i] : AGX_ZERO_PAGE_ADDRESS;
         if (address & 3)
            return 0;
         break;
      }
      case HK_IOTO_RANGE_SOURCE_INDEXED:
         address = hk_ioto_launch_indexed_address(desc, launch, i);
         if (address & 3)
            return 0;
         break;
      case HK_IOTO_RANGE_SOURCE_BUFFER: {
         struct hk_buffer_address buffer;
         if (!hk_g17p_dma_buffer(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                 launch->set[i] == HK_IOTO_LAUNCH_ROOT_SET
                                    ? -1 : launch->set[i],
                                 launch->descriptor_B[i], &buffer) ||
             ALIGN_POT((uint64_t)buffer.size, 4) <
                launch->offset[i] + 2u * launch->size_halfs[i])
            return 0;
         address = buffer.base_addr + launch->offset[i];
         if (address & 3)
            return 0;
         break;
      }
      case HK_IOTO_RANGE_SOURCE_CONSTANT:
         address = launch->offset[i];
         break;
      default:
         return 0;
      }
      ranges[i] = (struct agx3_ioto_uniform_range){
         .start_halfs = launch->start_halfs[i],
         .size_halfs = launch->size_halfs[i],
         .address = address,
      };
   }

   const struct hk_ioto_gfx_loader *l =
      launch->bypass_loader ? launch->bypass_loader : launch->loader;
   uint64_t published;
   if (likely(hk_ioto_gfx_loader_fits(l, ranges))) {
      published = hk_ioto_gfx_loader_publish(cmd, linked, &gfx->g17p_ioto[0], l,
                                             ranges, count);
   } else {
      /* Split bypass ranges (e.g. root-resident attrib_base plus pool-resident
       * push constants) have a different cluster shape than the initial full-root
       * loader. Build or look up a matching loader once and cache it on launch. */
      published = hk_ioto_publish_gfx_loader(
         cmd, s, linked, &gfx->g17p_ioto[0], ranges, count, launch->source);
      if (published)
         launch->bypass_loader = gfx->g17p_ioto[0].loader;
   }
   if (published) {
      gfx->lazy_vs_bypass.vb_base_cpu = vb_base_cpu;
      gfx->lazy_vs_bypass.vb_base_B = vb_base_B;
      gfx->lazy_vs_bypass.vb_clamp_cpu = vb_clamp_cpu;
      gfx->lazy_vs_bypass.vb_clamp_B = vb_clamp_B;
      gfx->lazy_vs_bypass.push_cpu = push_slice_cpu;
      gfx->lazy_vs_bypass.push_min_B = launch->push_min_B;
      gfx->lazy_vs_bypass.push_size_B = push_B;
      gfx->lazy_vs_bypass.active = true;
      hk_g18_note_graphics_stage_program(cmd, dev, s, linked);
   }
   return published;
}

/* Point gfx->fs_root_slice at the current bytes of what the launch copies of
 * the root, uploading them unless the last copy holds them already. The copy
 * in the command buffer is never rewritten, so programs that read it stay
 * valid. False if out of memory. */
static bool
hk_agx3_fs_root_slice(struct hk_cmd_buffer *cmd,
                      const struct hk_ioto_launch *launch)
{
   return hk_agx3_fs_root_slice_ensure(cmd, &launch->fs_root_copy,
                                        launch->fs_root_header_B);
}

/* The fragment program for a draw that changed only bytes of the root that a
 * vertex launch can bypass (hk_root_bypass_dirty()). It reads what the shader
 * needs of the root from a copy, and the rest of its ranges resolve as they
 * would for a current root. gfx->root stays as uploaded, and dirty. 0, with the
 * published program unchanged, if the launch cannot do that. */
uint64_t
hk_agx3_try_root_bypass_fs_program(struct hk_cmd_buffer *cmd,
                                   struct hk_shader *s,
                                   struct hk_linked_shader *linked,
                                   const struct hk_shader *hw_vs)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_descriptor_state *desc = &gfx->descriptors;

   if (linked && linked->g17p_layout)
      s = linked->g17p_layout;
   s = hk_linked_shader_source(s, linked);
   if (!agx_chip_agx3_path(dev->dev.chip) ||
       s->info.stage != MESA_SHADER_FRAGMENT || s->info.agx3_gen1_fragment_rq ||
       s->info.agx3_combined_sampler_valid || !gfx->root ||
       !hk_root_bypass_dirty(desc))
      return 0;

   const unsigned slot = hk_ioto_launch_find_slot(gfx, 1, linked, hw_vs);
   struct hk_ioto_launch *launch = &gfx->g17p_launch[1][slot];
   if (!hk_ioto_launch_matches(dev, cmd, 1, slot, s, linked,
                               hk_ioto_launch_flags(cmd, s), hw_vs) ||
       !launch->root_bypass_ok || !launch->loader)
      return 0;

   /* A lazy twin finds its dynamic buffers in the uploaded root. */
   if ((desc->root_change.dirty_mask & HK_ROOT_DIRTY_DYNBUF) &&
       hk_gfx_fs_late_lazy(cmd))
      return 0;

   /* The dirty bytes add up until the next root upload, so draws that change
    * only what the vertex shader reads come here too, and use the last copy
    * and program again. */
   const bool slice = !hk_root_spans_empty(&launch->fs_root_copy) &&
                      (launch->fs_root_header_B ||
                       (desc->root_change.dirty_mask & HK_ROOT_DIRTY_PUSH));
   if (slice && unlikely(!hk_agx3_fs_root_slice(cmd, launch)))
      return 0;

   const uint64_t published = hk_ioto_launch_replay_ex(
      cmd, launch, linked, &gfx->g17p_ioto[1], gfx->root,
      slice ? gfx->fs_root_slice.root : gfx->root,
      slice ? gfx->fs_root_slice.header : 0);
   if (likely(published)) {
      hk_gfx_reset_fs_slices(gfx);
      gfx->fs_root_slice.launched = slice;
      hk_gfx_invalidate_fs_root(gfx);
      hk_gfx_note_lazy_fs_root(gfx, false);
      hk_g18_note_graphics_stage_program(cmd, dev, s, linked);
   }
   return published;
}

uint64_t
hk_agx3_try_blend_const_only_fs_program(struct hk_cmd_buffer *cmd,
                                        struct hk_shader *s,
                                        struct hk_linked_shader *linked,
                                        const struct hk_shader *hw_vs)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;

   if (linked && linked->g17p_layout)
      s = linked->g17p_layout;
   s = hk_linked_shader_source(s, linked);
   if (s->info.agx3_combined_sampler_valid)
      return 0;
   if (!agx_chip_agx3_path(dev->dev.chip) ||
       s->info.stage != MESA_SHADER_FRAGMENT || s->info.agx3_gen1_fragment_rq ||
       !gfx->root || !hk_cmd_uses_blend_constant(cmd) ||
       (linked && linked->g17p_blend_const_from_root) ||
       !hk_root_blend_const_only_dirty(desc))
      return 0;

   const unsigned slot = hk_ioto_launch_find_slot(gfx, 1, linked, hw_vs);
   struct hk_ioto_launch *launch = &gfx->g17p_launch[1][slot];
   const uint8_t flags = hk_ioto_launch_flags(cmd, s);
   if (!hk_ioto_launch_matches(dev, cmd, 1, slot, s, linked, flags, hw_vs) ||
       !launch->blend_const_bypass_ok || !launch->loader)
      return 0;

   struct agx_ptr blend_up =
      hk_pool_alloc(cmd, sizeof(desc->root.draw.blend_constant), 4);
   if (!blend_up.cpu || !blend_up.gpu || (blend_up.gpu & 3u) != 0)
      return 0;
   memcpy(blend_up.cpu, desc->root.draw.blend_constant,
          sizeof(desc->root.draw.blend_constant));
   const uint64_t blend_va = blend_up.gpu;

   const unsigned count = launch->count;
   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   for (unsigned i = 0; i < count; ++i) {
      uint64_t address;
      switch (launch->source[i]) {
      case HK_IOTO_RANGE_SOURCE_BLEND_CONST:
         address = blend_va;
         break;
      case HK_IOTO_RANGE_SOURCE_ROOT:
      case HK_IOTO_RANGE_SOURCE_PUSH:
      case HK_IOTO_RANGE_SOURCE_ATTRIB_BASE:
      case HK_IOTO_RANGE_SOURCE_ATTRIB_CLAMP:
         address = gfx->root + launch->offset[i];
         break;
      case HK_IOTO_RANGE_SOURCE_SET: {
         const uint64_t base = desc->root.sets[launch->set[i]];
         address = base ? base + launch->offset[i] : AGX_ZERO_PAGE_ADDRESS;
         if (address & 3)
            return 0;
         break;
      }
      case HK_IOTO_RANGE_SOURCE_BUFFER: {
         struct hk_buffer_address buffer;
         if (!hk_g17p_dma_buffer(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                 launch->set[i] == HK_IOTO_LAUNCH_ROOT_SET
                                    ? -1 : launch->set[i],
                                 launch->descriptor_B[i], &buffer) ||
             ALIGN_POT((uint64_t)buffer.size, 4) <
                launch->offset[i] + 2u * launch->size_halfs[i])
            return 0;
         address = buffer.base_addr + launch->offset[i];
         if (address & 3)
            return 0;
         break;
      }
      case HK_IOTO_RANGE_SOURCE_CONSTANT:
         address = launch->offset[i];
         break;
      default:
         return 0;
      }
      ranges[i] = (struct agx3_ioto_uniform_range){
         .start_halfs = launch->start_halfs[i],
         .size_halfs = launch->size_halfs[i],
         .address = address,
      };
   }

   const struct hk_ioto_gfx_loader *l =
      launch->bypass_loader ? launch->bypass_loader : launch->loader;
   uint64_t published;
   if (likely(hk_ioto_gfx_loader_fits(l, ranges))) {
      published = hk_ioto_gfx_loader_publish(cmd, linked, &gfx->g17p_ioto[1], l,
                                             ranges, count);
   } else {
      published = hk_ioto_publish_gfx_loader(
         cmd, s, linked, &gfx->g17p_ioto[1], ranges, count, launch->source);
      if (published)
         launch->bypass_loader = gfx->g17p_ioto[1].loader;
   }
   if (published) {
      hk_gfx_reset_fs_slices(gfx);
      gfx->lazy_fs_blend_cpu = blend_up.cpu;
      hk_gfx_invalidate_fs_root(gfx);
      hk_gfx_note_lazy_fs_root(gfx, false);
      hk_g18_note_graphics_stage_program(cmd, dev, s, linked);
   }
   return published;
}

uint64_t
hk_upload_usc_words(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                    struct hk_linked_shader *linked)
{
   /* A linked program may launch with its own uniform layout or borrowed
    * source shader (e.g. dev->null_fs for pure no-op fragment draws). */
   s = hk_linked_shader_source(s, linked);
   if (s->info.stage == MESA_SHADER_VERTEX)
      cmd->state.gfx.lazy_vs_bypass.active = false;
   else if (s->info.stage == MESA_SHADER_FRAGMENT)
      hk_gfx_reset_fs_slices(&cmd->state.gfx);
   return hk_upload_usc_words_internal(cmd, s, linked);
}

uint64_t
hk_superset_upload_fs_program(struct hk_cmd_buffer *cmd, struct hk_device *dev,
                              struct hk_shader *s,
                              struct hk_linked_shader *linked,
                              const struct hk_m5_superset_fs_site *site)
{
   if (!s || !linked || !site)
      return 0;
   if (linked->g17p_layout)
      s = linked->g17p_layout;
   s = hk_linked_shader_source(s, linked);
   if (s->info.stage != MESA_SHADER_FRAGMENT)
      return 0;

   if (!agx_chip_agx3_path(dev->dev.chip)) {
      if (agx_tilebuffer_spills(&cmd->state.gfx.render.tilebuffer))
         return 0;
      const size_t usc_size = hk_agx2_vs_usc_max_size(s);
      struct agx_ptr t = hk_pool_usc_alloc(cmd, usc_size, 64);
      if (!t.cpu)
         return 0;
      struct agx_usc_builder b = agx_usc_builder(t.cpu, usc_size);
      if (site->uses_blend_constant) {
         agx_usc_uniform(
            &b, 4, 8,
            site->root_ptr + hk_root_descriptor_offset(draw.blend_constant));
      }
      agx_usc_push_packed(&b, SHARED, &cmd->state.gfx.render.tilebuffer.usc);
      agx_usc_uniform(&b, AGX_ABI_FUNI_ROOT, 4 * (1 + s->info.set_count),
                      site->root_ptr);
      agx_usc_push_blob(&b, linked->usc.data, linked->usc.size);
      return agx_usc_addr(&dev->dev, t.gpu);
   }

   if (site->range_count > HK_AGX3_G17P_GRAPHICS_MAX_RANGES)
      return 0;

   if (agx_chip_is_agx3d(dev->dev.chip)) {
      const uint32_t g18_scratch =
         MAX2(linked->b.scratch_size, linked->b.agx3_spectpr_scratch_size);
      if (g18_scratch != 0 || s->b.info.has_preamble ||
          s->info.agx3_gen1_fragment_rq) {
         return hk_g18g_upload_graphics_program_ranges(
            cmd, dev, s, linked, site->ranges, site->range_count, false, false);
      }
   }

   struct hk_graphics_ioto_cache_entry tmp_cached = {0};
   uint64_t prog = hk_ioto_publish_gfx_loader(
      cmd, s, linked, &tmp_cached, site->ranges, site->range_count, NULL);
   if (!prog && agx_chip_is_agx3d(dev->dev.chip) &&
       !vk_command_buffer_has_error(&cmd->vk)) {
      prog = hk_g18g_upload_graphics_program_ranges(
         cmd, dev, s, linked, site->ranges, site->range_count, false, false);
   }
   return prog;
}

uint64_t
hk_lazy_twin_upload_agx2_fs_usc(struct hk_device *dev,
                                struct hk_lazy_twin_patch_alloc *alloc,
                                const struct hk_shader *s,
                                const struct hk_linked_shader *linked,
                                uint64_t root_ptr,
                                const struct hk_lazy_twin_site *site)
{
   const size_t usc_size = hk_agx2_vs_usc_max_size(s);
   struct agx_ptr t = hk_lazy_twin_patch_alloc_bytes(alloc, usc_size, 64);
   if (!t.cpu)
      return 0;

   struct agx_usc_builder b = agx_usc_builder(t.cpu, usc_size);
   if (agx_tilebuffer_spills(&site->fs.tilebuffer)) {
      if (!site->fs.spilled_rt_descs_gpu)
         return 0;
      agx_usc_uniform(&b, 0, 4, site->fs.spilled_rt_descs_gpu);
   }
   if (site->fs.uses_blend_constant) {
      agx_usc_uniform(
         &b, 4, 8, root_ptr + hk_root_descriptor_offset(draw.blend_constant));
   }
   agx_usc_push_packed(&b, SHARED, &site->fs.tilebuffer.usc);
   agx_usc_uniform(&b, AGX_ABI_FUNI_ROOT, 4 * (1 + s->info.set_count), root_ptr);
   agx_usc_push_blob(&b, linked->usc.data, linked->usc.size);
   return agx_usc_addr(&dev->dev, t.gpu);
}

uint64_t
hk_lazy_twin_upload_agx3_graphics_program(
   struct hk_device *dev, struct hk_lazy_twin_patch_alloc *alloc,
   struct hk_shader *s, struct hk_linked_shader *linked, uint64_t root_ptr,
   const struct hk_root_descriptor_table *root_cpu,
   const struct hk_lazy_twin_site *site)
{
   if (linked && linked->g17p_layout)
      s = linked->g17p_layout;
   s = hk_linked_shader_source(s, linked);
   if (s->info.agx3_combined_sampler_valid)
      return 0;
   const bool fragment = s->info.stage == MESA_SHADER_FRAGMENT;
   const bool mesh = s->info.stage == MESA_SHADER_MESH;
   const bool native_mesh = mesh || s->info.stage == MESA_SHADER_TASK;
   const bool native_spills =
      fragment && agx_tilebuffer_spills(&site->fs.tilebuffer);
   const unsigned root_uniform = s->info.agx3_root_uniform;
   /* The uniform layout of hk_g17p_graphics_uniform_ranges(). */
   const unsigned texture_uniform_base =
      s->info.agx3_gen1_fragment_rq ? HK_NATIVE_QUERY_STATE_HALFS : 0;

   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   size_t count = 0;

   if (s->info.agx3_gen1_fragment_rq) {
      /* The block depends only on the device, so the one recorded for the
       * draw is right for the twin. A new one would come from cmd->pool,
       * which submission must not touch. */
      if (!site->rq_range.size_halfs)
         return 0;
      ranges[count++] = site->rq_range;
   }

   if (!fragment && !native_mesh) {
      const unsigned nr_attribs = DIV_ROUND_UP(
         BITSET_LAST_BIT(s->info.vs.attrib_components_read), 4);
      const unsigned uniform_base =
         (s->info.agx3_indexed_sampler_valid ? AGX_ABI_G17P_TEXTURE_POINTER_HALFS
                                             : 0) +
         texture_uniform_base;
      if (nr_attribs > AGX_MAX_VBUFS)
         return 0;
      const unsigned bases = uniform_base + AGX_ABI_VUNI_VBO_BASE(0);
      const unsigned clamps =
         uniform_base + AGX_ABI_VUNI_VBO_CLAMP(nr_attribs, 0);
      const struct agx_shader_info *info = &s->b.info;
      const bool known = !s->info.vs.use_prolog &&
                         info->agx3_root_uniform_usage_valid &&
                         info->agx3_uniform_halfs_valid;
      const unsigned words = ARRAY_SIZE(info->agx3_uniform_halfs);
      const unsigned base_count = hk_agx3_live_uniform_prefix(
         info->agx3_uniform_halfs, words, known, bases, nr_attribs, 4);
      const unsigned clamp_count = hk_agx3_live_uniform_prefix(
         info->agx3_uniform_halfs, words, known, clamps, nr_attribs, 2);
      if (nr_attribs && !root_ptr)
         return 0;
      if (base_count) {
         ranges[count++] = (struct agx3_ioto_uniform_range){
            .start_halfs = bases,
            .size_halfs = 4 * base_count,
            .address = root_ptr + hk_root_descriptor_offset(draw.attrib_base),
         };
      }
      if (clamp_count) {
         ranges[count++] = (struct agx3_ioto_uniform_range){
            .start_halfs = clamps,
            .size_halfs = 2 * clamp_count,
            .address = root_ptr + hk_root_descriptor_offset(draw.attrib_clamps),
         };
      }
      if (site->vs.draw_params) {
         ranges[count++] = (struct agx3_ioto_uniform_range){
            .start_halfs = uniform_base + AGX_ABI_VUNI_FIRST_VERTEX(nr_attribs),
            .size_halfs = 4,
            .address = site->vs.draw_params,
         };
      }
      if (site->vs.draw_id_ptr) {
         ranges[count++] = (struct agx3_ioto_uniform_range){
            .start_halfs = uniform_base + AGX_ABI_VUNI_DRAW_ID(nr_attribs),
            .size_halfs = 2,
            .address = site->vs.draw_id_ptr,
         };
      }
   } else if (fragment) {
      if (native_spills) {
         if (!site->fs.spilled_rt_descs_gpu || !linked->g17p_emrt_heap_base)
            return 0;
         ranges[count++] = (struct agx3_ioto_uniform_range){
            .start_halfs = linked->g17p_emrt_heap_base,
            .size_halfs = 4,
            .address = site->fs.spilled_rt_descs_gpu,
         };
      }
      if (linked->host_unif.n_out) {
         if (native_spills || !root_ptr)
            return 0;
         ranges[count++] = (struct agx3_ioto_uniform_range){
            .start_halfs = 0,
            .size_halfs = 2 * linked->host_unif.n_out,
            .address = root_ptr + hk_root_descriptor_offset(host_unif),
         };
      } else if (!linked->g17p_blend_const_from_root &&
                 site->fs.uses_blend_constant) {
         const uint16_t blend_base = linked->g17p_blend_constant_base
                                        ? linked->g17p_blend_constant_base
                                        : AGX_ABI_FUNI_BLEND_R;
         if (!root_ptr ||
             !hk_agx3_g17p_fragment_blend_constants_range(
                blend_base,
                root_ptr + hk_root_descriptor_offset(draw.blend_constant),
                &ranges[count]))
            return 0;
         count++;
      }
   }

   if (s->info.agx3_indexed_sampler_valid || native_spills) {
      if (!dev->sampled_images.base_va || !dev->samplers.table.bo ||
          !dev->rodata.indexed_heap_pointers ||
          count >= HK_AGX3_G17P_GRAPHICS_MAX_RANGES)
         return 0;
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = texture_uniform_base,
         .size_halfs = 8,
         .address = dev->rodata.indexed_heap_pointers,
      };
   }

   /* Which launch of the draw this record is. The twin may keep its root, and
    * with it this word, in other uniforms than the recorded program. */
   if (mesh && agx_chip_gen1_mesh(dev->dev.chip)) {
      if (root_uniform < 4 || !dev->rodata.mesh_launch_indices ||
          site->mesh.launch >= HK_MESH_LAUNCHES_MAX ||
          count >= HK_AGX3_G17P_GRAPHICS_MAX_RANGES)
         return 0;
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = root_uniform - 4,
         .size_halfs = 2,
         .address = dev->rodata.mesh_launch_indices + 4u * site->mesh.launch,
      };
   }

   bool effective_uses_root = s->info.agx3_uses_root;
   uint8_t live_set_count = s->info.set_count;
   if (!native_mesh &&
       (!fragment || (!s->info.agx3_gen1_fragment_rq &&
                      !linked->g17p_unrecorded_reads))) {
      if (s->b.info.agx3_root_uniform_usage_valid) {
         effective_uses_root = s->b.info.agx3_main_uses_root_uniform ||
                               (s->b.info.has_preamble &&
                                s->b.info.agx3_preamble_uses_root_uniform);
      }
      live_set_count = hk_agx3_g17p_graphics_live_set_count(
         s->b.info.agx3_uniform_halfs, ARRAY_SIZE(s->b.info.agx3_uniform_halfs),
         s->b.info.agx3_uniform_halfs_valid, root_uniform, s->info.set_count);
   }
   if (hk_agx3_g17p_graphics_needs_root(
          effective_uses_root, linked->g17p_prolog_uses_root, live_set_count)) {
      if (!root_ptr || count >= HK_AGX3_G17P_GRAPHICS_MAX_RANGES ||
          !hk_agx3_g17p_root_range(root_uniform, live_set_count, root_ptr,
                                   hk_shader_root_size(s), &ranges[count]))
         return 0;
      count++;
   }

   if (s->b.info.rodata.size_16 != 0) {
      const struct agx_rodata *rodata = &s->b.info.rodata;
      if (count >= HK_AGX3_G17P_GRAPHICS_MAX_RANGES || !s->bo || !s->bo->va ||
          !hk_agx3_g17p_rodata_range(
             rodata->base_uniform, rodata->size_16, hk_shader_rodata_base_va(s),
             hk_shader_rodata_offset(s), hk_shader_rodata_alloc_size(s),
             &ranges[count]))
         return 0;
      count++;
   }

   if (!hk_lazy_twin_dma_ranges(root_cpu,
                                s->info.stage == MESA_SHADER_VERTEX
                                   ? site->vs.set_sizes : NULL,
                                s, root_ptr, ranges,
                                HK_AGX3_G17P_GRAPHICS_MAX_RANGES, &count))
      return 0;

   if (native_mesh && agx_chip_g17_m5(dev->dev.chip)) {
      struct agx3_g17p_graphics_program_desc d =
         hk_m5_mesh_program_desc(dev, s, linked, ranges, count);
      size_t bound, written;
      if (!agx3_g17g_graphics_program_bound(dev->dev.chip, ranges, count,
                                            &bound))
         return 0;
      struct agx_ptr dst = hk_lazy_twin_patch_alloc_bytes(
         alloc, bound, AGX_IOTO_PROGRAM_ALIGNMENT);
      if (!dst.cpu)
         return 0;
      d.program_va = dst.gpu;
      if (!agx3_g17g_mesh_program_upload(dev->dev.chip, &d, !mesh, NULL,
                                         dst.cpu, bound, &written))
         return 0;
      hk_lazy_twin_patch_retain_bo(alloc, linked->b.bo);
      if (s->b.info.rodata.size_16)
         hk_lazy_twin_patch_retain_bo(alloc, s->bo);
      return dst.gpu;
   }

   const uint32_t pass_type = linked->b.fragment_control.opaque[0] >> 29;
   struct hk_agx3_g17p_graphics_program_desc desc = {
      .usc_clusters = dev->dev.params.num_clusters_total,
      .shader_va = linked->b.bo->va->addr + linked->b.entry_offset,
      .uniform_ranges = ranges,
      .uniform_range_count = count,
      .shader_binary_size = linked->b.size,
      .scratch_size = MAX3(linked->b.scratch_size,
                           mesh ? s->b.info.scratch_size : 0,
                           linked->b.agx3_spectpr_scratch_size),
      .threadgroup_memory_size_B = mesh ? s->b.info.local_size : 0,
      .nr_gprs = linked->b.nr_gprs,
      .compiler_d_valid = linked->b.g17p_compiler_d_valid,
      .compiler_d = linked->b.g17p_compiler_d,
      .fragment = fragment,
      .writes_sample_mask =
         fragment && (pass_type == AGX_PASS_TYPE_PUNCH_THROUGH ||
                      pass_type == AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH),
      .colour_classes = linked->b.g17p_colour_classes,
   };
   if (fragment) {
      desc.imageblock = (struct agx_ioto_g17p_imageblock){
         .sample_size_B =
            hk_agx3_fs_speclm_sample_size_B(dev, &site->fs.tilebuffer),
         .nr_samples = site->fs.tilebuffer.nr_samples,
         .tile_size_px = site->fs.tilebuffer.tile_size,
      };
      if (agx_chip_hal300_path(dev->dev.chip) &&
          desc.imageblock.nr_samples == 0 &&
          desc.imageblock.sample_size_B == 0)
         desc.imageblock.nr_samples = 1;
   }
   if (s->b.info.has_preamble) {
      if (!s->bo || !s->bo->va || s->code_size != s->b.info.binary_size ||
          !hk_shader_constant_program(s, &desc.constant_program))
         return 0;
      desc.constant_program.request_prelude =
         s->b.info.agx3_preamble_uniform_inputs;
      if (s->b.info.agx3_preamble_tps_inputs) {
         if (s->b.info.preamble_scratch_size <
             s->b.info.agx3_preamble_inputs.storage_bytes)
            return 0;
         desc.cprog_inputs = &s->b.info.agx3_preamble_inputs;
      }
   }

   if (agx_chip_is_agx3d(dev->dev.chip)) {
      if (desc.scratch_size) {
         desc.scratch_size = ALIGN_POT(desc.scratch_size, 16u);
         const bool envelope_ok =
            fragment
               ? hk_g18_render_scratch_envelope_ok(
                    &dev->dev, &site->fs.tilebuffer,
                    site->cs ? site->cs->cr.layers
                             : (site->fs.tilebuffer.layered ? 2u : 1u))
               : (site->cs && site->cs->tib.tile_size
                     ? hk_g18_render_scratch_envelope_ok(
                          &dev->dev, &site->cs->tib, site->cs->cr.layers)
                     : agx_g18_graphics_scratch(&dev->dev));
         const bool tps_envelope_ok =
            desc.scratch_size <= (uint32_t)UINT16_MAX * 4u && envelope_ok;
         if (!tps_envelope_ok)
            return 0;
      }

      desc.program_va = dev->dev.shader_base + 0x10000;
      struct hk_agx3_g17p_graphics_program program;
      const bool gen_ok = desc.scratch_size
         ? hk_agx3_g18g_graphics_program_generate_tps(&desc, &program)
         : hk_agx3_g17g_basic_graphics_program_generate(dev->dev.chip, &desc,
                                                        &program);
      if (!gen_ok)
         return 0;

      struct util_dynarray code;
      util_dynarray_init(&code, NULL);
      memcpy(util_dynarray_grow_bytes(&code, 1, program.length), program.bytes,
             program.length);
      const struct agx3_transcode_ioto ioto = {
         .api_program = true,
         .shader_gprs = desc.nr_gprs,
      };
      const char *why = NULL;
      unsigned at = 0;
      if (!agx3_transcode_agx3d_ioto(&code, 0, &ioto, &why, &at) ||
          code.size == 0) {
         util_dynarray_fini(&code);
         return 0;
      }
      struct agx_ptr dst = hk_lazy_twin_patch_alloc_bytes(
         alloc, code.size, AGX_IOTO_PROGRAM_ALIGNMENT);
      if (!dst.cpu || !agx_va_in_usc_window(&dev->dev, dst.gpu) ||
          !agx_va_in_usc_window(&dev->dev, desc.shader_va)) {
         util_dynarray_fini(&code);
         return 0;
      }
      memcpy(dst.cpu, code.data, code.size);
      util_dynarray_fini(&code);

      hk_lazy_twin_patch_retain_bo(alloc, linked->b.bo);
      if (s->b.info.rodata.size_16 || s->b.info.has_preamble)
         hk_lazy_twin_patch_retain_bo(alloc, s->bo);
      return dst.gpu;
   }

   struct agx3_g17p_graphics_program_template *t = malloc(sizeof(*t));
   if (!t)
      return 0;
   desc.program_va = dev->dev.shader_base + 0x10000;
   const bool gen_ok =
      hk_agx3_g17p_graphics_program_template_generate(dev->dev.chip, &desc, t);
   if (!gen_ok) {
      free(t);
      return 0;
   }

   const uint32_t orig_len = t->program.length;
   struct agx_ptr dst = hk_lazy_twin_patch_alloc_bytes(
      alloc, orig_len, AGX_IOTO_PROGRAM_ALIGNMENT);
   if (!dst.cpu) {
      free(t);
      return 0;
   }
   if (desc.constant_program.code_size &&
       !desc.constant_program.absolute_branch) {
      desc.program_va = dst.gpu;
      if (!hk_agx3_g17p_graphics_program_template_generate(dev->dev.chip, &desc,
                                                           t) ||
          t->program.length > AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE) {
         free(t);
         return 0;
      }
      if (t->program.length > orig_len) {
         dst = hk_lazy_twin_patch_alloc_bytes(alloc, t->program.length,
                                              AGX_IOTO_PROGRAM_ALIGNMENT);
         if (!dst.cpu) {
            free(t);
            return 0;
         }
         desc.program_va = dst.gpu;
         if (!hk_agx3_g17p_graphics_program_template_generate(dev->dev.chip,
                                                              &desc, t) ||
             t->program.length > AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE) {
            free(t);
            return 0;
         }
      }
   }
   memcpy(dst.cpu, t->program.bytes, t->program.length);
   free(t);

   hk_lazy_twin_patch_retain_bo(alloc, linked->b.bo);
   if (s->b.info.rodata.size_16 || s->b.info.has_preamble)
      hk_lazy_twin_patch_retain_bo(alloc, s->bo);
   return dst.gpu;
}

/* Per-thread cache of re-encoded G18G precompiled helper Ioto programs
 * (same TLS pattern as hk_g18_gfx_cache_get so initial-exec TLS stays tiny). */
static tss_t hk_g18_precomp_cache_key;
static once_flag hk_g18_precomp_cache_once = ONCE_FLAG_INIT;
static bool hk_g18_precomp_cache_key_valid;
static _Thread_local void *hk_g18_precomp_cache_tls;

static void
hk_g18_precomp_cache_key_init(void)
{
   hk_g18_precomp_cache_key_valid =
      tss_create(&hk_g18_precomp_cache_key, free) == thrd_success;
}

static void *
hk_g18_precomp_cache_get(size_t size)
{
   void *cache = hk_g18_precomp_cache_tls;
   if (cache)
      return cache;
   call_once(&hk_g18_precomp_cache_once, hk_g18_precomp_cache_key_init);
   if (!hk_g18_precomp_cache_key_valid)
      return NULL;
   cache = calloc(1, size);
   if (cache && tss_set(hk_g18_precomp_cache_key, cache) != thrd_success) {
      free(cache);
      cache = NULL;
   }
   hk_g18_precomp_cache_tls = cache;
   return cache;
}

static bool
hk_g18_prepare_precomp_launch(
   struct hk_cmd_buffer *cmd, enum libagx_program idx,
   struct agx_precompiled_shader *prog, const void *data, size_t data_size,
   struct agx3_compute_program *launch_out,
   struct drm_asahi_g18_compute_resources *res_out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const uint32_t scratch_bytes =
      MAX3(prog->info.scratch_size, prog->info.agx3_spectpr_scratch_size,
           prog->info.agx3_tps_size);
   const uint32_t max_spill = 1u << 16;
   const uint32_t shared_bytes =
      prog->info.local_size
         ? MAX2(256u, ALIGN_POT(prog->info.local_size * 4u, 64u))
         : 0;
   if (!prog->bo || !prog->info.main_size || !prog->info.nr_gprs ||
       prog->info.nr_preamble_gprs ||
       (scratch_bytes && !agx_g18_compute_resources(&dev->dev)) ||
       scratch_bytes > max_spill ||
       shared_bytes > 32768u ||
       (prog->info.rodata.size_16 && !prog->rodata_offset) ||
       (prog->info.printf_uniform &&
        prog->info.printf_uniform < AGX_ABI_AGX3_PRECOMP_ARG_HALFS) ||
       !prog->info.agx3_staging_known || !data || !data_size ||
       data_size > UINT16_MAX * 2u ||
       prog->entry_offset > UINT64_MAX - prog->ptr ||
       !prog->b.workgroup.x || !prog->b.workgroup.y ||
       !prog->b.workgroup.z) {
      mesa_loge("hk: refusing precompiled G18G program %u shape "
                "(preamble_gprs=%u scratch=%u tps=%u local=%u "
                "staging_known=%u)",
                idx, prog->info.nr_preamble_gprs, scratch_bytes,
                prog->info.agx3_tps_size, prog->info.local_size,
                prog->info.agx3_staging_known);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   const size_t printf_offset =
      prog->info.printf_uniform
         ? (size_t)(prog->info.printf_uniform -
                    AGX_ABI_AGX3_PRECOMP_ARG_HALFS) * 2
         : 0;
   const size_t upload_size =
      ALIGN_POT(prog->info.printf_uniform
                   ? MAX2(data_size, printf_offset + 8)
                   : data_size, 4);
   struct agx_ptr uploaded = hk_pool_alloc(cmd, upload_size, 4);
   if (!uploaded.cpu || upload_size / 2 > UINT16_MAX) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }
   memcpy(uploaded.cpu, data, data_size);
   memset((uint8_t *)uploaded.cpu + data_size, 0, upload_size - data_size);
   if (prog->info.printf_uniform)
      memcpy((uint8_t *)uploaded.cpu + printf_offset,
             &dev->dev.printf_buffer_address, sizeof(uint64_t));
   struct agx3_ioto_uniform_range ranges[2] = {0};
   unsigned range_count = 0;
   ranges[range_count++] = (struct agx3_ioto_uniform_range){
      .start_halfs = AGX_ABI_AGX3_PRECOMP_ARG_HALFS,
      .size_halfs = upload_size / 2,
      .address = uploaded.gpu,
   };
   if (prog->info.rodata.size_16) {
      ranges[range_count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = prog->info.rodata.base_uniform,
         .size_halfs = prog->info.rodata.size_16,
         .address = prog->ptr + prog->rodata_offset,
      };
   }

   struct g18_precomp_cache_key {
      uint64_t shader_va;
      uint32_t shader_binary_size;
      uint32_t scratch_size;
      uint32_t compiler_d;
      uint32_t threadgroup_memory_size_B;
      uint16_t nr_gprs;
      uint8_t flags;
      uint8_t range_count;
      uint16_t start_halfs[2];
      uint16_t size_halfs[2];
      uint32_t hi[2];
   };
   struct g18_precomp_cache_entry {
      struct g18_precomp_cache_key key;
      struct agx3d_ioto_range_patch patch;
      uint16_t len;
      uint8_t valid;
      uint8_t bytes[4096];
   };
   struct g18_precomp_cache {
      struct g18_precomp_cache_entry entries[32];
      unsigned next;
      uint8_t last;
   };

   const uint64_t shader_va = prog->ptr + prog->entry_offset;
   const uint32_t compiler_d = (uint32_t)prog->info.agx3_staging_halfs * 2u;
   const uint8_t pkey_flags = prog->info.agx3_staging_known ? 1u : 0u;
   uint64_t range_addrs[2] = {0};
   uint16_t range_sizes[2] = {0};
   for (unsigned r = 0; r < range_count; ++r) {
      range_addrs[r] = ranges[r].address;
      range_sizes[r] = ranges[r].size_halfs;
   }

   struct g18_precomp_cache *pcache = NULL;
   struct g18_precomp_cache_key pkey;
   bool pcache_eligible =
      agx3d_ioto_ranges_patch_eligible(range_addrs, range_sizes, range_count);
   if (pcache_eligible) {
      pcache = hk_g18_precomp_cache_get(sizeof(*pcache));
      pcache_eligible = pcache != NULL;
   }
   unsigned hit_slot = 0;
   bool cached_hit = false;
   if (pcache_eligible) {
      memset(&pkey, 0, sizeof(pkey));
      pkey.shader_va = shader_va;
      pkey.shader_binary_size = prog->info.main_size;
      pkey.scratch_size = scratch_bytes;
      pkey.compiler_d = compiler_d;
      pkey.threadgroup_memory_size_B = shared_bytes;
      pkey.nr_gprs = prog->info.nr_gprs;
      pkey.flags = pkey_flags;
      pkey.range_count = (uint8_t)range_count;
      for (unsigned r = 0; r < range_count; ++r) {
         pkey.start_halfs[r] = ranges[r].start_halfs;
         pkey.size_halfs[r] = range_sizes[r];
         pkey.hi[r] = (uint32_t)(range_addrs[r] >> 32);
      }
      const unsigned start = pcache->last & 31u;
      for (unsigned step = 0; step < 32; ++step) {
         const unsigned e = (start + step) & 31u;
         const struct g18_precomp_cache_entry *ce = &pcache->entries[e];
         if (ce->valid && ce->len > 0 &&
             ce->len <= AGX3_G17P_COMPUTE_PROGRAM_MAX_SIZE &&
             !memcmp(&ce->key, &pkey, sizeof(pkey)) &&
             agx3d_ioto_ranges_match_patch(&ce->patch, range_addrs,
                                           range_count)) {
            pcache->last = (uint8_t)e;
            hit_slot = e;
            cached_hit = true;
            break;
         }
      }
   }

   const uint32_t alloc_size = cached_hit
      ? pcache->entries[hit_slot].len
      : AGX3_G17P_COMPUTE_PROGRAM_MAX_SIZE;
   struct agx_ptr program_t =
      hk_pool_usc_alloc(cmd, alloc_size, AGX_IOTO_PROGRAM_ALIGNMENT);
   if (!program_t.cpu) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }
   if (!agx_va_in_usc_window(&dev->dev, program_t.gpu) ||
       !agx_va_in_usc_window(&dev->dev, shader_va)) {
      mesa_loge("hk: G18G helper %u: program %" PRIx64 " or entry %" PRIx64
                " outside the USC window (base %" PRIx64 ")",
                idx, (uint64_t)program_t.gpu, (uint64_t)shader_va,
                (uint64_t)dev->dev.shader_base);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return false;
   }

   if (cached_hit) {
      const struct g18_precomp_cache_entry *ce = &pcache->entries[hit_slot];
      if (cmd->uploader.usc.cpu_cached) {
         memcpy(program_t.cpu, ce->bytes, ce->len);
         agx3d_ioto_apply_range_patch(program_t.cpu, &ce->patch, range_addrs);
      } else {
         uint8_t patched[sizeof(ce->bytes)];
         memcpy(patched, ce->bytes, ce->len);
         agx3d_ioto_apply_range_patch(patched, &ce->patch, range_addrs);
         memcpy(program_t.cpu, patched, ce->len);
      }
   } else {
      const struct agx3_g17p_graphics_program_desc desc = {
         .program_va = program_t.gpu,
         .shader_va = shader_va,
         .uniform_ranges = ranges,
         .uniform_range_count = range_count,
         .shader_binary_size = prog->info.main_size,
         .scratch_size = scratch_bytes,
         .nr_gprs = prog->info.nr_gprs,
         .compiler_d_valid = prog->info.agx3_staging_known,
         .compiler_d = compiler_d,
         .threadgroup_memory_size_B = shared_bytes,
      };
      struct agx3_g17p_graphics_program generated;
      struct agx3_g17p_graphics_program_template *g18_tmpl =
         pcache_eligible ? malloc(sizeof(*g18_tmpl)) : NULL;
      bool gen_ok;
      if (g18_tmpl) {
         struct agx3_g17p_graphics_program_desc tmpl_desc = desc;
         tmpl_desc.patchable = true;
         gen_ok = agx3_g18g_compute_program_template_generate(&tmpl_desc,
                                                              g18_tmpl);
      } else {
         gen_ok = agx3_g18g_compute_program_generate(&desc, &generated);
      }
      const struct agx3_g17p_graphics_program *src_prog =
         g18_tmpl ? &g18_tmpl->program : &generated;
      if (!gen_ok || src_prog->length > AGX3_G17P_COMPUTE_PROGRAM_MAX_SIZE) {
         free(g18_tmpl);
         mesa_loge("hk: G18G compute program %u generation failed", idx);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return false;
      }
      struct util_dynarray code;
      util_dynarray_init(&code, NULL);
      memcpy(util_dynarray_grow_bytes(&code, 1, src_prog->length),
             src_prog->bytes, src_prog->length);
      const struct agx3_transcode_ioto ioto = {
         .api_program = true,
         .shader_gprs = prog->info.nr_gprs,
      };
      const char *why = NULL;
      unsigned at = 0;
      unsigned reloc_offsets[AGX3D_IOTO_PATCH_MAX_SITES];
      const bool use_relocs =
         g18_tmpl && g18_tmpl->relocation_count <= AGX3D_IOTO_PATCH_MAX_SITES;
      if (use_relocs) {
         for (unsigned k = 0; k < g18_tmpl->relocation_count; ++k)
            reloc_offsets[k] = (unsigned)g18_tmpl->relocations[k].offset;
      }
      const bool transcoded = use_relocs
         ? agx3_transcode_agx3d_ioto_with_offsets(
              &code, 0, &ioto, reloc_offsets, g18_tmpl->relocation_count, &why,
              &at)
         : agx3_transcode_agx3d_ioto(&code, 0, &ioto, &why, &at);
      const bool ok = transcoded && code.size > 0 &&
                      code.size <= AGX3_G17P_COMPUTE_PROGRAM_MAX_SIZE;
      if (!ok) {
         mesa_loge("hk: G18G compute program %u not re-encoded: %s at +0x%x",
                   idx, why ? why : "too long", at);
         util_dynarray_fini(&code);
         free(g18_tmpl);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return false;
      }
      if (pcache_eligible &&
          code.size <= sizeof(pcache->entries[0].bytes)) {
         struct agx3d_ioto_range_patch patch;
         const bool patch_ok = use_relocs
            ? agx3d_ioto_build_reloc_patch(
                 code.data, code.size, reloc_offsets, g18_tmpl->relocations,
                 g18_tmpl->relocation_count, range_addrs, range_sizes,
                 range_count, &patch)
            : agx3d_ioto_build_range_patch(code.data, code.size, range_addrs,
                                           range_sizes, range_count, &patch);
         if (patch_ok) {
            const unsigned slot = pcache->next++ & 31u;
            struct g18_precomp_cache_entry *ce = &pcache->entries[slot];
            ce->key = pkey;
            ce->patch = patch;
            ce->len = (uint16_t)code.size;
            memcpy(ce->bytes, code.data, code.size);
            ce->valid = 1;
            pcache->last = (uint8_t)slot;
         }
      }
      free(g18_tmpl);
      memcpy(program_t.cpu, code.data, code.size);
      struct hk_uploader *usc_up = &cmd->uploader.usc;
      if (usc_up->map && code.size < alloc_size &&
          usc_up->offset >= alloc_size &&
          (uint8_t *)program_t.cpu + alloc_size ==
             usc_up->map + usc_up->offset) {
         usc_up->offset -= (alloc_size - (uint32_t)code.size);
      }
      util_dynarray_fini(&code);
   }

   struct agx3_g17p_native_compute_program_desc bind_desc = {
      .chip = AGX_CHIP_G17G,
      .program_va = program_t.gpu,
      .shader_va = prog->ptr + prog->entry_offset,
   };
   if (!agx3_cdm_direct_template_sources_compute(false, false, false,
                                                 &bind_desc.launch_sources) ||
       !agx3_g17g_native_compute_program_bind(&bind_desc, launch_out)) {
      mesa_loge("hk: G18G compute program %u bind failed", idx);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }
   if (prog->info.local_size)
      launch_out->launch_template.word0 |= UINT32_C(1) << 23;

   const uint32_t main_scratch =
      MAX2(prog->info.scratch_size, prog->info.agx3_tps_size);
   *res_out = (struct drm_asahi_g18_compute_resources){
      .version = 2,
      .flags = 1u,
      .registers_16 = prog->info.nr_gprs,
      .scratch_bytes = main_scratch,
      .spectpr_scratch_bytes = prog->info.agx3_spectpr_scratch_size,
      .staging_16 = prog->info.agx3_staging_halfs,
      .local_bytes = shared_bytes,
      .imageblock_stride = prog->info.imageblock_stride,
      .local_size = {prog->b.workgroup.x, prog->b.workgroup.y,
                     prog->b.workgroup.z},
   };
   return true;
}

/* Allocates the root of the stream a G18 indirect launch runs and seeds it
 * with the no-op fallback launch, which libagx_g18_indirect_launch overwrites
 * on the GPU, followed by the zeroed bytes the hardware reads past the end of
 * a stream.
 *
 * The stream's current pointer ends at the launch, so the exact-extent clean
 * in hk_cmd_bo_clean_unlinked_streams() never reaches the zeroed bytes. Clean
 * them here when command memory is CPU-cached; publication fences. */
struct agx_ptr
hk_g18_indirect_stream_alloc(struct hk_cmd_buffer *cmd, const void *noop_tmpl,
                             size_t tmpl_size)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const size_t root_size = hk_cs_root_size(dev->dev.chip, true);
   assert(tmpl_size <= root_size &&
          HK_CS_SPACE_PADDING <= root_size - tmpl_size);
   struct agx_ptr root = hk_pool_cs_alloc(cmd, root_size, 1024);
   if (!root.cpu)
      return root;

   uint8_t *padding = (uint8_t *)root.cpu + tmpl_size;
   memcpy(root.cpu, noop_tmpl, tmpl_size);
   memset(padding, 0, HK_CS_SPACE_PADDING);
   if (hk_g17p_cached_cmd_memory(&dev->dev)) {
      util_flush_inval_range_no_fence(padding, HK_CS_SPACE_PADDING);
      cmd->uploader.streams.needs_clean = true;
   }
   return root;
}

bool
hk_g18_emit_indirect_launch(
   struct hk_cmd_buffer *cmd, struct hk_cs **target,
   const struct agx3_compute_program *launch, struct agx_grid grid,
   struct agx_workgroup local_size,
   const struct drm_asahi_g18_compute_resources *target_res,
   void **tmpl_cpu_out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (tmpl_cpu_out)
      *tmpl_cpu_out = NULL;
   if (!agx_is_indirect(grid) || !grid.ptr || !launch || !target || !target_res) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   /* Build the 48-byte direct CDM template (40B launch + 4B strong barrier +
    * 4B terminate) with 3D bits preserved; libagx_g18_indirect_launch clears
    * them when global_y < 2 && global_z < 2. */
   uint32_t tmpl[12] = {0};
   struct agx3_compute_dispatch_sink tmpl_sink = {
      .data = (uint8_t *)tmpl,
      .capacity = sizeof(tmpl),
   };
   const struct agx3_compute_direct_grid dummy_3d = {
      .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .size = {2, 2, 2},
      .local_size = {1, 1, 1},
      .dimensions = 3,
   };
   const bool sparse_xfer_dst = cmd->sync.xfer_dst.sparse_unmapped_dst ||
                                cmd->state.sparse_xfer_dst_recording;
   const bool flush_mem =
      hk_cmd_alias_scope(cmd) || cmd->state.sparse_ro_xfer_write ||
      sparse_xfer_dst || hk_cdm_opt_img_alias_active(dev) ||
      (dev->host_alias.dynamic &&
       p_atomic_read(&dev->ro_shadow_writable_live) != 0);
   uint8_t terminate[AGX3_CDM_STREAM_TERMINATE_SIZE];
   if (!agx3_g17g_native_compute_dispatch_append_ex(launch, &dummy_3d, 5,
                                                    flush_mem, &tmpl_sink) ||
       !agx3_cdm_stream_terminate_pack(dev->dev.chip, terminate) ||
       tmpl_sink.length != 44) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }
   memcpy((uint8_t *)tmpl + 44, terminate, sizeof(terminate));

   /* Build the 48-byte 1-thread no-op fallback launch for zero grids so G18
    * CDM never sees an empty or zero-dimension dispatch. */
   struct agx_precompiled_shader *noop_prog =
      agx_get_precompiled(&dev->bg_eot, LIBAGX_G18_NOOP);
   if (!noop_prog) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }
   struct agx_ptr scratch = hk_pool_alloc(cmd, 16, 16);
   if (!scratch.gpu) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }
   struct agx3_compute_program noop_launch;
   struct drm_asahi_g18_compute_resources noop_res;
   if (!hk_g18_prepare_precomp_launch(cmd, LIBAGX_G18_NOOP, noop_prog,
                                      &scratch.gpu, sizeof(scratch.gpu),
                                      &noop_launch, &noop_res))
      return false;
   noop_launch.launch_template.word0 &= UINT32_C(0xfff1ffff);

   uint32_t noop_tmpl[12] = {0};
   struct agx3_compute_dispatch_sink noop_sink = {
      .data = (uint8_t *)noop_tmpl,
      .capacity = sizeof(noop_tmpl),
   };
   const struct agx3_compute_direct_grid noop_direct = {
      .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .size = {1, 1, 1},
      .local_size = {1, 1, 1},
      .dimensions = 1,
   };
   if (!agx3_g17g_native_compute_dispatch_append(&noop_launch, &noop_direct, 5,
                                                 &noop_sink) ||
       noop_sink.length != 44) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }
   memcpy((uint8_t *)noop_tmpl + 44, terminate, sizeof(terminate));

   struct agx_ptr tmpl_mem = hk_pool_alloc(cmd, sizeof(tmpl), 16);
   const uint64_t tmpl_gpu = tmpl_mem.gpu;
   if (tmpl_mem.cpu) {
      memcpy(tmpl_mem.cpu, tmpl, sizeof(tmpl));
      if (!flush_mem && dev->host_alias.dynamic) {
         hk_cdm_note_alias_site_word(
            cmd, NULL, (uint32_t *)((uint8_t *)tmpl_mem.cpu + 40),
            HK_ALIAS_SITE_RO_SHADOW);
      }
   }
   const uint64_t noop_gpu =
      hk_pool_upload(cmd, noop_tmpl, sizeof(noop_tmpl), 16);
   if (!tmpl_mem.cpu || !tmpl_gpu || !noop_gpu) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }
   struct agx_ptr stream_mem =
      hk_g18_indirect_stream_alloc(cmd, noop_tmpl, sizeof(noop_tmpl));
   if (!stream_mem.cpu) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }

   const enum agx_barrier helper_barrier =
      AGX_BARRIER_ALL |
      (target == &cmd->current_cs.pre_gfx    ? AGX_PREGFX
       : target == &cmd->current_cs.post_gfx ? AGX_POSTGFX
                                             : 0);
   const uint8_t saved_overlap_class = cmd->state.pre_gfx_overlap_class;
   cmd->state.pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_NONE;
   libagx_g18_indirect_launch(cmd, agx_1d(1), helper_barrier, grid.ptr,
                              tmpl_gpu, noop_gpu, stream_mem.gpu, local_size.x,
                              local_size.y, local_size.z,
                              grid.mode == AGX_CDM_MODE_INDIRECT_LOCAL ? 1u : 0u);
   cmd->state.pre_gfx_overlap_class = saved_overlap_class;
   if (vk_command_buffer_has_error(&cmd->vk))
      return false;

   struct hk_cs *helper_cs = *target;
   struct hk_cs *exec_cs = hk_cs_create_at(cmd, true, stream_mem);
   if (!exec_cs) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return false;
   }
   if (target == &cmd->current_cs.pre_gfx && cmd->current_cs.gfx) {
      list_addtail(&exec_cs->node, &cmd->current_cs.gfx->node);
   } else {
      list_addtail(&exec_cs->node, &cmd->control_streams);
   }
   *target = exec_cs;
   hk_sync_stream_created(cmd, exec_cs, target, true);
   if (helper_cs) {
      exec_cs->sync.dep[HK_SYNC_CDM].cut =
         hk_sync_later(exec_cs->sync.dep[HK_SYNC_CDM].cut, helper_cs);
      exec_cs->sync.dep_ta[HK_SYNC_CDM].cut =
         hk_sync_later(exec_cs->sync.dep_ta[HK_SYNC_CDM].cut, helper_cs);
   }
   exec_cs->current = (uint8_t *)exec_cs->current + sizeof(tmpl);
   exec_cs->stats.cmds = 1;
   exec_cs->g18_dispatch_sealed = true;
   if (sparse_xfer_dst)
      exec_cs->sparse_xfer_dst_end_flush = true;
   if (target == &cmd->current_cs.pre_gfx && cmd->state.pre_gfx_reads_ro_shadow)
      exec_cs->reads_ro_shadow = true;

   struct drm_asahi_g18_compute_resources exec_res = *target_res;
   exec_res.registers_16 = MAX2(exec_res.registers_16, noop_res.registers_16);
   exec_res.scratch_bytes =
      MAX2(exec_res.scratch_bytes, noop_res.scratch_bytes);
   exec_res.spectpr_scratch_bytes =
      MAX2(exec_res.spectpr_scratch_bytes, noop_res.spectpr_scratch_bytes);
   exec_res.staging_16 = MAX2(exec_res.staging_16, noop_res.staging_16);
   if (grid.mode == AGX_CDM_MODE_INDIRECT_LOCAL) {
      exec_res.flags = (1u << 0) | (1u << 3);
      exec_res.local_size[0] = 0;
      exec_res.local_size[1] = 0;
      exec_res.local_size[2] = 0;
   } else {
      exec_res.flags = (1u << 0);
      exec_res.local_size[0] = local_size.x;
      exec_res.local_size[1] = local_size.y;
      exec_res.local_size[2] = local_size.z;
   }
   exec_cs->g18_compute_resources = exec_res;
   hk_cmd_buffer_retain_bo(cmd, noop_prog->bo);
   if (tmpl_cpu_out)
      *tmpl_cpu_out = tmpl_mem.cpu;
   return true;
}

void
hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                    enum agx_barrier barrier, enum libagx_program idx,
                    void *data, size_t data_size)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (agx_chip_native_agx3(dev->dev.chip)) {
      hk_dispatch_precomp_g17p(cmd, grid, barrier, idx, data, data_size);
      return;
   }

   if (agx_chip_g17_m5(dev->dev.chip)) {
      hk_dispatch_precomp_m5(cmd, grid, barrier, idx, data, data_size);
      return;
   }

   struct agx_precompiled_shader *prog = agx_get_precompiled(&dev->bg_eot, idx);
   if (!prog) {
      if (agx_chip_is_agx3d(dev->dev.chip))
         mesa_loge("missing precompiled helper %u on %s (barrier=%u)",
                   idx, agx_chip_name(dev->dev.chip), barrier);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   if (agx_chip_is_agx3d(dev->dev.chip)) {
      struct hk_cs **target =
         (barrier & AGX_POSTGFX)  ? &cmd->current_cs.post_gfx
         : (barrier & AGX_PREGFX) ? &cmd->current_cs.pre_gfx
                                  : &cmd->current_cs.cs;
      const bool indirect = agx_is_indirect(grid);
      const bool ind_local =
         indirect && grid.mode == AGX_CDM_MODE_INDIRECT_LOCAL;
      if (!indirect && (!grid.count[0] || !grid.count[1] || !grid.count[2]))
         return;
      if (indirect &&
          (!grid.ptr || (grid.ptr & 3) != 0 ||
           (grid.mode != AGX_CDM_MODE_INDIRECT_GLOBAL && !ind_local))) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }

      struct agx3_compute_program launch;
      struct drm_asahi_g18_compute_resources prog_res;
      if (!hk_g18_prepare_precomp_launch(cmd, idx, prog, data, data_size,
                                         &launch, &prog_res))
         return;

      if (*target && (*target)->imm_writes.size && !cmd->sync.pin_cs)
         hk_dispatch_imm_writes(cmd, *target);
      struct hk_cs *cs = hk_cmd_buffer_get_cs_general(cmd, target, true);
      if (!cs)
         return;
      hk_g18_prepare_cdm_launch(cmd, cs);
      if (!(barrier & (AGX_PREGFX | AGX_POSTGFX)))
         cs->render_pack_compute_internal = true;
      if (cs->compute_pair)
         hk_cs_invalidate_compute_pair(cs);

      hk_ensure_cs_has_space(cmd, cs, 0x200);
      struct agx3_compute_dispatch_sink sink = {
         .data = cs->current,
         .capacity = (size_t)((uint8_t *)cs->end - (uint8_t *)cs->current),
      };
      const uint32_t local[3] = {
         prog->b.workgroup.x, prog->b.workgroup.y, prog->b.workgroup.z,
      };
      const struct agx3_compute_direct_grid direct = {
         .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
         .size = {
            indirect ? 0u : grid.count[0],
            indirect ? 0u : grid.count[1],
            indirect ? 0u : grid.count[2],
         },
         .local_size = {local[0], local[1], local[2]},
         .dimensions =
            indirect ? 0
            : (grid.count[2] != 1 || local[2] != 1 ? 3
               : (grid.count[1] != 1 || local[1] != 1 ? 2 : 1)),
      };
      if (!indirect && prog->info.local_size && direct.size[1] < 2 &&
          direct.size[2] < 2)
         launch.launch_template.word0 &= UINT32_C(0xfff1ffff);
      const uint8_t cur_overlap_class = hk_cmd_pre_gfx_overlap_class(cmd);
      const bool cross_class_pending =
         (cs->pending_dgc_prep_flush && !cmd->state.dgc_prep_recording) ||
         (cs->pending_indirect_vdm_flush &&
          cur_overlap_class != HK_PRE_GFX_OVERLAP_VDM) ||
         (cs->pending_robust_index_flush &&
          cur_overlap_class != HK_PRE_GFX_OVERLAP_VDM) ||
         (cs->pending_pre_gfx_overlap_class != HK_PRE_GFX_OVERLAP_NONE &&
          cs->pending_pre_gfx_overlap_class != cur_overlap_class);
      if (cross_class_pending) {
         cs->overlap_precomp_end = NULL;
         if (!hk_cdm_visible_completion(dev) ||
             cs->current == cs->memory_flush_end) {
            if (!cmd->state.dgc_prep_recording)
               cs->pending_dgc_prep_flush = false;
            if (cur_overlap_class != HK_PRE_GFX_OVERLAP_VDM) {
               cs->pending_indirect_vdm_flush = false;
               cs->pending_robust_index_flush = false;
            }
            if (cs->pending_pre_gfx_overlap_class != cur_overlap_class)
               cs->pending_pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_NONE;
         }
      }
      const bool overlap =
         !indirect && (barrier & AGX_BARRIER_OVERLAP) &&
         !(barrier & AGX_BARRIER_ALL) && !HK_PERF(dev, FULLCDMBARRIER) &&
         prog_res.scratch_bytes <= HK_M5_OVERLAP_MAX_SCRATCH_B &&
         agx_chip_elide_app_dispatch_barrier(dev->dev.chip);
      void *saved_cur = NULL;
      if (overlap && cs->overlap_precomp_end &&
          cs->current == cs->overlap_precomp_end &&
          cs->current == cs->strong_flush_end &&
          cs->current != cs->alias_pin) {
         saved_cur = cs->current;
         cs->current = (uint8_t *)cs->current - AGX3_CDM_BARRIER_SIZE;
         sink.data = cs->current;
         sink.capacity += AGX3_CDM_BARRIER_SIZE;
         cs->strong_flush_end = NULL;
      }
      const bool will_seal = cs->stats.cmds + 1 >= HK_AGX3D_BATCH_LAUNCHES;
      const bool opt_img_writes = hk_cs_has_opt_img_alias_writes(cmd, cs);
      const bool launch_ro_shadow_buf =
         hk_libagx_may_write_ro_shadow_buf(cmd, idx);
      const bool ro_shadow_buf_writes =
         cs->may_write_ro_shadow_buf || launch_ro_shadow_buf;
      const bool sparse_xfer_dst = cs->has_unflushed_sparse_xfer_dst ||
                                   cmd->sync.xfer_dst.sparse_unmapped_dst ||
                                   cmd->state.sparse_xfer_dst_recording;
      const bool flush_mem =
         hk_cmd_alias_scope(cmd) || cmd->state.sparse_ro_xfer_write ||
         (will_seal && sparse_xfer_dst) ||
         (will_seal && hk_cdm_opt_img_alias_active(dev) && opt_img_writes) ||
         (will_seal && dev->host_alias.dynamic && ro_shadow_buf_writes &&
          p_atomic_read(&dev->ro_shadow_writable_live) != 0) ||
         (will_seal && cs->pending_gfx_visibility_alias) ||
         (will_seal && hk_cdm_visible_completion(dev) &&
          ((overlap && cs == cmd->current_cs.pre_gfx &&
            cmd->state.pre_gfx_overlap_class != HK_PRE_GFX_OVERLAP_NONE) ||
           cs->pending_dgc_prep_flush || cs->pending_indirect_vdm_flush ||
           cs->pending_robust_index_flush || cs->pre_gfx_needs_end_flush ||
           cs->pending_pre_gfx_overlap_class != HK_PRE_GFX_OVERLAP_NONE));
      const bool appended = indirect
         ? (ind_local
               ? agx3_g17g_native_indirect_compute_launch_append_ex(
                    &launch, grid.ptr, 5, flush_mem, &sink)
               : agx3_g17g_native_indirect_groups_compute_launch_append_ex(
                    &launch, grid.ptr, local, 5, flush_mem, &sink))
         : agx3_g17g_native_compute_dispatch_append_ex(&launch, &direct, 5,
                                                       flush_mem, &sink);
      if (!appended) {
         if (saved_cur) {
            cs->current = saved_cur;
            cs->strong_flush_end = saved_cur;
         }
         mesa_loge("hk: G18G compute program %u dispatch append failed", idx);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      if (ind_local) {
         prog_res.flags |= 1u << 3;
         prog_res.local_size[0] = 0;
         prog_res.local_size[1] = 0;
         prog_res.local_size[2] = 0;
      }
      uint8_t *after_launch = (uint8_t *)cs->current + sink.length;
      cs->strong_flush_end = after_launch;
      cs->memory_flush_end = flush_mem ? after_launch : NULL;
      cs->weak_barrier_end = NULL;
      cs->app_dispatch_end = NULL;
      cs->overlap_precomp_end =
         (overlap && !will_seal) ? after_launch : NULL;
      cs->query_copy_end = NULL;
      if (overlap && !will_seal && cs == cmd->current_cs.pre_gfx &&
          cmd->state.pre_gfx_overlap_class != HK_PRE_GFX_OVERLAP_NONE) {
         cs->pending_pre_gfx_overlap_class = cmd->state.pre_gfx_overlap_class;
      } else if (flush_mem) {
         cs->pending_dgc_prep_flush = false;
         cs->pending_indirect_vdm_flush = false;
         cs->pending_robust_index_flush = false;
         cs->pending_opt_img_alias_flush = false;
         cs->pre_gfx_needs_end_flush = false;
         cs->pending_pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_NONE;
      }
      if (flush_mem) {
         cs->has_unflushed_sparse_xfer_dst = false;
         cs->may_write_ro_shadow_buf = false;
         if (will_seal && sparse_xfer_dst)
            cs->sparse_xfer_dst_end_flush = true;
      } else if (launch_ro_shadow_buf) {
         cs->may_write_ro_shadow_buf = true;
      }
      hk_g18_merge_compute_resources(&cs->g18_compute_resources, &prog_res);
      if (will_seal) {
         if (!flush_mem && dev->host_alias.dynamic) {
            hk_cdm_note_alias_site_word(
               cmd, cs, (uint32_t *)(after_launch - AGX3_CDM_BARRIER_SIZE),
               (ro_shadow_buf_writes ? HK_ALIAS_SITE_RO_SHADOW : 0) |
                  (opt_img_writes ? HK_ALIAS_SITE_OPT_IMG : 0));
         }
         uint8_t terminate[AGX3_CDM_STREAM_TERMINATE_SIZE];
         if (!agx3_cdm_stream_terminate_pack(dev->dev.chip, terminate) ||
             sink.capacity - sink.length < sizeof(terminate)) {
            mesa_loge("hk: G18G compute program %u dispatch append failed",
                      idx);
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         memcpy(sink.data + sink.length, terminate, sizeof(terminate));
         sink.length += sizeof(terminate);
         cs->g18_dispatch_sealed = true;
      }
      cs->current = (uint8_t *)cs->current + sink.length;
      cs->stats.cmds++;
      hk_cmd_buffer_retain_bo(cmd, prog->bo);
      return;
   }

   struct hk_cs **target = (barrier & AGX_POSTGFX)  ? &cmd->current_cs.post_gfx
                           : (barrier & AGX_PREGFX) ? &cmd->current_cs.pre_gfx
                                                    : &cmd->current_cs.cs;

   struct hk_cs *cs = hk_cmd_buffer_get_cs_general(cmd, target, true);
   if (!cs)
      return;
   if (!(barrier & (AGX_PREGFX | AGX_POSTGFX)))
      cs->render_pack_compute_internal = true;

   struct agx_ptr t = hk_pool_usc_alloc(cmd, agx_usc_size(15), 64);
   uint64_t uploaded_data = hk_pool_upload(cmd, data, data_size, 4);

   agx_usc_words_precomp(t.cpu, &prog->b, uploaded_data, data_size);

   const bool allow_cs_defer =
      !agx_is_indirect(grid) && (barrier & AGX_BARRIER_OVERLAP) &&
      !(barrier & AGX_BARRIER_ALL) &&
      !(barrier & (AGX_PREGFX | AGX_POSTGFX)) &&
      cs == cmd->current_cs.cs && !HK_PERF(dev, FULLCDMBARRIER);
   const bool pure_global_store =
      allow_cs_defer && cmd->state.xfer_global_store_recording;
   if (cs == cmd->current_cs.cs && !pure_global_store) {
      if (cs->pending_ssbo_image_flush || cs->pending_gfx_visibility_flush)
         cmd->state.cs.cdm_barrier_pending = true;
      cmd->state.cs.cdm_barrier_full_needed = true;
      cmd->state.cs.cdm_barrier_war_only = false;
   }
   const uint8_t cur_overlap_class = hk_cmd_pre_gfx_overlap_class(cmd);
   const bool allow_pre_gfx_defer =
      (barrier & AGX_BARRIER_OVERLAP) && !(barrier & AGX_BARRIER_ALL) &&
      cs == cmd->current_cs.pre_gfx &&
      cur_overlap_class != HK_PRE_GFX_OVERLAP_NONE &&
      !HK_PERF(dev, FULLCDMBARRIER) && !cmd->in_meta &&
      agx_chip_is_agx2(dev->dev.chip);
   if (allow_pre_gfx_defer && cs->cdm_flush_pending) {
      const bool cross_class =
         (cs->pending_dgc_prep_flush && !cmd->state.dgc_prep_recording) ||
         ((cs->pending_indirect_vdm_flush || cs->pending_robust_index_flush) &&
          cur_overlap_class != HK_PRE_GFX_OVERLAP_VDM) ||
         (cs->pending_pre_gfx_overlap_class != HK_PRE_GFX_OVERLAP_NONE &&
          cs->pending_pre_gfx_overlap_class != cur_overlap_class);
      if (cross_class) {
         hk_ensure_cs_has_space(cmd, cs, AGX_CDM_BARRIER_LENGTH);
         hk_cdm_cache_flush(dev, cs);
      }
   }
   hk_dispatch_with_usc_launch(dev, cs, prog->b.launch,
                               agx_usc_addr(&dev->dev, t.gpu), grid,
                               prog->b.workgroup,
                               allow_cs_defer || allow_pre_gfx_defer);
   if (allow_pre_gfx_defer && cs->cdm_flush_pending) {
      cs->pending_pre_gfx_overlap_class = cur_overlap_class;
   }
   if (cs == cmd->current_cs.cs && !pure_global_store &&
       !cmd->state.xfer_global_store_recording &&
       cs->current != cs->strong_flush_end)
      hk_cdm_note_image_write(cmd, cs, true);
}

uint64_t
hk_apply_conditional_rendering(struct hk_cmd_buffer *cmd, uint64_t source,
                               uint32_t words, enum agx_barrier barrier)
{
   const struct hk_conditional_render_state *conditional =
      &cmd->state.conditional;

   if (!hk_conditional_render_is_active(conditional, cmd->in_meta,
                                         cmd->conditional_meta))
      return source;

   if (!source || !conditional->address || words == 0 ||
       words > HK_CONDITIONAL_RENDER_MAX_WORDS) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return 0;
   }

   const struct agx_ptr output =
      hk_pool_alloc(cmd, words * sizeof(uint32_t), 4);
   if (!output.gpu) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return 0;
   }

   hk_zclear_internal_begin(cmd);
   libagx_conditional_render(cmd, agx_1d(1), barrier, output.gpu, source,
                             conditional->address, words,
                             conditional->inverted);
   hk_zclear_internal_end(cmd);
   return vk_command_buffer_has_error(&cmd->vk) ? 0 : output.gpu;
}

static void
hk_cs_add_fragment_attachment_view(const struct hk_device *dev,
                                   struct hk_drm_attachment_set *set,
                                   const struct hk_image_view *view,
                                   VkImageAspectFlags aspect,
                                   uint32_t pass_layers,
                                   uint32_t remaining_views)
{
   if (!view)
      return;

   const struct hk_image *image =
      container_of(view->vk.image, struct hk_image, vk);
   const uint8_t image_plane =
      aspect == VK_IMAGE_ASPECT_COLOR_BIT
         ? view->planes[0].image_plane
         : hk_image_aspects_to_plane(image, aspect);
   if (image_plane >= image->plane_count) {
      set->complete = false;
      return;
   }

   const struct hk_image_plane *plane = &image->planes[image_plane];
   if (!plane->addr || !plane->layout.size_B) {
      set->complete = false;
      return;
   }

   const VkImageCreateFlags sparse_flags =
      VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
      VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
      VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
   const bool allow_narrow =
      !image->ax03 && !(image->vk.create_flags & sparse_flags) &&
      view->vk.view_type != VK_IMAGE_VIEW_TYPE_3D &&
      pass_layers > 0 && pass_layers <= view->vk.layer_count;

   hk_drm_attachment_set_add_subresource(
      set, &plane->layout, plane->addr, view->vk.base_mip_level,
      view->vk.level_count, view->vk.base_array_layer, pass_layers,
      allow_narrow, dev->dev.params.max_attachments, remaining_views);
}

void
hk_cs_capture_fragment_attachments(const struct hk_device *dev,
                                   const struct hk_rendering_state *render,
                                   struct hk_cs *cs)
{
   /* Retain the image allocation spans now. A command buffer may contain
    * several VDM commands with different render state, while queue submission
    * happens only after all of them have been recorded. */
   struct hk_attachment_view_ref {
      struct hk_image_view *view;
      VkImageAspectFlags aspect;
   } views[(2 * HK_MAX_RTS) + 4];
   static_assert(ARRAY_SIZE(views) == HK_DRM_MAX_FRAGMENT_ATTACHMENTS,
                 "fragment attachment capture capacity");
   unsigned view_count = 0;

   /* Each retained span is a G17P fragment write range, and the kernel
    * encodes at most sixteen of them next to its own. Only a direct colour
    * resolve writes a resolve attachment during the pass; every other resolve
    * is a later meta pass that retains its own attachments. Eight multisample
    * targets and their resolve targets would otherwise overflow the table and
    * fail the submit. */
   const bool g17p = agx_chip_native_agx3(dev->dev.chip);
   const bool resolves_written = !g17p || render->g17p_direct_color_resolve;

   for (unsigned i = 0; i < render->color_att_count; ++i) {
      views[view_count++] = (struct hk_attachment_view_ref){
         .view = render->color_att[i].iview,
         .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
      };
      views[view_count++] = (struct hk_attachment_view_ref){
         .view = resolves_written ? render->color_att[i].resolve_iview : NULL,
         .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
      };
   }

   views[view_count++] = (struct hk_attachment_view_ref){
      .view = render->depth_att.iview,
      .aspect = VK_IMAGE_ASPECT_DEPTH_BIT,
   };
   views[view_count++] = (struct hk_attachment_view_ref){
      .view = g17p ? NULL : render->depth_att.resolve_iview,
      .aspect = VK_IMAGE_ASPECT_DEPTH_BIT,
   };
   views[view_count++] = (struct hk_attachment_view_ref){
      .view = render->stencil_att.iview,
      .aspect = VK_IMAGE_ASPECT_STENCIL_BIT,
   };
   views[view_count++] = (struct hk_attachment_view_ref){
      .view = g17p ? NULL : render->stencil_att.resolve_iview,
      .aspect = VK_IMAGE_ASPECT_STENCIL_BIT,
   };

   assert(view_count <= ARRAY_SIZE(views));
   const uint32_t pass_layers = render->view_mask
                                   ? util_last_bit(render->view_mask)
                                   : render->layer_count;
   unsigned remaining = 0;
   for (unsigned i = 0; i < view_count; ++i) {
      if (views[i].view)
         remaining++;
   }

   for (unsigned i = 0; i < view_count; ++i) {
      struct hk_image_view *view = views[i].view;
      if (!view)
         continue;
      remaining--;
      hk_cs_add_fragment_attachment_view(dev, &cs->fragment_attachments, view,
                                         views[i].aspect, pass_layers,
                                         remaining);
   }
}

void
hk_cs_add_direct_resolves(const struct hk_device *dev,
                          const struct hk_rendering_state *render,
                          struct hk_cs *cs)
{
   const uint32_t pass_layers = render->view_mask
                                   ? util_last_bit(render->view_mask)
                                   : render->layer_count;
   unsigned remaining = 0;
   for (uint32_t i = 0; i < render->color_att_count; ++i) {
      if (render->color_att[i].resolve_iview)
         remaining++;
   }

   /* Pass one could spend spare slots on separate metadata spans. If the
    * new resolves no longer fit, rebudget the complete resident set (also
    * includes inactive attachments retained from the first pass).
    */
   const unsigned limit = dev->dev.params.max_attachments;
   const unsigned cap = limit ? MIN2(limit, HK_DRM_MAX_FRAGMENT_ATTACHMENTS)
                              : HK_DRM_MAX_FRAGMENT_ATTACHMENTS;
   if (cs->fragment_attachments.count + remaining > cap) {
      hk_drm_attachment_set_init(&cs->fragment_attachments);
      hk_cs_capture_fragment_attachments(dev, render, cs);
      return;
   }

   for (uint32_t i = 0; i < render->color_att_count; ++i) {
      struct hk_image_view *res_view =
         render->color_att[i].resolve_iview;
      if (!res_view)
         continue;
      remaining--;
      hk_cs_add_fragment_attachment_view(
         dev, &cs->fragment_attachments, res_view,
         VK_IMAGE_ASPECT_COLOR_BIT, pass_layers, remaining);
   }
}

bool
hk_cs_init_graphics(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   uint8_t *map = cs->current;

   /* Even a clear-only stream needs a stable root alias before EndCommandBuffer.
    * Linked chunks acquire theirs in hk_cmd_buffer_emit_cs_jump. */
   if (hk_g17p_vdm_low_window_enabled(&dev->dev) &&
       !hk_g17p_vdm_compact(cmd, cs->addr))
      return false;

   hk_drm_attachment_set_init(&cs->fragment_attachments);

   /* Capture only the bytes of a single uncompressed color mip in a
    * single layer of an ordinary 2D image. Keep the normal pass packing keys intact. */
   if (agx_aurora_render_prior(&dev->dev) && render->color_att_count == 1 &&
       render->layer_count == 1 && !render->view_mask &&
       !render->depth_att.iview && !render->stencil_att.iview &&
       !render->color_att[0].resolve_iview && render->color_att[0].iview) {
      const struct hk_image_view *view = render->color_att[0].iview;
      const struct hk_image *img = container_of(view->vk.image, struct hk_image, vk);
      const struct hk_image_plane *plane = &img->planes[0];
      const struct ail_layout *l = &plane->layout;
      const unsigned level = view->vk.base_mip_level;
      const unsigned layer = view->vk.base_array_layer;
      if (img->plane_count == 1 && !img->ax03 && !img->swapchain_memory &&
          img->vk.image_type == VK_IMAGE_TYPE_2D && view->vk.layer_count == 1 &&
          layer < img->vk.array_layers && l->depth_px == img->vk.array_layers &&
          img->vk.samples == 1 && !plane->va && plane->mem && plane->addr &&
          !l->compressed && !l->sparse_residency && level < l->levels) {
         /* layer_stride_B is undefined for a single layer. Include the
          * padding through the next level or the end of this layer. */
         const uint64_t stride =
            l->depth_px > 1 ? l->layer_stride_B : l->size_B;
         const uint64_t start = l->level_offsets_B[level];
         const uint64_t end =
            level + 1 < l->levels ? l->level_offsets_B[level + 1] : stride;
         if (start < end && end <= stride &&
             stride <= l->size_B / (layer + 1ull) &&
             plane->addr <= UINT64_MAX - l->size_B) {
            cs->target_start = plane->addr + stride * layer + start;
            cs->target_size = end - start;
         }
      }
   }

   if (agx_uses_fragment_attachments(&dev->dev))
      hk_cs_capture_fragment_attachments(dev, render, cs);

   if (agx_chip_agx3_path(dev->dev.chip)) {
      /* The final VDM word stays zero when this selector is the
       * UINT32_MAX sentinel.  This reproduces m1n1's direct-triangle prefix. */
      cs->agx3_active_context_selector_valid = true;
      cs->agx3_raw_active_context_selector = UINT32_MAX;
   }

   cs->tib = render->tilebuffer;
   cs->agx3_fs_speclm_sample_size_B =
      hk_agx3_fs_speclm_sample_size_B(dev, &cs->tib);
   cs->area_x1 = render->area.offset.x + render->area.extent.width;
   cs->area_y1 = render->area.offset.y + render->area.extent.height;
   /* Attachmentless rendering defers its API sample count. Publish the
    * native one-sample no-imageblock profile in this control stream while
    * preserving the deferred count in render state. */
   if (agx_chip_hal300_path(dev->dev.chip) && !cs->tib.sample_size_B &&
       !cs->tib.nr_samples && !render->color_att_count &&
       !render->depth_att.iview && !render->stencil_att.iview)
      cs->tib.nr_samples = 1;
   if (agx_chip_g17_m5(dev->dev.chip)) {
      const struct hk_bg_eot *programs[] = {
         &render->cr.bg.main, &render->cr.bg.partial,
         &render->cr.eot.main, &render->cr.eot.partial,
      };
      cs->tile_resources = (struct drm_asahi_render_program){
         .stage = 1,
         .imageblock_bytes = cs->tib.tile_size * cs->tib.sample_size_B *
                             cs->tib.nr_samples,
         .multisample_bytes = cs->tib.nr_samples == 2
                                ? cs->tib.tile_size * cs->tib.sample_size_B / 4
                                : cs->tib.nr_samples == 4
                                     ? cs->tib.tile_size * cs->tib.sample_size_B
                                     : cs->tib.nr_samples == 8
                                          ? 4 * cs->tib.tile_size * cs->tib.sample_size_B
                                          : 0,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(programs); i++) {
         cs->tile_resources.primary_bytes = MAX2(cs->tile_resources.primary_bytes,
                                                  programs[i]->primary_storage_B);
         cs->tile_resources.secondary_bytes = MAX2(cs->tile_resources.secondary_bytes,
                                                    programs[i]->staging_storage_B);
      }
   }

   /* Assume this is not the first control stream of the render pass, so
    * initially use the partial background/EOT program and ZLS control.
    * hk_BeginRendering/hk_EndRendering will override.
    */
   cs->cr = render->cr;
   cs->cr.bg.main = render->cr.bg.partial;
   cs->cr.eot.main = render->cr.eot.partial;
   cs->cr.zls_control = render->cr.zls_control_partial;
   if ((render->flags & VK_RENDERING_RESUMING_BIT) && !render->zls_resume_cs)
      render->zls_resume_cs = cs;

   /* Conservative default for continuation/split streams where bg.main is
    * bg.partial: every bound colour attachment has live BG contents and cannot
    * be synthesized by constant epilog clear-fill. hk_begin_rendering()
    * overrides these on the first stream of a non-resuming pass. */
   uint8_t bound_color_mask = 0;
   for (uint32_t i = 0; i < render->color_att_count; ++i) {
      if (render->color_att[i].iview)
         bound_color_mask |= BITFIELD_BIT(i);
   }
   cs->bg_live_mask = bound_color_mask;
   cs->bg_clear_fill_rt = 0;
   cs->user_color_written_mask = 0;
   cs->opaque_color_written = 0;

   /* Barrier to enforce GPU-CPU coherency, in case this batch is back to back
    * with another that caused stale data to be cached and the CPU wrote to it
    * in the meantime.
    */
   switch (agx_chip_command_stream_generation(dev->dev.chip)) {
   case AGX_CS_GENERATION_AGX2:
      agx_push(map, VDM_BARRIER, cfg) {
         cfg.usc_cache_inval = true;
      }
      break;

   case AGX_CS_GENERATION_G15:
   case AGX_CS_GENERATION_HAL200:
   case AGX_CS_GENERATION_HAL300: {
      struct agx_vdm_barrier_core barrier;
      const bool admits_inval =
         dev->dev.params.features & DRM_ASAHI_FEATURE_VDM_USC_INVALIDATE;
      if (!agx_vdm_barrier_core_pack(dev->dev.chip, admits_inval, &barrier)) {
         mesa_loge("no grounded AGX3 initial VDM barrier for %s",
                   agx_chip_name(dev->dev.chip));
         vk_command_buffer_set_error(&cmd->vk,
                                     VK_ERROR_FEATURE_NOT_PRESENT);
         return false;
      }

      if (agx_chip_vdm_usc_inval_elide(dev->dev.chip) &&
          (agx_vdm_barrier_core_word(dev->dev.chip, admits_inval) &
           AGX_VDM_BARRIER_CORE_USC_INVAL))
         cs->agx3_vdm_barrier_ptr = (uint32_t *)map;
      memcpy(map, barrier.bytes, barrier.length);
      map += barrier.length;
      break;
   }

   case AGX_CS_GENERATION_UNKNOWN:
   default:
      mesa_loge("unknown VDM command-stream generation for %s",
                agx_chip_name(dev->dev.chip));
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   if (agx_chip_command_stream_generation(dev->dev.chip) ==
       AGX_CS_GENERATION_HAL300) {
      struct agx_ppp_w_clamp_cull2_core initial;
      const struct agx_ppp_w_clamp_cull2_fields fields = {
         /* Exact G17G/G17X default: W clamp 0.0, clamp-W enabled. */
         .w_clamp_raw = 0,
         .cull2_raw = UINT32_C(0x80),
      };
      struct agx_ppp_hal300_depth_stencil_core depth_stencil;
      const struct agx_ppp_hal300_depth_stencil_fields depth_stencil_fields = {
         /* Exact G17G/G17X fixed-layout initial render-state witness. */
         .fragment_control_raw = UINT32_C(0x000007aa),
         .fragment_front_face_raw = UINT32_C(0xe2e00000),
         .fragment_back_face_raw = UINT32_C(0xf0c00000),
         .fragment_front_stencil_raw = UINT32_C(0x00023020),
         .fragment_back_stencil_raw = UINT32_C(0x0001ffff),
      };
      if (!agx_ppp_hal300_depth_stencil_core_pack(
             dev->dev.chip, &depth_stencil_fields, &depth_stencil) ||
          !agx_ppp_w_clamp_cull2_core_pack(dev->dev.chip, &fields,
                                            &initial)) {
         mesa_loge("no grounded HAL300 initial PPP payload for %s",
                   agx_chip_name(dev->dev.chip));
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return false;
      }

      const uint64_t depth_stencil_gpu = hk_pool_upload(
         cmd, depth_stencil.bytes, depth_stencil.length,
         AGX_PPP_HEADER_ALIGN);
      const uint64_t gpu = hk_pool_upload(
         cmd, initial.bytes, initial.length, AGX_PPP_HEADER_ALIGN);
      uint8_t records[2 * AGX_PPP_STATE_LENGTH];
      uint8_t *record = records;
      if (!depth_stencil_gpu || !gpu ||
          !hk_ppp_emit_state(dev->dev.chip, &record, depth_stencil_gpu,
                              depth_stencil.length) ||
          !hk_ppp_emit_state(dev->dev.chip, &record, gpu, initial.length) ||
          record != records + sizeof(records)) {
         mesa_loge("failed to emit HAL300 initial PPP state for %s",
                   agx_chip_name(dev->dev.chip));
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return false;
      }

      memcpy(map, records, sizeof(records));
      map += sizeof(records);
   } else if (agx_chip_native_agx3(dev->dev.chip)) {
      /* PPPEncoderGen6's inspected G17P fixed-layout opening is one exact
       * W-clamp/Cull-2 payload, not the legacy AGX2 selector graph below.
       * Keep the payload in the compact VDM window just like every other
       * nested HAL200 PPP pointer.
       */
      struct agx_ppp_w_clamp_cull2_core initial;
      const struct agx_ppp_w_clamp_cull2_fields fields = {
         .w_clamp_raw = 0,
         .cull2_raw = UINT32_C(0x80),
      };

      if (!agx_ppp_w_clamp_cull2_core_pack(dev->dev.chip, &fields,
                                            &initial)) {
         mesa_loge("no grounded G17P initial PPP payload for %s",
                   agx_chip_name(dev->dev.chip));
         vk_command_buffer_set_error(&cmd->vk,
                                     VK_ERROR_FEATURE_NOT_PRESENT);
         return false;
      }

      struct agx_ptr T =
         hk_pool_vdm_alloc(cmd, initial.length, AGX_PPP_HEADER_ALIGN);
      if (!T.cpu) {
         /* Returning without an error left the control stream stopped after
          * the VDM barrier, short of HK_G17P_VDM_INITIAL_SIZE, with the
          * command buffer still reporting VK_SUCCESS.  Every following draw
          * then appended to a half-built prelude, and the size assert below
          * aborts a debug build instead of reporting anything. */
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return false;
      }

      memcpy(T.cpu, initial.bytes, initial.length);
      if (!hk_ppp_emit_state(dev->dev.chip, &map, T.gpu, initial.length)) {
         mesa_loge("failed to emit G17P initial PPP state for %s",
                   agx_chip_name(dev->dev.chip));
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return false;
      }
   } else {
      struct AGX_PPP_HEADER present = {
         .w_clamp = true,
         .occlusion_query_2 = true,
         .output_unknown = true,
         .varying_word_2 = true,
         .viewport_count = 1, /* irrelevant */
      };

      size_t size = agx_ppp_update_size(&present);
      struct agx_ptr T = hk_pool_vdm_alloc(cmd, size, AGX_PPP_HEADER_ALIGN);
      if (!T.cpu)
         return false;

      struct agx_ppp_update ppp = agx_new_ppp_update(T, size, &present);

      /* clang-format off */
      agx_ppp_push(&ppp, W_CLAMP, cfg) cfg.w_clamp = 1e-10;
      agx_ppp_push(&ppp, FRAGMENT_OCCLUSION_QUERY_2, cfg);
      agx_ppp_push(&ppp, OUTPUT_UNKNOWN, cfg);
      agx_ppp_push(&ppp, VARYING_2, cfg);
      /* clang-format on */

      const bool ppp_ok = agx_ppp_legacy_payload_supported(dev->dev.chip) &&
                          agx_ppp_fini(dev->dev.chip, &map, &ppp);
      if (!ppp_ok) {
         mesa_loge("no grounded legacy PPP payload/finalizer for %s",
                   agx_chip_name(dev->dev.chip));
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return false;
      }
   }
   cs->current = map;

   util_dynarray_clear(&cs->scissor);
   util_dynarray_clear(&cs->depth_bias);
   util_dynarray_clear(&cs->dbias_scissor_sites);
   cs->rpack_scissor_off = 0;
   cs->rpack_dbias_off = 0;
   cs->dbias_scissor_sites_oom = false;
   if (!util_dynarray_ensure_cap(&cs->scissor,
                                 HK_MAX_VIEWPORTS * AGX_SCISSOR_LENGTH) ||
       !util_dynarray_ensure_cap(&cs->depth_bias,
                                 HK_MAX_VIEWPORTS * AGX_DEPTH_BIAS_LENGTH)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return false;
   }

   /* All graphics state must be reemited in each control stream */
   hk_cmd_buffer_dirty_all(cmd);

   if (agx_chip_native_agx3(dev->dev.chip))
      assert((cs->current - cs->start) == HK_G17P_VDM_INITIAL_SIZE);

   return true;
}

__attribute__((hot)) void
hk_ensure_cs_has_space(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                       size_t space)
{
   bool vdm = cs->type == HK_CS_VDM;

   size_t link_length =
      vdm ? AGX_VDM_STREAM_LINK_LENGTH : AGX_CDM_STREAM_LINK_LENGTH;

   /* Assert that we have space for a link tag */
   assert((cs->current + link_length) <= cs->end && "Encoder overflowed");

   /* Always leave room for a link tag, in case we run out of space later,
    * plus padding because VDM apparently overreads?
    *
    * 0x200 is not enough. 0x400 seems to work. 0x800 for safety.
    */
   /* If there is room in the command buffer, we're done */
   if (likely(hk_cs_space_fits(cs->end - cs->current, space, link_length)))
      return;

   /* Otherwise, allocate a continuation chunk from the dedicated stream
    * uploader so it uses the 64 KiB stream slab bucket and stays eligible for
    * exact chunk-only cache publication without evicting uploader.main. */
   size_t size = HK_CS_CHUNK_SIZE;
   struct agx_ptr T = hk_pool_cs_alloc(cmd, size, 256);
   if (!T.cpu)
      return;

   const bool keep_chunk_only = !cs->stream_linked || cs->chunk_only_linked;
   void *old_chunk_start = cs->chunk.cpu ? cs->chunk.cpu : cs->start;

   /* Jump from the old control stream to the new control stream. */
   void *link_end = hk_cmd_buffer_emit_cs_jump_ex(cmd, cs->current, T.gpu, vdm,
                                                  !keep_chunk_only);
   const bool linked = link_end != cs->current;
   if (!linked)
      return;

   if (keep_chunk_only) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      if (hk_g17p_cached_cmd_memory(&dev->dev)) {
         const uintptr_t s = (uintptr_t)old_chunk_start;
         const uintptr_t e = (uintptr_t)link_end;
         if (e > s) {
            util_flush_inval_range_no_fence(old_chunk_start, e - s);
            cmd->uploader.streams.needs_clean = true;
         }
      }
      cs->chunk_only_linked = true;
   }

   /* Swap out the control stream */
   cs->current = T.cpu;
   cs->end = cs->current + size;
   cs->chunk = T;
   cs->stream_linked |= linked;
   /* The predecessor chunk may already have been cache-cleaned above; do not
    * patch a recorded barrier word in a retired chunk. */
   cs->pending_indirect_geom_word = NULL;
   /* Conservative: AGX3 path chips re-emit their restart state after a
    * link, and HAL200 re-publishes its full bind tail before relying on
    * incremental FS PPP updates or tail elision in the new chunk. */
   if (vdm)
      hk_cs_invalidate_vdm_vertex_state(cs);
   if (vdm && agx_chip_agx3_path(hk_cmd_buffer_device(cmd)->dev.chip))
      cs->restart_index_set = false;
   if (vdm && agx_chip_native_agx3(hk_cmd_buffer_device(cmd)->dev.chip))
      cs->g17p_bind_tail.valid = false;
}

static bool
hk_attachment_clear_is_dead_at_pass_end(const struct hk_attachment *att)
{
   return att->store_op != VK_ATTACHMENT_STORE_OP_STORE &&
          att->resolve_mode == VK_RESOLVE_MODE_NONE;
}

static void
clear_attachment_as_image(struct hk_cmd_buffer *cmd,
                          struct hk_rendering_state *render,
                          struct hk_attachment *att, unsigned aspect,
                          bool skip_unstored)
{
   struct hk_image_view *view = att->iview;
   if (!att->clear || !view)
      return;
   if (skip_unstored && hk_attachment_clear_is_dead_at_pass_end(att))
      return;

   /* A depth/stencil attachment uses every aspect of its image whatever the
    * view's aspect mask says (the mask is ignored for render pass depth/stencil
    * attachments), so a depth-only view bound as the stencil attachment must
    * still have its stencil cleared. Its view format then names only the depth
    * aspect, so take the format from the image. Colour keeps the view format,
    * in which the clear value is expressed.
    */
   const bool zs = view->vk.image->aspects & (VK_IMAGE_ASPECT_DEPTH_BIT |
                                              VK_IMAGE_ASPECT_STENCIL_BIT);
   const VkImageAspectFlags aspects = zs ? view->vk.image->aspects
                                         : view->vk.aspects;
   if (!(aspects & aspect))
      return;

   const uint32_t layer_count = render->view_mask
                                   ? util_last_bit(render->view_mask)
                                   : render->layer_count;

   const VkImageSubresourceRange range = {
      .layerCount = layer_count,
      .levelCount = 1,
      .baseArrayLayer = view->vk.base_array_layer,
      .baseMipLevel = view->vk.base_mip_level,
      .aspectMask = aspects & aspect,
   };

   assert(util_bitcount(range.aspectMask) == 1);
   VkFormat format = zs ? view->vk.image->format : att->vk_format;

   if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
      format = vk_format_depth_only(format);
   } else if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
      format = vk_format_stencil_only(format);
   }

   struct hk_image *image = container_of(view->vk.image, struct hk_image, vk);
   /* The layers named here are the ones the fill writes and the ones the
    * footprint of this view was recorded with (hk_begin_rendering()): a
    * view mask clears up to its last view, a layered pass every layer of
    * the pass. Another view of the image bound in the same instance is
    * ordered like the fill only where it names one of these layers. A view
    * of a 3D image names slices of one level and the fill is not known to
    * stop at them, so there every footprint of the level counts. */
   const bool slices = view->vk.image->image_type == VK_IMAGE_TYPE_3D;
   const uint32_t fill_layer0 = slices ? 0 : range.baseArrayLayer;
   const uint32_t fill_layer1 =
      slices ? UINT32_MAX : range.baseArrayLayer + MAX2(layer_count, 1);
   hk_sync_pass_fill(cmd, view->vk.image, view->vk.base_mip_level,
                     fill_layer0, fill_layer1);
   const bool layout_hidden =
      !cmd->in_meta &&
      hk_cclear_image_layout_hides_storage(image, image->vk.usage, att->layout);
   const enum pipe_format clear_fmt = vk_format_to_pipe_format(format);
   hk_clear_image_ex(cmd, image, clear_fmt, att->clear_colour, &range,
                     false /* partially clear 3D */, layout_hidden);
   if (!zs && skip_unstored && att->store_op == VK_ATTACHMENT_STORE_OP_STORE &&
       range.baseMipLevel == 0 && layer_count == 1 &&
       !vk_command_buffer_has_error(&cmd->vk)) {
      const uint8_t clear_sync_reach =
         (!cmd->in_meta && !layout_hidden &&
          att->layout == VK_IMAGE_LAYOUT_GENERAL)
            ? HK_CSYNC_COLOR
            : 0;
      hk_cclear_note_clear_layer_sync(cmd, image, range.baseArrayLayer,
                                      clear_fmt,
                                      (const VkClearColorValue *)att->clear_colour,
                                      false, layout_hidden, clear_sync_reach,
                                      false, 0, false);
   }
}

/* Whether hk_clear_image() of this level writes compression metadata that later
 * texture reads may miss (agx_chip_raw_metadata_writes_stale()): they decode
 * the cleared pixels with the metadata of what the image held before. A clear
 * that a render makes has no such problem. */
bool
hk_image_clear_leaves_stale_metadata(const struct hk_device *dev,
                                     const struct hk_image *image,
                                     VkImageAspectFlags aspects, uint32_t level)
{
   if (!agx_chip_raw_metadata_writes_stale(dev->dev.chip))
      return false;

   for (unsigned p = 0; p < image->plane_count; ++p) {
      const bool cleared =
         image->plane_count == 1 || !(aspects & VK_IMAGE_ASPECT_STENCIL_BIT)
            ? p == 0
            : p == 1 || (aspects & VK_IMAGE_ASPECT_DEPTH_BIT);
      if (cleared &&
          ail_is_level_logically_compressed(&image->planes[p].layout, level))
         return true;
   }
   return false;
}

static bool
hk_attachment_clear_leaves_stale_metadata(const struct hk_device *dev,
                                          const struct hk_attachment *att,
                                          VkImageAspectFlags aspect,
                                          bool skip_unstored)
{
   if (!att->clear || !att->iview)
      return false;
   if (skip_unstored && hk_attachment_clear_is_dead_at_pass_end(att))
      return false;

   const struct hk_image_view *view = att->iview;
   return hk_image_clear_leaves_stale_metadata(
      dev, container_of(view->vk.image, struct hk_image, vk), aspect,
      view->vk.base_mip_level);
}

/* The same for the clears of a render pass, done as images. */
static bool
hk_render_clears_leave_stale_metadata(const struct hk_device *dev,
                                      const struct hk_rendering_state *render,
                                      bool skip_unstored)
{
   for (unsigned i = 0; i < render->color_att_count; ++i) {
      if (hk_attachment_clear_leaves_stale_metadata(dev, &render->color_att[i],
                                                    VK_IMAGE_ASPECT_COLOR_BIT,
                                                    skip_unstored))
         return true;
   }
   return hk_attachment_clear_leaves_stale_metadata(
             dev, &render->depth_att, VK_IMAGE_ASPECT_DEPTH_BIT,
             skip_unstored) ||
          hk_attachment_clear_leaves_stale_metadata(
             dev, &render->stencil_att, VK_IMAGE_ASPECT_STENCIL_BIT,
             skip_unstored);
}

static bool hk_deferred_clear_image_is_non_aliased(const struct hk_image *image);

static bool
hk_defer_clear_internal(struct hk_cmd_buffer *cmd, struct hk_image *image,
                        VkImageAspectFlags aspects, VkFormat format,
                        const VkClearValue *value, uint32_t range_count,
                        const VkImageSubresourceRange *ranges, bool from_gfx,
                        bool allow_subresource, bool layout_hidden,
                        bool att_layout_only, const struct hk_sync_dep *gfx_dep,
                        struct hk_cs *vdm_cs);

static bool
hk_deferred_clear_layout_att_only(VkImageLayout layout,
                                  VkImageAspectFlags aspects);

static bool
hk_deferred_clear_eligible_ex(struct hk_cmd_buffer *cmd,
                              const struct hk_image *image,
                              VkImageAspectFlags aspects, uint32_t range_count,
                              const VkImageSubresourceRange *ranges,
                              bool allow_subresource, bool allow_msaa);

static void
hk_init_empty_vdm_render_state(struct hk_cs *cs)
{
   /* Normally supplied by the first draw. A clear has no application
    * sample-location state; use the attachment sample count and leave
    * has_sample_locations uncommitted, just like other meta operations.
    */
   cs->ppp_multisamplectl =
      hk_default_sample_positions(MAX2(cs->tib.nr_samples, 1));

   /* The render submission still binds these arrays even without PPP draw
    * state referencing them. Give it an owned, neutral full-frame entry
    * rather than a zero-byte upload. Render-area handling and empty-tile
    * selection remain in the existing render setup.
    */
   if (cs->scissor.size == 0) {
      uint8_t *scissor =
         util_dynarray_grow_bytes(&cs->scissor, 1, AGX_SCISSOR_LENGTH);
      agx_pack(scissor, SCISSOR, cfg) {
         cfg.min_x = cfg.min_y = 0;
         cfg.max_x = cs->cr.width;
         cfg.max_y = cs->cr.height;
         cfg.min_z = 0.0f;
         cfg.max_z = 1.0f;
      }
   }

   if (cs->depth_bias.size == 0) {
      void *bias = util_dynarray_grow_bytes(&cs->depth_bias, 1,
                                            AGX_DEPTH_BIAS_LENGTH);
      memset(bias, 0, AGX_DEPTH_BIAS_LENGTH);
   }
}

static bool
hk_deferred_clear_vdm_in_use(const struct hk_cmd_buffer *cmd,
                             const struct hk_cs *vdm_cs)
{
   for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
      if (cmd->state.deferred_clear[i].vdm_cs == vdm_cs)
         return true;
   }
   return false;
}

static void
hk_cmd_buffer_forget_vdm_vtx_dim_fallback(struct hk_cmd_buffer *cmd,
                                          struct hk_cs *vdm_cs)
{
   if (vdm_cs->type != HK_CS_VDM)
      return;
   struct hk_cs *prev = NULL;
   for (struct list_head *n = vdm_cs->node.prev; n != &cmd->control_streams;
        n = n->prev) {
      struct hk_cs *it = list_entry(n, struct hk_cs, node);
      if (it->type == HK_CS_VDM) {
         prev = it;
         break;
      }
   }
   list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
      if (it->sync.vtx_dim_vdm_fallback == vdm_cs)
         it->sync.vtx_dim_vdm_fallback = prev;
   }
}

void
hk_drop_deferred_clear_vdm(struct hk_cmd_buffer *cmd, struct hk_cs *vdm_cs)
{
   if (!vdm_cs || hk_deferred_clear_vdm_in_use(cmd, vdm_cs))
      return;

   if (cmd->render_pack.head_stream == vdm_cs) {
      cmd->render_pack.head = false;
      cmd->render_pack.head_stream = NULL;
      cmd->render_pack.head_why = "deferred clear";
   }
   if (cmd->render_pack.tail_stream == vdm_cs) {
      cmd->render_pack.tail_open = false;
      cmd->render_pack.tail_stream = NULL;
   }
   if (cmd->pass_merge.cs == vdm_cs) {
      cmd->pass_merge.valid = false;
      cmd->pass_merge.cs = NULL;
   }
   if (cmd->m5_superset.cs == vdm_cs)
      hk_m5_superset_clear(cmd);
   if (vdm_cs->alias_sites) {
      assert(!vdm_cs->stream_linked && !vdm_cs->link_weak_end);
      hk_cmd_buffer_drop_alias_sites(cmd, vdm_cs->start, vdm_cs->current);
      vdm_cs->alias_sites = 0;
   }
   if (vdm_cs->sparse_sites) {
      assert(!vdm_cs->stream_linked);
      hk_cmd_buffer_drop_sparse_sites(cmd, vdm_cs->start, vdm_cs->current);
      vdm_cs->sparse_sites = 0;
   }
   if (cmd->g17p_storage.dormant_open_cs == vdm_cs)
      cmd->g17p_storage.dormant_open_cs = NULL;
   if (cmd->g17p_storage.dormant_intra_cb.size) {
      struct hk_cs *prev_cs =
         (vdm_cs->node.prev && vdm_cs->node.prev != &cmd->control_streams)
            ? list_entry(vdm_cs->node.prev, struct hk_cs, node)
            : NULL;
      util_dynarray_foreach(&cmd->g17p_storage.dormant_intra_cb,
                            struct hk_g17p_storage_intra_cb_entry, ic) {
         if (ic->after_cs == vdm_cs) {
            ic->after_cs = prev_cs;
            if (prev_cs)
               prev_cs->g17p_storage_no_merge = true;
         }
      }
   }

   hk_cmd_buffer_forget_vdm_vtx_dim_fallback(cmd, vdm_cs);
   hk_sync_forget_stream(cmd, vdm_cs);
   list_del(&vdm_cs->node);
   hk_cs_recycle_for_cmd(cmd, vdm_cs);
}

/* Try to fold an empty clear-only render pass into deferred whole-image clears
 * so a following pass that loads (or re-clears) the attachment absorbs the
 * clear directly as a tilebuffer load-op clear without an extra compute fill
 * job or memory round-trip. Only folds when every cleared attachment in the
 * pass is eligible; otherwise returns false so the caller emits compute fills. */
static bool
hk_try_defer_empty_render_clears(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                 bool keep_vdm)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   /* A render that would otherwise become a fill can defer that fill too.
    * Only do this for a complete, single-sample, side-effect-free pass. */
   if (cmd->in_meta || render->view_mask || render->layer_count != 1 ||
       (!keep_vdm && (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
                      cs->sync.kind != HK_SYNC_GFX ||
                      !hk_dead_clear_cs_eligible(cs) ||
                      cmd->current_cs.pre_gfx || cmd->current_cs.post_gfx ||
                      cmd->state.conditional.active)) ||
       (render->flags &
        (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)) ||
       hk_sync_xfer_pending(&cmd->sync))
      return false;

   for (unsigned i = 0; i < render->color_att_count; ++i) {
      if (render->color_att[i].resolve_mode != VK_RESOLVE_MODE_NONE)
         return false;
   }
   if (render->depth_att.resolve_mode != VK_RESOLVE_MODE_NONE ||
       render->stencil_att.resolve_mode != VK_RESOLVE_MODE_NONE)
      return false;

   struct empty_clear_cand {
      struct hk_image *image;
      VkImageAspectFlags aspects;
      uint32_t base_mip_level;
      uint32_t base_array_layer;
      VkFormat format;
      VkClearValue value;
      bool layout_hidden;
      bool att_layout_only;
      bool general_layout;
      uint8_t sync_reach;
   } cands[HK_MAX_RTS + 1];
   unsigned cand_count = 0;

   /* When the pass ends cleanly here (not suspended and not split into a
    * continuation stream), cleared attachments whose store_op is DONT_CARE or
    * NONE and that have no resolve have no observable memory write and can be
    * skipped rather than blocking deferral of stored attachments. */
   const bool skip_unstored = cs->g17p_pass_ends;

   for (unsigned i = 0; i < render->color_att_count; ++i) {
      const struct hk_attachment *att = &render->color_att[i];
      if (!att->clear || !att->iview)
         continue;
      if (att->store_op != VK_ATTACHMENT_STORE_OP_STORE) {
         if (skip_unstored)
            continue;
         return false;
      }

      struct hk_image_view *view = att->iview;
      struct hk_image *image = container_of(view->vk.image, struct hk_image, vk);
      const VkImageSubresourceRange range = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .baseMipLevel = view->vk.base_mip_level,
         .levelCount = view->vk.level_count,
         .baseArrayLayer = view->vk.base_array_layer,
         .layerCount = view->vk.layer_count,
      };
      const uint32_t level_w =
         u_minify(image->vk.extent.width, view->vk.base_mip_level);
      const uint32_t level_h =
         u_minify(image->vk.extent.height, view->vk.base_mip_level);
      if (view->vk.aspects != VK_IMAGE_ASPECT_COLOR_BIT ||
          image->vk.aspects != VK_IMAGE_ASPECT_COLOR_BIT ||
          (view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D &&
           view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY) ||
          (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) ||
          ((image->vk.create_flags & VK_IMAGE_CREATE_ALIAS_BIT) &&
           hk_image_va_unknown_or_external(image)) ||
          render->area.offset.x != 0 || render->area.offset.y != 0 ||
          render->area.extent.width != level_w ||
          render->area.extent.height != level_h ||
          !hk_deferred_clear_eligible_ex(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT,
                                         1, &range, true, true))
         return false;

      VkClearValue val = {0};
      memcpy(val.color.uint32, att->clear_colour, sizeof(val.color.uint32));
      const bool layout_hidden =
         !cmd->in_meta &&
         hk_cclear_image_layout_hides_storage(image, image->vk.usage,
                                              att->layout);
      const bool att_only =
         !cmd->in_meta &&
         hk_deferred_clear_layout_att_only(att->layout,
                                           VK_IMAGE_ASPECT_COLOR_BIT);
      const bool general =
         !cmd->in_meta && !att_only && att->layout == VK_IMAGE_LAYOUT_GENERAL;
      cands[cand_count++] = (struct empty_clear_cand){
         .image = image,
         .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
         .base_mip_level = view->vk.base_mip_level,
         .base_array_layer = view->vk.base_array_layer,
         .format = att->vk_format,
         .value = val,
         .layout_hidden = layout_hidden,
         .att_layout_only = att_only,
         .general_layout = general,
         .sync_reach = general ? HK_CSYNC_COLOR : 0,
      };
   }

   const bool z_clear = render->depth_att.clear && render->depth_att.iview;
   const bool s_clear = render->stencil_att.clear && render->stencil_att.iview;
   const bool z_unstored =
      z_clear && render->depth_att.store_op != VK_ATTACHMENT_STORE_OP_STORE;
   const bool s_unstored =
      s_clear && render->stencil_att.store_op != VK_ATTACHMENT_STORE_OP_STORE;
   if (!skip_unstored && (z_unstored || s_unstored))
      return false;

   const bool has_z = z_clear && !z_unstored;
   const bool has_s = s_clear && !s_unstored;
   if (has_z || has_s) {

      struct hk_image_view *z_view = has_z ? render->depth_att.iview : NULL;
      struct hk_image_view *s_view = has_s ? render->stencil_att.iview : NULL;
      struct hk_image *z_img =
         z_view ? container_of(z_view->vk.image, struct hk_image, vk) : NULL;
      struct hk_image *s_img =
         s_view ? container_of(s_view->vk.image, struct hk_image, vk) : NULL;
      if (has_z && has_s && z_img != s_img)
         return false;

      struct hk_image *image = z_img ? z_img : s_img;
      struct hk_image_view *view = z_view ? z_view : s_view;
      const VkImageAspectFlags aspects =
         (has_z ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) |
         (has_s ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
      const VkImageSubresourceRange range = {
         .aspectMask = aspects,
         .baseMipLevel = view->vk.base_mip_level,
         .levelCount = view->vk.level_count,
         .baseArrayLayer = view->vk.base_array_layer,
         .layerCount = view->vk.layer_count,
      };
      const uint32_t level_w =
         u_minify(image->vk.extent.width, view->vk.base_mip_level);
      const uint32_t level_h =
         u_minify(image->vk.extent.height, view->vk.base_mip_level);
      if ((view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D &&
           view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY) ||
          (has_z && has_s &&
           (z_view->vk.base_mip_level != s_view->vk.base_mip_level ||
            z_view->vk.level_count != s_view->vk.level_count ||
            z_view->vk.base_array_layer != s_view->vk.base_array_layer ||
            z_view->vk.layer_count != s_view->vk.layer_count)) ||
          (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) ||
          ((image->vk.create_flags & VK_IMAGE_CREATE_ALIAS_BIT) &&
           hk_image_va_unknown_or_external(image)) ||
          render->area.offset.x != 0 || render->area.offset.y != 0 ||
          render->area.extent.width != level_w ||
          render->area.extent.height != level_h ||
          !hk_deferred_clear_eligible_ex(cmd, image, aspects, 1, &range, true,
                                         true))
         return false;

      VkClearValue val = {0};
      if (has_z)
         val.depthStencil.depth = uif(render->depth_att.clear_colour[0]);
      if (has_s)
         val.depthStencil.stencil = render->stencil_att.clear_colour[1];
      bool ds_layout_hidden = !cmd->in_meta;
      bool ds_att_only = !cmd->in_meta;
      bool ds_general_all = !cmd->in_meta;
      if (has_z) {
         ds_layout_hidden &= hk_cclear_image_layout_hides_storage(
            image, image->vk.usage, render->depth_att.layout);
         ds_att_only &= hk_deferred_clear_layout_att_only(
            render->depth_att.layout, VK_IMAGE_ASPECT_DEPTH_BIT);
         ds_general_all &=
            render->depth_att.layout == VK_IMAGE_LAYOUT_GENERAL;
      }
      if (has_s) {
         ds_layout_hidden &= hk_cclear_image_layout_hides_storage(
            image, image->vk.usage, render->stencil_att.layout);
         ds_att_only &= hk_deferred_clear_layout_att_only(
            render->stencil_att.layout, VK_IMAGE_ASPECT_STENCIL_BIT);
         ds_general_all &=
            render->stencil_att.layout == VK_IMAGE_LAYOUT_GENERAL;
      }
      if (image->plane_count == 1 && aspects != image->vk.aspects) {
         ds_att_only = false;
         ds_general_all = false;
      }
      cands[cand_count++] = (struct empty_clear_cand){
         .image = image,
         .aspects = aspects,
         .base_mip_level = view->vk.base_mip_level,
         .base_array_layer = view->vk.base_array_layer,
         .format = image->vk.format,
         .value = val,
         .layout_hidden = ds_layout_hidden,
         .att_layout_only = ds_att_only,
         .general_layout = !ds_att_only && ds_general_all,
         .sync_reach =
            (!ds_att_only && ds_general_all)
               ? (HK_CSYNC_EARLY_Z | HK_CSYNC_LATE_Z)
               : 0,
      };
   }

   if (cand_count == 0 ||
       cmd->state.deferred_clear_count + cand_count > HK_MAX_DEFERRED_CLEARS)
      return false;

   for (unsigned i = 0; i < cand_count; ++i) {
      /* Without a VDM at the original position, require a tracked binding
       * that cannot be accessed through an alias. */
      if (!keep_vdm &&
          (!hk_deferred_clear_image_is_non_aliased(cands[i].image) ||
           (cands[i].image->vk.create_flags & VK_IMAGE_CREATE_ALIAS_BIT)))
         return false;

      for (unsigned j = i + 1; j < cand_count; ++j) {
         if (cands[i].image == cands[j].image ||
             hk_images_va_overlap_exact(cands[i].image, cands[j].image))
            return false;
      }
      /* Never flush pre-existing conflicting clears from inside
       * hk_optimize_empty_vdm() (doing so would emit fills after `cs`). */
      for (unsigned k = 0; k < cmd->state.deferred_clear_count; ++k) {
         const struct hk_deferred_clear *e = &cmd->state.deferred_clear[k];
         if (e->image != cands[i].image &&
             hk_images_va_overlap_exact(e->image, cands[i].image))
            return false;
         if (e->image == cands[i].image &&
             e->base_mip_level == cands[i].base_mip_level &&
             e->base_array_layer == cands[i].base_array_layer &&
             (cands[i].aspects & e->aspects) != 0 &&
             (cands[i].aspects & e->aspects) != e->aspects)
            return false;
      }
   }

   struct hk_sync_dep saved_dep[HK_SYNC_NUM_SQ];
   memcpy(saved_dep, cs->sync.dep, sizeof(saved_dep));

   for (unsigned i = 0; i < cand_count; ++i) {
      const VkImageSubresourceRange range = {
         .aspectMask = cands[i].aspects,
         .baseMipLevel = cands[i].base_mip_level,
         .levelCount = 1,
         .baseArrayLayer = cands[i].base_array_layer,
         .layerCount = 1,
      };
      UNUSED bool ok = hk_defer_clear_internal(
         cmd, cands[i].image, cands[i].aspects, cands[i].format,
         &cands[i].value, 1, &range, true, true, cands[i].layout_hidden,
         cands[i].att_layout_only, saved_dep, keep_vdm ? cs : NULL);
      assert(ok);
      struct hk_deferred_clear *slot =
         &cmd->state.deferred_clear[cmd->state.deferred_clear_count - 1];
      slot->general_layout = cands[i].general_layout;
      slot->sync_reach = cands[i].sync_reach;
      if (!slot->cclear_alias_gen_valid &&
          (slot->general_layout || slot->sync_reach != 0) &&
          cmd->vk.base.device) {
         slot->cclear_alias_gen =
            __atomic_load_n(&dev->image_va_alias_gen, __ATOMIC_SEQ_CST);
         slot->cclear_alias_gen_valid =
            hk_deferred_clear_image_is_non_aliased(cands[i].image);
      }
   }

   return true;
}

static void
hk_drop_empty_vdm(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                  struct hk_cs *keep_cdm)
{
   hk_cmd_buffer_forget_vdm_vtx_dim_fallback(cmd, cs);
   hk_sync_forget_stream(cmd, cs);
   if (keep_cdm && !cs->g17p_pass_ends && cmd->sync.in_pass)
      hk_sync_note_pass_pre_gfx_wait(cmd, keep_cdm);
   list_del(&cs->node);
   hk_cs_recycle_for_cmd(cmd, cs);
}

static bool
hk_empty_attachment_has_output(const struct hk_attachment *att)
{
   return att->resolve_mode != VK_RESOLVE_MODE_NONE ||
          (att->iview && att->clear &&
           att->store_op == VK_ATTACHMENT_STORE_OP_STORE);
}

static bool
hk_empty_render_has_output(const struct hk_rendering_state *render)
{
   for (unsigned i = 0; i < render->color_att_count; ++i) {
      if (hk_empty_attachment_has_output(&render->color_att[i]))
         return true;
   }
   return hk_empty_attachment_has_output(&render->depth_att) ||
          hk_empty_attachment_has_output(&render->stencil_att);
}

bool
hk_optimize_empty_vdm(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *cs = cmd->current_cs.gfx;
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   /* An empty final stream of a pass with earlier draws is not an empty
    * render. Replacing it with the load-op clears would erase those draws. */
   const bool continuation = cmd->sync.pass_vdm != cs;
   if (continuation && !agx_chip_agx3_path(dev->dev.chip))
      return false;

   /* The background clears a part of the target, and neither an image clear nor
    * a load op of a later pass can stand in for that. */
   if (unlikely(cs->bg_clear_rect)) {
      hk_init_empty_vdm_render_state(cs);
      return false;
   }

   /* A load followed by an unchanged store (or discard) needs neither a
    * render nor a replacement fill. In particular, don't end an independent
    * open compute stream to start a batch of zero fills. */
   if (!continuation && !cmd->in_meta && !cmd->sync.in_pass_marker_cs &&
       !cmd->state.oq_pending_render && !cmd->state.conditional.active &&
       !cmd->current_cs.pre_gfx && !cmd->current_cs.post_gfx &&
       !(render->flags & (VK_RENDERING_SUSPENDING_BIT |
                          VK_RENDERING_RESUMING_BIT)) &&
       !render->agx2_resolve_mask && !render->g17p_direct_color_resolve &&
       !cs->cr.process_empty_tiles && hk_dead_clear_cs_eligible(cs) &&
       !hk_empty_render_has_output(render)) {
      hk_drop_empty_vdm(cmd, cs, NULL);
      return true;
   }

   /* Two reasons to keep the graphics representation on AGX3 rather than
    * replace it with the image clears below.
    *
    * The first is capability: G17P has native BG/EOT programs for the
    * supported render-target clear path, but had no precompiled fill_uint4
    * for the compute replacement. That one retires itself once the shader is
    * available.
    *
    * The second is correctness, and it does not retire. A direct colour
    * resolve is performed by this render's OWN end-of-tile program, and no
    * resolve runs after the pass: with storeOp other than STORE the
    * multisample attachment is never stored and the pass's only output is
    * the resolve target, and with STORE the same program stores the samples
    * and resolves them. Clearing the attachment as an image then leaves the
    * resolve target untouched, which is exactly
    * why a clear-only multisample pass resolved to 00 00 00 00 while a pass
    * with any draw in it was correct. Whether fill_uint4 happens to be
    * available cannot be allowed to decide that.
    *
    * BeginRendering retained the attachments, initialized TA/PPP and selected
    * the BG clear; EndRendering selected the final EOT. process_empty_tiles
    * is the existing clear-and-store predicate, not a fabricated draw. The
    * common finalizer will append the native VDM terminator without uploading
    * any ordinary vertex or fragment program.
    */
   const bool native_eot = agx_chip_agx3_path(dev->dev.chip);
   const bool output_only_through_eot =
      (native_eot && render->g17p_direct_color_resolve) ||
      render->agx2_resolve_mask;

   /* A timestamp belongs to this render. A direct AGX2 resolve also needs
    * the neutral raster state below when there are no draws.
    */
   if ((cs->timestamp.start.handle || cs->timestamp.end.handle ||
        cs->timestamp.vtx_end.handle) &&
       !(render->agx2_resolve_mask && cs->cr.process_empty_tiles))
      return false;

   /* Native AGX3 / HAL300: a multisample clear-only pass stays a render. As
    * compute it is a separate job that every later render's vertex half must
    * wait for; as a render that writes only its attachments it is not. Still
    * defer eligible whole-level clears while keeping the VDM alive so a
    * following render pass that loads or resolves the MSAA attachment absorbs
    * the clear into LOAD_OP_CLEAR and drops the empty MSAA render completely;
    * if flushed unabsorbed, hk_deferred_clear_vdm_must_stay() keeps this VDM
    * intact. */
   const bool m5_ms_clear = agx_chip_agx3_path(dev->dev.chip) &&
                            cs->cr.process_empty_tiles && cs->tib.nr_samples > 1;
   const bool continued_empty = cs->m5_continued_pass;
   if (m5_ms_clear && !output_only_through_eot && !continuation &&
       !continued_empty) {
      if (unlikely(cmd->state.oq_pending_render == cs))
         hk_flush_oq_pending(cmd);
      if (!cmd->sync.in_pass_marker_cs && cs->g17p_pass_ends)
         hk_try_defer_empty_render_clears(cmd, cs, true);
      hk_init_empty_vdm_render_state(cs);
      return false;
   }
   if ((cs->cr.process_empty_tiles && output_only_through_eot) ||
       (native_eot &&
        (continuation || continued_empty ||
         (cs->cr.process_empty_tiles &&
          !agx_get_precompiled(&dev->bg_eot, LIBAGX_FILL_UINT4))))) {
      hk_init_empty_vdm_render_state(cs);
      return false;
   }

   /* Flush inline occlusion availability before replacing and destroying cs. */
   if (unlikely(cmd->state.oq_pending_render == cs))
      hk_flush_oq_pending(cmd);

   /* An in-pass buffer marker (and any in-pass timestamp moved onto post_gfx)
    * depends on this render completing first. Keep the VDM render intact when
    * it has clears or resolves to execute (process_empty_tiles); otherwise
    * remove the genuinely empty stream and transfer its incoming dependencies
    * onto post_gfx so we neither submit an empty VDM nor defer clears past
    * post_gfx. If the pass goes on in another stream, that one also loads the
    * clears that the pass doesn't store. */
   if (cmd->sync.in_pass_marker_cs) {
      if (!cs->g17p_pass_ends && render->unstored_clears)
         cs->cr.process_empty_tiles = true;
      if (cs->cr.process_empty_tiles) {
         if (native_eot)
            hk_init_empty_vdm_render_state(cs);
         return false;
      }
      if (cmd->current_cs.post_gfx) {
         hk_sync_apply_dep(cmd, cmd->current_cs.post_gfx, cs->sync.dep);
         hk_sync_apply_dep(cmd, cmd->current_cs.post_gfx, cs->sync.dep_ta);
      }
      struct hk_cs *keep_cdm = cmd->current_cs.post_gfx
                                  ? cmd->current_cs.post_gfx
                                  : cmd->current_cs.pre_gfx;
      hk_drop_empty_vdm(cmd, cs, keep_cdm);
      return true;
   }

   /* Fold whole-image single-sample clear-only render passes into deferred
    * clears so a following pass that loads (or re-clears) the attachment
    * absorbs the clear directly without an extra kick. On native AGX3 / M5,
    * keep the finalized VDM render stream alive while deferred: if absorbed,
    * hk_take_deferred_clears() drops it; if a later pass with different
    * attachments flushes it, the clear stays on VDM instead of a compute fill
    * between two renders (VDM->CDM->VDM); any other flush (for example
    * vkEndCommandBuffer()) drops it and fills the image as before, unless a
    * fill can't stand in for the render. */
   const bool pass_ends =
      cs->g17p_pass_ends && !(render->flags & VK_RENDERING_SUSPENDING_BIT);
   const bool keep_vdm =
      native_eot && cs->cr.process_empty_tiles && pass_ends;
   const bool only_render_clears =
      hk_render_clears_leave_stale_metadata(dev, render, pass_ends);
   if ((keep_vdm || !only_render_clears) &&
       hk_try_defer_empty_render_clears(cmd, cs, keep_vdm)) {
      if (keep_vdm) {
         hk_init_empty_vdm_render_state(cs);
         return false;
      }
      hk_drop_empty_vdm(cmd, cs, cmd->current_cs.pre_gfx);
      return true;
   }

   /* If the pass goes on in another stream, that one also loads the clears
    * that the pass doesn't store. If it ends here, those need no clear. */
   if (only_render_clears || cmd->state.coalescing_clear_vdm) {
      if (!cs->g17p_pass_ends && render->unstored_clears)
         cs->cr.process_empty_tiles = true;
      if (cs->cr.process_empty_tiles) {
         hk_init_empty_vdm_render_state(cs);
         return false;
      }
      hk_drop_empty_vdm(cmd, cs, cmd->current_cs.pre_gfx);
      return true;
   }

   /* The clears stand in for the render: they are graphics work for every
    * later dependency, and they were recorded under the same requirements
    * the render was created under. */
   /* Give the replacement an owned stream: extending an older compute job
    * could place its clear before a render it must wait for. */
   hk_cmd_buffer_end_compute(cmd);
   /* Everything recorded after this stream belongs to the replacement: a
    * fill can take more than one stream (hk_sync_replace_render()). */
   const struct list_head *before_fills = cmd->control_streams.prev;
   cmd->sync.kind_override = HK_SYNC_GFX;

   for (unsigned i = 0; i < render->color_att_count; ++i) {
      clear_attachment_as_image(cmd, render, &render->color_att[i], ~0,
                                pass_ends);
   }

   clear_attachment_as_image(cmd, render, &render->depth_att,
                             VK_IMAGE_ASPECT_DEPTH_BIT, pass_ends);

   clear_attachment_as_image(cmd, render, &render->stencil_att,
                             VK_IMAGE_ASPECT_STENCIL_BIT, pass_ends);

   cmd->sync.kind_override = 0;
   bool replaced_with_fills = false;
   if (cmd->current_cs.cs) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      const bool flush_mem =
         hk_cmd_alias_scope(cmd) ||
         (hk_cdm_opt_img_alias_active(dev) &&
          hk_cs_has_opt_img_alias_writes(cmd, cmd->current_cs.cs));
      if (hk_cdm_visibility_flush_needed(dev, cmd->current_cs.cs,
                                         flush_mem)) {
         hk_cdm_ensure_flush_space(cmd, cmd->current_cs.cs);
         hk_cdm_visibility_flush(dev, cmd->current_cs.cs, flush_mem);
      }
      /* Clear-only render passes read no application images, so they do not
       * need deferred compute->read-only image waits. */
      hk_sync_replace_render_ex(cmd, cs, before_fills, 0, 0);
      hk_cmd_buffer_end_compute(cmd);
      replaced_with_fills = true;
   }

   /* Remove the VDM control stream from the command buffer, now that it is
    * replaced by equivalent other operations. If a mid-pass split drops an
    * empty render without fills while a pre-graphics compute stream is open,
    * record it on pass_pre_gfx_wait so the next render waits on it with both
    * vertex and fragment halves without clobbering pass_tile_first/last. */
   hk_drop_empty_vdm(cmd, cs,
                     replaced_with_fills ? NULL : cmd->current_cs.pre_gfx);
   return true;
}

/*
 * Deferred whole-image clears.
 *
 * A vkCmdClearColorImage or vkCmdClearDepthStencilImage of a whole
 * single-level, single-layer attachment image is a compute job: a fill of
 * the entire allocation for a plain image, a metadata fast clear for a
 * compressed one. Applications commonly clear an image this way and
 * then begin a full-area render pass that loads it, which reads the whole
 * image back into the tilebuffer. Minecraft clears six 2976x1872 images
 * per frame like that: 138 MB of fills, then the loads.
 *
 * Instead such a clear is remembered. When the next render pass covers the
 * whole image with it as an attachment that it loads (or does not care
 * about) and stores (or does not care about), the attachment's load
 * becomes a load-op clear of the same value: the tilebuffer starts with the
 * clear value and the pass stores the image, which is what the fill
 * followed by the load and the store produces. Anything else records the
 * fill first: any other work, through hk_cmd_buffer_get_cs_general(); a
 * render pass that does not take the clear; the end of the command buffer;
 * and the commands below that order or observe earlier work without
 * recording any. A pass that may also read the image's memory takes the
 * load-op clear and records the fill as well, before the pass
 * (hk_deferred_clear_layout_use()). The fill is then recorded after the
 * barriers that followed the clear, so it is followed by a transfer-to-all
 * barrier of its own: later work still waits for it.
 */
static bool
hk_deferred_clear_subresource_ok(const struct hk_image *image,
                                 uint32_t range_count,
                                 const VkImageSubresourceRange *ranges,
                                 VkImageAspectFlags aspects,
                                 bool allow_subresource, bool allow_msaa)
{
   const bool samples_ok =
      image->vk.samples == VK_SAMPLE_COUNT_1_BIT ||
      (allow_msaa &&
       (image->vk.samples == VK_SAMPLE_COUNT_2_BIT ||
        image->vk.samples == VK_SAMPLE_COUNT_4_BIT ||
        image->vk.samples == VK_SAMPLE_COUNT_8_BIT));
   if (range_count != 1 || image->vk.image_type != VK_IMAGE_TYPE_2D ||
       image->vk.extent.depth != 1 || !samples_ok ||
       image->vk.tiling != VK_IMAGE_TILING_OPTIMAL ||
       ranges[0].aspectMask != aspects ||
       vk_image_subresource_level_count(&image->vk, &ranges[0]) != 1 ||
       vk_image_subresource_layer_count(&image->vk, &ranges[0]) != 1)
      return false;

   if (!allow_subresource) {
      if (image->vk.mip_levels != 1 || image->vk.array_layers != 1 ||
          ranges[0].baseMipLevel != 0 || ranges[0].baseArrayLayer != 0)
         return false;
   } else {
      if (ranges[0].baseMipLevel >= image->vk.mip_levels ||
          ranges[0].baseArrayLayer >= image->vk.array_layers)
         return false;
   }

   return true;
}

static bool
hk_deferred_clear_eligible_ex(struct hk_cmd_buffer *cmd,
                              const struct hk_image *image,
                              VkImageAspectFlags aspects, uint32_t range_count,
                              const VkImageSubresourceRange *ranges,
                              bool allow_subresource, bool allow_msaa)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_physical_device *pdev = hk_device_physical(dev);
   const VkImageUsageFlags attachment =
      aspects == VK_IMAGE_ASPECT_COLOR_BIT
         ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
         : VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;

   if (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT)
      return false;
   if ((image->vk.create_flags & VK_IMAGE_CREATE_ALIAS_BIT) &&
       hk_image_va_unknown_or_external(image))
      return false;

   const VkImageAspectFlags valid_aspects =
      image->vk.aspects &
      (aspects == VK_IMAGE_ASPECT_COLOR_BIT
          ? VK_IMAGE_ASPECT_COLOR_BIT
          : (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT));
   const bool aspects_ok =
      allow_subresource ? (aspects != 0 && (aspects & ~valid_aspects) == 0)
                        : (aspects == valid_aspects);

   return !cmd->in_meta &&
          cmd->vk.pool->queue_family_index < pdev->queue_family_count &&
          (pdev->queue_families[cmd->vk.pool->queue_family_index].queue_flags &
           VK_QUEUE_GRAPHICS_BIT) &&
          (image->vk.usage & attachment) && aspects_ok &&
          hk_deferred_clear_subresource_ok(image, range_count, ranges, aspects,
                                           allow_subresource, allow_msaa);
}

static bool
hk_defer_clear_internal(struct hk_cmd_buffer *cmd, struct hk_image *image,
                        VkImageAspectFlags aspects, VkFormat format,
                        const VkClearValue *value, uint32_t range_count,
                        const VkImageSubresourceRange *ranges, bool from_gfx,
                        bool allow_subresource, bool layout_hidden,
                        bool att_layout_only, const struct hk_sync_dep *gfx_dep,
                        struct hk_cs *vdm_cs)
{
   if (!hk_deferred_clear_eligible_ex(cmd, image, aspects, range_count, ranges,
                                      allow_subresource, from_gfx))
      return false;

   const uint32_t base_mip_level = ranges[0].baseMipLevel;
   const uint32_t base_array_layer = ranges[0].baseArrayLayer;

   /* Flush earlier deferred clears if this clear aliases a different deferred
    * image or partially overlaps an earlier entry's aspects on the same
    * subresource, so clear order and untouched aspects are preserved. */
   for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
      const struct hk_deferred_clear *e = &cmd->state.deferred_clear[i];
      if (e->image != image && hk_images_va_overlap_exact(e->image, image)) {
         hk_flush_deferred_clears(cmd);
         break;
      }
      if (e->image == image && e->base_mip_level == base_mip_level &&
          e->base_array_layer == base_array_layer &&
          (aspects & e->aspects) != 0 &&
          (aspects & e->aspects) != e->aspects) {
         hk_flush_deferred_clears(cmd);
         break;
      }
   }

   /* The clear is recorded here, whenever it is emitted. On split D/S,
    * invalidate only the cleared aspect plane so an untouched sibling plane
    * keeps its tracked clear state. */
   if (image->plane_count > 1 && hk_split_depth_stencil(image->vk.format)) {
      if (aspects & VK_IMAGE_ASPECT_DEPTH_BIT)
         hk_zclear_write_layers(cmd, image, 0, base_array_layer, 1);
      if (aspects & VK_IMAGE_ASPECT_STENCIL_BIT)
         hk_zclear_write_layers(cmd, image, 1, base_array_layer, 1);
   } else {
      hk_zclear_write_image(cmd, image);
   }
   hk_undef_contents_note_write(cmd, image);
   cmd->state.pending_msaa_resolve.cs = NULL;
   cmd->state.pending_msaa_resolve.resolve_pass_active = false;
   cmd->state.pending_dual_store.cs = NULL;
   cmd->state.pending_dual_store.copy_pass_active = false;

   /* The deferred clear overwrites the whole image, whether it becomes a
    * load-op clear or a fill: a pending store of those aspects is dead. */
   if (cmd->state.pending_z_store.cs &&
       cmd->state.pending_z_store.image == image && base_mip_level == 0 &&
       base_array_layer == 0 && image->vk.mip_levels == 1 &&
       image->vk.array_layers == 1) {
      if (cmd->state.pending_z_store.carried) {
         const struct hk_device *dev = hk_cmd_buffer_device(cmd);
         if (!dev ||
             __atomic_load_n(&dev->image_va_alias_gen, __ATOMIC_SEQ_CST) !=
                cmd->state.pending_z_store.alias_gen ||
             __atomic_load_n(&image->has_va_alias, __ATOMIC_SEQ_CST) != 0) {
            cmd->state.pending_z_store.cs = NULL;
         } else {
            hk_kill_pending_z_store_aspects(cmd, aspects);
         }
      } else {
         hk_kill_pending_z_store_aspects(cmd, aspects);
      }
   }

   /* A later clear covering earlier entries on the same subresource drops
    * every covered entry (for example, separate DEPTH and STENCIL clears
    * followed by a combined DEPTH|STENCIL clear), including their kept VDM
    * renders, and appends the new clear at the end. */
   struct hk_cs *dropped_vdm[HK_MAX_DEFERRED_CLEARS];
   unsigned dropped_vdm_count = 0;
   unsigned kept = 0;
   for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
      struct hk_deferred_clear *e = &cmd->state.deferred_clear[i];
      if (e->image == image && e->base_mip_level == base_mip_level &&
          e->base_array_layer == base_array_layer &&
          (aspects & e->aspects) == e->aspects) {
         if (e->vdm_cs && e->vdm_cs != vdm_cs) {
            bool seen = false;
            for (unsigned k = 0; k < dropped_vdm_count; ++k)
               seen |= dropped_vdm[k] == e->vdm_cs;
            if (!seen)
               dropped_vdm[dropped_vdm_count++] = e->vdm_cs;
         }
         continue;
      }
      if (kept != i)
         cmd->state.deferred_clear[kept] = *e;
      ++kept;
   }
   cmd->state.deferred_clear_count = kept;

   if (cmd->state.deferred_clear_count == HK_MAX_DEFERRED_CLEARS)
      hk_flush_deferred_clears(cmd);

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   uint64_t cclear_alias_gen = 0;
   bool cclear_alias_gen_valid = false;
   if (layout_hidden && dev) {
      cclear_alias_gen =
         __atomic_load_n(&dev->image_va_alias_gen, __ATOMIC_SEQ_CST);
      cclear_alias_gen_valid = hk_deferred_clear_image_is_non_aliased(image);
   }

   struct hk_deferred_clear *slot =
      &cmd->state.deferred_clear[cmd->state.deferred_clear_count++];
   *slot = (struct hk_deferred_clear){
      .image = image,
      .aspects = aspects,
      .base_mip_level = base_mip_level,
      .base_array_layer = base_array_layer,
      .format = format,
      .value = *value,
      .from_gfx = from_gfx,
      .layout_hidden = layout_hidden,
      .att_layout_only = att_layout_only,
      .zclear_tainted = cmd->state.conditional.active || cmd->in_meta ||
                        cmd->sync.brl_transition_active,
      .zclear_exposed = false,
      .cclear_exposed = false,
      .cclear_hidden_shader = false,
      .cclear_alias_gen_valid = cclear_alias_gen_valid,
      .cclear_alias_gen = cclear_alias_gen,
      .vdm_cs = vdm_cs,
   };
   if (from_gfx && gfx_dep)
      memcpy(slot->gfx_dep, gfx_dep, sizeof(slot->gfx_dep));

   for (unsigned i = dropped_vdm_count; i-- > 0;)
      hk_drop_deferred_clear_vdm(cmd, dropped_vdm[i]);
   return true;
}

/* The last deferred clear is one that no fill can stand in for: record its
 * render now, where the application cleared the image, and keep it like the
 * render of a clear-only pass. A pass that takes the clear drops it. */
static void
hk_deferred_clear_record_render(struct hk_cmd_buffer *cmd,
                                struct hk_image *image,
                                VkImageAspectFlags aspects,
                                const VkClearValue *value,
                                const VkImageSubresourceRange *range)
{
   const uint32_t seq = cmd->sync.next_seq;

   /* The render only writes this image: neither the other deferred clears nor
    * a depth store that is still pending have to be settled for it, and what
    * layout transitions discarded of other images stays discarded. */
   const struct hk_pending_z_store pending_z = cmd->state.pending_z_store;
   const uint32_t undef_count = cmd->undef_contents.count;
   assert(!cmd->state.deferred_clear_flushing);
   cmd->state.deferred_clear_flushing = true;

   uint64_t lo, hi;
   hk_image_va_range(image, &lo, &hi);
   hk_sync_xfer_begin_dst_bloom(cmd, lo, hi, false,
                                hk_image_att_bloom_cmd(cmd, &image->vk));
   hk_clear_image_with_render(cmd, image, value, range);
   hk_sync_xfer_end(cmd);

   cmd->state.deferred_clear_flushing = false;
   cmd->state.pending_z_store = pending_z;
   cmd->undef_contents.count = undef_count;

   struct hk_cs *cs = cmd->sync.last_any[HK_SYNC_VDM];
   if (vk_command_buffer_has_error(&cmd->vk) || !cs || cs->sync.seq <= seq)
      cs = NULL;

   for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
      struct hk_deferred_clear *e = &cmd->state.deferred_clear[i];
      if (e->image != image || e->aspects != aspects ||
          e->base_mip_level != range->baseMipLevel ||
          e->base_array_layer != range->baseArrayLayer)
         continue;

      e->vdm_cs = cs;
      /* The clear render itself just ran (and noted its own image write via
       * hk_sync_xfer_begin_dst_bloom above); start clean tracking from here. */
      e->zclear_tainted = cmd->state.conditional.active || cmd->in_meta ||
                          cmd->sync.brl_transition_active;
      e->zclear_exposed = false;
      e->cclear_exposed = false;
      e->cclear_hidden_shader = false;
      if (!cs) {
         memmove(e, e + 1,
                 (--cmd->state.deferred_clear_count - i) * sizeof(*e));
      }
      return;
   }
   UNREACHABLE("the clear was just deferred");
}

bool
hk_defer_clear_ex(struct hk_cmd_buffer *cmd, struct hk_image *image,
                  VkImageAspectFlags aspects, const VkClearValue *value,
                  uint32_t range_count, const VkImageSubresourceRange *ranges,
                  bool layout_hidden)
{
   /* Keep the existing transfer lowering. Render clears have their own
    * graphics dependency snapshot and fill fallback on all generations. */
   if (!agx_chip_agx3_path(hk_cmd_buffer_device(cmd)->dev.chip))
      return false;

   if (!hk_defer_clear_internal(cmd, image, aspects, VK_FORMAT_UNDEFINED, value,
                                range_count, ranges, false, true,
                                layout_hidden, false, NULL, NULL))
      return false;

   if (hk_image_clear_leaves_stale_metadata(hk_cmd_buffer_device(cmd), image,
                                            aspects, ranges[0].baseMipLevel)) {
      const VkImageSubresourceRange single_range = {
         .aspectMask = aspects,
         .baseMipLevel = ranges[0].baseMipLevel,
         .levelCount = 1,
         .baseArrayLayer = ranges[0].baseArrayLayer,
         .layerCount = 1,
      };
      hk_deferred_clear_record_render(cmd, image, aspects, value,
                                      &single_range);
   }
   return true;
}

bool
hk_defer_clear(struct hk_cmd_buffer *cmd, struct hk_image *image,
               VkImageAspectFlags aspects, const VkClearValue *value,
               uint32_t range_count, const VkImageSubresourceRange *ranges)
{
   return hk_defer_clear_ex(cmd, image, aspects, value, range_count, ranges,
                            false);
}

static bool
hk_deferred_clear_layout_att_only(VkImageLayout layout,
                                  VkImageAspectFlags aspects)
{
   switch (layout) {
   case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
      return true;
   case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
      return aspects == VK_IMAGE_ASPECT_COLOR_BIT;
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
      return (aspects & VK_IMAGE_ASPECT_COLOR_BIT) == 0;
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
      return aspects == VK_IMAGE_ASPECT_DEPTH_BIT;
   case VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
      return aspects == VK_IMAGE_ASPECT_STENCIL_BIT;
   default:
      return false;
   }
}

/* Exact GPU VA overlap check between a deferred-clear image and a buffer
 * barrier range. Fails closed on NULL/unknown/external/sparse/separate-VA/
 * unbound/overflowing addresses without requiring VK_IMAGE_CREATE_ALIAS_BIT
 * (since a VkBuffer and non-ALIAS_BIT VkImage may share a VkDeviceMemory). */
static bool
hk_image_va_overlaps_buffer_barrier(const struct hk_image *image,
                                    const VkBufferMemoryBarrier2 *b)
{
   if (!image || !b || b->buffer == VK_NULL_HANDLE)
      return true;
   if (hk_image_va_unknown_or_external(image))
      return true;

   VK_FROM_HANDLE(hk_buffer, buf, b->buffer);
   if ((buf->vk.create_flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT) ||
       buf->va != NULL || buf->raw_addr_wrapper || !buf->vk.device_address)
      return true;
   if (b->offset > buf->vk.size)
      return true;

   const uint64_t size =
      b->size == VK_WHOLE_SIZE ? (buf->vk.size - b->offset) : b->size;
   if (!size)
      return false;
   if (size > buf->vk.size - b->offset)
      return true;

   const uint64_t blo = buf->vk.device_address + b->offset;
   if (blo < buf->vk.device_address)
      return true;
   const uint64_t bhi = blo + size;
   if (bhi < blo)
      return true;

   for (unsigned p = 0; p < image->plane_count; ++p) {
      const uint64_t alo = image->planes[p].addr;
      const uint64_t ahi = alo + image->planes[p].layout.size_B;
      if (alo < bhi && blo < ahi)
         return true;
   }
   return false;
}

static bool
hk_deferred_clear_image_is_non_aliased(const struct hk_image *image)
{
   if (!image || !image->va_bind_tracked || image->disjoint ||
       image->swapchain_memory || image->ax03 ||
       image->vk.tiling != VK_IMAGE_TILING_OPTIMAL ||
       image->vk.external_handle_types != 0 ||
       (image->vk.create_flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                  VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                                  VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)) ||
       image->plane_count == 0 ||
       image->plane_count > ARRAY_SIZE(image->planes) ||
       (image->plane_count > 1 && !hk_split_depth_stencil(image->vk.format)))
      return false;

   for (unsigned p = 0; p < image->plane_count; ++p) {
      const struct hk_image_plane *plane = &image->planes[p];
      const struct hk_device_memory *mem = plane->mem;
      if (!plane->addr || plane->va || !plane->layout.size_B || !mem ||
          mem->alias_import || mem->alias_fd || mem->host_alias_tracked ||
          mem->vk.export_handle_types != 0 ||
          mem->vk.import_handle_type != 0 || mem->vk.host_ptr != NULL ||
          (mem->bo && (mem->bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE |
                                         AGX_BO_HOST_PTR))))
         return false;
   }

   return __atomic_load_n(&image->has_va_alias, __ATOMIC_SEQ_CST) == 0;
}

bool
hk_deferred_clear_can_retain_across_compute_bloom(
   const struct hk_cmd_buffer *cmd, const struct hk_deferred_clear *e,
   uint64_t cs_access_bloom)
{
   if (!cmd || !e || !e->vdm_cs || !e->image ||
       e->image->vk.mip_levels != 1 || e->image->vk.array_layers != 1)
      return false;

   if (e->image->g17p_storage_decomp && !e->layout_hidden)
      return false;

   if (e->vdm_cs->timestamp.start.handle || e->vdm_cs->timestamp.end.handle ||
       e->vdm_cs->timestamp.vtx_end.handle)
      return false;

   if (!hk_deferred_clear_image_is_non_aliased(e->image))
      return false;

   /* Strict attachment-only layout not exposed to non-attachment stages:
    * no compute descriptor can legally access this image. */
   if (e->att_layout_only && !e->non_att_visible)
      return true;

   /* Kept clear-only graphics VDM in a storage-hidden layout (such as
    * SHADER_READ_ONLY_OPTIMAL after a VkRenderPass finalLayout transition)
    * on a non-aliasable optimal image may stay deferred across a primary
    * compute dispatch whose exact descriptor image bloom is provably disjoint
    * from this image. */
   if (!e->from_gfx || !e->layout_hidden ||
       cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       (e->image->vk.create_flags & VK_IMAGE_CREATE_ALIAS_BIT) ||
       __atomic_load_n(&e->image->has_buf_va_alias, __ATOMIC_SEQ_CST) != 0 ||
       cs_access_bloom == UINT64_MAX)
      return false;

   const uint64_t bloom = hk_image_att_bloom(&e->image->vk);
   return bloom != 0 && bloom != UINT64_MAX && (cs_access_bloom & bloom) == 0;
}

bool
hk_deferred_clear_can_retain_across_compute(const struct hk_cmd_buffer *cmd,
                                            const struct hk_deferred_clear *e)
{
   return hk_deferred_clear_can_retain_across_compute_bloom(cmd, e, UINT64_MAX);
}

/* Mark pending deferred clears whose writes a pipeline barrier made visible
 * or WAW-ordered to non-attachment stages/accesses/layouts (even when the
 * barrier itself did not trigger an immediate flush). A subsequent disjoint
 * render pass must flush any marked entry before executing so shaders cannot
 * race on it. */
bool
hk_deferred_clear_note_barrier(struct hk_cmd_buffer *cmd,
                               const VkDependencyInfo *info)
{
   if (!cmd || !cmd->state.deferred_clear_count || !info)
      return false;

   bool marked = false;
   const VkPipelineStageFlags2 local_att_stages =
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   const VkAccessFlags2 local_att_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT;

   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      const uint8_t b_src = hk_csync_src_stages(b->srcStageMask);
      const uint8_t b_dst = hk_csync_dst_stages(b->dstStageMask);
      const bool non_local = (b->dstStageMask & ~local_att_stages) != 0 ||
                             (b->dstAccessMask & ~local_att_access) != 0;
      for (unsigned k = 0; k < cmd->state.deferred_clear_count; ++k) {
         struct hk_deferred_clear *e = &cmd->state.deferred_clear[k];
         const bool hit_sync = (e->sync_reach & b_src) != 0;
         if (hit_sync)
            e->sync_reach |= b_dst;
         if (!non_local)
            continue;
         if (e->att_layout_only &&
             hk_deferred_clear_image_is_non_aliased(e->image))
            continue;
         if (e->general_layout && e->sync_reach != 0 &&
             hk_deferred_clear_image_is_non_aliased(e->image) && !hit_sync)
            continue;
         e->general_layout = false;
         e->non_att_visible = true;
         marked = true;
      }
   }

   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      const uint8_t b_src = hk_csync_src_stages(b->srcStageMask);
      const uint8_t b_dst = hk_csync_dst_stages(b->dstStageMask);
      for (unsigned k = 0; k < cmd->state.deferred_clear_count; ++k) {
         if (cmd->state.deferred_clear[k].sync_reach & b_src)
            cmd->state.deferred_clear[k].sync_reach |= b_dst;
      }
      if (b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          (b->dstStageMask & ~local_att_stages) ||
          (b->dstAccessMask & ~local_att_access)) {
         for (unsigned k = 0; k < cmd->state.deferred_clear_count; ++k) {
            if (hk_image_va_overlaps_buffer_barrier(
                   cmd->state.deferred_clear[k].image, b)) {
               cmd->state.deferred_clear[k].non_att_visible = true;
               cmd->state.deferred_clear[k].layout_hidden = false;
               cmd->state.deferred_clear[k].att_layout_only = false;
               cmd->state.deferred_clear[k].general_layout = false;
               marked = true;
            }
         }
      }
   }

   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      if (b->image == VK_NULL_HANDLE) {
         for (unsigned k = 0; k < cmd->state.deferred_clear_count; ++k) {
            cmd->state.deferred_clear[k].non_att_visible = true;
            cmd->state.deferred_clear[k].layout_hidden = false;
            cmd->state.deferred_clear[k].att_layout_only = false;
            cmd->state.deferred_clear[k].general_layout = false;
            cmd->state.deferred_clear[k].sync_reach = HK_CSYNC_ALL;
         }
         return true;
      }
      VK_FROM_HANDLE(vk_image, b_vk, b->image);
      const struct hk_image *b_img = container_of(b_vk, struct hk_image, vk);
      const uint8_t b_src = hk_csync_src_stages(b->srcStageMask);
      const uint8_t b_dst = hk_csync_dst_stages(b->dstStageMask);
      for (unsigned k = 0; k < cmd->state.deferred_clear_count; ++k) {
         if (cmd->state.deferred_clear[k].sync_reach & b_src)
            cmd->state.deferred_clear[k].sync_reach |= b_dst;
      }
      const bool non_local = (b->dstStageMask & ~local_att_stages) != 0 ||
                             (b->dstAccessMask & ~local_att_access) != 0;
      const bool layout_exposed =
         hk_deferred_clear_image_is_non_aliased(b_img)
            ? !hk_clear_usage_layout_hides_storage(b_img->vk.usage, b->newLayout)
            : !hk_clear_layout_hides_storage(b->newLayout);
      const uint32_t b_mips =
         vk_image_subresource_level_count(&b_img->vk, &b->subresourceRange);
      const uint32_t b_layers =
         vk_image_subresource_layer_count(&b_img->vk, &b->subresourceRange);
      const VkImageAspectFlags b_aspects = b->subresourceRange.aspectMask;

      for (unsigned k = 0; k < cmd->state.deferred_clear_count; ++k) {
         struct hk_deferred_clear *e = &cmd->state.deferred_clear[k];
         const struct hk_image *d_img = e->image;
         if (b_img == d_img) {
            if (b_aspects != 0 && (b_aspects & e->aspects) == 0 &&
                d_img->plane_count > 1 &&
                hk_split_depth_stencil(d_img->vk.format))
               continue;
            const VkImageAspectFlags hit_aspects =
               b_aspects ? (b_aspects & e->aspects) : e->aspects;
            const bool mip_overlaps =
               b_mips == 0 ||
               (e->base_mip_level >= b->subresourceRange.baseMipLevel &&
                e->base_mip_level - b->subresourceRange.baseMipLevel < b_mips);
            const bool layer_overlaps =
               b_layers == 0 ||
               (e->base_array_layer >= b->subresourceRange.baseArrayLayer &&
                e->base_array_layer - b->subresourceRange.baseArrayLayer <
                   b_layers);
            if (mip_overlaps && layer_overlaps) {
               if (layout_exposed ||
                   b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
                   b->srcQueueFamilyIndex != b->dstQueueFamilyIndex)
                  e->layout_hidden = false;
               if (b->srcQueueFamilyIndex != b->dstQueueFamilyIndex) {
                  e->att_layout_only = false;
                  e->general_layout = false;
               } else if (b->oldLayout != b->newLayout) {
                  if (b->newLayout != VK_IMAGE_LAYOUT_GENERAL)
                     e->general_layout = false;
                  if (!hk_deferred_clear_layout_att_only(b->newLayout,
                                                         hit_aspects)) {
                     e->att_layout_only = false;
                  } else if (!e->att_layout_only && !e->non_att_visible &&
                             !non_local && b_aspects != 0 &&
                             (b_aspects & e->aspects) == e->aspects &&
                             b_mips > 0 && b_layers > 0 &&
                             b->oldLayout != VK_IMAGE_LAYOUT_UNDEFINED &&
                             (d_img->plane_count > 1 ||
                              e->aspects == d_img->vk.aspects)) {
                     e->att_layout_only = true;
                     e->general_layout = false;
                  }
               }
            }
            const bool att_only_non_aliased =
               e->att_layout_only &&
               hk_deferred_clear_image_is_non_aliased(d_img);
            if (!att_only_non_aliased &&
                (non_local ||
                 (b->oldLayout != b->newLayout &&
                  !hk_deferred_clear_layout_att_only(b->newLayout,
                                                     hit_aspects)))) {
               e->non_att_visible = true;
               if (mip_overlaps && layer_overlaps) {
                  e->att_layout_only = false;
                  e->general_layout = false;
               }
               marked = true;
            }
         } else if (hk_images_va_overlap_exact(d_img, b_img)) {
            e->layout_hidden = false;
            e->att_layout_only = false;
            e->general_layout = false;
            if (non_local || b->oldLayout != b->newLayout ||
                b->srcQueueFamilyIndex != b->dstQueueFamilyIndex) {
               e->non_att_visible = true;
               marked = true;
            }
         }
      }
   }
   return marked;
}

/* Invalidate a pending depth/stencil store (either out-of-pass or carried
 * inside an active disjoint render pass) when a pipeline barrier exposes its
 * memory to the host (directly from depth/stencil stages or through an
 * earlier execution dependency chain), transfers queue ownership, transitions
 * to presentation, or names an overlapping buffer or aliasing image.
 *
 * A host barrier whose first synchronization scope does not reach the
 * depth/stencil write (e.g., a TRANSFER -> HOST barrier draining a disjoint
 * buffer marker) cannot synchronize with this store and leaves it intact.
 * A non-host layout transition on the image itself (e.g., to
 * DEPTH_STENCIL_READ_ONLY_OPTIMAL for depth-only sampling while carrying a
 * pending stencil store) does not itself read the image; any subsequent
 * shader read is checked by per-plane descriptor tracking. */
static void
hk_barrier_check_pending_z_slot(struct hk_pending_z_store *p,
                                const VkDependencyInfo *info)
{
   if (!p->cs)
      return;
   if (!info || !p->image) {
      p->cs = NULL;
      return;
   }

   const struct hk_image *z_img = p->image;
   const VkAccessFlags2 local_att_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT;

   /* Stages from which a barrier's first scope can reach this pending Z/S
    * store (initially fragment/depth-stencil stages, plus any stages reached
    * via earlier execution dependency chains). Barriers in the same
    * VkDependencyInfo do not chain into one another. */
   const uint16_t reach = p->host_chain | HK_SYNC_GFX_FRAG;
   const bool host_reached = p->host_stage_reached;
   uint16_t next_chain = 0;
   bool next_host_stage = false;

   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      const bool src_reaches =
         (hk_sync_chain_src(b->srcStageMask) & reach) != 0 ||
         (host_reached && (b->srcStageMask & VK_PIPELINE_STAGE_2_HOST_BIT));
      if (src_reaches) {
         if (hk_sync_barrier_has_host_access(b->dstStageMask,
                                             b->dstAccessMask)) {
            p->cs = NULL;
            return;
         }
         next_chain |= hk_sync_chain_dst(b->dstStageMask);
         next_host_stage |=
            (b->dstStageMask & VK_PIPELINE_STAGE_2_HOST_BIT) != 0;
      }
   }

   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      if ((b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
           (b->dstAccessMask & ~local_att_access)) &&
          hk_image_va_overlaps_buffer_barrier(z_img, b)) {
         p->cs = NULL;
         return;
      }
      if ((hk_sync_chain_src(b->srcStageMask) & reach) != 0 ||
          (host_reached && (b->srcStageMask & VK_PIPELINE_STAGE_2_HOST_BIT))) {
         next_chain |= hk_sync_chain_dst(b->dstStageMask);
         next_host_stage |=
            (b->dstStageMask & VK_PIPELINE_STAGE_2_HOST_BIT) != 0;
      }
   }

   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      if (b->image == VK_NULL_HANDLE) {
         p->cs = NULL;
         return;
      }
      VK_FROM_HANDLE(vk_image, b_vk, b->image);
      const struct hk_image *b_img = container_of(b_vk, struct hk_image, vk);
      if (b_img == z_img) {
         if (b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
             b->newLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR ||
             b->newLayout == VK_IMAGE_LAYOUT_SHARED_PRESENT_KHR ||
             hk_sync_barrier_has_host_access(b->dstStageMask,
                                             b->dstAccessMask)) {
            p->cs = NULL;
            return;
         }
      } else if (hk_images_va_overlap_exact(z_img, b_img)) {
         p->cs = NULL;
         return;
      }
      if ((hk_sync_chain_src(b->srcStageMask) & reach) != 0 ||
          (host_reached && (b->srcStageMask & VK_PIPELINE_STAGE_2_HOST_BIT))) {
         next_chain |= hk_sync_chain_dst(b->dstStageMask);
         next_host_stage |=
            (b->dstStageMask & VK_PIPELINE_STAGE_2_HOST_BIT) != 0;
      }
   }

   p->host_chain |= next_chain;
   p->host_stage_reached |= next_host_stage;
}

void
hk_barrier_pending_z_store(struct hk_cmd_buffer *cmd,
                           const VkDependencyInfo *info)
{
   if (!cmd || cmd->driver_barrier)
      return;
   if (unlikely(cmd->state.pending_z_store.cs))
      hk_barrier_check_pending_z_slot(&cmd->state.pending_z_store, info);
   if (unlikely(cmd->sync.in_pass && cmd->used_gfx &&
                cmd->state.gfx.render.carried_z_store.cs)) {
      hk_barrier_check_pending_z_slot(&cmd->state.gfx.render.carried_z_store,
                                      info);
   }
}

/* Per-entry mask of pending deferred clears that a pipeline barrier must flush
 * so the barrier orders or exposes them in recorded order:
 *  - any host access (host availability is recorded against prior work);
 *  - for any pending ALIAS_BIT / SPARSE_BINDING deferred clear that is not
 *    provably non-aliased in a strict attachment-only layout, a global memory
 *    barrier that makes writes visible to non-attachment reads (which could
 *    read the memory through a different aliased resource in the next pass);
 *  - a buffer barrier whose VA overlaps the deferred clear image with
 *    non-attachment visibility or a queue ownership transfer;
 *  - an image barrier on a deferred clear image itself (queue transfer,
 *    UNDEFINED discard, or non-attachment visibility on an aliasable entry) or
 *    on a different image whose VA overlaps a deferred clear image. */
static bool
hk_deferred_clear_barrier_flush_mask(const struct hk_cmd_buffer *cmd,
                                     const VkDependencyInfo *info,
                                     bool flush_out[HK_MAX_DEFERRED_CLEARS])
{
   memset(flush_out, 0, HK_MAX_DEFERRED_CLEARS * sizeof(flush_out[0]));
   if (!cmd || !cmd->state.deferred_clear_count)
      return false;

   const unsigned count = cmd->state.deferred_clear_count;
   if (!info || hk_sync_dependency_has_host_access(info)) {
      for (unsigned k = 0; k < count; ++k)
         flush_out[k] = true;
      return true;
   }

   const VkAccessFlags2 local_att_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT;

   bool may_alias[HK_MAX_DEFERRED_CLEARS] = {false};
   bool any_may_alias = false;
   for (unsigned k = 0; k < count; ++k) {
      const struct hk_deferred_clear *e = &cmd->state.deferred_clear[k];
      if ((e->image->vk.create_flags &
           (VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_SPARSE_BINDING_BIT)) &&
          !(e->att_layout_only &&
            hk_deferred_clear_image_is_non_aliased(e->image))) {
         may_alias[k] = true;
         any_may_alias = true;
      }
   }

   bool any_flush = false;
   if (any_may_alias) {
      bool mem_non_att = false;
      for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
         if (info->pMemoryBarriers[i].dstAccessMask & ~local_att_access) {
            mem_non_att = true;
            break;
         }
      }
      if (mem_non_att) {
         for (unsigned k = 0; k < count; ++k) {
            if (may_alias[k]) {
               flush_out[k] = true;
               any_flush = true;
            }
         }
      }
   }

   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      if (b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          (b->dstAccessMask & ~local_att_access)) {
         for (unsigned k = 0; k < count; ++k) {
            if (!flush_out[k] &&
                hk_image_va_overlaps_buffer_barrier(
                   cmd->state.deferred_clear[k].image, b)) {
               flush_out[k] = true;
               any_flush = true;
            }
         }
      }
   }

   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      if (b->image == VK_NULL_HANDLE) {
         for (unsigned k = 0; k < count; ++k)
            flush_out[k] = true;
         return true;
      }
      VK_FROM_HANDLE(vk_image, b_vk, b->image);
      const struct hk_image *b_img = container_of(b_vk, struct hk_image, vk);
      const bool transfer = b->srcQueueFamilyIndex != b->dstQueueFamilyIndex;
      const VkImageAspectFlags b_aspects = b->subresourceRange.aspectMask;

      for (unsigned k = 0; k < count; ++k) {
         if (flush_out[k])
            continue;
         const struct hk_deferred_clear *e = &cmd->state.deferred_clear[k];
         const struct hk_image *d_img = e->image;
         if (b_img == d_img) {
            if (transfer) {
               flush_out[k] = true;
               any_flush = true;
               continue;
            }
            if (b_aspects != 0 && (b_aspects & e->aspects) == 0 &&
                d_img->plane_count > 1 &&
                hk_split_depth_stencil(d_img->vk.format))
               continue;
            if (b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
                (may_alias[k] && (b->dstAccessMask & ~local_att_access))) {
               flush_out[k] = true;
               any_flush = true;
            }
         } else if (hk_images_va_overlap_exact(d_img, b_img)) {
            if (transfer || b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
                b->oldLayout != b->newLayout || b->dstAccessMask != 0) {
               flush_out[k] = true;
               any_flush = true;
            }
         }
      }
   }

   return any_flush;
}

bool
hk_deferred_clear_barrier_flushes(const struct hk_cmd_buffer *cmd,
                                  const VkDependencyInfo *info)
{
   bool flush[HK_MAX_DEFERRED_CLEARS];
   return hk_deferred_clear_barrier_flush_mask(cmd, info, flush);
}

/* A buffer command (copy, fill, update) cannot access an image except
 * through memory the two share. Keep the deferred clears across one whose
 * buffer ranges miss every image they clear; call it for each range of the
 * command before recording it, and clear deferred_clear_hold after. */
void
hk_deferred_clears_hold_buffer(struct hk_cmd_buffer *cmd, uint64_t addr,
                               uint64_t size)
{
   /* The same holds for the depth image of a pending store. */
   const struct hk_image *z_image = cmd->state.pending_z_store.cs
                                       ? cmd->state.pending_z_store.image
                                       : NULL;
   if (z_image) {
      if (hk_image_va_unknown_or_external(z_image) ||
          (size && (!addr || addr + size < addr))) {
         cmd->state.pending_z_store.cs = NULL;
      } else if (size) {
         for (unsigned p = 0; p < z_image->plane_count; ++p) {
            const uint64_t base = z_image->planes[p].addr;
            const uint64_t end = base + z_image->planes[p].layout.size_B;
            if (addr < end && base < addr + size) {
               cmd->state.pending_z_store.cs = NULL;
               break;
            }
         }
      }
   }

   /* The same holds for the images of a pending dual-store copy candidate. */
   if (cmd->state.pending_dual_store.cs) {
      const struct hk_image *ds_images[3] = {
         cmd->state.pending_dual_store.src_image,
         cmd->state.pending_dual_store.z_image,
         cmd->state.pending_dual_store.s_image,
      };
      for (unsigned k = 0; k < ARRAY_SIZE(ds_images) &&
                           cmd->state.pending_dual_store.cs; ++k) {
         const struct hk_image *img = ds_images[k];
         if (!img)
            continue;
         if (hk_image_va_unknown_or_external(img) ||
             (size && (!addr || addr + size < addr))) {
            cmd->state.pending_dual_store.cs = NULL;
            cmd->state.pending_dual_store.copy_pass_active = false;
            break;
         }
         if (size) {
            for (unsigned p = 0; p < img->plane_count; ++p) {
               const uint64_t base = img->planes[p].addr;
               const uint64_t end = base + img->planes[p].layout.size_B;
               if (addr < end && base < addr + size) {
                  cmd->state.pending_dual_store.cs = NULL;
                  cmd->state.pending_dual_store.copy_pass_active = false;
                  break;
               }
            }
         }
      }
   }

   if (!cmd->state.deferred_clear_count) {
      cmd->state.deferred_clear_hold =
         cmd->state.pending_z_store.cs != NULL ||
         cmd->state.pending_dual_store.cs != NULL;
      return;
   }

   for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
      const struct hk_image *image = cmd->state.deferred_clear[i].image;
      if (((image->vk.create_flags &
            (VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_SPARSE_BINDING_BIT)) &&
           hk_image_va_unknown_or_external(image)) ||
          (size && (!addr || addr + size < addr))) {
         hk_flush_deferred_clears(cmd);
         return;
      }
      for (unsigned p = 0; p < image->plane_count; ++p) {
         const uint64_t base = image->planes[p].addr;
         const uint64_t end = base + image->planes[p].layout.size_B;
         if (!base || (size && addr < end && base < addr + size)) {
            hk_flush_deferred_clears(cmd);
            return;
         }
      }
   }
   cmd->state.deferred_clear_hold = true;
}

/* Whether a fill of any clear that this kept render makes would leave stale
 * metadata or degrade a kept multisample render clear into a compute fill.
 * The render then has to stay, for all of its clears. */
static bool
hk_deferred_clear_vdm_must_stay_entries(const struct hk_device *dev,
                                        const struct hk_deferred_clear *entries,
                                        unsigned count,
                                        const struct hk_cs *vdm_cs)
{
   for (unsigned i = 0; i < count; ++i) {
      const struct hk_deferred_clear *e = &entries[i];
      if (e->vdm_cs == vdm_cs &&
          (e->carried_across_draw ||
           e->image->vk.samples > VK_SAMPLE_COUNT_1_BIT ||
           hk_image_clear_leaves_stale_metadata(dev, e->image, e->aspects,
                                                e->base_mip_level)))
         return true;
   }
   return false;
}

/* On kernels advertising ORDERED_PARTIAL_RENDERS (hk_sync_load_hazard_frag()),
 * keeping a graphics clear-only VDM at vkEndCommandBuffer() avoids lowering
 * uncompressed clears into a cross-CB compute fill (which emits a full
 * HK_SYNC_GFX -> HK_SYNC_ALL barrier and forces a following render pass that
 * loads the attachment to serialize both TA and 3D behind the CDM job).
 * Keeping the VDM lets the next command buffer's render pass wait on the clear
 * in its fragment half only (TA || 3D), and lets
 * hk_coalesce_deferred_clear_vdms() fold uncompressed and compressed clears
 * into one VDM stream. Drop back to a compute fill if any entry on this VDM
 * came from vkCmdClear*Image() or became visible to non-attachment stages. */
static bool
hk_deferred_clear_vdm_keep_at_end(const struct hk_cmd_buffer *cmd,
                                  const struct hk_deferred_clear *entries,
                                  unsigned count,
                                  const struct hk_cs *vdm_cs)
{
   if (!cmd->state.deferred_clear_flushing_at_end ||
       !hk_sync_load_hazard_frag(hk_cmd_buffer_device(cmd)))
      return false;

   bool any = false;
   for (unsigned i = 0; i < count; ++i) {
      const struct hk_deferred_clear *e = &entries[i];
      if (e->vdm_cs != vdm_cs)
         continue;
      if (!e->from_gfx || e->non_att_visible)
         return false;
      any = true;
   }
   return any;
}

/* Unless a render pass follows (or vkEndCommandBuffer() keeps an eligible
 * attachment-only clear render on ORDERED_PARTIAL_RENDERS kernels), turn the
 * kept clear-only VDM renders back into deferred fills: a clear that compute,
 * a transfer, or a barrier flushes is cheaper as a compute fill than as a
 * render of its own. Every entry of a dropped render is filled. A render that
 * no fill can stand in for stays where it was recorded.
 *
 * Must run while all entries (both flushed and retained) still live in
 * cmd->state.deferred_clear[] so hk_sync_forget_stream() rewrites every
 * entry's gfx_dep[].cut before the dropped VDM is recycled into pool->free_cs.
 * When flush != NULL, every sibling sharing a VDM with a flushed entry must
 * already have flush[j] == true. */
static void
hk_unkeep_deferred_clear_vdms_masked(struct hk_cmd_buffer *cmd,
                                     const bool *flush)
{
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const unsigned count = cmd->state.deferred_clear_count;
   struct hk_cs *vdm[HK_MAX_DEFERRED_CLEARS];
   unsigned vdm_count = 0;
   for (unsigned i = 0; i < count; ++i) {
      if (flush && !flush[i])
         continue;
      struct hk_deferred_clear *e = &cmd->state.deferred_clear[i];
      if (!e->vdm_cs ||
          hk_deferred_clear_vdm_must_stay_entries(
             dev, cmd->state.deferred_clear, count, e->vdm_cs) ||
          hk_deferred_clear_vdm_keep_at_end(cmd, cmd->state.deferred_clear,
                                            count, e->vdm_cs))
         continue;
      bool seen = false;
      for (unsigned k = 0; k < vdm_count; ++k)
         seen |= vdm[k] == e->vdm_cs;
      if (!seen)
         vdm[vdm_count++] = e->vdm_cs;
      e->vdm_cs = NULL;
   }
   for (unsigned i = vdm_count; i-- > 0;)
      hk_drop_deferred_clear_vdm(cmd, vdm[i]);
}

static void
hk_flush_deferred_clear_gfx_batch_end(
   struct hk_cmd_buffer *cmd, const struct list_head *before_batch,
   const struct hk_deferred_clear *entries, const unsigned *batch_idx,
   unsigned batch_count)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (cmd->current_cs.cs) {
      const bool flush_mem =
         hk_cmd_alias_scope(cmd) ||
         (hk_cdm_opt_img_alias_active(dev) &&
          hk_cs_has_opt_img_alias_writes(cmd, cmd->current_cs.cs));
      if (hk_cdm_visibility_flush_needed(dev, cmd->current_cs.cs,
                                         flush_mem)) {
         hk_cdm_ensure_flush_space(cmd, cmd->current_cs.cs);
         hk_cdm_visibility_flush(dev, cmd->current_cs.cs, flush_mem);
      }
   }

   struct hk_cs *first = NULL;
   list_for_each_entry_from(struct hk_cs, it, before_batch->next,
                            &cmd->control_streams, node) {
      if (it->type == HK_CS_CDM && (it->sync.kind & HK_SYNC_GFX)) {
         first = it;
         break;
      }
   }

   for (unsigned b = 0; b < batch_count; ++b) {
      const struct hk_deferred_clear *e = &entries[batch_idx[b]];
      if (first)
         hk_sync_apply_dep(cmd, first, e->gfx_dep);
      /* The saved dependencies are those of a render: they hold no wait on an
       * earlier complete write of the image, which a compute fill needs. */
      hk_sync_flushed_fill_subresource(
         cmd, before_batch, &e->image->vk, e->base_mip_level,
         e->base_array_layer,
         u_minify(e->image->vk.extent.width, e->base_mip_level),
         u_minify(e->image->vk.extent.height, e->base_mip_level));
   }

   hk_cmd_buffer_end_compute(cmd);
   cmd->sync.kind_override = 0;
}

struct hk_clear_vdm_batch {
   uint32_t width, height;
   bool from_gfx;
   unsigned color_count;
   unsigned color_idx[HK_MAX_RTS];
   VkFormat color_formats[HK_MAX_RTS];
   int depth_idx;
   int stencil_idx;
   struct hk_image *ds_image;
   uint32_t ds_mip;
   uint32_t ds_layer;
   struct hk_cs *sole_vdm;
   bool multi_vdm;
};

static bool
hk_clear_vdm_in_set(const struct hk_cs *cs, struct hk_cs *const *set,
                    unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      if (set[i] == cs)
         return true;
   }
   return false;
}

static bool
hk_clear_vdm_batch_has_vdm(const struct hk_clear_vdm_batch *b,
                           const struct hk_deferred_clear *entries,
                           const struct hk_cs *vdm)
{
   for (unsigned i = 0; i < b->color_count; ++i) {
      if (entries[b->color_idx[i]].vdm_cs == vdm)
         return true;
   }
   if (b->depth_idx >= 0 && entries[b->depth_idx].vdm_cs == vdm)
      return true;
   if (b->stencil_idx >= 0 && entries[b->stencil_idx].vdm_cs == vdm)
      return true;
   return false;
}

static void
hk_clear_vdm_batch_note_vdm(struct hk_clear_vdm_batch *b, struct hk_cs *vdm)
{
   if (!b->sole_vdm)
      b->sole_vdm = vdm;
   else if (b->sole_vdm != vdm)
      b->multi_vdm = true;
}

static bool
hk_clear_vdm_image_conflicts(const struct hk_image *a, const struct hk_image *b)
{
   return a == b || hk_images_va_overlap_exact(a, b);
}

static unsigned
hk_plan_clear_vdm_batches(const struct hk_device *dev,
                          const struct hk_deferred_clear *entries,
                          unsigned count, struct hk_cs *const *old_vdms,
                          unsigned old_count,
                          struct hk_clear_vdm_batch *batches)
{
   unsigned batch_count = 0;

   for (unsigned i = 0; i < count; ++i) {
      const struct hk_deferred_clear *e = &entries[i];
      if (!e->vdm_cs || !hk_clear_vdm_in_set(e->vdm_cs, old_vdms, old_count))
         continue;

      const uint32_t w = u_minify(e->image->vk.extent.width, e->base_mip_level);
      const uint32_t h = u_minify(e->image->vk.extent.height, e->base_mip_level);
      const bool is_color = e->aspects == VK_IMAGE_ASPECT_COLOR_BIT;
      const bool want_d = (e->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
      const bool want_s = (e->aspects & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
      const VkFormat view_fmt =
         (is_color && e->format != VK_FORMAT_UNDEFINED) ? e->format
                                                        : e->image->vk.format;

      bool placed = false;
      for (unsigned b = 0; b < batch_count; ++b) {
         struct hk_clear_vdm_batch *dst = &batches[b];
         if (dst->width != w || dst->height != h ||
             dst->from_gfx != e->from_gfx)
            continue;

         if (is_color) {
            if (dst->color_count >= HK_MAX_RTS)
               continue;
            bool conflict =
               dst->ds_image && hk_clear_vdm_image_conflicts(dst->ds_image, e->image);
            for (unsigned c = 0; !conflict && c < dst->color_count; ++c) {
               if (hk_clear_vdm_image_conflicts(
                      entries[dst->color_idx[c]].image, e->image))
                  conflict = true;
            }
            if (conflict)
               continue;

            VkFormat trial[HK_MAX_RTS];
            memcpy(trial, dst->color_formats,
                   dst->color_count * sizeof(trial[0]));
            trial[dst->color_count] = view_fmt;
            if (!hk_deferred_clear_tilebuffer_fits(dev, trial,
                                                   dst->color_count + 1))
               continue;

            dst->color_formats[dst->color_count] = view_fmt;
            dst->color_idx[dst->color_count++] = i;
            hk_clear_vdm_batch_note_vdm(dst, e->vdm_cs);
            placed = true;
            break;
         } else {
            if (!dst->ds_image) {
               bool conflict = false;
               for (unsigned c = 0; !conflict && c < dst->color_count; ++c) {
                  if (hk_clear_vdm_image_conflicts(
                         entries[dst->color_idx[c]].image, e->image))
                     conflict = true;
               }
               if (conflict)
                  continue;

               dst->ds_image = e->image;
               dst->ds_mip = e->base_mip_level;
               dst->ds_layer = e->base_array_layer;
               if (want_d)
                  dst->depth_idx = (int)i;
               if (want_s)
                  dst->stencil_idx = (int)i;
               hk_clear_vdm_batch_note_vdm(dst, e->vdm_cs);
               placed = true;
               break;
            } else if (dst->ds_image == e->image &&
                       dst->ds_mip == e->base_mip_level &&
                       dst->ds_layer == e->base_array_layer &&
                       (!want_d || dst->depth_idx < 0) &&
                       (!want_s || dst->stencil_idx < 0)) {
               if (want_d)
                  dst->depth_idx = (int)i;
               if (want_s)
                  dst->stencil_idx = (int)i;
               hk_clear_vdm_batch_note_vdm(dst, e->vdm_cs);
               placed = true;
               break;
            }
         }
      }

      if (!placed) {
         assert(batch_count < HK_MAX_DEFERRED_CLEARS);
         struct hk_clear_vdm_batch *dst = &batches[batch_count++];
         *dst = (struct hk_clear_vdm_batch){
            .width = w,
            .height = h,
            .from_gfx = e->from_gfx,
            .depth_idx = -1,
            .stencil_idx = -1,
            .sole_vdm = e->vdm_cs,
         };
         if (is_color) {
            dst->color_formats[0] = view_fmt;
            dst->color_idx[0] = i;
            dst->color_count = 1;
         } else {
            dst->ds_image = e->image;
            dst->ds_mip = e->base_mip_level;
            dst->ds_layer = e->base_array_layer;
            if (want_d)
               dst->depth_idx = (int)i;
            if (want_s)
               dst->stencil_idx = (int)i;
         }
      }
   }

   return batch_count;
}

static bool
hk_clear_vdm_entry_eligible(const struct hk_cmd_buffer *cmd,
                            const struct hk_deferred_clear *e)
{
   const struct hk_cs *v = e->vdm_cs;
   if (!v || v->type != HK_CS_VDM || v->stats.cmds != 0 ||
       v->m5_continued_pass ||
       (v->sync.kind & (HK_SYNC_STAMP | HK_SYNC_QRESET)) ||
       v->timestamp.start.handle || v->timestamp.end.handle ||
       v->timestamp.vtx_end.handle || v->stream_linked || v->link_weak_end ||
       v->calls_stream || v->sync.brl_transition || v->sync.heap_slot ||
       cmd->sync.lead_ts_vdm == v || cmd->sync.as_build_end_cs == v ||
       hk_deferred_clear_vdm_in_use(cmd, v))
      return false;

   if (!e->image || e->image->vk.samples != 1 ||
       e->image->vk.image_type != VK_IMAGE_TYPE_2D ||
       e->image->vk.extent.depth != 1 ||
       e->base_mip_level >= e->image->vk.mip_levels ||
       e->base_array_layer >= e->image->vk.array_layers)
      return false;

   const VkImageAspectFlags ds_mask =
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
   return e->aspects == VK_IMAGE_ASPECT_COLOR_BIT ||
          (e->aspects != 0 && (e->aspects & ~ds_mask) == 0);
}

/* Coalesce one maximal contiguous run old_vdms[0..old_count-1] of kept
 * clear-only VDM streams in cmd->control_streams in place (whether at the tail
 * or ahead of intervening streams) into fewer multi-attachment empty render
 * passes without shrinking tile size, spilling the tilebuffer, or reordering
 * across any intervening stream. */
static void
hk_coalesce_deferred_clear_vdm_run(struct hk_cmd_buffer *cmd, const char *why,
                                   struct hk_deferred_clear *entries,
                                   unsigned count, struct hk_cs **old_vdms,
                                   unsigned old_count)
{
   /* Never reorder across aliasing images: if two entries in old_vdms[]
    * overlap in VA (other than disjoint depth/stencil aspects on the exact
    * same subresource), trim the earlier VDM out of the coalescing window so
    * every remaining batch is strictly pairwise VA-disjoint. */
   for (unsigned trim = 0; trim < old_count; ) {
      bool conflict_at_or_before = false;
      for (unsigned i = 0; i < count && !conflict_at_or_before; ++i) {
         const struct hk_deferred_clear *a = &entries[i];
         if (!a->vdm_cs ||
             !hk_clear_vdm_in_set(a->vdm_cs, &old_vdms[trim],
                                  old_count - trim))
            continue;
         unsigned pos_a = old_count;
         for (unsigned p = trim; p < old_count; ++p) {
            if (old_vdms[p] == a->vdm_cs) {
               pos_a = p;
               break;
            }
         }
         for (unsigned j = i + 1; j < count; ++j) {
            const struct hk_deferred_clear *b = &entries[j];
            if (!b->vdm_cs ||
                !hk_clear_vdm_in_set(b->vdm_cs, &old_vdms[trim],
                                     old_count - trim))
               continue;
            if (!hk_clear_vdm_image_conflicts(a->image, b->image))
               continue;
            const bool same_ds_disjoint =
               a->image == b->image &&
               a->base_mip_level == b->base_mip_level &&
               a->base_array_layer == b->base_array_layer &&
               ((a->aspects == VK_IMAGE_ASPECT_DEPTH_BIT &&
                 b->aspects == VK_IMAGE_ASPECT_STENCIL_BIT) ||
                (a->aspects == VK_IMAGE_ASPECT_STENCIL_BIT &&
                 b->aspects == VK_IMAGE_ASPECT_DEPTH_BIT));
            if (same_ds_disjoint)
               continue;
            unsigned pos_b = old_count;
            for (unsigned p = trim; p < old_count; ++p) {
               if (old_vdms[p] == b->vdm_cs) {
                  pos_b = p;
                  break;
               }
            }
            const unsigned earlier = MIN2(pos_a, pos_b);
            trim = earlier + 1;
            conflict_at_or_before = true;
            break;
         }
      }
      if (!conflict_at_or_before) {
         if (trim > 0) {
            old_count -= trim;
            memmove(&old_vdms[0], &old_vdms[trim],
                    old_count * sizeof(old_vdms[0]));
         }
         break;
      }
      if (old_count - trim < 2)
         return;
   }
   if (old_count < 2)
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_clear_vdm_batch batches[HK_MAX_DEFERRED_CLEARS];
   unsigned batch_count = 0;

   while (old_count >= 2) {
      batch_count = hk_plan_clear_vdm_batches(dev, entries, count, old_vdms,
                                              old_count, batches);
      if (batch_count == 0 || batch_count >= old_count)
         return;

      bool first_merged = false;
      for (unsigned b = 0; b < batch_count; ++b) {
         if (batches[b].multi_vdm &&
             hk_clear_vdm_batch_has_vdm(&batches[b], entries, old_vdms[0])) {
            first_merged = true;
            break;
         }
      }
      if (first_merged)
         break;

      memmove(&old_vdms[0], &old_vdms[1],
              (--old_count) * sizeof(old_vdms[0]));
   }
   if (old_count < 2 || batch_count == 0 || batch_count >= old_count)
      return;

   const bool is_tail =
      &old_vdms[old_count - 1]->node == cmd->control_streams.prev;
   if (is_tail && (cmd->current_cs.cs || hk_sync_xfer_pending(&cmd->sync)))
      return;

   struct hk_sync_state saved_sync;
   size_t saved_pass_records_size = 0;
   struct hk_cs *saved_open_cs = NULL;
   bool rpack_tail_clean = false;
   bool pass_merge_clean = false;
   bool pending_resolve_clean = false;
   bool pending_dual_clean = false;
   if (!is_tail) {
      saved_sync = cmd->sync;
      saved_pass_records_size = cmd->sync_pass_records.size;
      rpack_tail_clean =
         cmd->render_pack.tail_open && cmd->render_pack.tail_stream &&
         !hk_clear_vdm_in_set(cmd->render_pack.tail_stream, old_vdms,
                              old_count) &&
         cmd->render_pack.tail_next_seq == cmd->sync.next_seq &&
         cmd->render_pack.tail_epoch == cmd->sync.epoch;
      pass_merge_clean =
         cmd->pass_merge.valid && cmd->pass_merge.cs &&
         !hk_clear_vdm_in_set(cmd->pass_merge.cs, old_vdms, old_count) &&
         cmd->pass_merge.next_seq == cmd->sync.next_seq &&
         cmd->pass_merge.sync_epoch == cmd->sync.epoch;
      pending_resolve_clean =
         cmd->state.pending_msaa_resolve.cs &&
         !hk_clear_vdm_in_set(cmd->state.pending_msaa_resolve.cs, old_vdms,
                              old_count) &&
         cmd->state.pending_msaa_resolve.next_seq == cmd->sync.next_seq;
      pending_dual_clean =
         cmd->state.pending_dual_store.cs &&
         !hk_clear_vdm_in_set(cmd->state.pending_dual_store.cs, old_vdms,
                              old_count) &&
         cmd->state.pending_dual_store.next_seq == cmd->sync.next_seq;
      saved_open_cs = cmd->current_cs.cs;
      cmd->current_cs.cs = NULL;
   }

   struct hk_cs *new_vdms[HK_MAX_DEFERRED_CLEARS];
   for (unsigned b = 0; b < batch_count; ++b) {
      const struct hk_clear_vdm_batch *batch = &batches[b];
      const struct hk_deferred_clear *color_ptrs[HK_MAX_RTS];
      for (unsigned c = 0; c < batch->color_count; ++c)
         color_ptrs[c] = &entries[batch->color_idx[c]];
      const struct hk_deferred_clear *depth_ptr =
         batch->depth_idx >= 0 ? &entries[batch->depth_idx] : NULL;
      const struct hk_deferred_clear *stencil_ptr =
         batch->stencil_idx >= 0 ? &entries[batch->stencil_idx] : NULL;

      new_vdms[b] = hk_clear_deferred_batch_with_render(
         cmd, color_ptrs, batch->color_count, depth_ptr, stencil_ptr,
         batch->width, batch->height, batch->from_gfx);
      if (!new_vdms[b]) {
         if (!is_tail) {
            cmd->current_cs.cs = saved_open_cs;
            for (unsigned k = b; k-- > 0;) {
               struct hk_cs *drop = new_vdms[k];
               if (drop->alias_sites) {
                  hk_cmd_buffer_drop_alias_sites(cmd, drop->start,
                                                 drop->current);
                  drop->alias_sites = 0;
               }
               if (drop->sparse_sites) {
                  hk_cmd_buffer_drop_sparse_sites(cmd, drop->start,
                                                  drop->current);
                  drop->sparse_sites = 0;
               }
               list_del(&drop->node);
               hk_cs_recycle_for_cmd(cmd, drop);
            }
            const uint32_t cur_next_seq = cmd->sync.next_seq;
            cmd->sync = saved_sync;
            cmd->sync.next_seq = cur_next_seq;
            cmd->sync.epoch++;
            cmd->sync_pass_records.size = saved_pass_records_size;
         } else {
            for (unsigned k = b; k-- > 0;)
               hk_drop_deferred_clear_vdm(cmd, new_vdms[k]);
         }
         return;
      }
   }

   if (!is_tail)
      cmd->current_cs.cs = saved_open_cs;

   const uint8_t old_expose_mark = old_vdms[0]->att_only_expose_mark;
   const uint32_t old_expose_gen = old_vdms[0]->att_only_expose_gen;
   const uint8_t old_sync_mark = old_vdms[0]->sync_event_mark;
   const uint32_t old_sync_gen = old_vdms[0]->sync_event_overflow_gen;
   const uint32_t old_unknown_gen = old_vdms[0]->zclear_unknown_gen;

   hk_sync_replace_vdm_run(cmd, old_vdms, old_count, new_vdms, batch_count,
                           is_tail ? NULL : &saved_sync,
                           saved_pass_records_size);

   struct hk_cs *last_new = new_vdms[batch_count - 1];
   for (unsigned i = 0; i < count; ++i) {
      if (hk_clear_vdm_in_set(entries[i].gfx_dep[HK_SYNC_VDM].cut, old_vdms,
                              old_count))
         entries[i].gfx_dep[HK_SYNC_VDM].cut = last_new;
   }
   for (unsigned b = 0; b < batch_count; ++b) {
      const struct hk_clear_vdm_batch *batch = &batches[b];
      new_vdms[b]->att_only_expose_mark = old_expose_mark;
      new_vdms[b]->att_only_expose_gen = old_expose_gen;
      new_vdms[b]->sync_event_mark = old_sync_mark;
      new_vdms[b]->sync_event_overflow_gen = old_sync_gen;
      new_vdms[b]->zclear_unknown_gen = old_unknown_gen;
      if (cmd->zclear.enabled && !vk_command_buffer_has_error(&cmd->vk) &&
          hk_dead_clear_cs_eligible(new_vdms[b])) {
         struct hk_dead_clear_plane planes[HK_DEAD_CLEAR_MAX_PLANES];
         unsigned plane_count = 0;
         bool ok = true;
         for (unsigned c = 0; c < batch->color_count && ok; ++c) {
            const struct hk_deferred_clear *e = &entries[batch->color_idx[c]];
            const VkFormat view_fmt =
               e->format != VK_FORMAT_UNDEFINED ? e->format
                                                : e->image->vk.format;
            if (!(e->att_layout_only || e->general_layout) ||
                e->non_att_visible || e->zclear_tainted ||
                e->base_mip_level != 0 || !e->cclear_alias_gen_valid ||
                e->image->vk.extent.width != batch->width ||
                e->image->vk.extent.height != batch->height ||
                plane_count >= HK_DEAD_CLEAR_MAX_PLANES ||
                !hk_dead_clear_plane_init_color(
                   dev, e->image, e->base_array_layer,
                   hk_format_to_pipe_format(view_fmt), &e->value.color,
                   e->cclear_alias_gen, true, &planes[plane_count])) {
               ok = false;
               break;
            }
            planes[plane_count].general_layout =
               !e->att_layout_only && e->general_layout;
            planes[plane_count].storage_capable =
               e->image->vk.usage == 0 ||
               (e->image->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0;
            plane_count++;
         }
         if (ok && batch->depth_idx >= 0) {
            const struct hk_deferred_clear *e = &entries[batch->depth_idx];
            if (!(e->att_layout_only || e->general_layout) ||
                e->non_att_visible || e->zclear_tainted ||
                e->base_mip_level != 0 || !e->cclear_alias_gen_valid ||
                e->image->vk.extent.width != batch->width ||
                e->image->vk.extent.height != batch->height ||
                plane_count >= HK_DEAD_CLEAR_MAX_PLANES ||
                !hk_dead_clear_plane_init_zs(
                   dev, e->image, VK_IMAGE_ASPECT_DEPTH_BIT,
                   e->base_array_layer, &e->value.depthStencil,
                   e->cclear_alias_gen, true, &planes[plane_count])) {
               ok = false;
            } else {
               planes[plane_count].general_layout =
                  !e->att_layout_only && e->general_layout;
               planes[plane_count].storage_capable =
                  e->image->vk.usage == 0 ||
                  (e->image->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0;
               plane_count++;
            }
         }
         if (ok && batch->stencil_idx >= 0) {
            const struct hk_deferred_clear *e = &entries[batch->stencil_idx];
            if (!(e->att_layout_only || e->general_layout) ||
                e->non_att_visible || e->zclear_tainted ||
                e->base_mip_level != 0 || !e->cclear_alias_gen_valid ||
                e->image->vk.extent.width != batch->width ||
                e->image->vk.extent.height != batch->height ||
                plane_count >= HK_DEAD_CLEAR_MAX_PLANES ||
                !hk_dead_clear_plane_init_zs(
                   dev, e->image, VK_IMAGE_ASPECT_STENCIL_BIT,
                   e->base_array_layer, &e->value.depthStencil,
                   e->cclear_alias_gen, true, &planes[plane_count])) {
               ok = false;
            } else {
               planes[plane_count].general_layout =
                  !e->att_layout_only && e->general_layout;
               planes[plane_count].storage_capable =
                  e->image->vk.usage == 0 ||
                  (e->image->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0;
               plane_count++;
            }
         }
         if (ok && plane_count > 0) {
            struct hk_dead_clear_info *dc = hk_dead_clear_add(cmd);
            if (dc) {
               dc->plane_count = plane_count;
               dc->att_only_expose_mark = new_vdms[b]->att_only_expose_mark;
               dc->att_only_expose_gen = new_vdms[b]->att_only_expose_gen;
               dc->sync_event_mark = new_vdms[b]->sync_event_mark;
               dc->sync_event_overflow_gen =
                  new_vdms[b]->sync_event_overflow_gen;
               dc->zclear_unknown_gen = new_vdms[b]->zclear_unknown_gen;
               memcpy(dc->planes, planes, plane_count * sizeof(planes[0]));
               new_vdms[b]->dead_clear = dc;
            }
         }
      }
      for (unsigned c = 0; c < batch->color_count; ++c)
         entries[batch->color_idx[c]].vdm_cs = new_vdms[b];
      if (batch->depth_idx >= 0)
         entries[batch->depth_idx].vdm_cs = new_vdms[b];
      if (batch->stencil_idx >= 0)
         entries[batch->stencil_idx].vdm_cs = new_vdms[b];
   }

   for (unsigned i = old_count; i-- > 0;) {
      struct hk_cs *vdm_cs = old_vdms[i];
      if (cmd->render_pack.head_stream == vdm_cs) {
         cmd->render_pack.head = false;
         cmd->render_pack.head_stream = NULL;
         cmd->render_pack.head_why = "deferred clear";
      }
      if (cmd->render_pack.tail_stream == vdm_cs) {
         cmd->render_pack.tail_open = false;
         cmd->render_pack.tail_stream = NULL;
      }
      if (cmd->pass_merge.cs == vdm_cs) {
         cmd->pass_merge.valid = false;
         cmd->pass_merge.cs = NULL;
      }
      if (cmd->m5_superset.cs == vdm_cs)
         hk_m5_superset_clear(cmd);
      if (vdm_cs->alias_sites) {
         assert(!vdm_cs->stream_linked && !vdm_cs->link_weak_end);
         hk_cmd_buffer_drop_alias_sites(cmd, vdm_cs->start, vdm_cs->current);
         vdm_cs->alias_sites = 0;
      }
      if (vdm_cs->sparse_sites) {
         assert(!vdm_cs->stream_linked);
         hk_cmd_buffer_drop_sparse_sites(cmd, vdm_cs->start, vdm_cs->current);
         vdm_cs->sparse_sites = 0;
      }
      list_del(&vdm_cs->node);
      hk_cs_recycle_for_cmd(cmd, vdm_cs);
   }

   if (rpack_tail_clean && cmd->render_pack.tail_open) {
      cmd->render_pack.tail_next_seq = cmd->sync.next_seq;
      cmd->render_pack.tail_epoch = cmd->sync.epoch;
   }
   if (pass_merge_clean && cmd->pass_merge.valid) {
      cmd->pass_merge.next_seq = cmd->sync.next_seq;
      cmd->pass_merge.sync_epoch = cmd->sync.epoch;
   }
   if (pending_resolve_clean && cmd->state.pending_msaa_resolve.cs)
      cmd->state.pending_msaa_resolve.next_seq = cmd->sync.next_seq;
   if (pending_dual_clean && cmd->state.pending_dual_store.cs)
      cmd->state.pending_dual_store.next_seq = cmd->sync.next_seq;

   if (unlikely(dev->frame_anatomy)) {
      hk_frame_anatomy_note(dev,
                            "deferred-clear coalesced %u vdms -> %u vdms by %s",
                            old_count, batch_count, why);
   }
}

static bool
hk_coalesce_deferred_clear_vdms_blocked(const struct hk_cmd_buffer *cmd)
{
   return cmd->in_meta || cmd->sync.in_pass || cmd->sync.xfer_depth ||
          cmd->suspended_pass.valid || cmd->sync.suspended_last ||
          cmd->copy_pending.batch.count || cmd->tiled_upload_pending.count ||
          cmd->sync.internal_active || cmd->sync.brl_transition_active ||
          cmd->sync.pending_start_ts.handle || cmd->sync.lead_ts.handle ||
          cmd->sync.stamp_copy_count || cmd->state.oq_pending_render ||
          cmd->marker_pending.count;
}

/* When multiple kept clear-only VDM streams sit in maximal contiguous runs
 * inside cmd->control_streams (either at the tail or ahead of intervening
 * render passes after carrying), coalesce each run of same-extent disjoint
 * clears in place into fewer multi-attachment empty render passes without
 * shrinking tile size, spilling the tilebuffer, or reordering across any
 * intervening stream. Returns false only when temporarily blocked by a nested
 * or transient recording state so callers can defer kept VDMs for later
 * in-place coalescing. */
static bool
hk_coalesce_deferred_clear_vdms(struct hk_cmd_buffer *cmd, const char *why,
                                struct hk_deferred_clear *entries,
                                unsigned count)
{
   if (count < 2 || cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       vk_command_buffer_has_error(&cmd->vk) ||
       list_is_empty(&cmd->control_streams))
      return true;
   if (hk_coalesce_deferred_clear_vdms_blocked(cmd))
      return false;

   struct hk_cs *cand_vdms[HK_MAX_DEFERRED_CLEARS];
   bool cand_ok[HK_MAX_DEFERRED_CLEARS];
   unsigned cand_count = 0;

   for (unsigned i = 0; i < count; ++i) {
      struct hk_cs *v = entries[i].vdm_cs;
      if (!v)
         continue;
      const bool ok = hk_clear_vdm_entry_eligible(cmd, &entries[i]);
      unsigned slot = cand_count;
      for (unsigned k = 0; k < cand_count; ++k) {
         if (cand_vdms[k] == v) {
            slot = k;
            break;
         }
      }
      if (slot == cand_count) {
         cand_vdms[cand_count] = v;
         cand_ok[cand_count] = ok;
         cand_count++;
      } else {
         cand_ok[slot] &= ok;
      }
   }

   struct hk_cs *elig_vdms[HK_MAX_DEFERRED_CLEARS];
   unsigned elig_count = 0;
   for (unsigned k = 0; k < cand_count; ++k) {
      if (cand_ok[k])
         elig_vdms[elig_count++] = cand_vdms[k];
   }
   if (elig_count < 2)
      return true;

   struct {
      struct hk_cs *vdms[HK_MAX_DEFERRED_CLEARS];
      unsigned count;
   } runs[HK_MAX_DEFERRED_CLEARS / 2];
   unsigned run_count = 0;
   struct hk_cs *cur_run[HK_MAX_DEFERRED_CLEARS];
   unsigned cur_len = 0;

   list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
      if (hk_clear_vdm_in_set(it, elig_vdms, elig_count)) {
         assert(cur_len < HK_MAX_DEFERRED_CLEARS);
         cur_run[cur_len++] = it;
      } else if (cur_len > 0) {
         if (cur_len >= 2) {
            assert(run_count < ARRAY_SIZE(runs));
            memcpy(runs[run_count].vdms, cur_run,
                   cur_len * sizeof(cur_run[0]));
            runs[run_count].count = cur_len;
            run_count++;
         }
         cur_len = 0;
      }
   }
   if (cur_len >= 2) {
      assert(run_count < ARRAY_SIZE(runs));
      memcpy(runs[run_count].vdms, cur_run, cur_len * sizeof(cur_run[0]));
      runs[run_count].count = cur_len;
      run_count++;
   }

   for (unsigned r = 0; r < run_count; ++r) {
      hk_coalesce_deferred_clear_vdm_run(cmd, why, entries, count,
                                         runs[r].vdms, runs[r].count);
   }
   return true;
}

static void
hk_flush_deferred_clear_entries(struct hk_cmd_buffer *cmd, const char *why,
                                struct hk_deferred_clear *entries,
                                unsigned count)
{
   if (!count)
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   cmd->state.deferred_clear_flushing = true;
   /* At vkEndCommandBuffer(), an independent earlier compute stream may still
    * be open ahead of trailing kept clear-only render passes. Close it before
    * coalescing (unless it holds queued immediate writes that hk_cclear/zclear
    * must see as pending) so tail clear VDMs can coalesce cleanly. */
   if (cmd->state.deferred_clear_flushing_at_end && cmd->current_cs.cs &&
       !cmd->current_cs.cs->imm_writes.size && !cmd->sync.pin_cs &&
       !list_is_empty(&cmd->control_streams)) {
      const struct hk_cs *tail =
         list_last_entry(&cmd->control_streams, struct hk_cs, node);
      for (unsigned i = 0; i < count; ++i) {
         if (entries[i].vdm_cs == tail) {
            hk_cmd_buffer_end_compute(cmd);
            break;
         }
      }
   }

   const bool coalesced =
      hk_coalesce_deferred_clear_vdms(cmd, why, entries, count);
   bool any_xfer = false, any_gfx = false;
   unsigned gfx_batch[HK_MAX_DEFERRED_CLEARS];
   unsigned gfx_batch_count = 0;
   const struct list_head *before_gfx_batch = NULL;
   hk_cclear_fills_begin(cmd);

   for (unsigned i = 0; i < count; ++i) {
      const struct hk_deferred_clear *e = &entries[i];
      const enum pipe_format clear_fmt =
         (e->aspects == VK_IMAGE_ASPECT_COLOR_BIT &&
          e->format != VK_FORMAT_UNDEFINED)
            ? vk_format_to_pipe_format(e->format)
            : PIPE_FORMAT_NONE;

      if (e->vdm_cs) {
         if (!e->zclear_tainted && e->base_mip_level == 0 &&
             !vk_command_buffer_has_error(&cmd->vk)) {
            if (e->aspects == VK_IMAGE_ASPECT_COLOR_BIT) {
               hk_cclear_note_clear_layer_sync(
                  cmd, e->image, e->base_array_layer, clear_fmt,
                  &e->value.color, e->cclear_exposed, e->layout_hidden,
                  e->sync_reach, e->cclear_hidden_shader, e->cclear_alias_gen,
                  e->cclear_alias_gen_valid);
            } else {
               hk_zclear_note_clear_aspect_sync(
                  cmd, e->image, e->aspects, e->base_array_layer, 1,
                  &e->value.depthStencil, e->zclear_exposed, e->layout_hidden,
                  e->sync_reach, e->zclear_hidden_shader, e->cclear_alias_gen,
                  e->cclear_alias_gen_valid);
            }
         } else {
            hk_cclear_note_clear(cmd, e->image, PIPE_FORMAT_NONE, NULL, false);
         }
         /* If this kept clear VDM was exposed outside attachment/tracked
          * GENERAL layouts, marked non-attachment visible, or tainted before
          * flush, disallow submit-time dead-clear VDM stripping on it. */
         if (!(e->att_layout_only || e->general_layout) || e->non_att_visible ||
             e->zclear_tainted)
            e->vdm_cs->dead_clear = NULL;
         if (!coalesced && !cmd->state.deferred_clear_flushing_at_end)
            hk_queue_evicted_deferred_clear(cmd, e);
         /* The empty clear-only render stream is already in control_streams
          * at its recorded VDM position with its dependencies and footprints
          * intact; the render pass that follows would otherwise wait on a
          * compute fill between two renders (VDM->CDM->VDM). */
         if (unlikely(dev->frame_anatomy)) {
            hk_frame_anatomy_note(
               dev,
               "deferred-clear kept vdm by %s: %ux%u %s aspects=0x%x compressed=%u",
               why, e->image->vk.extent.width, e->image->vk.extent.height,
               util_format_short_name(
                  hk_format_to_pipe_format(e->image->vk.format)),
               e->aspects, e->image->planes[0].layout.compressed);
         }
         continue;
      }
      if (unlikely(dev->frame_anatomy)) {
         hk_frame_anatomy_note(
            dev,
            "deferred-clear fill by %s: %ux%u %s aspects=0x%x compressed=%u gfx=%u",
            why, e->image->vk.extent.width, e->image->vk.extent.height,
            util_format_short_name(
               hk_format_to_pipe_format(e->image->vk.format)),
            e->aspects, e->image->planes[0].layout.compressed, e->from_gfx);
      }
      assert(!hk_image_clear_leaves_stale_metadata(dev, e->image, e->aspects,
                                                   e->base_mip_level));
      const VkImageSubresourceRange range = {
         .aspectMask = e->aspects,
         .baseMipLevel = e->base_mip_level,
         .levelCount = 1,
         .baseArrayLayer = e->base_array_layer,
         .layerCount = 1,
      };
      uint32_t colour[4];
      if (e->aspects == VK_IMAGE_ASPECT_COLOR_BIT) {
         memcpy(colour, e->value.color.uint32, sizeof(colour));
      } else {
         colour[0] = fui(e->value.depthStencil.depth);
         colour[1] = e->value.depthStencil.stencil;
         colour[2] = colour[3] = 0;
      }

      if (e->from_gfx) {
         bool split_batch = false;
         for (unsigned b = 0; !split_batch && b < gfx_batch_count; ++b) {
            if (entries[gfx_batch[b]].image == e->image ||
                hk_images_va_overlap_exact(entries[gfx_batch[b]].image,
                                           e->image))
               split_batch = true;
         }
         if (gfx_batch_count && split_batch) {
            hk_flush_deferred_clear_gfx_batch_end(cmd, before_gfx_batch,
                                                  entries, gfx_batch,
                                                  gfx_batch_count);
            gfx_batch_count = 0;
         }
         if (!gfx_batch_count) {
            hk_cmd_buffer_end_compute(cmd);
            before_gfx_batch = cmd->control_streams.prev;
            cmd->sync.kind_override = HK_SYNC_GFX;
         }
         hk_clear_image_ex(cmd, e->image, clear_fmt, colour, &range, true,
                           e->layout_hidden);
         gfx_batch[gfx_batch_count++] = i;
         any_gfx = true;
      } else {
         if (gfx_batch_count) {
            hk_flush_deferred_clear_gfx_batch_end(cmd, before_gfx_batch,
                                                  entries, gfx_batch,
                                                  gfx_batch_count);
            gfx_batch_count = 0;
         }
         hk_sync_xfer_begin(cmd);
         hk_clear_image_ex(cmd, e->image, clear_fmt, colour, &range, true,
                           e->layout_hidden);
         hk_sync_xfer_end(cmd);
         any_xfer = true;
      }

      /* A compute fill overwrites the image outside render-pass attachments:
       * note non-attachment use so no earlier clear VDM can be stripped. */
      hk_cclear_note_image_non_att_use(cmd, e->image);

      /* Note the filled clear value AFTER emitting the fill (which called
       * hk_zclear_write_layers() to invalidate any prior tracked state). */
      if (!e->zclear_tainted && e->base_mip_level == 0 &&
          !vk_command_buffer_has_error(&cmd->vk)) {
         if (e->aspects == VK_IMAGE_ASPECT_COLOR_BIT) {
            hk_cclear_note_clear_layer_sync(cmd, e->image, e->base_array_layer,
                                            clear_fmt, &e->value.color,
                                            e->cclear_exposed, e->layout_hidden,
                                            e->sync_reach,
                                            e->cclear_hidden_shader,
                                            e->cclear_alias_gen,
                                            e->cclear_alias_gen_valid);
         } else {
            hk_zclear_note_clear_aspect_sync(
               cmd, e->image, e->aspects, e->base_array_layer, 1,
               &e->value.depthStencil, e->zclear_exposed, e->layout_hidden,
               e->sync_reach, e->zclear_hidden_shader, e->cclear_alias_gen,
               e->cclear_alias_gen_valid);
         }
      }
   }

   if (gfx_batch_count) {
      hk_flush_deferred_clear_gfx_batch_end(cmd, before_gfx_batch, entries,
                                            gfx_batch, gfx_batch_count);
   }
   hk_cclear_fills_end(cmd);

   /* The barriers that followed the clears were recorded before the fills;
    * order everything recorded from now on after them, as
    * hk_CmdPipelineBarrier2() does outside a render pass. */
   if (any_xfer || any_gfx) {
      struct hk_cs *cs = cmd->current_cs.cs;
      if (cs) {
         cs->app_dispatch_end = NULL;
         cs->overlap_precomp_end = NULL;
         cs->rt_batch_end = NULL;
         cs->rt_batch_count = 0;
      }
      const bool alias_scope = hk_cmd_alias_scope(cmd);
      const bool opt_img_writes = hk_cs_has_opt_img_alias_writes(cmd, cs);
      const bool flush_mem =
         alias_scope || (hk_cdm_opt_img_alias_active(dev) && opt_img_writes);
      if (cs && hk_cdm_visibility_flush_needed(dev, cs, flush_mem)) {
         hk_cdm_ensure_flush_space(cmd, cs);
         hk_cdm_visibility_flush(dev, cs, flush_mem);
      }
      if (cs && !flush_mem)
         hk_cdm_note_alias_site_flags(
            cmd, cs, opt_img_writes ? HK_ALIAS_SITE_OPT_IMG : 0);
      if (any_xfer)
         hk_sync_barrier(cmd, HK_SYNC_XFER, HK_SYNC_ALL);
      if (any_gfx)
         hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_ALL);
   }
   cmd->state.deferred_clear_flushing = false;
}

void
hk_coalesce_evicted_deferred_clears(struct hk_cmd_buffer *cmd, const char *why)
{
   if (!cmd->state.evicted_carry_clear_count ||
       cmd->state.deferred_clear_flushing ||
       hk_coalesce_deferred_clear_vdms_blocked(cmd))
      return;

   struct hk_deferred_clear entries[HK_MAX_DEFERRED_CLEARS];
   const unsigned count = cmd->state.evicted_carry_clear_count;
   memcpy(entries, cmd->state.evicted_carry_clears, count * sizeof(entries[0]));
   cmd->state.evicted_carry_clear_count = 0;
   if (count < 2)
      return;

   cmd->state.deferred_clear_flushing = true;
   hk_coalesce_deferred_clear_vdms(cmd, why, entries, count);
   cmd->state.deferred_clear_flushing = false;
}

static void
hk_flush_deferred_clears_impl(struct hk_cmd_buffer *cmd, const char *why,
                              bool render_follows)
{
   /* Whatever observes the deferred clears may also read a pending store. */
   cmd->state.pending_z_store.cs = NULL;
   cmd->state.pending_msaa_resolve.cs = NULL;
   cmd->state.pending_msaa_resolve.resolve_pass_active = false;
   cmd->state.pending_dual_store.cs = NULL;
   cmd->state.pending_dual_store.copy_pass_active = false;
   cmd->state.deferred_clear_hold = false;
   if (cmd->state.evicted_carry_clear_count && !cmd->sync.in_pass)
      hk_coalesce_evicted_deferred_clears(cmd, why);
   if (!cmd->state.deferred_clear_count || cmd->state.deferred_clear_flushing)
      return;

   /* Any deferred clear carried into an active render pass has a finalized
    * VDM stream already placed before that pass in control_streams: keep those
    * VDMs intact rather than emitting CDM fills mid-pass. */
   if (cmd->sync.in_pass)
      render_follows = true;

   if (!render_follows)
      hk_unkeep_deferred_clear_vdms_masked(cmd, NULL);

   struct hk_deferred_clear entries[HK_MAX_DEFERRED_CLEARS];
   const unsigned count = cmd->state.deferred_clear_count;
   memcpy(entries, cmd->state.deferred_clear, count * sizeof(entries[0]));
   cmd->state.deferred_clear_count = 0;

   hk_flush_deferred_clear_entries(cmd, why, entries, count);
}

static void
hk_flush_deferred_clears_masked(struct hk_cmd_buffer *cmd, const char *why,
                                const bool flush_in[HK_MAX_DEFERRED_CLEARS],
                                bool render_follows)
{
   if (!cmd->state.deferred_clear_count || cmd->state.deferred_clear_flushing)
      return;

   const unsigned count = cmd->state.deferred_clear_count;
   bool flush[HK_MAX_DEFERRED_CLEARS] = {false};
   bool any = false;
   for (unsigned i = 0; i < count; ++i) {
      flush[i] = flush_in[i];
      any |= flush[i];
   }
   if (!any)
      return;

   /* Flush all sibling entries sharing a kept VDM stream together so a later
    * absorption can never drop a VDM stream committed for a flushed sibling. */
   for (unsigned i = 0; i < count; ++i) {
      if (!flush[i] || !cmd->state.deferred_clear[i].vdm_cs)
         continue;
      struct hk_cs *vdm = cmd->state.deferred_clear[i].vdm_cs;
      for (unsigned j = 0; j < count; ++j) {
         if (cmd->state.deferred_clear[j].vdm_cs == vdm)
            flush[j] = true;
      }
   }

   cmd->state.pending_z_store.cs = NULL;
   cmd->state.pending_msaa_resolve.cs = NULL;
   cmd->state.pending_msaa_resolve.resolve_pass_active = false;
   cmd->state.pending_dual_store.cs = NULL;
   cmd->state.pending_dual_store.copy_pass_active = false;
   cmd->state.deferred_clear_hold = false;
   if (cmd->state.evicted_carry_clear_count && !cmd->sync.in_pass)
      hk_coalesce_evicted_deferred_clears(cmd, why);

   if (cmd->sync.in_pass)
      render_follows = true;

   if (!render_follows)
      hk_unkeep_deferred_clear_vdms_masked(cmd, flush);

   struct hk_deferred_clear to_flush[HK_MAX_DEFERRED_CLEARS];
   unsigned flush_count = 0, kept = 0;
   for (unsigned i = 0; i < count; ++i) {
      if (flush[i])
         to_flush[flush_count++] = cmd->state.deferred_clear[i];
      else
         cmd->state.deferred_clear[kept++] = cmd->state.deferred_clear[i];
   }
   cmd->state.deferred_clear_count = kept;

   bool any_cdm_fill = false;
   for (unsigned i = 0; i < flush_count; ++i)
      any_cdm_fill |= to_flush[i].vdm_cs == NULL;
   if (any_cdm_fill) {
      for (unsigned i = 0; i < kept; ++i)
         cmd->state.deferred_clear[i].carried_across_draw = true;
   }

   hk_flush_deferred_clear_entries(cmd, why, to_flush, flush_count);
}

static void
hk_flush_deferred_clears_for_compute_impl(struct hk_cmd_buffer *cmd,
                                          const char *why, bool mark_carried)
{
   cmd->state.pending_z_store.cs = NULL;
   cmd->state.pending_msaa_resolve.cs = NULL;
   cmd->state.pending_msaa_resolve.resolve_pass_active = false;
   cmd->state.pending_dual_store.cs = NULL;
   cmd->state.pending_dual_store.copy_pass_active = false;
   cmd->state.deferred_clear_hold = false;
   if (cmd->state.evicted_carry_clear_count && !cmd->sync.in_pass)
      hk_coalesce_evicted_deferred_clears(cmd, why);
   if (!cmd->state.deferred_clear_count || cmd->state.deferred_clear_flushing)
      return;

   const unsigned count = cmd->state.deferred_clear_count;
   const uint64_t cs_bloom = hk_deferred_clear_active_compute_bloom(cmd);
   const bool uab_ok = cmd->state.deferred_clear_compute_bloom_valid &&
                       cs_bloom == UINT64_MAX &&
                       cmd->state.deferred_clear_compute_bloom_uab_ok &&
                       cmd->state.deferred_clear_compute_bloom_uab_base !=
                          UINT64_MAX;
   const uint64_t uab_base =
      uab_ok ? cmd->state.deferred_clear_compute_bloom_uab_base : UINT64_MAX;
   bool flush[HK_MAX_DEFERRED_CLEARS] = {false};
   for (unsigned i = 0; i < count; ++i) {
      if (!hk_deferred_clear_can_retain_across_compute_bloom(
             cmd, &cmd->state.deferred_clear[i], cs_bloom))
         flush[i] = true;
   }

   for (unsigned i = 0; i < count; ++i) {
      if (!flush[i] || !cmd->state.deferred_clear[i].vdm_cs)
         continue;
      struct hk_cs *vdm = cmd->state.deferred_clear[i].vdm_cs;
      for (unsigned j = 0; j < count; ++j) {
         if (cmd->state.deferred_clear[j].vdm_cs == vdm)
            flush[j] = true;
      }
   }

   /* When the active compute dispatch only failed closed because of eligible
    * compute UPDATE_AFTER_BIND descriptor sets, keep eligible layout-hidden
    * clear-only VDMs instead of replacing them with compute fills. Remove
    * their entries from cmd->state.deferred_clear[] (feeding hk_cclear/zclear
    * just like a flushed kept VDM) and mark their dead_clear planes
    * uab_layout_hidden so submit-time selection checks the resolved UAB
    * compute blooms before stripping the VDM. */
   bool uab_keep[HK_MAX_DEFERRED_CLEARS] = {false};
   if (uab_ok && !cmd->sync.in_pass && !vk_command_buffer_has_error(&cmd->vk)) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      for (unsigned i = 0; i < count; ++i) {
         if (!flush[i] || uab_keep[i])
            continue;
         struct hk_cs *vdm = cmd->state.deferred_clear[i].vdm_cs;
         if (!vdm || !hk_dead_clear_cs_eligible(vdm))
            continue;

         bool group_ok = true;
         unsigned sib_plane_count = 0;
         for (unsigned j = 0; j < count; ++j) {
            const struct hk_deferred_clear *e = &cmd->state.deferred_clear[j];
            if (e->vdm_cs != vdm)
               continue;
            if (e->zclear_tainted || e->base_mip_level != 0 ||
                e->general_layout || !(e->layout_hidden || e->att_layout_only) ||
                !hk_deferred_clear_can_retain_across_compute_bloom(cmd, e,
                                                                   uab_base)) {
               group_ok = false;
               break;
            }
            if (e->aspects == VK_IMAGE_ASPECT_COLOR_BIT) {
               if (e->cclear_exposed) {
                  group_ok = false;
                  break;
               }
               sib_plane_count++;
            } else {
               if (e->zclear_exposed) {
                  group_ok = false;
                  break;
               }
               const VkImageAspectFlags ds_aspects =
                  e->aspects & (VK_IMAGE_ASPECT_DEPTH_BIT |
                                VK_IMAGE_ASPECT_STENCIL_BIT);
               if (!ds_aspects) {
                  group_ok = false;
                  break;
               }
               sib_plane_count += util_bitcount(ds_aspects);
            }
         }
         if (!group_ok || sib_plane_count == 0 ||
             sib_plane_count > HK_DEAD_CLEAR_MAX_PLANES)
            continue;

         struct hk_dead_clear_info *dc = vdm->dead_clear;
         if (dc) {
            if (dc->plane_count != sib_plane_count)
               continue;
            bool planes_ok = true;
            for (unsigned pi = 0; pi < dc->plane_count; ++pi) {
               struct hk_dead_clear_plane *p = &dc->planes[pi];
               if (p->general_layout) {
                  planes_ok = false;
                  break;
               }
               if (!p->att_bloom && p->image)
                  p->att_bloom = hk_image_att_bloom(&p->image->vk);
               if (!p->att_bloom || p->att_bloom == UINT64_MAX) {
                  planes_ok = false;
                  break;
               }
            }
            if (!planes_ok)
               continue;
            for (unsigned pi = 0; pi < dc->plane_count; ++pi) {
               dc->planes[pi].uab_layout_hidden = true;
               dc->planes[pi].general_layout = false;
            }
         } else {
            struct hk_dead_clear_plane planes[HK_DEAD_CLEAR_MAX_PLANES];
            unsigned pcount = 0;
            bool built_ok = true;
            for (unsigned j = 0; j < count && built_ok; ++j) {
               const struct hk_deferred_clear *e = &cmd->state.deferred_clear[j];
               if (e->vdm_cs != vdm)
                  continue;
               if (e->aspects == VK_IMAGE_ASPECT_COLOR_BIT) {
                  const VkFormat view_fmt =
                     e->format != VK_FORMAT_UNDEFINED ? e->format
                                                      : e->image->vk.format;
                  if (pcount >= HK_DEAD_CLEAR_MAX_PLANES ||
                      !hk_dead_clear_plane_init_color(
                         dev, e->image, e->base_array_layer,
                         hk_format_to_pipe_format(view_fmt), &e->value.color,
                         e->cclear_alias_gen, e->cclear_alias_gen_valid,
                         &planes[pcount])) {
                     built_ok = false;
                     break;
                  }
                  planes[pcount].uab_layout_hidden = true;
                  planes[pcount].general_layout = false;
                  planes[pcount].storage_capable =
                     e->image->vk.usage == 0 ||
                     (e->image->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0;
                  if (!planes[pcount].att_bloom ||
                      planes[pcount].att_bloom == UINT64_MAX) {
                     built_ok = false;
                     break;
                  }
                  pcount++;
               } else {
                  if (e->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
                     if (pcount >= HK_DEAD_CLEAR_MAX_PLANES ||
                         !hk_dead_clear_plane_init_zs(
                            dev, e->image, VK_IMAGE_ASPECT_DEPTH_BIT,
                            e->base_array_layer, &e->value.depthStencil,
                            e->cclear_alias_gen, e->cclear_alias_gen_valid,
                            &planes[pcount])) {
                        built_ok = false;
                        break;
                     }
                     planes[pcount].uab_layout_hidden = true;
                     planes[pcount].general_layout = false;
                     planes[pcount].storage_capable =
                        e->image->vk.usage == 0 ||
                        (e->image->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0;
                     if (!planes[pcount].att_bloom ||
                         planes[pcount].att_bloom == UINT64_MAX) {
                        built_ok = false;
                        break;
                     }
                     pcount++;
                  }
                  if (e->aspects & VK_IMAGE_ASPECT_STENCIL_BIT) {
                     if (pcount >= HK_DEAD_CLEAR_MAX_PLANES ||
                         !hk_dead_clear_plane_init_zs(
                            dev, e->image, VK_IMAGE_ASPECT_STENCIL_BIT,
                            e->base_array_layer, &e->value.depthStencil,
                            e->cclear_alias_gen, e->cclear_alias_gen_valid,
                            &planes[pcount])) {
                        built_ok = false;
                        break;
                     }
                     planes[pcount].uab_layout_hidden = true;
                     planes[pcount].general_layout = false;
                     planes[pcount].storage_capable =
                        e->image->vk.usage == 0 ||
                        (e->image->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0;
                     if (!planes[pcount].att_bloom ||
                         planes[pcount].att_bloom == UINT64_MAX) {
                        built_ok = false;
                        break;
                     }
                     pcount++;
                  }
               }
            }
            if (!built_ok || pcount == 0)
               continue;
            dc = hk_dead_clear_add(cmd);
            if (!dc)
               continue;
            dc->plane_count = pcount;
            dc->att_only_expose_mark = vdm->att_only_expose_mark;
            dc->att_only_expose_gen = vdm->att_only_expose_gen;
            dc->sync_event_mark = vdm->sync_event_mark;
            dc->sync_event_overflow_gen = vdm->sync_event_overflow_gen;
            dc->zclear_unknown_gen = vdm->zclear_unknown_gen;
            memcpy(dc->planes, planes, pcount * sizeof(planes[0]));
            vdm->dead_clear = dc;
         }

         for (unsigned j = 0; j < count; ++j) {
            if (cmd->state.deferred_clear[j].vdm_cs == vdm) {
               flush[j] = false;
               uab_keep[j] = true;
            }
         }
      }
   }

   if (!cmd->sync.in_pass)
      hk_unkeep_deferred_clear_vdms_masked(cmd, flush);

   struct hk_deferred_clear to_flush[HK_MAX_DEFERRED_CLEARS];
   struct hk_deferred_clear uab_kept[HK_MAX_DEFERRED_CLEARS];
   unsigned flush_count = 0, uab_kept_count = 0, kept = 0;
   for (unsigned i = 0; i < count; ++i) {
      if (flush[i])
         to_flush[flush_count++] = cmd->state.deferred_clear[i];
      else if (uab_keep[i])
         uab_kept[uab_kept_count++] = cmd->state.deferred_clear[i];
      else
         cmd->state.deferred_clear[kept++] = cmd->state.deferred_clear[i];
   }
   cmd->state.deferred_clear_count = kept;

   for (unsigned i = 0; i < uab_kept_count; ++i) {
      const struct hk_deferred_clear *e = &uab_kept[i];
      const enum pipe_format clear_fmt =
         (e->aspects == VK_IMAGE_ASPECT_COLOR_BIT &&
          e->format != VK_FORMAT_UNDEFINED)
            ? vk_format_to_pipe_format(e->format)
            : PIPE_FORMAT_NONE;
      if (e->aspects == VK_IMAGE_ASPECT_COLOR_BIT) {
         hk_cclear_note_clear_layer_sync(
            cmd, e->image, e->base_array_layer, clear_fmt, &e->value.color,
            e->cclear_exposed, e->layout_hidden, e->sync_reach,
            e->cclear_hidden_shader, e->cclear_alias_gen,
            e->cclear_alias_gen_valid);
      } else {
         hk_zclear_note_clear_aspect_sync(
            cmd, e->image, e->aspects, e->base_array_layer, 1,
            &e->value.depthStencil, e->zclear_exposed, e->layout_hidden,
            e->sync_reach, e->zclear_hidden_shader, e->cclear_alias_gen,
            e->cclear_alias_gen_valid);
      }
   }

   bool any_cdm_fill = false;
   for (unsigned i = 0; i < flush_count; ++i)
      any_cdm_fill |= to_flush[i].vdm_cs == NULL;
   if (mark_carried || any_cdm_fill) {
      for (unsigned i = 0; i < kept; ++i)
         cmd->state.deferred_clear[i].carried_across_draw = true;
   }

   if (flush_count)
      hk_flush_deferred_clear_entries(cmd, why, to_flush, flush_count);
}

void
hk_flush_deferred_clears_for_compute(struct hk_cmd_buffer *cmd)
{
   hk_flush_deferred_clears_for_compute_impl(cmd, __func__, true);
}

void
hk_flush_deferred_clears_for_compute_no_carry(struct hk_cmd_buffer *cmd)
{
   hk_flush_deferred_clears_for_compute_impl(cmd, __func__, false);
}

static void
hk_flush_deferred_clears_for_barrier_init(struct hk_cmd_buffer *cmd,
                                          const VkDependencyInfo *info)
{
   cmd->state.pending_z_store.cs = NULL;
   cmd->state.pending_msaa_resolve.cs = NULL;
   cmd->state.pending_msaa_resolve.resolve_pass_active = false;
   cmd->state.pending_dual_store.cs = NULL;
   cmd->state.pending_dual_store.copy_pass_active = false;
   cmd->state.deferred_clear_hold = false;
   if (cmd->state.evicted_carry_clear_count && !cmd->sync.in_pass)
      hk_coalesce_evicted_deferred_clears(cmd, "brl_discard_init_prepare");
   if (!cmd->state.deferred_clear_count || cmd->state.deferred_clear_flushing)
      return;
   if (!info) {
      hk_flush_deferred_clears_impl(cmd, "brl_discard_init_prepare", false);
      return;
   }

   const unsigned count = cmd->state.deferred_clear_count;
   bool flush[HK_MAX_DEFERRED_CLEARS] = {false};
   for (unsigned k = 0; k < count; ++k) {
      if (!hk_deferred_clear_can_retain_across_compute_bloom(
             cmd, &cmd->state.deferred_clear[k], 0))
         flush[k] = true;
   }

   const uint8_t *cached_ops = cmd->g17p_storage.barrier_ops.data;
   const size_t cached_op_count = cmd->g17p_storage.barrier_ops.size;
   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *bar = &info->pImageMemoryBarriers[i];
      if (bar->image == VK_NULL_HANDLE) {
         if (i < cached_op_count &&
             cached_ops[i] != HK_G17P_STORAGE_BAR_NONE) {
            for (unsigned k = 0; k < count; ++k)
               flush[k] = true;
            break;
         }
         continue;
      }
      VK_FROM_HANDLE(hk_image, bar_img, bar->image);
      bool active_op = false;
      if (bar_img->g17p_storage_decomp) {
         active_op = i < cached_op_count &&
                     cached_ops[i] != HK_G17P_STORAGE_BAR_NONE;
      } else {
         bool acquire;
         active_op = brl_barrier_needs_metadata_init(cmd, bar, &acquire);
      }
      if (!active_op)
         continue;

      const VkImageAspectFlags b_aspects = bar->subresourceRange.aspectMask;
      for (unsigned k = 0; k < count; ++k) {
         if (flush[k])
            continue;
         const struct hk_deferred_clear *e = &cmd->state.deferred_clear[k];
         if (bar_img == e->image) {
            const bool aspect_disjoint =
               b_aspects != 0 && (b_aspects & e->aspects) == 0 &&
               e->image->plane_count > 1 &&
               hk_split_depth_stencil(e->image->vk.format);
            if (!aspect_disjoint)
               flush[k] = true;
         } else if (hk_images_va_overlap_exact(e->image, bar_img)) {
            flush[k] = true;
         }
      }
   }

   hk_flush_deferred_clears_masked(cmd, "brl_discard_init_prepare", flush,
                                   false);
}

void
hk_flush_deferred_clears_why(struct hk_cmd_buffer *cmd, const char *why)
{
   if (cmd->state.deferred_clear_flush_for_compute) {
      cmd->state.deferred_clear_flush_for_compute = false;
      hk_flush_deferred_clears_for_compute_impl(cmd, why, true);
      return;
   }
   hk_flush_deferred_clears_impl(cmd, why, false);
}

void
hk_flush_deferred_clears_before_render(struct hk_cmd_buffer *cmd)
{
   hk_flush_deferred_clears_impl(cmd, "render pass", true);
}

static bool
hk_deferred_clear_overlaps_att(const struct hk_deferred_clear *e,
                               const VkRenderingAttachmentInfo *att)
{
   if (!att)
      return false;

   if (att->imageView != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(hk_image_view, view, att->imageView);
      const struct hk_image *other =
         container_of(view->vk.image, struct hk_image, vk);
      if (other == e->image || hk_images_va_overlap_exact(e->image, other))
         return true;
   }

   if (att->resolveMode != VK_RESOLVE_MODE_NONE &&
       att->resolveImageView != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(hk_image_view, res_view, att->resolveImageView);
      const struct hk_image *res_img =
         container_of(res_view->vk.image, struct hk_image, vk);
      if (res_img == e->image || hk_images_va_overlap_exact(e->image, res_img))
         return true;
   }

   return false;
}

static bool
hk_deferred_clear_overlaps_rendering(const struct hk_deferred_clear *e,
                                     const VkRenderingInfo *info)
{
   for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) {
      if (hk_deferred_clear_overlaps_att(e, &info->pColorAttachments[i]))
         return true;
   }
   if (hk_deferred_clear_overlaps_att(e, info->pDepthAttachment))
      return true;
   if (hk_deferred_clear_overlaps_att(e, info->pStencilAttachment))
      return true;
   return false;
}

static uint64_t hk_deferred_clear_lazy_bloom(struct hk_cmd_buffer *cmd,
                                             const struct hk_image *image);

bool
hk_deferred_clears_overlap_rendering(const struct hk_cmd_buffer *cmd,
                                     const VkRenderingInfo *info)
{
   if (!cmd || !info)
      return false;
   for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
      if (hk_deferred_clear_overlaps_rendering(&cmd->state.deferred_clear[i],
                                               info))
         return true;
   }
   return false;
}

bool
hk_deferred_clears_overlap_image(const struct hk_cmd_buffer *cmd,
                                 const struct hk_image *image)
{
   if (!cmd || !image)
      return false;
   for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
      const struct hk_image *other = cmd->state.deferred_clear[i].image;
      if (other == image || hk_images_va_overlap_exact(other, image))
         return true;
   }
   return false;
}

static bool
hk_deferred_clear_can_carry_non_att(struct hk_cmd_buffer *cmd,
                                    const struct hk_deferred_clear *e)
{
   if (!e->vdm_cs || !e->from_gfx || !e->image ||
       (e->image->vk.create_flags &
        (VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
         VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)) ||
       !e->image->va_bind_tracked ||
       __atomic_load_n(&e->image->has_va_alias, __ATOMIC_SEQ_CST) != 0 ||
       e->vdm_cs->timestamp.start.handle || e->vdm_cs->timestamp.end.handle ||
       e->vdm_cs->timestamp.vtx_end.handle)
      return false;

   return hk_deferred_clear_lazy_bloom(cmd, e->image) != UINT64_MAX;
}

bool
hk_deferred_clears_can_carry_non_att(struct hk_cmd_buffer *cmd)
{
   if (!cmd)
      return false;
   for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
      const struct hk_deferred_clear *e = &cmd->state.deferred_clear[i];
      if (e->non_att_visible && !hk_deferred_clear_can_carry_non_att(cmd, e))
         return false;
   }
   return true;
}

bool
hk_flush_deferred_clears_for_render_ex(struct hk_cmd_buffer *cmd,
                                       const VkRenderingInfo *info,
                                       bool *carried_non_att_out)
{
   if (carried_non_att_out)
      *carried_non_att_out = false;

   cmd->state.pending_z_store.cs = NULL;
   if (!cmd->state.pending_msaa_resolve.resolve_pass_active)
      cmd->state.pending_msaa_resolve.cs = NULL;
   if (!cmd->state.pending_dual_store.copy_pass_active) {
      cmd->state.pending_dual_store.cs = NULL;
      cmd->state.pending_dual_store.copy_pass_active = false;
   }
   cmd->state.deferred_clear_hold = false;
   if (!cmd->state.deferred_clear_count || cmd->state.deferred_clear_flushing)
      return false;

   if (!info || cmd->in_meta ||
       cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       (info->flags &
        (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)) ||
       cmd->state.deferred_clear_count >= HK_MAX_DEFERRED_CLEARS) {
      bool any_fill = false;
      for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i)
         any_fill |= cmd->state.deferred_clear[i].vdm_cs == NULL;
      hk_flush_deferred_clears_impl(cmd, "render pass", true);
      return any_fill;
   }

   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   unsigned pass_atts = info->colorAttachmentCount;
   if ((info->pDepthAttachment &&
        info->pDepthAttachment->imageView != VK_NULL_HANDLE) ||
       (info->pStencilAttachment &&
        info->pStencilAttachment->imageView != VK_NULL_HANDLE))
      pass_atts++;
   const bool capacity_blocks_carry =
      cmd->state.deferred_clear_count + pass_atts > HK_MAX_DEFERRED_CLEARS;
   const bool allow_carry_non_att =
      carried_non_att_out != NULL && dev != NULL && !capacity_blocks_carry &&
      hk_pass_merge_supported(dev->dev.chip) && hk_sync_image_class(cmd);

   const unsigned count = cmd->state.deferred_clear_count;
   bool flush[HK_MAX_DEFERRED_CLEARS] = {false};
   for (unsigned i = 0; i < count; ++i) {
      const struct hk_deferred_clear *e = &cmd->state.deferred_clear[i];
      /* Only clears of render passes add up over the passes after them. One
       * that vkCmdClear*Image() made is for the pass that comes next. Kept
       * clear-only VDMs marked non_att_visible may also stay deferred across a
       * disjoint primary render pass (including secondary-CB contents) and be
       * validated against its descriptor read bloom at
       * hk_CmdEndRendering2KHR(). */
      if (!e->vdm_cs || !e->from_gfx ||
          hk_deferred_clear_overlaps_rendering(e, info) ||
          (e->non_att_visible &&
           (!allow_carry_non_att ||
            !hk_deferred_clear_can_carry_non_att(cmd, e))))
         flush[i] = true;
   }

   /* If any entry sharing a kept VDM stream is committed to stay in
    * control_streams, flush all sibling entries owned by that same VDM stream
    * so a later absorption can never drop an already-committed VDM stream. */
   for (unsigned i = 0; i < count; ++i) {
      if (!flush[i] || !cmd->state.deferred_clear[i].vdm_cs)
         continue;
      struct hk_cs *vdm = cmd->state.deferred_clear[i].vdm_cs;
      for (unsigned j = 0; j < count; ++j) {
         if (cmd->state.deferred_clear[j].vdm_cs == vdm)
            flush[j] = true;
      }
   }

   struct hk_deferred_clear to_flush[HK_MAX_DEFERRED_CLEARS];
   unsigned flush_count = 0, kept = 0;
   bool any_fill = false;
   bool any_carried_non_att = false;
   for (unsigned i = 0; i < count; ++i) {
      if (flush[i]) {
         any_fill |= cmd->state.deferred_clear[i].vdm_cs == NULL;
         to_flush[flush_count++] = cmd->state.deferred_clear[i];
      } else {
         any_carried_non_att |= cmd->state.deferred_clear[i].non_att_visible;
         cmd->state.deferred_clear[kept++] = cmd->state.deferred_clear[i];
      }
   }
   cmd->state.deferred_clear_count = kept;

   if (flush_count)
      hk_flush_deferred_clear_entries(cmd, "render pass", to_flush,
                                      flush_count);
   if (carried_non_att_out)
      *carried_non_att_out = any_carried_non_att;
   return any_fill;
}

bool
hk_flush_deferred_clears_for_render(struct hk_cmd_buffer *cmd,
                                    const VkRenderingInfo *info)
{
   return hk_flush_deferred_clears_for_render_ex(cmd, info, NULL);
}

void
hk_finish_carried_non_att_deferred_clears(struct hk_cmd_buffer *cmd,
                                          struct hk_cs *cs, bool had_aux_cdm,
                                          bool need_resolve,
                                          bool empty_carry_pass)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   if (!render->carry_non_att_clear_active)
      return;

   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool empty_ok =
      empty_carry_pass && !need_resolve && !cmd->current_cs.pre_gfx &&
      !cmd->current_cs.post_gfx && !vk_command_buffer_has_error(&cmd->vk) &&
      cmd->sync.next_seq == render->carry_non_att_clear_next_seq &&
      dev != NULL &&
      __atomic_load_n(&dev->image_va_alias_gen, __ATOMIC_SEQ_CST) ==
         render->carry_non_att_clear_alias_gen;
   const bool draw_ok =
      !empty_ok && cs && cs == render->carry_non_att_clear_cs &&
      (!cs->m5_continued_pass || render->carry_non_att_clear_continued) &&
      !vk_command_buffer_has_error(&cmd->vk) &&
      !need_resolve && !had_aux_cdm && !cmd->current_cs.pre_gfx &&
      !cmd->current_cs.post_gfx &&
      cmd->sync.next_seq == render->carry_non_att_clear_next_seq &&
      !(cs->sync.kind & HK_SYNC_GFX_MEM) && !cs->m5_shader_writes_memory &&
      !render->barrier_shader_writes && !render->m5_attachments_reach_memory &&
      !render->m5_attachments_alias_image && dev != NULL &&
      hk_pass_merge_supported(dev->dev.chip) &&
      cs->m5_read_img_view_bloom != UINT64_MAX &&
      __atomic_load_n(&dev->image_va_alias_gen, __ATOMIC_SEQ_CST) ==
         render->carry_non_att_clear_alias_gen;
   const bool pass_clean = empty_ok || draw_ok;
   const uint64_t read_bloom = draw_ok ? cs->m5_read_img_view_bloom : 0;

   render->carry_non_att_clear_active = false;
   render->carry_non_att_clear_continued = false;
   render->carry_non_att_clear_cs = NULL;

   const unsigned count = cmd->state.deferred_clear_count;
   if (!count)
      return;

   bool evict[HK_MAX_DEFERRED_CLEARS] = {false};
   bool any_evict = false;
   for (unsigned i = 0; i < count; ++i) {
      const struct hk_deferred_clear *e = &cmd->state.deferred_clear[i];
      if (!e->non_att_visible)
         continue;
      if (!pass_clean || !e->vdm_cs || !e->image || !e->image->va_bind_tracked ||
          __atomic_load_n(&e->image->has_va_alias, __ATOMIC_SEQ_CST) != 0) {
         evict[i] = true;
         any_evict = true;
         continue;
      }
      const uint64_t bloom = hk_deferred_clear_lazy_bloom(cmd, e->image);
      if (bloom == UINT64_MAX || (read_bloom & bloom) != 0) {
         evict[i] = true;
         any_evict = true;
      }
   }
   if (!any_evict)
      return;

   /* Evict every carried non_att_visible entry (and sibling entries sharing
    * their VDM streams) together so post-pass in-place VDM coalescing always
    * recovers at least baseline coalescing parity even on partial bloom hits. */
   for (unsigned i = 0; i < count; ++i) {
      if (cmd->state.deferred_clear[i].non_att_visible)
         evict[i] = true;
   }
   for (unsigned i = 0; i < count; ++i) {
      if (!evict[i] || !cmd->state.deferred_clear[i].vdm_cs)
         continue;
      struct hk_cs *vdm = cmd->state.deferred_clear[i].vdm_cs;
      for (unsigned j = 0; j < count; ++j) {
         if (cmd->state.deferred_clear[j].vdm_cs == vdm)
            evict[j] = true;
      }
   }

   unsigned kept = 0;
   for (unsigned i = 0; i < count; ++i) {
      if (evict[i]) {
         hk_queue_evicted_deferred_clear(cmd, &cmd->state.deferred_clear[i]);
         if (unlikely(dev && dev->frame_anatomy) &&
             cmd->state.deferred_clear[i].vdm_cs) {
            hk_frame_anatomy_note(
               (struct hk_device *)dev,
               "deferred-clear committed carried vdm at end-rendering: i=%u",
               cmd->state.deferred_clear[i].vdm_cs->sync.seq);
         }
         continue;
      }
      cmd->state.deferred_clear[kept++] = cmd->state.deferred_clear[i];
   }
   cmd->state.deferred_clear_count = kept;
}

/* Flush non-VDM deferred clears taken under VK_IMAGE_LAYOUT_GENERAL or
 * non-attachment barriers into dedicated CDM stream(s) isolated from any
 * prior compute stream, and record those CDM stream(s) in lazy_out so
 * hk_CmdEndRendering2KHR() can drop them if the pass never reads their images
 * via non-attachment descriptors. Fails closed (leaves the flushed streams
 * intact in control_streams) if any stream is non-CDM, carries timestamps, or
 * exceeds lazy_out capacity. */
void
hk_flush_lazy_deferred_clears(struct hk_cmd_buffer *cmd,
                              const struct hk_deferred_clear *lazy_fills,
                              unsigned lazy_fill_count,
                              struct hk_lazy_clear_vdm_list *lazy_out)
{
   if (!lazy_fill_count || !lazy_out || cmd->state.deferred_clear_flushing)
      return;

   hk_cmd_buffer_end_compute(cmd);
   struct list_head *before_lazy = cmd->control_streams.prev;
   const uint8_t saved_count = lazy_out->count;

   struct hk_deferred_clear lazy_copy[HK_MAX_DEFERRED_CLEARS];
   assert(lazy_fill_count <= HK_MAX_DEFERRED_CLEARS);
   memcpy(lazy_copy, lazy_fills, lazy_fill_count * sizeof(lazy_copy[0]));
   /* Lazy fills may be dropped at EndRendering if unread: never track them
    * as committed clears for later passes. */
   for (unsigned i = 0; i < lazy_fill_count; ++i)
      lazy_copy[i].zclear_tainted = true;
   hk_flush_deferred_clear_entries(cmd, "render pass", lazy_copy,
                                   lazy_fill_count);
   hk_cmd_buffer_end_compute(cmd);

   if (vk_command_buffer_has_error(&cmd->vk)) {
      lazy_out->count = saved_count;
      return;
   }

   bool ok = true;
   unsigned added = 0;
   for (struct list_head *n = before_lazy->next; n != &cmd->control_streams;
        n = n->next) {
      struct hk_cs *cs = list_entry(n, struct hk_cs, node);
      if (cs->type != HK_CS_CDM || cs == cmd->current_cs.cs ||
          cs == cmd->current_cs.gfx || cs->timestamp.start.handle ||
          cs->timestamp.end.handle || cs->timestamp.vtx_end.handle ||
          cs->stream_linked || cs->link_weak_end || cs->lazy_twin_sites ||
          cs->oq_stamps.size || cs->calls_stream ||
          lazy_out->count >= ARRAY_SIZE(lazy_out->vdms)) {
         ok = false;
         break;
      }
      lazy_out->vdms[lazy_out->count++] = cs;
      added++;
   }

   if (!ok || !added)
      lazy_out->count = saved_count;
}

/* How a pass may use a deferred clear for an attachment of the given aspect
 * in this layout. A load-op clear lands in the tilebuffer, not in memory.
 *
 * In an attachment layout the pass can access the image only as that
 * attachment, so the load-op clear replaces the fill. In GENERAL, a
 * feedback-loop or the local-read layout the pass may also read the image's
 * memory, as a sampled or storage image, an input attachment (lowered to a
 * texture load) or through local read; it still takes the load-op clear in
 * place of the load, but the fill is recorded before the pass. Every layout
 * is GENERAL under unified image layouts, which zink uses. A read-only
 * aspect takes nothing: the clear is recorded as a fill. */
enum hk_deferred_clear_use {
   HK_DEFERRED_CLEAR_UNUSED,
   HK_DEFERRED_CLEAR_LOAD,
   HK_DEFERRED_CLEAR_LOAD_AND_FILL,
};

static enum hk_deferred_clear_use
hk_deferred_clear_layout_use(VkImageLayout layout, VkImageAspectFlags aspect)
{
   bool attachment;
   switch (layout) {
   case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
      attachment = true;
      break;
   case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
      attachment = aspect == VK_IMAGE_ASPECT_COLOR_BIT;
      break;
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
      attachment = aspect != VK_IMAGE_ASPECT_COLOR_BIT;
      break;
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
      attachment = aspect == VK_IMAGE_ASPECT_DEPTH_BIT;
      break;
   case VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
      attachment = aspect == VK_IMAGE_ASPECT_STENCIL_BIT;
      break;
   case VK_IMAGE_LAYOUT_GENERAL:
   case VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT:
   case VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR:
      return HK_DEFERRED_CLEAR_LOAD_AND_FILL;
   default:
      return HK_DEFERRED_CLEAR_UNUSED;
   }
   return attachment ? HK_DEFERRED_CLEAR_LOAD : HK_DEFERRED_CLEAR_UNUSED;
}

/* The deferred clear of the image an attachment views, if the attachment can
 * take it as its load-op clear (or overwrite it cleanly with its own
 * LOAD_OP_CLEAR in a strict attachment layout); *fill is set when the clear
 * must also be recorded as a fill before the pass, and *overwrite is set when
 * the attachment already specifies LOAD_OP_CLEAR so its own clear value must
 * be preserved while dropping the dead earlier clear. */
static uint64_t
hk_deferred_clear_lazy_bloom(struct hk_cmd_buffer *cmd,
                             const struct hk_image *image)
{
   if (!image || !image->va_bind_tracked ||
       (image->vk.create_flags & VK_IMAGE_CREATE_ALIAS_BIT))
      return UINT64_MAX;
   const uint64_t bloom = hk_image_att_bloom_cmd(cmd, &image->vk);
   return bloom ? bloom : UINT64_MAX;
}

static struct hk_deferred_clear *
hk_deferred_clear_for(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
                      const VkRenderingAttachmentInfo *att,
                      VkImageAspectFlags aspect, bool *fill, bool *overwrite,
                      bool *lazy_ok, bool allow_lazy_fill)
{
   *fill = false;
   *overwrite = false;
   if (lazy_ok)
      *lazy_ok = false;
   if (!att || !att->imageView)
      return NULL;

   enum hk_deferred_clear_use use =
      hk_deferred_clear_layout_use(att->imageLayout, aspect);
   if (use == HK_DEFERRED_CLEAR_UNUSED)
      return NULL;

   const bool layout_allows_lazy =
      use == HK_DEFERRED_CLEAR_LOAD ||
      att->imageLayout == VK_IMAGE_LAYOUT_GENERAL;

   /* An input-attachment feedback flag reads the attachment in the pass. */
   const VkRenderingAttachmentFlagsInfoKHR *flags =
      vk_find_struct_const(att->pNext, RENDERING_ATTACHMENT_FLAGS_INFO_KHR);
   const bool has_feedback_flags = flags && flags->flags;
   if (has_feedback_flags)
      use = HK_DEFERRED_CLEAR_LOAD_AND_FILL;

   VK_FROM_HANDLE(hk_image_view, view, att->imageView);
   struct hk_image *image = container_of(view->vk.image, struct hk_image, vk);
   struct hk_deferred_clear *e = NULL;
   for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
      struct hk_deferred_clear *cand = &cmd->state.deferred_clear[i];
      if (cand->image == image && (cand->aspects & aspect) &&
          cand->base_mip_level == view->vk.base_mip_level &&
          cand->base_array_layer == view->vk.base_array_layer)
         e = cand;
   }

   if (!e)
      return NULL;

   /* If an earlier barrier exposed or WAW-ordered this deferred clear to
    * non-attachment stages (e.g. a shader reading an aliasing VkBuffer on the
    * same VkDeviceMemory), keep the clear committed to DRAM before this pass
    * instead of dropping it eagerly. A non-aliasing kept clear-only VDM or
    * isolated lazy CDM clear may still be dropped lazily at
    * hk_CmdEndRendering2KHR() once the pass ends without non-attachment
    * descriptor reads of this image. */
   if (e->non_att_visible)
      use = HK_DEFERRED_CLEAR_LOAD_AND_FILL;

   const bool can_lazy_vdm =
      e->vdm_cs != NULL && !e->vdm_cs->timestamp.start.handle &&
      !e->vdm_cs->timestamp.end.handle && !e->vdm_cs->timestamp.vtx_end.handle;
   const bool can_lazy_fill =
      allow_lazy_fill && e->vdm_cs == NULL && !cmd->sync.pending_start_ts.handle;
   const bool can_lazy =
      lazy_ok != NULL && layout_allows_lazy && !has_feedback_flags &&
      (can_lazy_vdm || can_lazy_fill);

   const bool load_overwrite =
      att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR &&
      (use == HK_DEFERRED_CLEAR_LOAD ||
       (can_lazy && use == HK_DEFERRED_CLEAR_LOAD_AND_FILL));

   const VkFormat expected_fmt =
      (aspect == VK_IMAGE_ASPECT_COLOR_BIT && e->format != VK_FORMAT_UNDEFINED)
         ? e->format
         : image->vk.format;
   const uint32_t level_w = u_minify(image->vk.extent.width, e->base_mip_level);
   const uint32_t level_h = u_minify(image->vk.extent.height, e->base_mip_level);

   if ((att->loadOp != VK_ATTACHMENT_LOAD_OP_LOAD &&
        att->loadOp != VK_ATTACHMENT_LOAD_OP_DONT_CARE && !load_overwrite) ||
       (att->storeOp != VK_ATTACHMENT_STORE_OP_STORE &&
        att->storeOp != VK_ATTACHMENT_STORE_OP_DONT_CARE) ||
       (view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D &&
        view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY) ||
       view->vk.format != expected_fmt ||
       view->vk.level_count != 1 || view->vk.layer_count != 1 ||
       info->renderArea.offset.x != 0 || info->renderArea.offset.y != 0 ||
       info->renderArea.extent.width != level_w ||
       info->renderArea.extent.height != level_h)
      return NULL;

   *fill = use == HK_DEFERRED_CLEAR_LOAD_AND_FILL;
   *overwrite = load_overwrite;
   if (lazy_ok)
      *lazy_ok = *fill && can_lazy;
   if (unlikely(hk_cmd_buffer_device(cmd)->frame_anatomy)) {
      hk_frame_anatomy_note(
         hk_cmd_buffer_device(cmd),
         "deferred-clear %s: %ux%u layout=%u fill=%u",
         load_overwrite ? "overwritten" : "taken", image->vk.extent.width,
         image->vk.extent.height, att->imageLayout, *fill);
   }
   return e;
}

static bool
hk_rendering_att_aliases_deferred(const VkRenderingAttachmentInfo *att,
                                  const struct hk_deferred_clear *e,
                                  bool att_took_e)
{
   if (!att)
      return false;

   if (!att_took_e && att->imageView != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(hk_image_view, view, att->imageView);
      const struct hk_image *other =
         container_of(view->vk.image, struct hk_image, vk);
      if (other == e->image) {
         if (view->vk.base_mip_level == e->base_mip_level &&
             view->vk.base_array_layer == e->base_array_layer)
            return true;
      } else if (hk_images_va_overlap_exact(e->image, other)) {
         return true;
      }
   }

   if (att->resolveMode != VK_RESOLVE_MODE_NONE &&
       att->resolveImageView != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(hk_image_view, res_view, att->resolveImageView);
      const struct hk_image *res_img =
         container_of(res_view->vk.image, struct hk_image, vk);
      if (res_img == e->image || hk_images_va_overlap_exact(e->image, res_img))
         return true;
   }
   return false;
}

const VkRenderingInfo *
hk_take_deferred_clears_full(struct hk_cmd_buffer *cmd,
                             const VkRenderingInfo *info, VkRenderingInfo *copy,
                             VkRenderingAttachmentInfo *color,
                             VkRenderingAttachmentInfo *depth,
                             VkRenderingAttachmentInfo *stencil,
                             struct hk_lazy_clear_vdm_list *lazy_out,
                             struct hk_deferred_clear *lazy_fills_out,
                             unsigned *lazy_fill_count_out)
{
   if (lazy_out)
      memset(lazy_out, 0, sizeof(*lazy_out));
   if (lazy_fill_count_out)
      *lazy_fill_count_out = 0;

   if (cmd->in_meta || (info->flags & VK_RENDERING_RESUMING_BIT) ||
       info->viewMask || info->layerCount != 1 ||
       info->colorAttachmentCount > HK_MAX_RTS)
      return info;

   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool pass_lazy_ok =
      lazy_out != NULL && dev != NULL &&
      cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
      !(info->flags & (VK_RENDERING_SUSPENDING_BIT |
                       VK_RENDERING_RESUMING_BIT)) &&
      hk_sync_image_class(cmd);
   const bool allow_lazy_fill =
      pass_lazy_ok && lazy_fills_out != NULL && lazy_fill_count_out != NULL;

   struct hk_deferred_clear *col[HK_MAX_RTS] = {NULL};
   bool col_fill[HK_MAX_RTS] = {false}, z_fill = false, s_fill = false;
   bool col_overwrite[HK_MAX_RTS] = {false}, z_overwrite = false,
        s_overwrite = false;
   bool col_lazy[HK_MAX_RTS] = {false}, z_lazy = false, s_lazy = false;
   for (unsigned i = 0; i < info->colorAttachmentCount; ++i) {
      col[i] = hk_deferred_clear_for(
         cmd, info, &info->pColorAttachments[i], VK_IMAGE_ASPECT_COLOR_BIT,
         &col_fill[i], &col_overwrite[i], pass_lazy_ok ? &col_lazy[i] : NULL,
         allow_lazy_fill);
   }
   struct hk_deferred_clear *z = hk_deferred_clear_for(
      cmd, info, info->pDepthAttachment, VK_IMAGE_ASPECT_DEPTH_BIT, &z_fill,
      &z_overwrite, pass_lazy_ok ? &z_lazy : NULL, allow_lazy_fill);
   struct hk_deferred_clear *s = hk_deferred_clear_for(
      cmd, info, info->pStencilAttachment, VK_IMAGE_ASPECT_STENCIL_BIT, &s_fill,
      &s_overwrite, pass_lazy_ok ? &s_lazy : NULL, allow_lazy_fill);

   /* A depth/stencil clear is taken only if every aspect it cleared is. */
   struct hk_deferred_clear *zs[2] = {z, s};
   for (unsigned i = 0; i < 2; ++i) {
      struct hk_deferred_clear *e = zs[i];
      if (e && (((e->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) && z != e) ||
                ((e->aspects & VK_IMAGE_ASPECT_STENCIL_BIT) && s != e))) {
         if (z == e)
            z = NULL;
         if (s == e)
            s = NULL;
      }
   }

   bool any = z || s;
   for (unsigned i = 0; i < info->colorAttachmentCount; ++i)
      any |= col[i] != NULL;
   if (!any)
      return info;

   *copy = *info;
   for (unsigned i = 0; i < info->colorAttachmentCount; ++i) {
      color[i] = info->pColorAttachments[i];
      if (col[i] && !col_overwrite[i]) {
         color[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
         color[i].clearValue = col[i]->value;
      }
   }
   copy->pColorAttachments = color;
   if (z && !z_overwrite) {
      *depth = *info->pDepthAttachment;
      depth->loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      depth->clearValue = z->value;
      copy->pDepthAttachment = depth;
   }
   if (s && !s_overwrite) {
      *stencil = *info->pStencilAttachment;
      stencil->loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      stencil->clearValue = s->value;
      copy->pStencilAttachment = stencil;
   }

   const uint64_t alias_gen =
      pass_lazy_ok
         ? __atomic_load_n(&dev->image_va_alias_gen, __ATOMIC_SEQ_CST)
         : 0;

   /* Classify every deferred clear entry:
    * - DC_DROP_NOW: absorbed cleanly with no memory fill needed.
    * - DC_LAZY: kept clear-only VDM or isolated CDM clear absorbed under
    *   GENERAL or a non-attachment barrier on a non-aliasable optimal image;
    *   kept in control_streams until hk_CmdEndRendering2KHR() proves the pass
    *   never read it via descriptors.
    * - DC_KEEP: remains in deferred_clear[] for the caller to flush. */
   enum { DC_KEEP = 0, DC_DROP_NOW = 1, DC_LAZY = 2 };
   const unsigned count = cmd->state.deferred_clear_count;
   uint8_t action[HK_MAX_DEFERRED_CLEARS] = {0};
   uint64_t entry_bloom[HK_MAX_DEFERRED_CLEARS] = {0};
   VkImageAspectFlags entry_zls_store[HK_MAX_DEFERRED_CLEARS] = {0};
   bool entry_any_store[HK_MAX_DEFERRED_CLEARS] = {false};

   for (unsigned i = 0; i < count; ++i) {
      struct hk_deferred_clear *e = &cmd->state.deferred_clear[i];
      bool taken = e == z || e == s;
      bool fill = (e == z && z_fill) || (e == s && s_fill);
      bool lazy = pass_lazy_ok && (e->vdm_cs != NULL || allow_lazy_fill);
      VkImageAspectFlags zls_store = 0;
      bool any_store = false;

      if (e == z) {
         if (z_fill && !z_lazy)
            lazy = false;
         if (info->pDepthAttachment &&
             (info->pDepthAttachment->storeOp == VK_ATTACHMENT_STORE_OP_STORE ||
              info->pDepthAttachment->resolveMode != VK_RESOLVE_MODE_NONE)) {
            zls_store |= VK_IMAGE_ASPECT_DEPTH_BIT;
            any_store = true;
         }
      }
      if (e == s) {
         if (s_fill && !s_lazy)
            lazy = false;
         if (info->pStencilAttachment &&
             (info->pStencilAttachment->storeOp ==
                 VK_ATTACHMENT_STORE_OP_STORE ||
              info->pStencilAttachment->resolveMode != VK_RESOLVE_MODE_NONE)) {
            zls_store |= VK_IMAGE_ASPECT_STENCIL_BIT;
            any_store = true;
         }
      }
      for (unsigned j = 0; j < info->colorAttachmentCount; ++j) {
         if (e == col[j]) {
            taken = true;
            fill |= col_fill[j];
            if (!hk_g17p_storage_layout_hides_storage(
                   info->pColorAttachments[j].imageLayout))
               e->layout_hidden = false;
            if (col_fill[j] && !col_lazy[j])
               lazy = false;
            if (info->pColorAttachments[j].storeOp ==
                   VK_ATTACHMENT_STORE_OP_STORE ||
                info->pColorAttachments[j].resolveMode != VK_RESOLVE_MODE_NONE)
               any_store = true;
         }
      }

      if (taken && (!fill || lazy)) {
         bool aliased = false;
         for (unsigned j = 0; j < info->colorAttachmentCount && !aliased; ++j) {
            aliased |= hk_rendering_att_aliases_deferred(
               &info->pColorAttachments[j], e, col[j] == e);
         }
         if (!aliased) {
            aliased |= hk_rendering_att_aliases_deferred(
               info->pDepthAttachment, e,
               z == e || (e->aspects == VK_IMAGE_ASPECT_STENCIL_BIT &&
                          info->pDepthAttachment &&
                          info->pDepthAttachment->imageView &&
                          container_of(
                             hk_image_view_from_handle(
                                info->pDepthAttachment->imageView)
                                ->vk.image,
                             struct hk_image, vk) == e->image));
         }
         if (!aliased) {
            aliased |= hk_rendering_att_aliases_deferred(
               info->pStencilAttachment, e,
               s == e || (e->aspects == VK_IMAGE_ASPECT_DEPTH_BIT &&
                          info->pStencilAttachment &&
                          info->pStencilAttachment->imageView &&
                          container_of(
                             hk_image_view_from_handle(
                                info->pStencilAttachment->imageView)
                                ->vk.image,
                             struct hk_image, vk) == e->image));
         }
         if (aliased) {
            fill = true;
            lazy = false;
         }
      }

      entry_zls_store[i] = zls_store;
      entry_any_store[i] = any_store;

      if (taken && !fill) {
         action[i] = DC_DROP_NOW;
      } else if (taken && lazy) {
         const uint64_t bloom = hk_deferred_clear_lazy_bloom(cmd, e->image);
         if (bloom != UINT64_MAX) {
            action[i] = DC_LAZY;
            entry_bloom[i] = bloom;
         }
      }
   }

   /* A kept clear-only VDM cannot be dropped lazily if any sibling entry
    * sharing that same VDM stream remains in deferred_clear[]. */
   for (unsigned i = 0; i < count; ++i) {
      if (action[i] != DC_KEEP || !cmd->state.deferred_clear[i].vdm_cs)
         continue;
      struct hk_cs *vdm = cmd->state.deferred_clear[i].vdm_cs;
      for (unsigned j = 0; j < count; ++j) {
         if (action[j] == DC_LAZY && cmd->state.deferred_clear[j].vdm_cs == vdm)
            action[j] = DC_KEEP;
      }
   }

   /* Collect unique lazy VDM streams; demote any VDM that would overflow the
    * fixed-size lazy list back to DC_KEEP. Non-VDM lazy fills are copied out
    * below after dropped VDMs are forgotten so hk_sync_forget_stream() rewrites
    * their gfx_dep[].cut first. */
   if (pass_lazy_ok) {
      lazy_out->alias_gen = alias_gen;
      for (unsigned i = 0; i < count; ++i) {
         if (action[i] != DC_LAZY)
            continue;
         struct hk_cs *vdm = cmd->state.deferred_clear[i].vdm_cs;
         if (vdm) {
            bool seen = false;
            for (unsigned k = 0; k < lazy_out->count; ++k)
               seen |= lazy_out->vdms[k] == vdm;
            if (!seen) {
               if (lazy_out->count >= ARRAY_SIZE(lazy_out->vdms)) {
                  for (unsigned j = i; j < count; ++j) {
                     if (action[j] == DC_LAZY &&
                         cmd->state.deferred_clear[j].vdm_cs == vdm)
                        action[j] = DC_KEEP;
                  }
                  continue;
               }
               lazy_out->vdms[lazy_out->count++] = vdm;
            }
         } else {
            assert(allow_lazy_fill);
         }
         lazy_out->bloom |= entry_bloom[i];
         lazy_out->zls_store_aspects |= entry_zls_store[i];
         lazy_out->any_store |= entry_any_store[i];
      }
      /* If a DC_DROP_NOW entry shares a VDM with a DC_LAZY entry, defer
       * dropping that VDM to EndRendering and include its store requirements. */
      for (unsigned i = 0; i < count; ++i) {
         if (action[i] != DC_DROP_NOW || !cmd->state.deferred_clear[i].vdm_cs)
            continue;
         struct hk_cs *vdm = cmd->state.deferred_clear[i].vdm_cs;
         for (unsigned k = 0; k < lazy_out->count; ++k) {
            if (lazy_out->vdms[k] == vdm) {
               lazy_out->zls_store_aspects |= entry_zls_store[i];
               lazy_out->any_store |= entry_any_store[i];
               break;
            }
         }
      }
   }

   /* Drop the taken clears that need no fill while all entries (including
    * DC_LAZY non-VDM fills) are still in cmd->state.deferred_clear[] so
    * hk_sync_forget_stream() rewrites every gfx_dep[].cut cleanly before the
    * dropped VDMs are recycled. */
   struct hk_cs *dropped_vdm[HK_MAX_DEFERRED_CLEARS];
   unsigned dropped_vdm_count = 0;
   for (unsigned i = 0; i < count; ++i) {
      struct hk_deferred_clear *e = &cmd->state.deferred_clear[i];
      if (action[i] == DC_DROP_NOW && e->vdm_cs) {
         bool in_lazy = false;
         if (lazy_out) {
            for (unsigned k = 0; k < lazy_out->count; ++k)
               in_lazy |= lazy_out->vdms[k] == e->vdm_cs;
         }
         if (!in_lazy) {
            bool seen = false;
            for (unsigned k = 0; k < dropped_vdm_count; ++k)
               seen |= dropped_vdm[k] == e->vdm_cs;
            if (!seen)
               dropped_vdm[dropped_vdm_count++] = e->vdm_cs;
            e->vdm_cs = NULL;
         }
      }
   }
   for (unsigned i = 0; i < dropped_vdm_count; ++i)
      hk_drop_deferred_clear_vdm(cmd, dropped_vdm[i]);

   unsigned kept = 0;
   for (unsigned i = 0; i < count; ++i) {
      struct hk_deferred_clear *e = &cmd->state.deferred_clear[i];
      if (action[i] == DC_KEEP) {
         cmd->state.deferred_clear[kept++] = *e;
      } else if (action[i] == DC_LAZY && !e->vdm_cs) {
         assert(pass_lazy_ok && allow_lazy_fill);
         lazy_fills_out[(*lazy_fill_count_out)++] = *e;
      }
   }
   cmd->state.deferred_clear_count = kept;
   /* The pass does the clear now, so what waits for it comes after the pass. */
   if (kept != count && cmd->marker_pending.after_clear)
      cmd->marker_pending.before_render = false;
   return copy;
}

const VkRenderingInfo *
hk_take_deferred_clears_ex(struct hk_cmd_buffer *cmd,
                           const VkRenderingInfo *info, VkRenderingInfo *copy,
                           VkRenderingAttachmentInfo *color,
                           VkRenderingAttachmentInfo *depth,
                           VkRenderingAttachmentInfo *stencil,
                           struct hk_lazy_clear_vdm_list *lazy_out)
{
   return hk_take_deferred_clears_full(cmd, info, copy, color, depth, stencil,
                                       lazy_out, NULL, NULL);
}

const VkRenderingInfo *
hk_take_deferred_clears(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
                        VkRenderingInfo *copy,
                        VkRenderingAttachmentInfo *color,
                        VkRenderingAttachmentInfo *depth,
                        VkRenderingAttachmentInfo *stencil)
{
   return hk_take_deferred_clears_ex(cmd, info, copy, color, depth, stencil,
                                     NULL);
}
