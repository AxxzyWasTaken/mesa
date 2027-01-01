/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#ifndef HK_AGX3B_STORAGE_DECOMP_H
#define HK_AGX3B_STORAGE_DECOMP_H

#include <stdbool.h>
#include <stdint.h>

#include "aurora/layout/layout.h"
#include "aurora/lib/agx_chip.h"
#include "hk_storage_batch.h"
#include "util/rb_tree.h"
#include "util/simple_mtx.h"
#include "util/u_dynarray.h"
#include "vk_queue.h"
#include "vulkan/vulkan_core.h"

struct hk_buffer;
struct hk_cmd_buffer;
struct hk_cs;
struct hk_device;
struct hk_device_memory;
struct hk_image;
struct hk_queue;
struct hk_rendering_state;
struct vk_command_buffer;

struct hk_g17p_storage_dirty_entry {
   struct hk_image *image;
   struct hk_queue *producer_queue;
   uint64_t producer_point;
   uint64_t producer_submit_id;
   uint64_t va_lo;
   uint64_t va_hi;
   uint16_t base_mip;
   uint16_t mip_count;
   uint16_t base_layer;
   uint16_t layer_count;
   bool reset_only;
   bool force_flush;
   bool covered_by_intra_cb;
   bool skip_restore;
   /* The range is in a layout that no storage descriptor can name, so no
    * storage shader needs it decompressed until a barrier moves it to another
    * layout (hk_g17p_storage_cmd_note_barrier()). Only trusted while nothing
    * else shares the memory. */
   bool layout_hidden;
   /* Set on a CB-local reset_only entry that superseded an earlier compressed
    * write or deferred clear in the same CB, so submit-time skip_reset cannot
    * trust pre-CB uncomp_mips. Cleared when merged into device state. */
   bool dirty_in_cb;
};

/* What a command buffer does with a demoted image, for the policy that demotes
 * and promotes (update_demotion()). */
struct hk_g17p_storage_use {
   struct hk_image *image;
   /* Tile loads and stores of render passes that wrote it uncompressed. */
   uint32_t sweeps;
   /* Decompresses the command buffer would have needed with it compressed. */
   uint32_t exposures;
   /* Rendered since the last of those, and a storage shader could see that. */
   bool rendered;
   bool exposed;
   /* Another barrier would not have needed another decompress. */
   bool clean;
};

struct hk_g17p_storage_intra_cb_entry {
   struct hk_g17p_storage_dirty_entry entry;
   /* Stream in cmd->control_streams strictly after which this entry must be
    * decompressed if entry.image->g17p_storage_view_created != 0 at submit.
    * NULL means before the first stream of this CB. */
   struct hk_cs *after_cs;
};

struct hk_g17p_storage_va_range {
   uint64_t va_lo;
   uint64_t va_hi;
   const struct hk_image *keep_image;
   struct hk_device_memory *mem;
   uint64_t bo_lo;
   uint64_t bo_hi;
   uint16_t sub_base_mip;
   uint16_t sub_mip_count;
   uint16_t sub_base_layer;
   uint16_t sub_layer_count;
   bool only_if_aliased;
   bool preserve_identical_dirty;
   bool preserve_identical_uncomp;
};

struct hk_g17p_storage_mem_bind {
   struct uinterval_node node;
   struct hk_device_memory *mem;
   struct hk_image *image;
   uint64_t lo;
   uint64_t hi;
};

struct hk_g17p_storage_buf_bind {
   struct uinterval_node node;
   struct hk_device_memory *mem;
   struct hk_buffer *buffer;
   uint64_t lo;
   uint64_t hi;
};

struct hk_g17p_storage_stats {
   uint64_t admitted;
   uint64_t storage_views;
   uint64_t demoted;
   uint64_t promoted;
   uint64_t zero_overhead_renders;
   uint64_t decompresses;
   uint64_t resets;
   uint64_t skipped_srv;
   uint64_t submit_prepends;
   uint64_t alias_evicts;
   uint64_t submits;
   uint64_t uncomp_bind_img_alias;
   uint64_t uncomp_bind_buf_alias;
   uint64_t uncomp_bind_host_vis;
   uint64_t uncomp_bind_ext_alias;
   uint64_t pinned_alias;
};

struct hk_g17p_storage_inflight {
   uint64_t id;
   struct hk_image *image;
   struct hk_device_memory *mem;
   struct hk_queue *queue;
   uint64_t point;
   bool forgotten;
};

struct hk_g17p_storage_queue_clock {
   struct hk_queue *queue;
   uint64_t queue_id;
   uint64_t point;
   uint64_t submit_id;
};

struct hk_g17p_storage_sync_signal {
   const struct vk_sync *sync;
   struct hk_queue *owner_queue;
   uint64_t owner_submit_id;
   uint64_t signal_value; /* 0 for binary semaphore, >0 for timeline */
   bool is_timeline;
   struct util_dynarray clocks; /* struct hk_g17p_storage_queue_clock */
};

struct hk_g17p_storage_dev_state {
   simple_mtx_t lock;
   struct util_dynarray dirty;        /* struct hk_g17p_storage_dirty_entry */
   struct util_dynarray dormant;      /* struct hk_g17p_storage_dirty_entry */
   struct util_dynarray inflight;     /* struct hk_g17p_storage_inflight */
   struct util_dynarray sync_signals; /* struct hk_g17p_storage_sync_signal */
   uint64_t next_inflight_id;
   uint64_t next_submit_id;
   uint64_t next_queue_id;
   uint32_t dirty_count;           /* atomic count of dirty entries */
   uint32_t force_flush_count;     /* atomic count of dirty entries with force_flush */
   uint32_t dormant_count;         /* atomic count of dormant entries */
   uint32_t inflight_count;        /* atomic count of inflight prep entries */
   uint32_t created_queue_count;   /* atomic count of created non-kick queues */
   uint32_t storage_view_gen;      /* atomic generation incremented on first STORAGE view */
   uint64_t va_alias_gen;          /* atomic generation incremented on new VA image alias */
   uint32_t demote_threshold;      /* decompresses before adaptive demotion (0 = off) */
   struct hk_g17p_storage_stats stats;
   bool stats_enabled;
   bool enabled;
   bool initialized;
};

struct hk_g17p_storage_cmd_state {
   struct util_dynarray dirty;                    /* hk_g17p_storage_dirty_entry */
   struct util_dynarray dormant_dirty;            /* hk_g17p_storage_dirty_entry */
   struct util_dynarray dormant_intra_cb;         /* hk_g17p_storage_intra_cb_entry */
   struct util_dynarray uncomp_writes;            /* hk_g17p_storage_dirty_entry */
   struct util_dynarray decompresses;             /* hk_g17p_storage_dirty_entry */
   struct util_dynarray clean;                    /* hk_g17p_storage_dirty_entry */
   struct util_dynarray clean_before_storage;     /* hk_g17p_storage_dirty_entry */
   struct util_dynarray discard_before_storage;   /* hk_g17p_storage_dirty_entry */
   struct util_dynarray discard_trimmed_before_storage; /* hk_g17p_storage_dirty_entry */
   struct util_dynarray deferred_undef_trimmed;   /* hk_g17p_storage_dirty_entry */
   struct util_dynarray clean_after;              /* hk_g17p_storage_dirty_entry */
   /* Ranges that barriers moved to a layout that storage shaders can reach.
    * They start out in `exposing`, which a decompress at the barrier removes
    * them from, and the next storage shader moves the rest to `exposed`. */
   struct util_dynarray exposing;                 /* hk_g17p_storage_dirty_entry */
   struct util_dynarray exposed;                  /* hk_g17p_storage_dirty_entry */
   struct util_dynarray uses;                     /* hk_g17p_storage_use */
   struct util_dynarray evict_vas_before_storage; /* hk_g17p_storage_va_range */
   struct util_dynarray evict_vas_after;          /* hk_g17p_storage_va_range */
   struct util_dynarray barrier_ops;              /* uint8_t (enum hk_g17p_storage_barrier_op) */
   uint32_t *evict_va_hash;                       /* open-addressed (idx + 1) table for evict_vas_after */
   uint32_t evict_va_hash_cap;
   uint32_t *evict_va_before_hash;                /* open-addressed (idx + 1) table for evict_vas_before_storage */
   uint32_t evict_va_before_hash_cap;
   struct hk_cs *dormant_open_cs;
   uint64_t alias_write_gen;
   uint32_t checked_view_gen;
   bool alias_write_gen_valid;
   bool has_active_alias_write;
   bool has_active_before_alias_write;
   bool dormant_untracked;
   bool uses_storage_shader;
   bool writes_buffer_mem;
   bool barrier_buf_alias_flush;
   bool any_use_exposed; /* any uses[].exposed */
};

struct hk_g17p_storage_prep_slot {
   VkCommandBuffer vk_cb;
   uint64_t done_point;
};

struct hk_g17p_storage_queue_state {
   VkCommandPool pool;
   struct util_dynarray slots;    /* struct hk_g17p_storage_prep_slot */
   struct util_dynarray observed; /* struct hk_g17p_storage_queue_clock */
   uint64_t queue_id;
   bool is_kick;
   bool counted;
};

enum hk_g17p_storage_barrier_op {
   HK_G17P_STORAGE_BAR_NONE = 0,
   HK_G17P_STORAGE_BAR_RESET,
   HK_G17P_STORAGE_BAR_DECOMPRESS,
};

#define HK_G17P_STORAGE_SUBMIT_INLINE_CBS 32u

struct hk_g17p_storage_submit_ctx {
   struct vk_queue_submit *effective;
   struct vk_queue_submit effective_storage;
   struct vk_command_buffer *inline_cbs[HK_G17P_STORAGE_SUBMIT_INLINE_CBS];
   struct vk_command_buffer **heap_cbs;
   struct hk_cmd_buffer *slices;
   struct hk_cs *slice_cs;
   uint32_t slice_count;
   struct util_dynarray used_slots;     /* uint32_t indices into queue->slots */
   struct util_dynarray inflight_slots; /* struct hk_g17p_storage_inflight */
   struct util_dynarray prepped_dirty;  /* struct hk_g17p_storage_dirty_entry */
   struct util_dynarray saved_observed; /* struct hk_g17p_storage_queue_clock */
   uint64_t stamp_submit_id;
   bool has_saved_observed;
   bool active;
};

void hk_g17p_storage_decomp_device_init(struct hk_device *dev,
                                        enum agx_chip chip);
void hk_g17p_storage_decomp_device_finish(struct hk_device *dev);
void hk_g17p_storage_stats_log(const struct hk_device *dev, const char *reason);

void hk_g17p_storage_note_storage_view(struct hk_device *dev,
                                       struct hk_image *image);
void hk_g17p_storage_note_image_bind_ex(struct hk_device *dev,
                                        struct hk_device_memory *mem,
                                        struct hk_image *image,
                                        uint64_t lo, uint64_t hi,
                                        bool allow_uncompress_on_bind);
void hk_g17p_storage_note_image_bind(struct hk_device *dev,
                                     struct hk_device_memory *mem,
                                     struct hk_image *image,
                                     uint64_t lo, uint64_t hi);
void hk_g17p_storage_note_buffer_bind(struct hk_device *dev,
                                      struct hk_device_memory *mem,
                                      struct hk_buffer *buffer,
                                      uint64_t offset, uint64_t size);
void hk_g17p_storage_note_memory_sparse_alias(struct hk_device *dev,
                                              struct hk_device_memory *mem,
                                              bool is_buffer);
void hk_g17p_storage_note_host_image_write(struct hk_device *dev,
                                           const struct hk_image *image);
void hk_g17p_storage_note_decompress(struct hk_device *dev,
                                     struct hk_image *image,
                                     uint32_t base_mip, uint32_t mip_count,
                                     uint32_t base_layer, uint32_t layer_count);
bool hk_g17p_storage_will_write_uncompressed(
   const struct hk_cmd_buffer *cmd, struct hk_image *image,
   uint32_t base_mip, uint32_t mip_count, uint32_t base_layer,
   uint32_t layer_count);
bool hk_g17p_storage_should_write_uncompressed(struct hk_cmd_buffer *cmd,
                                               struct hk_image *image,
                                               uint32_t base_mip,
                                               uint32_t mip_count,
                                               uint32_t base_layer,
                                               uint32_t layer_count);
bool hk_g17p_storage_cmd_has_pending_dirty(struct hk_cmd_buffer *cmd);
/* Whether a storage shader must take hk_g17p_storage_flush_dirty_compute(). */
bool hk_g17p_storage_cmd_needs_flush(const struct hk_g17p_storage_cmd_state *st);

void hk_g17p_storage_dev_forget_image(struct hk_device *dev,
                                      struct hk_image *image);
void hk_g17p_storage_dev_forget_buffer(struct hk_device *dev,
                                       struct hk_buffer *buffer);
void hk_g17p_storage_dev_forget_memory(struct hk_device *dev,
                                       struct hk_device_memory *mem);

void hk_g17p_storage_cmd_init(struct hk_g17p_storage_cmd_state *st);
void hk_g17p_storage_cmd_reset(struct hk_g17p_storage_cmd_state *st);
void hk_g17p_storage_cmd_fini(struct hk_g17p_storage_cmd_state *st);

static inline void
hk_g17p_storage_cmd_forget_cs(struct hk_g17p_storage_cmd_state *st,
                              const struct hk_cs *cs)
{
   if (!st || !cs)
      return;

   if (st->dormant_open_cs == cs)
      st->dormant_open_cs = NULL;

   if (st->dormant_intra_cb.size == 0)
      return;

   struct hk_g17p_storage_intra_cb_entry *items =
      (struct hk_g17p_storage_intra_cb_entry *)st->dormant_intra_cb.data;
   const size_t count = util_dynarray_num_elements(
      &st->dormant_intra_cb, struct hk_g17p_storage_intra_cb_entry);
   size_t out = 0;
   for (size_t i = 0; i < count; ++i) {
      if (items[i].after_cs != cs)
         items[out++] = items[i];
   }
   st->dormant_intra_cb.size =
      out * sizeof(struct hk_g17p_storage_intra_cb_entry);
}

void hk_g17p_storage_queue_mark_internal(struct hk_device *dev,
                                         struct hk_queue *queue);

/* Storage descriptors name an image in GENERAL, RENDERING_LOCAL_READ or
 * SHARED_PRESENT (VUID-VkWriteDescriptorSet-descriptorType-04152). */
static inline bool
hk_g17p_storage_layout_hides_storage(VkImageLayout layout)
{
   switch (layout) {
   case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
   case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
      return true;
   default:
      return false;
   }
}

void hk_g17p_storage_cmd_mark_dirty(struct hk_cmd_buffer *cmd,
                                    struct hk_image *image,
                                    uint32_t base_mip, uint32_t mip_count,
                                    uint32_t base_layer, uint32_t layer_count);
void hk_g17p_storage_cmd_mark_dirty_ex(struct hk_cmd_buffer *cmd,
                                       struct hk_image *image,
                                       uint32_t base_mip, uint32_t mip_count,
                                       uint32_t base_layer,
                                       uint32_t layer_count,
                                       bool layout_hidden);
void hk_g17p_storage_mark_render_dirty(struct hk_cmd_buffer *cmd,
                                       const struct hk_rendering_state *render,
                                       bool mid_pass_split);
void hk_g17p_storage_cmd_mark_clean(struct hk_cmd_buffer *cmd,
                                    struct hk_image *image,
                                    uint32_t base_mip, uint32_t mip_count,
                                    uint32_t base_layer, uint32_t layer_count);
bool hk_g17p_storage_cmd_is_clean(const struct hk_g17p_storage_cmd_state *st,
                                  const struct hk_image *image,
                                  uint32_t base_mip, uint32_t mip_count,
                                  uint32_t base_layer, uint32_t layer_count);
void hk_g17p_storage_cmd_evict_alias_va(struct hk_cmd_buffer *cmd,
                                        uint64_t va_lo, uint64_t va_hi,
                                        const struct hk_image *keep_image);
void hk_g17p_storage_cmd_note_alias_write_ex(struct hk_cmd_buffer *cmd,
                                             const struct hk_image *image,
                                             bool preserve_identical_dirty,
                                             bool preserve_identical_uncomp);
void hk_g17p_storage_cmd_note_alias_write(struct hk_cmd_buffer *cmd,
                                          const struct hk_image *image);
void hk_g17p_storage_cmd_note_barrier(struct hk_cmd_buffer *cmd,
                                      const VkDependencyInfo *info);
void hk_g17p_storage_cmd_note_deferred_undef_reset(
   struct hk_cmd_buffer *cmd, struct hk_image *image,
   const VkImageMemoryBarrier2 *bar, bool has_deferred_clear,
   bool from_prepare);
void hk_g17p_storage_cmd_note_initial_transition(struct hk_cmd_buffer *cmd,
                                                 struct hk_image *image,
                                                 uint32_t base_mip,
                                                 uint32_t base_layer,
                                                 uint32_t layer_count,
                                                 VkImageLayout new_layout);

enum hk_g17p_storage_barrier_op hk_g17p_storage_classify_barrier_ex(
   const struct hk_g17p_storage_cmd_state *st, const struct hk_image *image,
   const VkImageMemoryBarrier2 *bar, uint32_t queue_family_index,
   bool has_deferred_clear, bool *acquire_out, bool *skipped_guard_out,
   bool *skipped_reset_only_out);
void hk_g17p_storage_cmd_note_skipped_range(
   struct hk_cmd_buffer *cmd, struct hk_image *image,
   const VkImageSubresourceRange *range, bool reset_only);
/* Convenience/test wrappers over _classify_barrier_ex() / _note_skipped_range(). */
enum hk_g17p_storage_barrier_op hk_g17p_storage_classify_barrier(
   const struct hk_g17p_storage_cmd_state *st, const struct hk_image *image,
   const VkImageMemoryBarrier2 *bar, uint32_t queue_family_index,
   bool *acquire_out);
void hk_g17p_storage_cmd_note_skipped_undef(
   struct hk_cmd_buffer *cmd, struct hk_image *image,
   const VkImageSubresourceRange *range);
void hk_g17p_storage_cmd_note_skipped_barrier(
   struct hk_cmd_buffer *cmd, struct hk_image *image,
   const VkImageMemoryBarrier2 *bar, uint32_t queue_family_index);

bool hk_g17p_storage_image_may_alias_buffer(const struct hk_image *image);
bool hk_g17p_storage_dep_needs_buf_alias_flush(const struct hk_cmd_buffer *cmd,
                                               const VkDependencyInfo *info);

/* Emits into the general compute stream. The launches of a batch may overlap:
 * end it before other work that depends on them. */
bool hk_g17p_storage_emit_image_range(struct hk_cmd_buffer *cmd,
                                      struct hk_storage_batch *batch,
                                      struct hk_image *image,
                                      const VkImageSubresourceRange *range,
                                      bool reset_only);

void hk_g17p_storage_flush_buf_alias_dirty(struct hk_cmd_buffer *cmd,
                                           struct hk_storage_batch *batch,
                                           const VkDependencyInfo *info);

/* Flushes behind the launches of a batch in the general compute stream. */
void hk_g17p_storage_batch_end(struct hk_cmd_buffer *cmd,
                               struct hk_storage_batch *batch);

void hk_g17p_storage_flush_dirty_compute(struct hk_cmd_buffer *cmd);
void hk_g17p_storage_flush_dirty_gfx(struct hk_cmd_buffer *cmd);

void hk_g17p_storage_queue_init(struct hk_device *dev, struct hk_queue *queue,
                                bool kick);
void hk_g17p_storage_queue_finish(struct hk_device *dev,
                                  struct hk_queue *queue);

bool hk_g17p_storage_submit_has_external_signal(
   const struct vk_queue_submit *submit);
VkResult hk_g17p_storage_submit_prepare(struct hk_device *dev,
                                        struct hk_queue *queue,
                                        struct vk_queue_submit *submit,
                                        struct hk_g17p_storage_submit_ctx *ctx,
                                        struct vk_queue_submit **effective_out);
void hk_g17p_storage_submit_retire(struct hk_device *dev,
                                   struct hk_queue *queue,
                                   struct hk_g17p_storage_submit_ctx *ctx,
                                   VkResult submit_result,
                                   uint64_t final_timeline);

/* Pure device-state simulation steps for unit testing cross-CB, multi-queue,
 * single-queue timeline signals, and selective buffer-alias draining without
 * requiring a DRM device or kernel queue. */
void hk_g17p_storage_dev_apply_cmd_state_full(
   struct hk_device *dev, struct hk_g17p_storage_dev_state *dev_st,
   struct hk_queue *queue, uint64_t submit_id,
   const struct vk_queue_submit *submit,
   const struct hk_g17p_storage_cmd_state *cmd_st,
   struct util_dynarray *prep_out, struct util_dynarray *intra_cb_out);
void hk_g17p_storage_dev_observe_waits(
   struct hk_g17p_storage_dev_state *dev_st, struct hk_queue *queue,
   const struct vk_queue_submit *submit);
void hk_g17p_storage_dev_note_signals(
   struct hk_g17p_storage_dev_state *dev_st, struct hk_queue *queue,
   uint64_t submit_id, const struct vk_queue_submit *submit);
void hk_g17p_storage_stamp_submit_points(
   struct hk_g17p_storage_dev_state *dev_st, struct hk_queue *queue,
   uint64_t submit_id, uint64_t assigned_point);
void hk_g17p_storage_dev_apply_cmd_state_ex(
   struct hk_g17p_storage_dev_state *dev_st, struct hk_queue *queue,
   const struct hk_g17p_storage_cmd_state *cmd_st,
   struct util_dynarray *prep_out);
void hk_g17p_storage_dev_drain_queue_dirty_ex(
   struct hk_g17p_storage_dev_state *dev_st, struct hk_queue *queue,
   bool buf_alias_only, struct util_dynarray *post_prep_out);
void hk_g17p_storage_dev_drain_queue_dirty(
   struct hk_g17p_storage_dev_state *dev_st, struct hk_queue *queue,
   struct util_dynarray *post_prep_out);
void hk_g17p_storage_dev_apply_cmd_state(
   struct hk_g17p_storage_dev_state *dev_st,
   const struct hk_g17p_storage_cmd_state *cmd_st,
   struct util_dynarray *prep_out);

#endif /* HK_AGX3B_STORAGE_DECOMP_H */
