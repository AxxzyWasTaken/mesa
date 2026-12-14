/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#ifndef HK_G17P_STORAGE_DECOMP_H
#define HK_G17P_STORAGE_DECOMP_H

#include <stdbool.h>
#include <stdint.h>

#include "asahi/layout/layout.h"
#include "asahi/lib/agx_chip.h"
#include "util/simple_mtx.h"
#include "util/u_dynarray.h"
#include "vk_queue.h"
#include "vulkan/vulkan_core.h"

struct hk_cmd_buffer;
struct hk_device;
struct hk_device_memory;
struct hk_image;
struct hk_queue;
struct hk_rendering_state;
struct vk_command_buffer;

struct hk_g17p_storage_dirty_entry {
   struct hk_image *image;
   struct hk_queue *producer_queue;
   uint64_t va_lo;
   uint64_t va_hi;
   uint16_t base_mip;
   uint16_t mip_count;
   uint16_t base_layer;
   uint16_t layer_count;
};

struct hk_g17p_storage_va_range {
   uint64_t va_lo;
   uint64_t va_hi;
   const struct hk_image *keep_image;
};

struct hk_g17p_storage_stats {
   uint64_t admitted;
   uint64_t decompresses;
   uint64_t resets;
   uint64_t skipped_srv;
   uint64_t submit_prepends;
   uint64_t alias_evicts;
   uint64_t submits;
};

struct hk_g17p_storage_inflight {
   uint64_t id;
   struct hk_image *image;
   struct hk_device_memory *mem;
   struct hk_queue *queue;
   uint64_t point;
   bool forgotten;
};

struct hk_g17p_storage_dev_state {
   simple_mtx_t lock;
   struct util_dynarray dirty;    /* struct hk_g17p_storage_dirty_entry */
   struct util_dynarray inflight; /* struct hk_g17p_storage_inflight */
   uint64_t next_inflight_id;
   uint32_t dirty_count;          /* atomic count of dirty entries */
   uint32_t inflight_count;       /* atomic count of inflight prep entries */
   uint32_t active_queue_count;   /* atomic count of active application queues */
   struct hk_g17p_storage_stats stats;
   bool stats_enabled;
   bool enabled;
   bool initialized;
};

struct hk_g17p_storage_cmd_state {
   struct util_dynarray dirty;                    /* hk_g17p_storage_dirty_entry */
   struct util_dynarray clean;                    /* hk_g17p_storage_dirty_entry */
   struct util_dynarray clean_before_storage;     /* hk_g17p_storage_dirty_entry */
   struct util_dynarray clean_after;              /* hk_g17p_storage_dirty_entry */
   struct util_dynarray evict_vas_before_storage; /* hk_g17p_storage_va_range */
   struct util_dynarray evict_vas_after;          /* hk_g17p_storage_va_range */
   bool uses_storage_shader;
   bool writes_buffer_mem;
};

struct hk_g17p_storage_prep_slot {
   VkCommandBuffer vk_cb;
   uint64_t done_point;
};

struct hk_g17p_storage_queue_state {
   VkCommandPool pool;
   struct util_dynarray slots; /* struct hk_g17p_storage_prep_slot */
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
   struct util_dynarray used_slots;     /* uint32_t indices into queue->slots */
   struct util_dynarray inflight_slots; /* struct hk_g17p_storage_inflight */
   struct util_dynarray prepped_dirty;  /* struct hk_g17p_storage_dirty_entry */
   bool active;
};

/* Parse HK_G17P_STORAGE_RT_COMPRESS env value (default true; 0/false/no/off
 * disables). Exposed separately for deterministic unit testing. */
bool hk_g17p_storage_rt_compress_parse_opt(const char *val);
bool hk_g17p_storage_rt_compress_enabled(void);
bool hk_g17p_storage_compress_stats_enabled(void);

void hk_g17p_storage_decomp_device_init(struct hk_device *dev,
                                        enum agx_chip chip);
void hk_g17p_storage_decomp_device_finish(struct hk_device *dev);
void hk_g17p_storage_stats_log(const struct hk_device *dev, const char *reason);

void hk_g17p_storage_dev_forget_image(struct hk_device *dev,
                                      struct hk_image *image);
void hk_g17p_storage_dev_forget_memory(struct hk_device *dev,
                                       struct hk_device_memory *mem);

void hk_g17p_storage_cmd_init(struct hk_g17p_storage_cmd_state *st);
void hk_g17p_storage_cmd_reset(struct hk_g17p_storage_cmd_state *st);
void hk_g17p_storage_cmd_fini(struct hk_g17p_storage_cmd_state *st);

void hk_g17p_storage_cmd_mark_dirty(struct hk_cmd_buffer *cmd,
                                    struct hk_image *image,
                                    uint32_t base_mip, uint32_t mip_count,
                                    uint32_t base_layer, uint32_t layer_count);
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
void hk_g17p_storage_cmd_note_barrier(struct hk_cmd_buffer *cmd,
                                      const VkDependencyInfo *info);

enum hk_g17p_storage_barrier_op hk_g17p_storage_classify_barrier(
   const struct hk_g17p_storage_cmd_state *st, const struct hk_image *image,
   const VkImageMemoryBarrier2 *bar, uint32_t queue_family_index,
   bool *acquire_out);

bool hk_g17p_storage_dep_needs_buf_alias_flush(const struct hk_cmd_buffer *cmd,
                                               const VkDependencyInfo *info);

bool hk_g17p_storage_emit_image_range(struct hk_cmd_buffer *cmd,
                                      struct hk_image *image,
                                      const VkImageSubresourceRange *range,
                                      bool reset_only, unsigned barrier);

void hk_g17p_storage_flush_buf_alias_dirty(struct hk_cmd_buffer *cmd,
                                           const VkDependencyInfo *info);
void hk_g17p_storage_flush_dirty_compute(struct hk_cmd_buffer *cmd);
void hk_g17p_storage_flush_dirty_gfx(struct hk_cmd_buffer *cmd);

void hk_g17p_storage_queue_init(struct hk_device *dev, struct hk_queue *queue,
                                bool kick);
void hk_g17p_storage_queue_finish(struct hk_device *dev,
                                  struct hk_queue *queue);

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

/* Pure device-state simulation steps for unit testing cross-CB and multi-queue
 * dirty tracking without requiring a DRM device or kernel queue. */
void hk_g17p_storage_dev_apply_cmd_state_ex(
   struct hk_g17p_storage_dev_state *dev_st, struct hk_queue *queue,
   const struct hk_g17p_storage_cmd_state *cmd_st,
   struct util_dynarray *prep_out);
void hk_g17p_storage_dev_drain_queue_dirty(
   struct hk_g17p_storage_dev_state *dev_st, struct hk_queue *queue,
   struct util_dynarray *post_prep_out);
void hk_g17p_storage_dev_apply_cmd_state(
   struct hk_g17p_storage_dev_state *dev_st,
   const struct hk_g17p_storage_cmd_state *cmd_st,
   struct util_dynarray *prep_out);

#endif /* HK_G17P_STORAGE_DECOMP_H */
