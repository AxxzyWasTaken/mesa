/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "util/format/u_formats.h"
#include "vulkan/vulkan_core.h"

/*
 * Colour images that a clear left at one value.
 *
 * A clear that no pass of its command buffer absorbs runs either as a compute
 * fill or as a clear-only render pass (hk_flush_deferred_clears()). When a
 * later pass (in the same or a later command buffer of the submission) loads
 * the whole image, every tile would otherwise read the value back from memory.
 * While nothing has written the image in between, the tiles can start from the
 * value instead. Only the background program differs: the clear still runs,
 * the pass waits for it as recorded, and memory holds the same at every point.
 *
 * Which command buffer comes before the pass is known at submission, but
 * programs are built while recording. So the image remembers the value of its
 * last such clear, and a pass that loads the image builds an alternate
 * background program that starts from that value. A submission uses the
 * alternate program if an earlier clear in the same command buffer or in a
 * command buffer ahead of the pass in the same submission left the image
 * filled with just that value; otherwise the pass loads.
 *
 * What the command buffers in between wrote is tracked together with
 * struct hk_zclear_state: address ranges, unknown writes, and application
 * shader dispatches invalidate or taint tracked colour layers directly.
 */
struct hk_bg_eot;
struct hk_cmd_buffer;
struct hk_cs;
struct hk_device_memory;
struct hk_image;
struct vk_command_buffer;

#define HK_CCLEAR_LAYERS 16
/* Attachments of one pass that can start from a value. */
#define HK_CCLEAR_ATTACHMENTS 8
/* Passes that build programs for one fill of an image. An image that is filled
 * once and then only rendered to doesn't cost programs forever. */
#define HK_CCLEAR_PASSES 16

struct hk_cclear_layer {
   uint64_t lo, hi;
   /* What a texel holds, as a clear value: loading the image gives this. */
   VkClearColorValue value;
   enum pipe_format format;
   uint32_t width, height;
   struct hk_device_memory *mem;
   /* Whether the image plane is losslessly compressed. */
   bool compressed;
   /* Filled earlier in the same command buffer (needs no prior-CB live entry). */
   bool local;
   /* A shader whose bindings are not known ran since the fill, or for a pass,
    * since its command buffer began. */
   bool exposed;
   /* The image was cleared in a non-aliased layout that hides it from storage
    * descriptors (hk_g17p_storage_layout_hides_storage()) and no barrier in
    * this command buffer has exposed it since. */
   bool layout_hidden;
   /* A compute shader ran in this command buffer while layout_hidden was true. */
   bool hidden_shader;
   /* Snapshot of dev->image_va_alias_gen when layout_hidden was established. */
   bool alias_gen_valid;
   uint64_t alias_gen;
};

/* On the first stream of a pass (hk_cs::cclear), owned by the command
 * buffer. */
struct hk_cclear_pass {
   struct hk_cclear_pass *next;
   /* The background program that the ones below replace. */
   uint64_t base_usc;
   uint8_t count;
   uint8_t rt[HK_CCLEAR_ATTACHMENTS];
   struct hk_cclear_layer layers[HK_CCLEAR_ATTACHMENTS];
   /* Program i starts attachment rt[i] from its value and loads the others.
    * With more than one attachment, program `count` starts them all. */
   struct hk_bg_eot *programs;
   /* The decision for the submission being built: NULL to load. */
   const struct hk_bg_eot *chosen;
   uint8_t chosen_rts;
   /* Why some attachment loads (frame anatomy). */
   const char *miss;
};

struct hk_cclear_state {
   /* Colour images that hold a known clear value at this point of recording. */
   uint8_t layer_count;
   struct hk_cclear_layer layers[HK_CCLEAR_LAYERS];

   /* For the pass being begun. */
   uint8_t pending_count;
   uint8_t pending_rt[HK_CCLEAR_ATTACHMENTS];
   struct hk_cclear_layer pending[HK_CCLEAR_ATTACHMENTS];

   struct hk_cclear_pass *passes;
   /* Seen in the submission being built. */
   bool resolved;
};

/* The texel that a clear leaves in an image of this format, as a clear value.
 * False if a background program might not put exactly that texel in the tile. */
bool hk_cclear_texel_value(enum pipe_format format,
                           const VkClearColorValue *clear,
                           VkClearColorValue *texel);

/* Invalidate tracked colour layers overlapping GPU VA range [lo, hi). */
void hk_cclear_write(struct hk_cmd_buffer *cmd, uint64_t lo, uint64_t hi);

/* Around the fills of deferred clears, and for each cleared image. */
void hk_cclear_fills_begin(struct hk_cmd_buffer *cmd);
void hk_cclear_note_clear_ex(struct hk_cmd_buffer *cmd, struct hk_image *image,
                             enum pipe_format format,
                             const VkClearColorValue *value, bool exposed,
                             bool layout_hidden, bool hidden_shader,
                             uint64_t alias_gen, bool alias_gen_valid);
void hk_cclear_note_clear(struct hk_cmd_buffer *cmd, struct hk_image *image,
                          enum pipe_format format,
                          const VkClearColorValue *value, bool exposed);
void hk_cclear_note_fill(struct hk_cmd_buffer *cmd, struct hk_image *image,
                         enum pipe_format format,
                         const VkClearColorValue *value);
void hk_cclear_fills_end(struct hk_cmd_buffer *cmd);
void hk_cclear_note_barrier(struct hk_cmd_buffer *cmd,
                            const VkDependencyInfo *info);
void hk_cclear_note_image_exposed(struct hk_cmd_buffer *cmd,
                                  const struct hk_image *image);

void hk_cclear_begin_rendering(struct hk_cmd_buffer *cmd,
                               const VkRenderingInfo *info);
struct hk_cclear_pass *hk_cclear_add_pass(struct hk_cmd_buffer *cmd,
                                          unsigned programs);
void hk_cclear_end_cmd(struct hk_cmd_buffer *cmd);
void hk_cclear_reset(struct hk_cmd_buffer *cmd);

void hk_cclear_resolve(struct vk_command_buffer *const *cmds, unsigned count,
                       bool bindings_ready);

/* The main background program of a render stream in the submission that
 * hk_cclear_resolve() last ran for. */
const struct hk_bg_eot *hk_cclear_background(const struct hk_cs *cs);
