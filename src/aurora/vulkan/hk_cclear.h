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
 * Uncompressed colour images that a fill left at one value.
 *
 * A clear that no pass of its command buffer takes is a fill of the whole
 * image (hk_flush_deferred_clears()). When a pass of a later command buffer
 * loads the image, every tile reads the value back from memory. While nothing
 * has written the image in between, the tiles can start from the value
 * instead. Only the background program differs: the fill still runs, the pass
 * waits for it as recorded, and memory holds the same at every point.
 *
 * Which command buffer comes before the pass is known at submission, but
 * programs are built while recording. So the image remembers the value of its
 * last such fill, and a pass that loads the image builds a second background
 * program that starts from that value. A submission uses the second program if
 * a command buffer ahead of the pass in the same submission left the image
 * filled with just that value; otherwise the pass loads.
 *
 * What the command buffers in between wrote is what struct hk_zclear_state
 * noted for depth layers: address ranges, unknown writes and the dispatches of
 * application shaders. This only reads it. A fill counts only if it is the
 * last work of its command buffer, so nothing has to be tracked after it.
 */
struct hk_bg_eot;
struct hk_cmd_buffer;
struct hk_cs;
struct hk_device;
struct hk_device_memory;
struct hk_image;
struct vk_command_buffer;

#define HK_CCLEAR_LAYERS 8
/* Attachments of one pass that can start from a value. */
#define HK_CCLEAR_ATTACHMENTS 4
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
   /* A shader whose bindings are not known ran since the fill, or for a pass,
    * since its command buffer began. */
   bool exposed;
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
   /* The images filled by the last recorded work, and what tells that it still
    * is the last: no stream and no launch were added. */
   uint8_t layer_count;
   struct hk_cclear_layer layers[HK_CCLEAR_LAYERS];
   const struct hk_cs *tail, *open;
   uint32_t tail_cmds, open_cmds, seq;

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

/* Around the fills of deferred clears, and for each of them. */
void hk_cclear_fills_begin(struct hk_cmd_buffer *cmd);
void hk_cclear_note_fill(struct hk_cmd_buffer *cmd, struct hk_image *image,
                         enum pipe_format format,
                         const VkClearColorValue *value);
void hk_cclear_fills_end(struct hk_cmd_buffer *cmd);

void hk_cclear_begin_rendering(struct hk_cmd_buffer *cmd,
                               const VkRenderingInfo *info);
struct hk_cclear_pass *hk_cclear_add_pass(struct hk_cmd_buffer *cmd,
                                          unsigned programs);
void hk_cclear_end_cmd(struct hk_cmd_buffer *cmd);
void hk_cclear_reset(struct hk_cmd_buffer *cmd);

void hk_cclear_resolve(struct hk_device *dev,
                       struct vk_command_buffer *const *cmds, unsigned count);

/* The main background program of a render stream in the submission that
 * hk_cclear_resolve() last ran for. */
const struct hk_bg_eot *hk_cclear_background(const struct hk_cs *cs);
