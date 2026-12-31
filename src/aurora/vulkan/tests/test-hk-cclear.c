/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Colour images that a fill left at one value (hk_cclear.h): which fills and
 * passes are noted, and when a submission lets a pass start from the value.
 */

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "aurora/lib/agx_bo.h"
#include "util/format/u_format.h"
#include "hk_buffer.h"
#include "hk_cclear.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_image.h"
#include "hk_image_view.h"

/* Every check in this test is an assert(); keep them in NDEBUG builds. */
#undef NDEBUG
#include <assert.h>

#define WIDTH   3024
#define HEIGHT  1964
#define SIZE_B  (UINT64_C(3072) * 1984 * 4)
#define NUM_IMG 10
#define MAX_CBS 6

struct cb {
   struct hk_cmd_buffer cmd;
   struct hk_cs compute, render;
   struct hk_cclear_pass pass;
   struct hk_bg_eot programs[HK_CCLEAR_ATTACHMENTS + 1];
};

static struct hk_device dev;
static struct agx_va mem_va;
static struct agx_bo mem_bo;
static struct hk_device_memory mem;
static struct hk_image img[NUM_IMG];
static struct hk_image_view view[NUM_IMG];
static struct cb cb[MAX_CBS];

static const VkClearColorValue SEVEN = {.uint32 = {7, 0, 0, 1}};
static const VkClearColorValue NINE = {.uint32 = {9, 0, 0, 1}};

static void
begin_cb(unsigned i)
{
   memset(&cb[i], 0, sizeof(cb[i]));
   struct hk_cmd_buffer *cmd = &cb[i].cmd;
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &dev.vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd->control_streams);
   cmd->zclear.enabled = true;
}

static void
reset(void)
{
   memset(&dev, 0, sizeof(dev));
   dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev.dev.chip = AGX_CHIP_G17C;

   memset(&mem, 0, sizeof(mem));
   mem_va.addr = UINT64_C(0x100000000);
   mem_bo.va = &mem_va;
   mem_bo.size = NUM_IMG * SIZE_B;
   mem.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   mem.bo = &mem_bo;
   simple_mtx_init(&mem.shader_reach.lock, mtx_plain);

   memset(img, 0, sizeof(img));
   memset(view, 0, sizeof(view));
   for (unsigned i = 0; i < NUM_IMG; ++i) {
      img[i].vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img[i].vk.image_type = VK_IMAGE_TYPE_2D;
      img[i].vk.format = VK_FORMAT_R32_UINT;
      img[i].vk.extent = (VkExtent3D){WIDTH, HEIGHT, 1};
      img[i].vk.mip_levels = 1;
      img[i].vk.array_layers = 1;
      img[i].vk.samples = VK_SAMPLE_COUNT_1_BIT;
      img[i].vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
      img[i].plane_count = 1;
      img[i].planes[0].mem = &mem;
      img[i].planes[0].addr = mem_va.addr + i * SIZE_B;
      img[i].planes[0].bo_offset_B = i * SIZE_B;
      img[i].planes[0].layout = (struct ail_layout){
         .width_px = WIDTH,
         .height_px = HEIGHT,
         .depth_px = 1,
         .levels = 1,
         .sample_count_sa = 1,
         .format = PIPE_FORMAT_R32_UINT,
         .layer_stride_B = SIZE_B,
         .size_B = SIZE_B,
      };
      view[i].vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
      view[i].vk.image = &img[i].vk;
      view[i].vk.format = VK_FORMAT_R32_UINT;
      view[i].vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
      view[i].vk.level_count = 1;
      view[i].vk.layer_count = 1;
   }
   for (unsigned i = 0; i < MAX_CBS; ++i)
      begin_cb(i);
}

/* Compute work that writes [lo, hi). */
static void
compute(unsigned i, uint64_t lo, uint64_t hi)
{
   struct hk_cmd_buffer *cmd = &cb[i].cmd;
   if (!cmd->current_cs.cs) {
      cb[i].compute.type = HK_CS_CDM;
      cb[i].compute.cmd = cmd;
      list_addtail(&cb[i].compute.node, &cmd->control_streams);
      cmd->current_cs.cs = &cb[i].compute;
      cmd->sync.next_seq++;
   }
   cb[i].compute.stats.cmds++;
   hk_zclear_write(cmd, lo, hi);
}

static void
write_image(unsigned i, unsigned im)
{
   const uint64_t lo = img[im].planes[0].addr;
   compute(i, lo, lo + img[im].planes[0].layout.size_B);
}

static void
fill_as(unsigned i, unsigned im, enum pipe_format format,
        const VkClearColorValue *value)
{
   struct hk_cmd_buffer *cmd = &cb[i].cmd;
   hk_cclear_fills_begin(cmd);
   write_image(i, im);
   hk_cclear_note_fill(cmd, &img[im], format, value);
   hk_cclear_fills_end(cmd);
}

static void
fill(unsigned i, unsigned im, VkClearColorValue value)
{
   fill_as(i, im, PIPE_FORMAT_NONE, &value);
}

static VkRenderingAttachmentInfo
attachment(unsigned im)
{
   return (VkRenderingAttachmentInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&view[im]),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
}

static VkRenderingInfo
rendering(const VkRenderingAttachmentInfo *att, unsigned count)
{
   return (VkRenderingInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {WIDTH, HEIGHT},
      .layerCount = 1,
      .colorAttachmentCount = count,
      .pColorAttachments = att,
   };
}

/* The pass, with programs as hk_build_value_backgrounds() lays them out.
 * Returns how many attachments may start from a value. */
static unsigned
pass_with(unsigned i, const VkRenderingInfo *info)
{
   struct hk_cmd_buffer *cmd = &cb[i].cmd;
   struct hk_cs *cs = &cb[i].render;
   cmd->current_cs.cs = NULL;
   hk_cclear_begin_rendering(cmd, info);
   hk_zclear_begin_rendering(cmd, info);
   cmd->zclear.pass_depth--;

   cs->type = HK_CS_VDM;
   cs->cmd = cmd;
   cs->cr.bg.main.usc = 0x1000;
   list_addtail(&cs->node, &cmd->control_streams);
   cmd->sync.next_seq++;

   struct hk_cclear_state *c = &cmd->cclear;
   const unsigned count = c->pending_count;
   if (count) {
      struct hk_cclear_pass *pass = &cb[i].pass;
      *pass = (struct hk_cclear_pass){
         .next = c->passes,
         .base_usc = cs->cr.bg.main.usc,
         .count = count,
         .programs = cb[i].programs,
      };
      memcpy(pass->rt, c->pending_rt, sizeof(pass->rt));
      memcpy(pass->layers, c->pending, sizeof(pass->layers));
      c->passes = pass;
      cs->cclear = pass;
      c->pending_count = 0;
   }
   return count;
}

static unsigned
pass(unsigned i, unsigned im)
{
   const VkRenderingAttachmentInfo att = attachment(im);
   const VkRenderingInfo info = rendering(&att, 1);
   return pass_with(i, &info);
}

static void
submit_list(const unsigned *list, unsigned count)
{
   struct vk_command_buffer *cmds[MAX_CBS + 2];
   for (unsigned i = 0; i < count; ++i)
      cmds[i] = &cb[list[i]].cmd.vk;
   hk_cclear_resolve(cmds, count, true);
}

static void
submit(unsigned count)
{
   const unsigned list[MAX_CBS] = {0, 1, 2, 3, 4, 5};
   for (unsigned i = 0; i < count; ++i)
      hk_cclear_end_cmd(&cb[i].cmd);
   submit_list(list, count);
}

/* The colour attachments that the pass of a command buffer starts from their
 * value. */
static unsigned
starts(unsigned i)
{
   const struct hk_cs *cs = &cb[i].render;
   const struct hk_bg_eot *bg = hk_cclear_background(cs);
   if (bg == &cs->cr.bg.main)
      return 0;
   assert(bg == cs->cclear->chosen && cs->cclear->chosen_rts);
   return cs->cclear->chosen_rts;
}

/* A pass learns the value when it is recorded, from an earlier fill. Fill in
 * the first command buffer and render in the second. */
static void
record_pair(void)
{
   reset();
   fill(0, 0, SEVEN);
   assert(pass(1, 0) == 1);
}

static bool
texel(enum pipe_format format, VkClearColorValue in, VkClearColorValue *out)
{
   memset(out, 0xaa, sizeof(*out));
   return hk_cclear_texel_value(format, &in, out);
}

static void
test_texel_values(void)
{
   const VkClearColorValue uints = {
      .uint32 = {1, 0x80000001, 0xffffffff, 70000}};
   const VkClearColorValue ints = {.int32 = {-1, INT32_MIN, INT32_MAX, 5}};
   const VkClearColorValue floats = {.float32 = {1.0f, -0.0f, 0.1f, 1e6f}};
   VkClearColorValue t;

   /* Every bit of a 32-bit integer survives, and what the format lacks reads
    * as (0, 0, 0, 1). */
   assert(texel(PIPE_FORMAT_R32_UINT, uints, &t));
   assert(t.uint32[0] == 1 && !t.uint32[1] && !t.uint32[2] && t.uint32[3] == 1);
   assert(texel(PIPE_FORMAT_R32_UINT,
                (VkClearColorValue){.uint32 = {0xffffffff}}, &t));
   assert(t.uint32[0] == 0xffffffff);
   /* The bits of a float NaN are an ordinary integer. */
   assert(texel(PIPE_FORMAT_R32_UINT,
                (VkClearColorValue){.uint32 = {0x7fa00001}}, &t));
   assert(t.uint32[0] == 0x7fa00001);
   assert(texel(PIPE_FORMAT_R32_SINT, ints, &t));
   assert(t.int32[0] == -1 && t.int32[3] == 1);
   assert(texel(PIPE_FORMAT_R32G32B32A32_UINT, uints, &t));
   assert(!memcmp(&t, &uints, sizeof(t)));
   assert(texel(PIPE_FORMAT_R32G32B32A32_SINT, ints, &t));
   assert(!memcmp(&t, &ints, sizeof(t)));

   /* The value is what the texel holds, not what the application passed. */
   const struct {
      enum pipe_format format;
      VkClearColorValue in;
   } narrow[] = {
      {PIPE_FORMAT_R8_UINT, uints},
      {PIPE_FORMAT_R16_UINT, uints},
      {PIPE_FORMAT_R16G16_SINT, ints},
      {PIPE_FORMAT_R8G8B8A8_UINT, uints},
      {PIPE_FORMAT_R8G8B8A8_SINT, ints},
      {PIPE_FORMAT_R10G10B10A2_UINT, uints},
      {PIPE_FORMAT_R16_FLOAT, floats},
      {PIPE_FORMAT_R16G16B16A16_FLOAT, {.float32 = {0.1f, 1.0f, 0.0f, 2.5f}}},
      {PIPE_FORMAT_R11G11B10_FLOAT, {.float32 = {0.0f, 0.5f, 1.0f, 1.0f}}},
      {PIPE_FORMAT_R11G11B10_FLOAT,
       {.float32 = {2.0f, 0x1p-14f, 64512.0f, 1.0f}}},
      {PIPE_FORMAT_R32_FLOAT, floats},
      {PIPE_FORMAT_R32G32B32A32_FLOAT, floats},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(narrow); ++i) {
      uint32_t a[4] = {0}, b[4] = {0};
      assert(texel(narrow[i].format, narrow[i].in, &t));
      util_format_pack_rgba(narrow[i].format, a, &narrow[i].in, 1);
      util_format_pack_rgba(narrow[i].format, b, &t, 1);
      assert(!memcmp(a, b, sizeof(a)));
      VkClearColorValue again;
      assert(texel(narrow[i].format, t, &again));
      assert(!memcmp(&again, &t, sizeof(t)));
   }

   /* R11G11B10_FLOAT rejects negative, denormal, non-exact, overflow, NaN. */
   assert(!texel(PIPE_FORMAT_R11G11B10_FLOAT,
                 (VkClearColorValue){.float32 = {-1.0f, 0.0f, 0.0f, 1.0f}},
                 &t));
   assert(!texel(PIPE_FORMAT_R11G11B10_FLOAT,
                 (VkClearColorValue){.float32 = {1e-6f, 0.0f, 0.0f, 1.0f}},
                 &t));
   assert(!texel(PIPE_FORMAT_R11G11B10_FLOAT,
                 (VkClearColorValue){.float32 = {0.3f, 0.0f, 0.0f, 1.0f}}, &t));
   assert(!texel(PIPE_FORMAT_R11G11B10_FLOAT,
                 (VkClearColorValue){.float32 = {70000.0f, 0.0f, 0.0f, 1.0f}},
                 &t));
   assert(!texel(PIPE_FORMAT_R11G11B10_FLOAT,
                 (VkClearColorValue){.float32 = {NAN, 0.0f, 0.0f, 1.0f}}, &t));

   /* Normalized and sRGB formats accept exact 0.0 / 1.0 endpoints on active
    * channels and reject interior or out-of-range values. */
   const enum pipe_format norm_formats[] = {
      PIPE_FORMAT_R8G8B8A8_UNORM,    PIPE_FORMAT_R8G8B8A8_SRGB,
      PIPE_FORMAT_B8G8R8A8_UNORM,    PIPE_FORMAT_B8G8R8A8_SRGB,
      PIPE_FORMAT_R10G10B10A2_UNORM, PIPE_FORMAT_R16G16B16A16_UNORM,
      PIPE_FORMAT_R16_UNORM,         PIPE_FORMAT_R16G16_SNORM,
   };
   const VkClearColorValue norm_ok = {.float32 = {0.0f, 1.0f, 0.0f, 1.0f}};
   const VkClearColorValue norm_half = {.float32 = {0.5f, 0.0f, 0.0f, 1.0f}};
   const VkClearColorValue norm_neg = {.float32 = {-1.0f, 0.0f, 0.0f, 1.0f}};
   const VkClearColorValue norm_over = {.float32 = {2.0f, 0.0f, 0.0f, 1.0f}};
   const VkClearColorValue norm_nan = {.float32 = {NAN, 0.0f, 0.0f, 1.0f}};
   for (unsigned i = 0; i < ARRAY_SIZE(norm_formats); ++i) {
      assert(texel(norm_formats[i], norm_ok, &t));
      assert(t.float32[0] == 0.0f);
      assert(t.float32[3] == 1.0f);
      assert(!texel(norm_formats[i], norm_half, &t));
      assert(!texel(norm_formats[i], norm_neg, &t));
      assert(!texel(norm_formats[i], norm_over, &t));
      assert(!texel(norm_formats[i], norm_nan, &t));
   }

   /* Unsupported formats stay refused even for zero. */
   const enum pipe_format refused[] = {
      PIPE_FORMAT_R9G9B9E5_FLOAT,
      PIPE_FORMAT_R8G8B8A8_USCALED,
      PIPE_FORMAT_R64_UINT,
      PIPE_FORMAT_Z32_FLOAT,
      PIPE_FORMAT_S8_UINT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(refused); ++i)
      assert(!texel(refused[i], (VkClearColorValue){{0}}, &t));

   /* A value that is too large becomes the largest one, as in the fill. */
   assert(
      texel(PIPE_FORMAT_R16_FLOAT, (VkClearColorValue){.float32 = {1e9f}}, &t));
   assert(t.float32[0] == 65504.0f);
   /* The smallest values that are normal in each format are fine. */
   assert(texel(PIPE_FORMAT_R32_FLOAT,
                (VkClearColorValue){.float32 = {0x1p-126f}}, &t));
   assert(texel(PIPE_FORMAT_R16_FLOAT,
                (VkClearColorValue){.float32 = {0x1p-14f}}, &t));

   /* Nor may shaders keep these bits. */
   const float special[] = {NAN, INFINITY, -INFINITY, 1e-40f};
   for (unsigned i = 0; i < ARRAY_SIZE(special); ++i) {
      assert(!texel(PIPE_FORMAT_R32_FLOAT,
                    (VkClearColorValue){.float32 = {special[i]}}, &t));
   }
   assert(!texel(PIPE_FORMAT_R16_FLOAT, (VkClearColorValue){.float32 = {1e-7f}},
                 &t));
}

static void
test_next_command_buffer(void)
{
   record_pair();
   submit(2);
   assert(starts(1) == 1);
   assert(cb[1].pass.chosen == &cb[1].programs[0]);
   assert(cb[1].pass.layers[0].value.uint32[0] == 7);
   assert(!cb[1].pass.miss);

   /* Command buffers in between that write other memory don't matter. */
   reset();
   fill(0, 0, SEVEN);
   write_image(1, 1);
   pass(2, 2);
   assert(pass(3, 0) == 1);
   submit(4);
   assert(starts(3) == 1);

   /* Work ahead of the fill doesn't either, even if it wrote the image. */
   reset();
   write_image(0, 0);
   fill(0, 0, SEVEN);
   assert(pass(1, 0) == 1);
   submit(2);
   assert(starts(1) == 1);
}

static void
test_pass_must_cover_the_image(void)
{
   VkRenderingAttachmentInfo att;
   VkRenderingInfo info;
#define TRY(expected, ...)                                                     \
   do {                                                                        \
      reset();                                                                 \
      fill(0, 0, SEVEN);                                                       \
      att = attachment(0);                                                     \
      info = rendering(&att, 1);                                               \
      __VA_ARGS__;                                                             \
      assert(pass_with(1, &info) == (expected));                               \
      submit(2);                                                               \
      assert(starts(1) == (expected));                                         \
   } while (0)

   TRY(1, );
   TRY(0, info.renderArea.extent.width--);
   TRY(0, info.renderArea.extent.height /= 2);
   TRY(0, info.renderArea.offset.x = 1; info.renderArea.extent.width--);
   TRY(0, info.renderArea.offset.y = 32; info.renderArea.extent.height -= 32);
   TRY(0, info.layerCount = 2);
   TRY(0, info.viewMask = 1);
   TRY(0, info.flags = VK_RENDERING_RESUMING_BIT);
   TRY(1, info.flags = VK_RENDERING_SUSPENDING_BIT);
   TRY(1, info.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT);

   TRY(0, att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE);
   TRY(0, att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR);
   TRY(0, att.loadOp = VK_ATTACHMENT_LOAD_OP_NONE);
   TRY(1, att.storeOp = VK_ATTACHMENT_STORE_OP_NONE);
   TRY(1, att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE);
   TRY(0, att.resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
       att.resolveImageView = hk_image_view_to_handle(&view[1]));
   TRY(0, att.imageView = VK_NULL_HANDLE);
   TRY(0, att = attachment(1));

   /* The view has to show the same texels. */
   TRY(0, view[0].vk.format = VK_FORMAT_R32_SINT);
   TRY(0, view[0].vk.format = VK_FORMAT_R32_SFLOAT);
   TRY(0, view[0].vk.format = VK_FORMAT_R8G8B8A8_UINT);
   TRY(0, view[0].vk.base_mip_level = 1);
   TRY(0, view[0].vk.base_array_layer = 1);
   TRY(0, view[0].vk.layer_count = 2);
   TRY(1, view[0].vk.view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY);
   TRY(0, view[0].vk.view_type = VK_IMAGE_VIEW_TYPE_3D);
#undef TRY
}

static void
test_images_with_one_value(void)
{
#define TRY(...)                                                               \
   do {                                                                        \
      reset();                                                                 \
      __VA_ARGS__;                                                             \
      fill(0, 0, SEVEN);                                                       \
      assert(!cb[0].cmd.cclear.layer_count);                                   \
      assert(!pass(1, 0));                                                     \
      submit(2);                                                               \
      assert(!starts(1));                                                      \
   } while (0)

   TRY(img[0].planes[0].mem = NULL);
   TRY(img[0].planes[0].layout.sparse_residency = true);
   TRY(img[0].vk.create_flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT);
   TRY(img[0].vk.mip_levels = 2);
   TRY(img[0].vk.array_layers = 2);
   TRY(img[0].vk.samples = VK_SAMPLE_COUNT_4_BIT);
   TRY(img[0].vk.image_type = VK_IMAGE_TYPE_3D);
   TRY(img[0].vk.aspects = VK_IMAGE_ASPECT_DEPTH_BIT);
   TRY(img[0].planes[0].layout.format = PIPE_FORMAT_R8G8B8A8_UNORM);
   /* A command buffer that may be pending more than once at a time. */
   TRY(cb[0].cmd.zclear.enabled = false);
   TRY(cb[0].cmd.state.conditional.active = true);
#undef TRY

   /* Single-level single-layer compressed color images are tracked (including
    * their metadata range within size_B). */
   reset();
   img[0].planes[0].layout.compressed = true;
   fill(0, 0, SEVEN);
   assert(cb[0].cmd.cclear.layer_count == 1 &&
          cb[0].cmd.cclear.layers[0].compressed);
   assert(pass(1, 0) == 1);
   submit(2);
   assert(starts(1) == 1);

   /* An overlapping write in the compressed image's metadata tail drops it. */
   reset();
   img[0].planes[0].layout.compressed = true;
   fill(0, 0, SEVEN);
   compute(0, img[0].planes[0].addr + SIZE_B - 64,
           img[0].planes[0].addr + SIZE_B);
   assert(!cb[0].cmd.cclear.layer_count);
   assert(pass(1, 0) == 1);
   submit(2);
   assert(!starts(1));

   /* A clear through a view of another format leaves other texels. */
   reset();
   fill_as(0, 0, PIPE_FORMAT_R32_SINT, &SEVEN);
   assert(!cb[0].cmd.cclear.layer_count && !pass(1, 0));
   reset();
   fill_as(0, 0, PIPE_FORMAT_R32_UINT, &SEVEN);
   assert(cb[0].cmd.cclear.layer_count == 1 && pass(1, 0) == 1);
   /* A clear with a render, or of another aspect. */
   reset();
   fill_as(0, 0, PIPE_FORMAT_NONE, NULL);
   assert(!cb[0].cmd.cclear.layer_count && !pass(1, 0));
}

static void
test_later_clears(void)
{
   /* In one batch, in two, and in two command buffers: the last one counts. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      reset();
      fill(0, 0, SEVEN);
      if (mode == 0) {
         cb[0].cmd.cclear.layer_count = 0;
         struct hk_cmd_buffer *cmd = &cb[0].cmd;
         hk_cclear_fills_begin(cmd);
         write_image(0, 0);
         hk_cclear_note_fill(cmd, &img[0], PIPE_FORMAT_NONE, &SEVEN);
         write_image(0, 0);
         hk_cclear_note_fill(cmd, &img[0], PIPE_FORMAT_NONE, &NINE);
         hk_cclear_fills_end(cmd);
         assert(cmd->cclear.layer_count == 1);
      } else {
         fill(mode - 1, 0, NINE);
      }
      assert(pass(2, 0) == 1);
      submit(3);
      assert(starts(2) == 1);
      assert(cb[2].pass.layers[0].value.uint32[0] == 9);
   }

   /* The pass was recorded for another value than the submission has. */
   reset();
   fill(0, 0, SEVEN);
   assert(pass(2, 0) == 1);
   fill(1, 0, NINE);
   submit(3);
   assert(!starts(2) && !strcmp(cb[2].pass.miss, "other value"));

   /* A clear whose value can't be used hides the earlier one. */
   reset();
   fill(0, 0, SEVEN);
   fill_as(1, 0, PIPE_FORMAT_NONE, NULL);
   assert(pass(2, 0) == 1);
   submit(3);
   assert(!starts(2));
}

static void
test_other_writes(void)
{
   const uint64_t lo = img[0].planes[0].addr;

   /* A copy in between, in its own command buffer or ahead of the pass. */
   record_pair();
   begin_cb(2);
   write_image(2, 0);
   submit_list((unsigned[]){0, 2, 1}, 3);
   assert(!starts(1) && !strcmp(cb[1].pass.miss, "not filled"));
   reset();
   fill(0, 0, SEVEN);
   write_image(1, 0);
   assert(!pass(1, 0));

   /* One byte is enough; the bytes next to the image are not. */
   const struct {
      uint64_t lo, hi;
      bool ok;
   } ranges[] = {
      {lo, lo + 1, false},
      {lo + SIZE_B - 1, lo + SIZE_B, false},
      {lo - 16, lo, true},
      {lo + SIZE_B, lo + SIZE_B + 16, true},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(ranges); ++i) {
      record_pair();
      compute(2, ranges[i].lo, ranges[i].hi);
      submit_list((unsigned[]){0, 2, 1}, 3);
      assert(starts(1) == ranges[i].ok);
   }

   /* Writes whose destination nobody knows: secondaries, draws that store. */
   record_pair();
   hk_zclear_write_all(&cb[2].cmd, HK_ZCLEAR_STAT_ALL_SECONDARY);
   submit_list((unsigned[]){0, 2, 1}, 3);
   assert(!starts(1));
   reset();
   fill(0, 0, SEVEN);
   hk_zclear_write_all(&cb[1].cmd, HK_ZCLEAR_STAT_ALL_SHADER);
   assert(!pass(1, 0));

   /* An earlier pass that rendered to it, in another command buffer or in
    * the same one. */
   reset();
   fill(0, 0, SEVEN);
   assert(pass(1, 0) == 1);
   assert(pass(2, 0) == 1);
   submit(3);
   assert(starts(1) == 1 && !starts(2));
   const VkRenderingAttachmentInfo att = attachment(0);
   const VkRenderingInfo info = rendering(&att, 1);
   hk_cclear_begin_rendering(&cb[1].cmd, &info);
   assert(!cb[1].cmd.cclear.pending_count);
}

static void
test_shaders(void)
{
   for (unsigned where = 0; where < 2; ++where) {
      for (unsigned bound = 0; bound < 2; ++bound) {
         reset();
         /* Another image next to it is what a shader can reach. */
         hk_device_memory_note_binding(&mem, bound ? 0 : SIZE_B,
                                       bound ? SIZE_B : 2 * SIZE_B, false);
         fill(0, 0, SEVEN);
         /* Without a dispatch in between it doesn't matter what is bound. */
         assert(pass(1, 0) == 1);
         submit_list((unsigned[]){0, 1}, 2);
         assert(starts(1) == 1);

         begin_cb(1);
         hk_zclear_write_shader(&cb[where ? 1 : 2].cmd);
         assert(pass(1, 0) == 1);
         submit_list((unsigned[]){0, 2, 1}, 3);
         assert(starts(1) == !bound);
         assert(!bound == !cb[1].pass.miss);
         if (bound)
            assert(!strcmp(cb[1].pass.miss, "reachable"));
      }
   }

   /* A dispatch ahead of the fill, or after the pass, is ordered with it. */
   reset();
   hk_device_memory_note_binding(&mem, 0, SIZE_B, false);
   hk_zclear_write_shader(&cb[0].cmd);
   fill(0, 0, SEVEN);
   assert(pass(1, 0) == 1);
   hk_zclear_write_shader(&cb[1].cmd);
   submit(2);
   assert(starts(1) == 1);
}

static void
test_mid_cb_and_invalidation(void)
{
   /* Disjoint work after a fill in the same CB preserves the tracked clear. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      reset();
      fill(0, 0, SEVEN);
      if (mode == 0)
         compute(0, 0x1000, 0x2000);
      else
         pass(0, 1);
      assert(cb[0].cmd.cclear.layer_count == 1);
      assert(pass(1, 0) == 1);
      submit(2);
      assert(starts(1) == 1);
   }

   /* Overlapping writes, open graphics passes, or recording errors drop it. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      reset();
      fill(0, 0, SEVEN);
      struct hk_cmd_buffer *cmd = &cb[0].cmd;
      switch (mode) {
      case 0: /* overlapping write */
         write_image(0, 0);
         break;
      case 1: /* a pass is still open */
         cmd->current_cs.gfx = &cb[0].render;
         break;
      case 2: /* recording failed */
         cmd->vk.record_result = VK_ERROR_OUT_OF_HOST_MEMORY;
         break;
      }
      assert(pass(1, 0) == 1);
      submit(2);
      assert(!cmd->cclear.layer_count && !starts(1));
   }

   /* Unknown pre_gfx write while pass is open cancels cs->cclear. */
   reset();
   fill(0, 0, SEVEN);
   assert(pass(1, 0) == 1);
   cb[1].cmd.current_cs.gfx = &cb[1].render;
   hk_zclear_write_all(&cb[1].cmd, HK_ZCLEAR_STAT_ALL_PRE_GFX);
   assert(!cb[1].render.cclear);
   cb[1].cmd.current_cs.gfx = NULL;
   submit(2);
   assert(!starts(1));

   /* Shaders writing memory inside the render stream fall back to load. */
   record_pair();
   submit(2);
   assert(starts(1) == 1);
   cb[1].render.m5_shader_writes_memory = true;
   assert(!starts(1));
   cb[1].render.m5_shader_writes_memory = false;

   /* Same-CB local clear survives an earlier wrote_unknown and feeds a later
    * pass in the same command buffer. */
   reset();
   hk_zclear_write_all(&cb[0].cmd, HK_ZCLEAR_STAT_ALL_SHADER);
   fill(0, 0, SEVEN);
   assert(pass(0, 0) == 1);
   assert(cb[0].pass.layers[0].local);
   submit(1);
   assert(starts(0) == 1);

   /* Same-CB shader dispatch after the clear exposes local layers. */
   reset();
   hk_device_memory_note_binding(&mem, 0, SIZE_B, false);
   fill(0, 0, SEVEN);
   hk_zclear_write_shader(&cb[0].cmd);
   assert(pass(0, 0) == 1);
   assert(cb[0].pass.layers[0].local && cb[0].pass.layers[0].exposed);
   submit(1);
   assert(!starts(0) && !strcmp(cb[0].pass.miss, "reachable"));

   /* Multiple clears with disjoint work between them all survive. */
   reset();
   fill(0, 0, SEVEN);
   compute(0, 0x1000, 0x2000);
   fill(0, 1, SEVEN);
   assert(cb[0].cmd.cclear.layer_count == 2);
   VkRenderingAttachmentInfo att[2] = {attachment(0), attachment(1)};
   const VkRenderingInfo info = rendering(att, 2);
   assert(pass_with(1, &info) == 2);
   submit(2);
   assert(starts(1) == 3);
}

static void
test_several_attachments(void)
{
   /* Which of the attachments are filled in the submission, and which start
    * from their value then: all, or else one. */
   for (unsigned filled = 0; filled < 8; ++filled) {
      reset();
      VkRenderingAttachmentInfo att[4] = {
         attachment(3),
         attachment(0),
         attachment(1),
         attachment(2),
      };
      for (unsigned i = 0; i < 3; ++i)
         fill(0, i, SEVEN);
      const VkRenderingInfo info = rendering(att, 4);
      assert(pass_with(1, &info) == 3);
      for (unsigned i = 0; i < 3; ++i) {
         if (filled & BITFIELD_BIT(i))
            fill(2, i, SEVEN);
      }
      hk_cclear_end_cmd(&cb[2].cmd);
      submit_list((unsigned[]){2, 1}, 2);

      const struct hk_cclear_pass *p = &cb[1].pass;
      if (filled == 7) {
         assert(starts(1) == 0xe && p->chosen == &cb[1].programs[3]);
      } else if (filled) {
         const unsigned first = ffs(filled) - 1;
         assert(starts(1) == BITFIELD_BIT(first + 1));
         assert(p->chosen == &cb[1].programs[first] && p->miss);
      } else {
         assert(!starts(1) && p->miss);
      }
   }

   /* Full 8-MRT G-buffer: all 8 attachments start from their clear values. */
   reset();
   VkRenderingAttachmentInfo mrt8[HK_CCLEAR_ATTACHMENTS];
   for (unsigned i = 0; i < HK_CCLEAR_ATTACHMENTS; ++i) {
      fill(0, i, SEVEN);
      mrt8[i] = attachment(i);
   }
   const VkRenderingInfo info8 = rendering(mrt8, HK_CCLEAR_ATTACHMENTS);
   assert(pass_with(1, &info8) == HK_CCLEAR_ATTACHMENTS);
   submit(2);
   assert(starts(1) == BITFIELD_MASK(HK_CCLEAR_ATTACHMENTS));

   /* More candidates than there are programs for. */
   reset();
   VkRenderingAttachmentInfo att[NUM_IMG];
   for (unsigned i = 0; i < NUM_IMG; ++i) {
      fill(0, i, SEVEN);
      att[i] = attachment(i);
   }
   const VkRenderingInfo info = rendering(att, NUM_IMG);
   assert(pass_with(1, &info) == HK_CCLEAR_ATTACHMENTS);
   submit(2);
   assert(starts(1) == BITFIELD_MASK(HK_CCLEAR_ATTACHMENTS));
}

/* The choice is per attachment, both locally and across command buffers.
 * Binding a page after recording invalidates only the affected allocation.
 */
static void
test_sparse_backing(void)
{
   for (unsigned consumer = 0; consumer <= 1; ++consumer) {
      reset();
      struct agx_va va = {.addr = mem_va.addr + mem_bo.size};
      struct agx_bo bo = {.va = &va, .size = SIZE_B};
      struct hk_device_memory other = {.bo = &bo};
      other.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
      simple_mtx_init(&other.shader_reach.lock, mtx_plain);
      img[1].planes[0].mem = &other;
      img[1].planes[0].addr = va.addr;
      img[1].planes[0].bo_offset_B = 0;
      fill(0, 0, SEVEN);
      fill(0, 1, NINE);
      VkRenderingAttachmentInfo att[] = {attachment(0), attachment(1)};
      const VkRenderingInfo info = rendering(att, ARRAY_SIZE(att));
      assert(pass_with(consumer, &info) == 2);

      dev.sparse_used = 1;
      submit(consumer + 1);
      assert(starts(consumer) == 3);
      p_atomic_set(&mem.has_sparse_binding, true);
      submit(consumer + 1);
      assert(starts(consumer) == 2);
      p_atomic_set(&other.has_sparse_binding, true);
      submit(consumer + 1);
      assert(!starts(consumer));
      simple_mtx_destroy(&other.shader_reach.lock);
   }
}

static void
test_submissions(void)
{
   /* Every submission decides again. */
   record_pair();
   submit(2);
   assert(starts(1) == 1);
   submit_list((unsigned[]){1}, 1);
   assert(!starts(1));
   submit_list((unsigned[]){0, 1}, 2);
   assert(starts(1) == 1);
   submit_list((unsigned[]){1, 0}, 2);
   assert(!starts(1));

   /* A command buffer that is there twice has one decision for both. */
   submit_list((unsigned[]){0, 1, 1}, 3);
   assert(!starts(1));
   submit_list((unsigned[]){0, 1, 0, 1}, 4);
   assert(!starts(1));

   /* The host may take part between two command buffers. */
   for (unsigned i = 0; i < 3; ++i) {
      record_pair();
      cb[i].cmd.state.uses_events = true;
      submit_list((unsigned[]){0, 2, 1}, 3);
      assert(!starts(1));
   }

   /* So may a command buffer whose writes are not noted. */
   record_pair();
   cb[2].cmd.zclear.enabled = false;
   submit_list((unsigned[]){0, 2, 1}, 3);
   assert(!starts(1));

   /* An unrelated sparse resource does not alias this allocation. Replay
    * with a pending wait, then after a sparse bind of the same allocation.
    */
   record_pair();
   dev.sparse_used = 1;
   submit(2);
   assert(starts(1) == 1);
   struct vk_command_buffer *cmds[] = {&cb[0].cmd.vk, &cb[1].cmd.vk};
   hk_cclear_resolve(cmds, 2, false);
   assert(!starts(1));
   submit(2);
   assert(starts(1) == 1);
   p_atomic_set(&mem.has_sparse_binding, true);
   submit(2);
   assert(!starts(1) && !strcmp(cb[1].pass.miss, "reachable"));

   /* Memory that something else can write, or at another address. */
   record_pair();
   hk_device_memory_note_binding(&mem, 4 * SIZE_B, 5 * SIZE_B, true);
   submit(2);
   assert(!starts(1) && !strcmp(cb[1].pass.miss, "reachable"));
   record_pair();
   mem.bo = &(struct agx_bo){.va = &mem_va,
                             .size = mem_bo.size,
                             .flags = AGX_BO_SHARED};
   submit(2);
   assert(!starts(1) && !strcmp(cb[1].pass.miss, "reachable"));

   /* The background program was replaced after the pass began. */
   record_pair();
   cb[1].render.cr.bg.main.usc++;
   submit(2);
   assert(cb[1].pass.chosen && !starts(1));

   /* A stream that no such pass begins with. */
   record_pair();
   cb[1].render.cclear = NULL;
   submit(2);
   assert(!starts(1));
}

/* An image that is no longer filled stops costing programs. */
static void
test_program_budget(void)
{
   reset();
   fill(0, 0, SEVEN);
   for (unsigned i = 0; i < HK_CCLEAR_PASSES; ++i) {
      begin_cb(1);
      assert(pass(1, 0) == 1);
   }
   begin_cb(1);
   assert(!pass(1, 0));
   begin_cb(0);
   fill(0, 0, NINE);
   begin_cb(1);
   assert(pass(1, 0) == 1);
   submit(2);
   assert(starts(1) == 1);
}

/* Driver-owned AGX_PREGFX dispatches wrapped in hk_zclear_internal_begin/end
 * must not wipe cs->cclear on the active render stream, whereas unwrapped
 * pre_gfx work still clears it conservatively. */
static void
test_pre_gfx_internal_scope(void)
{
   struct hk_cs pre_gfx;

   reset();
   fill(0, 0, SEVEN);
   assert(pass(0, 0) == 1);
   memset(&pre_gfx, 0, sizeof(pre_gfx));
   pre_gfx.type = HK_CS_CDM;
   pre_gfx.cmd = &cb[0].cmd;
   cb[0].cmd.current_cs.gfx = &cb[0].render;
   cb[0].cmd.current_cs.pre_gfx = &pre_gfx;

   hk_zclear_internal_begin(&cb[0].cmd);
   assert(hk_cmd_buffer_get_cs_general(&cb[0].cmd,
                                       &cb[0].cmd.current_cs.pre_gfx, true) ==
          &pre_gfx);
   hk_zclear_internal_end(&cb[0].cmd);
   assert(cb[0].render.cclear != NULL);
   submit(1);
   assert(starts(0) == 1);

   reset();
   fill(0, 0, SEVEN);
   assert(pass(0, 0) == 1);
   memset(&pre_gfx, 0, sizeof(pre_gfx));
   pre_gfx.type = HK_CS_CDM;
   pre_gfx.cmd = &cb[0].cmd;
   cb[0].cmd.current_cs.gfx = &cb[0].render;
   cb[0].cmd.current_cs.pre_gfx = &pre_gfx;

   assert(hk_cmd_buffer_get_cs_general(&cb[0].cmd,
                                       &cb[0].cmd.current_cs.pre_gfx, true) ==
          &pre_gfx);
   assert(cb[0].render.cclear == NULL);
   submit(1);
   assert(!starts(0));
}

/* Intra-CB layout_hidden tracking for non-aliased storage-capable colour
 * attachments (e.g. RGBA16F in COLOR_ATTACHMENT_OPTIMAL across unrelated
 * compute dispatches), plus barrier / VA-alias / cross-CB fail-closed checks. */
static void
setup_hidden_storage_clear(unsigned cbi, unsigned im, bool layout_hidden)
{
   reset();
   dev.image_va_alias_gen = 7;
   /* Image memory is shader-reachable (storage-image binding registered). */
   hk_device_memory_note_binding(&mem, 0, SIZE_B, false);
   img[im].va_bind_tracked = true;
   img[im].has_va_alias = 0;

   struct hk_cmd_buffer *cmd = &cb[cbi].cmd;
   hk_cclear_fills_begin(cmd);
   write_image(cbi, im);
   hk_cclear_note_clear_ex(cmd, &img[im], PIPE_FORMAT_NONE, &SEVEN, false,
                           layout_hidden, false, 0, false);
   hk_cclear_fills_end(cmd);
}

static void
test_layout_hidden_storage_image(void)
{
   /* (a) Cleared while layout_hidden=true; unrelated compute shader runs
    * before pass in same CB -> starts from clear value! */
   setup_hidden_storage_clear(0, 0, true);
   hk_zclear_write_shader(&cb[0].cmd);
   assert(pass(0, 0) == 1);
   submit(1);
   assert(starts(0) == 1 && !cb[0].pass.miss);

   /* (b) Barrier transitions image to GENERAL before compute shader ->
    * exposed, must load ("reachable"). */
   setup_hidden_storage_clear(0, 0, true);
   {
      const VkImageMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img[0]),
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar,
      };
      hk_cclear_note_barrier(&cb[0].cmd, &dep);
   }
   hk_zclear_write_shader(&cb[0].cmd);
   assert(pass(0, 0) == 1);
   submit(1);
   assert(!starts(0) && cb[0].pass.miss &&
          !strcmp(cb[0].pass.miss, "reachable"));

   /* (c) Barrier transitions image to SHADER_READ_ONLY_OPTIMAL (still hides
    * storage descriptors) before compute shader -> still starts from clear! */
   setup_hidden_storage_clear(0, 0, true);
   {
      const VkImageMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img[0]),
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar,
      };
      hk_cclear_note_barrier(&cb[0].cmd, &dep);
   }
   hk_zclear_write_shader(&cb[0].cmd);
   assert(pass(0, 0) == 1);
   submit(1);
   assert(starts(0) == 1 && !cb[0].pass.miss);

   /* (d1) Barrier with oldLayout=UNDEFINED exposes layout_hidden. */
   setup_hidden_storage_clear(0, 0, true);
   {
      const VkImageMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img[0]),
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar,
      };
      hk_cclear_note_barrier(&cb[0].cmd, &dep);
   }
   hk_zclear_write_shader(&cb[0].cmd);
   assert(pass(0, 0) == 1);
   submit(1);
   assert(!starts(0) && cb[0].pass.miss &&
          !strcmp(cb[0].pass.miss, "reachable"));

   /* (d2) QFOT barrier exposes layout_hidden. */
   setup_hidden_storage_clear(0, 0, true);
   {
      const VkImageMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .srcQueueFamilyIndex = 0,
         .dstQueueFamilyIndex = 1,
         .image = hk_image_to_handle(&img[0]),
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar,
      };
      hk_cclear_note_barrier(&cb[0].cmd, &dep);
   }
   hk_zclear_write_shader(&cb[0].cmd);
   assert(pass(0, 0) == 1);
   submit(1);
   assert(!starts(0) && cb[0].pass.miss &&
          !strcmp(cb[0].pass.miss, "reachable"));

   /* (d3) Overlapping VkBufferMemoryBarrier2 exposes layout_hidden. */
   setup_hidden_storage_clear(0, 0, true);
   {
      struct hk_buffer buf = {
         .vk = {
            .base.type = VK_OBJECT_TYPE_BUFFER,
            .device_address = img[0].planes[0].addr,
            .size = SIZE_B,
         },
      };
      const VkBufferMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .buffer = hk_buffer_to_handle(&buf),
         .offset = 0,
         .size = VK_WHOLE_SIZE,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &bar,
      };
      hk_cclear_note_barrier(&cb[0].cmd, &dep);
   }
   hk_zclear_write_shader(&cb[0].cmd);
   assert(pass(0, 0) == 1);
   submit(1);
   assert(!starts(0) && cb[0].pass.miss &&
          !strcmp(cb[0].pass.miss, "reachable"));

   /* (e) A later VA alias bind bumps dev.image_va_alias_gen before submit ->
    * submit-time validation rejects hidden_shader and loads. */
   setup_hidden_storage_clear(0, 0, true);
   hk_zclear_write_shader(&cb[0].cmd);
   assert(pass(0, 0) == 1);
   p_atomic_inc(&dev.image_va_alias_gen);
   submit(1);
   assert(!starts(0) && cb[0].pass.miss &&
          !strcmp(cb[0].pass.miss, "reachable"));

   /* (f1) Image already VA-aliased at clear time -> layout_hidden rejected. */
   reset();
   dev.image_va_alias_gen = 7;
   hk_device_memory_note_binding(&mem, 0, SIZE_B, false);
   img[0].va_bind_tracked = true;
   img[0].has_va_alias = 1;
   hk_cclear_fills_begin(&cb[0].cmd);
   write_image(0, 0);
   hk_cclear_note_clear_ex(&cb[0].cmd, &img[0], PIPE_FORMAT_NONE, &SEVEN,
                           false, true, false, 0, false);
   hk_cclear_fills_end(&cb[0].cmd);
   hk_zclear_write_shader(&cb[0].cmd);
   assert(pass(0, 0) == 1);
   submit(1);
   assert(!starts(0) && cb[0].pass.miss &&
          !strcmp(cb[0].pass.miss, "reachable"));

   /* (f2) Image not VA-bind-tracked -> layout_hidden rejected. */
   reset();
   dev.image_va_alias_gen = 7;
   hk_device_memory_note_binding(&mem, 0, SIZE_B, false);
   img[0].va_bind_tracked = false;
   img[0].has_va_alias = 0;
   hk_cclear_fills_begin(&cb[0].cmd);
   write_image(0, 0);
   hk_cclear_note_clear_ex(&cb[0].cmd, &img[0], PIPE_FORMAT_NONE, &SEVEN,
                           false, true, false, 0, false);
   hk_cclear_fills_end(&cb[0].cmd);
   hk_zclear_write_shader(&cb[0].cmd);
   assert(pass(0, 0) == 1);
   submit(1);
   assert(!starts(0) && cb[0].pass.miss &&
          !strcmp(cb[0].pass.miss, "reachable"));

   /* (g) Cleared with layout_hidden=false (e.g. GENERAL) + compute shader ->
    * exposed, must load. */
   setup_hidden_storage_clear(0, 0, false);
   hk_zclear_write_shader(&cb[0].cmd);
   assert(pass(0, 0) == 1);
   submit(1);
   assert(!starts(0) && cb[0].pass.miss &&
          !strcmp(cb[0].pass.miss, "reachable"));

   /* (h) Cross-CB: CB0 clears with layout_hidden=true, CB1 runs compute
    * shader with NO exposing barrier before pass (in COLOR_ATTACHMENT_OPTIMAL)
    * -> cross-CB layout_hidden succeeds, sets chosen_hidden=true, and bypasses
    * m5_shader_writes_memory unless cclear_hidden_blocked is set. */
   setup_hidden_storage_clear(0, 0, true);
   hk_zclear_write_shader(&cb[1].cmd);
   assert(pass(1, 0) == 1);
   submit(2);
   assert(starts(1) == 1 && !cb[1].pass.miss && cb[1].pass.chosen_hidden);
   cb[1].render.m5_shader_writes_memory = true;
   assert(hk_cclear_background(&cb[1].render) == cb[1].pass.chosen);
   cb[1].render.cclear_hidden_blocked = true;
   assert(hk_cclear_background(&cb[1].render) == &cb[1].render.cr.bg.main);
   cb[1].render.cclear_hidden_blocked = false;
   cb[1].render.m5_shader_writes_memory = false;

   /* (h1) Cross-CB: exposing barrier in CB1 (COLOR_ATTACHMENT -> GENERAL)
    * before compute shader -> rejected, must load. */
   setup_hidden_storage_clear(0, 0, true);
   {
      VkImageMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = hk_image_to_handle(&img[0]),
         .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .levelCount = 1,
            .layerCount = 1,
         },
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar,
      };
      hk_cclear_note_barrier(&cb[1].cmd, &dep);
   }
   hk_zclear_write_shader(&cb[1].cmd);
   assert(pass(1, 0) == 1);
   submit(2);
   assert(!starts(1) && cb[1].pass.miss &&
          !strcmp(cb[1].pass.miss, "reachable"));

   /* (h2) Cross-CB: pass uses GENERAL layout in CB1 after compute shader ->
    * attachment layout does not hide storage, must load. */
   setup_hidden_storage_clear(0, 0, true);
   hk_zclear_write_shader(&cb[1].cmd);
   {
      VkRenderingAttachmentInfo att = attachment(0);
      att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
      VkRenderingInfo ri = rendering(&att, 1);
      hk_cclear_begin_rendering(&cb[1].cmd, &ri);
      assert(cb[1].cmd.cclear.pending_count == 1);
      cb[1].pass = (struct hk_cclear_pass){
         .base_usc = 0x1000,
         .count = 1,
         .rt = {0},
         .layers = {cb[1].cmd.cclear.pending[0]},
         .programs = cb[1].programs,
      };
      cb[1].programs[0].usc = 0x2000;
      cb[1].cmd.cclear.passes = &cb[1].pass;
      cb[1].cmd.cclear.pending_count = 0;
      cb[1].render.type = HK_CS_VDM;
      cb[1].render.cmd = &cb[1].cmd;
      cb[1].render.cr.bg.main.usc = 0x1000;
      cb[1].render.cclear = &cb[1].pass;
      list_addtail(&cb[1].render.node, &cb[1].cmd.control_streams);
   }
   submit(2);
   assert(!starts(1) && cb[1].pass.miss &&
          !strcmp(cb[1].pass.miss, "reachable"));

   /* (h3) Cross-CB: image_va_alias_gen bump invalidates cross-CB hidden. */
   setup_hidden_storage_clear(0, 0, true);
   hk_zclear_write_shader(&cb[1].cmd);
   assert(pass(1, 0) == 1);
   p_atomic_inc(&dev.image_va_alias_gen);
   submit(2);
   assert(!starts(1) && cb[1].pass.miss &&
          !strcmp(cb[1].pass.miss, "reachable"));

   /* (h4) Cross-CB 3-CB chain: intermediate CB1 exposes image -> CB2 rejects. */
   setup_hidden_storage_clear(0, 0, true);
   {
      VkImageMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = hk_image_to_handle(&img[0]),
         .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .levelCount = 1,
            .layerCount = 1,
         },
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar,
      };
      hk_cclear_note_barrier(&cb[1].cmd, &dep);
   }
   hk_zclear_write_shader(&cb[2].cmd);
   assert(pass(2, 0) == 1);
   submit(3);
   assert(!starts(2) && cb[2].pass.miss &&
          !strcmp(cb[2].pass.miss, "reachable"));

   /* (h5) Cross-CB 3-CB chain: intermediate CB1 has storage buffer barrier
    * (exposes all) -> CB2 rejects. */
   setup_hidden_storage_clear(0, 0, true);
   {
      VkBufferMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &bar,
      };
      hk_cclear_note_barrier(&cb[1].cmd, &dep);
   }
   hk_zclear_write_shader(&cb[2].cmd);
   assert(pass(2, 0) == 1);
   submit(3);
   assert(!starts(2) && cb[2].pass.miss &&
          !strcmp(cb[2].pass.miss, "reachable"));

   /* (h6) Without layout_hidden (cleared in GENERAL, no shader), chosen_hidden
    * is false so m5_shader_writes_memory forces fallback to bg.main. */
   setup_hidden_storage_clear(0, 0, false);
   assert(pass(0, 0) == 1);
   submit(1);
   assert(starts(0) == 1 && !cb[0].pass.chosen_hidden);
   cb[0].render.m5_shader_writes_memory = true;
   assert(hk_cclear_background(&cb[0].render) == &cb[0].render.cr.bg.main);
   cb[0].render.m5_shader_writes_memory = false;

   /* (i) Cross-CB: CB0 clears with layout_hidden=true and runs compute shader
    * in CB0, CB1 renders with NO CB1 shader -> starts while alias_gen matches,
    * and rejects after dev.image_va_alias_gen++! */
   setup_hidden_storage_clear(0, 0, true);
   hk_zclear_write_shader(&cb[0].cmd);
   assert(pass(1, 0) == 1);
   submit(2);
   assert(starts(1) == 1 && !cb[1].pass.miss);
   p_atomic_inc(&dev.image_va_alias_gen);
   submit(2);
   assert(!starts(1) && cb[1].pass.miss &&
          !strcmp(cb[1].pass.miss, "reachable"));

   /* (j) hk_cclear_note_image_exposed clears layout_hidden before compute. */
   setup_hidden_storage_clear(0, 0, true);
   hk_cclear_note_image_exposed(&cb[0].cmd, &img[0]);
   hk_zclear_write_shader(&cb[0].cmd);
   assert(pass(0, 0) == 1);
   submit(1);
   assert(!starts(0) && cb[0].pass.miss &&
          !strcmp(cb[0].pass.miss, "reachable"));

   /* (k) Barriers on sparse images, non-attachment images, sparse buffers, and
    * >64 va_bind_checked disjoint buffers (including capture-replay buf->va)
    * must NOT expose layout_hidden or cause cstart_miss="reachable"; an actual
    * overlapping hk_sync_note_buffer_va_bind() still invalidates via
    * dev.image_va_alias_gen. */
   setup_hidden_storage_clear(0, 0, true);
   simple_mtx_init(&dev.image_va_binds_lock, mtx_plain);
   rb_tree_init(&mem.image_va_binds);
   rb_tree_init(&mem.buffer_va_binds);
   img[0].vk.usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
   hk_sync_note_image_bind(&dev, &img[0], &mem);
   /* Re-establish clear after bind so alias_gen matches. */
   hk_cclear_fills_begin(&cb[0].cmd);
   write_image(0, 0);
   hk_cclear_note_clear_ex(&cb[0].cmd, &img[0], PIPE_FORMAT_NONE, &SEVEN, false,
                           true, false, 0, false);
   hk_cclear_fills_end(&cb[0].cmd);

   img[1].vk.usage =
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   hk_sync_note_image_bind(&dev, &img[1], &mem);

   struct hk_image sp_img = img[2];
   sp_img.vk.create_flags =
      VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT;
   sp_img.planes[0].addr = 0;

   struct hk_buffer disjoint_buf = {
      .vk = {
         .base.type = VK_OBJECT_TYPE_BUFFER,
         .device_address = mem_va.addr + 3 * SIZE_B,
         .size = SIZE_B,
      },
   };
   hk_sync_note_buffer_va_bind(&dev, &disjoint_buf, &mem, 3 * SIZE_B);
   assert(disjoint_buf.va_bind_checked);

   struct hk_buffer sp_buf = {
      .vk = {
         .base.type = VK_OBJECT_TYPE_BUFFER,
         .create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT,
         .size = SIZE_B,
      },
   };

   {
      const VkImageMemoryBarrier2 ibars[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .image = hk_image_to_handle(&sp_img),
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .image = hk_image_to_handle(&img[1]),
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         },
      };
      const VkBufferMemoryBarrier2 bbars[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .buffer = hk_buffer_to_handle(&sp_buf),
            .offset = 0,
            .size = VK_WHOLE_SIZE,
         },
         {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .buffer = hk_buffer_to_handle(&disjoint_buf),
            .offset = 0,
            .size = VK_WHOLE_SIZE,
         },
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 2,
         .pImageMemoryBarriers = ibars,
         .bufferMemoryBarrierCount = 2,
         .pBufferMemoryBarriers = bbars,
      };
      for (unsigned k = 0; k < 80; ++k)
         hk_cclear_note_barrier(&cb[1].cmd, &dep);
      hk_cclear_note_image_exposed(&cb[1].cmd, &sp_img);
      hk_cclear_note_image_exposed(&cb[1].cmd, &img[1]);
      assert(!cb[1].cmd.cclear.expose_all);
      assert(cb[1].cmd.cclear.expose_range_count == 0);
   }
   hk_zclear_write_shader(&cb[1].cmd);
   assert(pass(1, 0) == 1);
   submit(2);
   assert(starts(1) == 1 && !cb[1].pass.miss && cb[1].pass.chosen_hidden);

   /* Binding an overlapping buffer on mem must bump image_va_alias_gen and
    * reject layout_hidden ("reachable") at submit! */
   struct hk_buffer alias_buf = {
      .vk = {
         .base.type = VK_OBJECT_TYPE_BUFFER,
         .device_address = img[0].planes[0].addr,
         .size = SIZE_B,
      },
   };
   hk_sync_note_buffer_va_bind(&dev, &alias_buf, &mem, 0);
   assert(img[0].has_va_alias == 1);
   submit(2);
   assert(!starts(1) && cb[1].pass.miss &&
          !strcmp(cb[1].pass.miss, "reachable"));
}

static void
test_multilayer_and_mip0_cclear(void)
{
   for (unsigned comp = 0; comp < 2; ++comp) {
      reset();
      const uint64_t layer_stride = UINT64_C(0x100000);
      const uint64_t mip1_off = UINT64_C(0xc0000);
      const uint64_t meta_off = comp ? UINT64_C(0x600000) : 0;
      const uint64_t meta_stride = comp ? UINT64_C(0x10000) : 0;
      const uint64_t meta_mip1 = comp ? UINT64_C(0xc000) : 0;

      img[0].vk.mip_levels = 2;
      img[0].vk.array_layers = 6;
      img[0].planes[0].layout = (struct ail_layout){
         .width_px = 512,
         .height_px = 512,
         .depth_px = 6,
         .levels = 2,
         .sample_count_sa = 1,
         .format = PIPE_FORMAT_R32_UINT,
         .tiling = AIL_TILING_TWIDDLED,
         .compressed = comp != 0,
         .layer_stride_B = layer_stride,
         .metadata_offset_B = meta_off,
         .compression_layer_stride_B = meta_stride,
         .level_offsets_B = {0, mip1_off, layer_stride},
         .level_offsets_compressed_B = {0, meta_mip1, meta_stride},
         .size_B = comp ? meta_off + 6 * meta_stride : 6 * layer_stride,
      };
      img[0].vk.extent = (VkExtent3D){512, 512, 1};

      struct hk_image_view face_views[3];
      struct hk_image_view mip1_view;
      for (unsigned f = 0; f < 3; ++f) {
         face_views[f] = view[0];
         face_views[f].vk.base_mip_level = 0;
         face_views[f].vk.level_count = 1;
         face_views[f].vk.base_array_layer = f;
         face_views[f].vk.layer_count = 1;
      }
      mip1_view = face_views[0];
      mip1_view.vk.base_mip_level = 1;

      /* Clear face 0 and face 1 to SEVEN in CB0. */
      hk_cclear_fills_begin(&cb[0].cmd);
      hk_cclear_note_clear_layer_ex(&cb[0].cmd, &img[0], 0, PIPE_FORMAT_NONE,
                                    &SEVEN, false, false, false, 0, false);
      hk_cclear_note_clear_layer_ex(&cb[0].cmd, &img[0], 1, PIPE_FORMAT_NONE,
                                    &SEVEN, false, false, false, 0, false);
      hk_cclear_fills_end(&cb[0].cmd);

      /* Writing face 1 in CB1 must NOT invalidate face 0, and CB2 loads face 0
       * while CB3 loads mip 1 (rejected). */
      const uint64_t f1_lo = img[0].planes[0].addr + layer_stride;
      compute(1, f1_lo, f1_lo + mip1_off);

      /* Pass on face 0 in CB2 -> starts from SEVEN. */
      {
         VkRenderingAttachmentInfo att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&face_views[0]),
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         VkRenderingInfo ri = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea.extent = {512, 512},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &att,
         };
         hk_cclear_begin_rendering(&cb[2].cmd, &ri);
         assert(cb[2].cmd.cclear.pending_count == 1);
         cb[2].pass = (struct hk_cclear_pass){
            .base_usc = 0x1000,
            .count = 1,
            .rt = {0},
            .layers = {cb[2].cmd.cclear.pending[0]},
            .programs = cb[2].programs,
         };
         cb[2].programs[0].usc = 0x2000;
         cb[2].cmd.cclear.passes = &cb[2].pass;
         cb[2].cmd.cclear.pending_count = 0;
         cb[2].render.type = HK_CS_VDM;
         cb[2].render.cmd = &cb[2].cmd;
         cb[2].render.cr.bg.main.usc = 0x1000;
         cb[2].render.cclear = &cb[2].pass;
         list_addtail(&cb[2].render.node, &cb[2].cmd.control_streams);
      }
      /* Pass on face 1 in CB3 -> invalidated by CB1's write to face 1! */
      {
         VkRenderingAttachmentInfo att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&face_views[1]),
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         VkRenderingInfo ri = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea.extent = {512, 512},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &att,
         };
         hk_cclear_begin_rendering(&cb[3].cmd, &ri);
         assert(cb[3].cmd.cclear.pending_count == 1);
         cb[3].pass = (struct hk_cclear_pass){
            .base_usc = 0x1000,
            .count = 1,
            .rt = {0},
            .layers = {cb[3].cmd.cclear.pending[0]},
            .programs = cb[3].programs,
         };
         cb[3].programs[0].usc = 0x2000;
         cb[3].cmd.cclear.passes = &cb[3].pass;
         cb[3].cmd.cclear.pending_count = 0;
         cb[3].render.type = HK_CS_VDM;
         cb[3].render.cmd = &cb[3].cmd;
         cb[3].render.cr.bg.main.usc = 0x1000;
         cb[3].render.cclear = &cb[3].pass;
         list_addtail(&cb[3].render.node, &cb[3].cmd.control_streams);
      }
      /* Pass on mip 1 in CB4 -> rejected (only mip 0 is tracked). */
      {
         VkRenderingAttachmentInfo att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&mip1_view),
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         VkRenderingInfo ri = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea.extent = {256, 256},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &att,
         };
         hk_cclear_begin_rendering(&cb[4].cmd, &ri);
         assert(cb[4].cmd.cclear.pending_count == 0);
      }

      submit(5);
      assert(starts(2) == 1 && !cb[2].pass.miss);
      assert(memcmp(&cb[2].pass.layers[0].value, &SEVEN, sizeof(SEVEN)) == 0);
      assert(!starts(3));
   }
}

static unsigned
pass_general(unsigned i, unsigned im)
{
   VkRenderingAttachmentInfo att = attachment(im);
   att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
   const VkRenderingInfo info = rendering(&att, 1);
   return pass_with(i, &info);
}

static void
setup_general_clear(unsigned cbi, unsigned im, VkImageUsageFlags usage,
                    bool aliased)
{
   reset();
   dev.image_va_alias_gen = 13;
   hk_device_memory_note_binding(&mem, 0, SIZE_B, false);
   img[im].vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img[im].vk.usage = usage;
   img[im].va_bind_tracked = true;
   img[im].has_va_alias = aliased ? 1 : 0;

   const bool layout_hidden =
      hk_cclear_image_is_non_aliased(&img[im])
         ? hk_clear_usage_layout_hides_storage(usage, VK_IMAGE_LAYOUT_GENERAL)
         : hk_clear_layout_hides_storage(VK_IMAGE_LAYOUT_GENERAL);
   const uint8_t sync_reach = layout_hidden ? 0 : HK_CSYNC_COLOR;

   struct hk_cmd_buffer *cmd = &cb[cbi].cmd;
   hk_cclear_fills_begin(cmd);
   write_image(cbi, im);
   hk_cclear_note_clear_layer_sync(cmd, &img[im], 0, PIPE_FORMAT_NONE, &SEVEN,
                                   false, layout_hidden, sync_reach, false, 0,
                                   false);
   hk_cclear_fills_end(cmd);
}

static void
test_general_sync_chains_barriers_and_sparse(void)
{
   const VkImageUsageFlags non_storage_usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   const VkImageUsageFlags storage_usage =
      non_storage_usage | VK_IMAGE_USAGE_STORAGE_BIT;

   /* 1. Non-storage GENERAL image hides storage writes across compute shaders
    * and GENERAL->GENERAL barriers, and bypasses m5_shader_writes_memory; an
    * aliased image rejects it. */
   setup_general_clear(0, 0, non_storage_usage, false);
   {
      const VkImageMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img[0]),
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar,
      };
      hk_cclear_note_barrier(&cb[1].cmd, &dep);
   }
   hk_zclear_write_shader(&cb[1].cmd);
   assert(pass_general(1, 0) == 1);
   submit(2);
   assert(starts(1) == 1 && !cb[1].pass.miss && cb[1].pass.chosen_hidden);
   cb[1].render.m5_shader_writes_memory = true;
   assert(hk_cclear_background(&cb[1].render) == cb[1].pass.chosen);
   cb[1].render.m5_shader_writes_memory = false;

   /* Aliased non-storage GENERAL image must reject. */
   setup_general_clear(0, 0, non_storage_usage, true);
   hk_zclear_write_shader(&cb[1].cmd);
   assert(pass_general(1, 0) == 1);
   submit(2);
   assert(!starts(1) && cb[1].pass.miss &&
          !strcmp(cb[1].pass.miss, "reachable"));

   /* 2. Storage-capable GENERAL image:
    * (a) Positive: unrelated COMPUTE->COMPUTE barrier + compute shader
    *     between clear and GENERAL pass -> starts (sync_hidden). */
   setup_general_clear(0, 0, storage_usage, false);
   {
      const VkMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &bar,
      };
      hk_cclear_note_barrier(&cb[1].cmd, &dep);
   }
   hk_zclear_write_shader(&cb[1].cmd);
   assert(pass_general(1, 0) == 1);
   submit(2);
   assert(starts(1) == 1 && !cb[1].pass.miss && cb[1].pass.chosen_hidden);
   cb[1].render.m5_shader_writes_memory = true;
   assert(hk_cclear_background(&cb[1].render) == cb[1].pass.chosen);
   cb[1].render.m5_shader_writes_memory = false;

   /* Alias gen bump rejects storage-capable sync_hidden at submit. */
   p_atomic_inc(&dev.image_va_alias_gen);
   submit(2);
   assert(!starts(1) && cb[1].pass.miss &&
          !strcmp(cb[1].pass.miss, "reachable"));

   /* (b) Negative: direct COLOR->COMPUTE barrier (global, buffer, image)
    *     before compute shader exposes sync_hidden -> rejected. */
   for (unsigned bkind = 0; bkind < 3; ++bkind) {
      setup_general_clear(0, 0, storage_usage, false);
      if (bkind == 0) {
         const VkMemoryBarrier2 bar = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         };
         const VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &bar,
         };
         hk_cclear_note_barrier(&cb[1].cmd, &dep);
      } else if (bkind == 1) {
         struct hk_buffer dummy_buf = {
            .vk = {
               .base.type = VK_OBJECT_TYPE_BUFFER,
               .device_address = img[1].planes[0].addr,
               .size = 4096,
            },
         };
         const VkBufferMemoryBarrier2 bar = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .buffer = hk_buffer_to_handle(&dummy_buf),
            .size = VK_WHOLE_SIZE,
         };
         const VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .bufferMemoryBarrierCount = 1,
            .pBufferMemoryBarriers = &bar,
         };
         hk_cclear_note_barrier(&cb[1].cmd, &dep);
      } else {
         const VkImageMemoryBarrier2 bar = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(&img[0]),
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         };
         const VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &bar,
         };
         hk_cclear_note_barrier(&cb[1].cmd, &dep);
      }
      hk_zclear_write_shader(&cb[1].cmd);
      assert(pass_general(1, 0) == 1);
      submit(2);
      assert(!starts(1) && cb[1].pass.miss &&
             !strcmp(cb[1].pass.miss, "reachable"));
   }

   /* (c) Negative: transitive 2-hop chain across CBs (COLOR->TRANSFER in CB1,
    *     TRANSFER->COMPUTE in CB2, then shader) AND BOTTOM sentinel chain
    *     (COLOR->BOTTOM in CB1, BOTTOM->COMPUTE in CB2). */
   for (unsigned chain = 0; chain < 2; ++chain) {
      setup_general_clear(0, 0, storage_usage, false);
      const VkPipelineStageFlags2 mid =
         chain == 0 ? VK_PIPELINE_STAGE_2_TRANSFER_BIT
                    : VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
      const VkMemoryBarrier2 b1 = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstStageMask = mid,
      };
      const VkDependencyInfo d1 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &b1,
      };
      hk_cclear_note_barrier(&cb[1].cmd, &d1);

      const VkMemoryBarrier2 b2 = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = mid,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      };
      const VkDependencyInfo d2 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &b2,
      };
      hk_cclear_note_barrier(&cb[2].cmd, &d2);
      hk_zclear_write_shader(&cb[2].cmd);
      assert(pass_general(2, 0) == 1);
      submit(3);
      assert(!starts(2) && cb[2].pass.miss &&
             !strcmp(cb[2].pass.miss, "reachable"));
   }

   /* (d) Negative: in-pass shader barrier blocks chosen_hidden on the open
    *     render pass so m5_shader_writes_memory falls back to bg.main. */
   setup_general_clear(0, 0, storage_usage, false);
   assert(pass_general(0, 0) == 1);
   cb[0].cmd.sync.in_pass = true;
   cb[0].cmd.current_cs.gfx = &cb[0].render;
   {
      const VkMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &bar,
      };
      hk_cclear_note_barrier(&cb[0].cmd, &dep);
   }
   cb[0].cmd.sync.in_pass = false;
   cb[0].cmd.current_cs.gfx = NULL;
   assert(cb[0].render.cclear_hidden_blocked);
   submit(1);
   cb[0].render.m5_shader_writes_memory = true;
   assert(hk_cclear_background(&cb[0].render) == &cb[0].render.cr.bg.main);
   cb[0].render.m5_shader_writes_memory = false;

   /* 3. Deferred-clear non-storage GENERAL barrier regression:
    *    a non-storage GENERAL deferred clear MUST still mark non_att_visible
    *    and flush on a COLOR_WRITE -> FRAGMENT_SHADER SHADER_READ global
    *    VkMemoryBarrier2, while ignoring unrelated COMPUTE->COMPUTE. */
   reset();
   img[0].vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img[0].vk.usage = non_storage_usage;
   img[0].va_bind_tracked = true;
   img[0].has_va_alias = 0;
   cb[0].cmd.state.deferred_clear_count = 1;
   cb[0].cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
      .image = &img[0],
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .format = VK_FORMAT_R32_UINT,
      .layout_hidden = true,
      .general_layout = true,
      .sync_reach = HK_CSYNC_COLOR,
   };
   {
      const VkMemoryBarrier2 unrelated = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo dep_u = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &unrelated,
      };
      assert(!hk_deferred_clear_note_barrier(&cb[0].cmd, &dep_u));
      assert(!cb[0].cmd.state.deferred_clear[0].non_att_visible);

      const VkMemoryBarrier2 read_bar = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo dep_r = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &read_bar,
      };
      assert(hk_deferred_clear_note_barrier(&cb[0].cmd, &dep_r));
      assert(cb[0].cmd.state.deferred_clear[0].non_att_visible);
   }

   /* 4. >64 barriers (HK_CCLEAR_EXPOSE_RANGES = 240) + dedup + overflow:
    *    120 distinct disjoint image exposures (plus duplicates) stay under 240
    *    so img[0] still starts; 241 unique ranges trip expose_all cleanly. */
   setup_hidden_storage_clear(0, 0, true);
   struct hk_image dummy_img = img[1];
   dummy_img.planes[0].layout.size_B = 4096;
   for (unsigned k = 0; k < 120; ++k) {
      dummy_img.planes[0].addr =
         mem_va.addr + UINT64_C(0x40000000) + (uint64_t)k * 4096;
      const VkImageMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&dummy_img),
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar,
      };
      /* Emit each range twice to exercise duplicate coalescing. */
      hk_cclear_note_barrier(&cb[1].cmd, &dep);
      hk_cclear_note_barrier(&cb[1].cmd, &dep);
   }
   assert(!cb[1].cmd.cclear.expose_all &&
          cb[1].cmd.cclear.expose_range_count == 120);
   hk_zclear_write_shader(&cb[2].cmd);
   assert(pass(2, 0) == 1);
   submit(3);
   assert(starts(2) == 1 && !cb[2].pass.miss);

   /* Push past HK_CCLEAR_EXPOSE_RANGES (240): 241st unique range trips
    * expose_all and conservatively rejects img[0] after shader. */
   for (unsigned k = 120; k <= HK_CCLEAR_EXPOSE_RANGES; ++k) {
      dummy_img.planes[0].addr =
         mem_va.addr + UINT64_C(0x40000000) + (uint64_t)k * 4096;
      const VkImageMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&dummy_img),
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar,
      };
      hk_cclear_note_barrier(&cb[1].cmd, &dep);
   }
   assert(cb[1].cmd.cclear.expose_all);
   submit(3);
   assert(!starts(2) && cb[2].pass.miss &&
          !strcmp(cb[2].pass.miss, "reachable"));

   /* 5. Sparse-barrier isolation: sparse buffer/image barriers do NOT nuke
    *    expose_all or drop layout_hidden on non-sparse img[0], while a sparse
    *    binding on img[0]'s VkDeviceMemory still rejects at submit. */
   setup_hidden_storage_clear(0, 0, true);
   {
      struct hk_buffer sparse_buf = {
         .vk = {
            .base.type = VK_OBJECT_TYPE_BUFFER,
            .create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT,
            .device_address = 0,
            .size = 65536,
         },
      };
      struct hk_image sparse_img = img[1];
      sparse_img.vk.create_flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
      sparse_img.planes[0].addr = 0;

      const VkBufferMemoryBarrier2 bbar = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .buffer = hk_buffer_to_handle(&sparse_buf),
         .size = VK_WHOLE_SIZE,
      };
      const VkImageMemoryBarrier2 ibar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&sparse_img),
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &bbar,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ibar,
      };
      hk_cclear_note_barrier(&cb[1].cmd, &dep);
   }
   assert(!cb[1].cmd.cclear.expose_all);
   hk_zclear_write_shader(&cb[1].cmd);
   assert(pass(1, 0) == 1);
   submit(2);
   assert(starts(1) == 1 && !cb[1].pass.miss);

   p_atomic_set(&mem.has_sparse_binding, true);
   submit(2);
   assert(!starts(1) && cb[1].pass.miss &&
          !strcmp(cb[1].pass.miss, "reachable"));
}

int
main(void)
{
   test_texel_values();
   test_next_command_buffer();
   test_pass_must_cover_the_image();
   test_images_with_one_value();
   test_later_clears();
   test_other_writes();
   test_shaders();
   test_mid_cb_and_invalidation();
   test_several_attachments();
   test_sparse_backing();
   test_submissions();
   test_program_budget();
   test_pre_gfx_internal_scope();
   test_layout_hidden_storage_image();
   test_multilayer_and_mip0_cclear();
   test_general_sync_chains_barriers_and_sparse();
   puts("ok");
   return 0;
}
