/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Regression tests for indirect-count draw and device-generated command
 * overflow, OOM, VDM truncation bounds, and transfer coverage fixes:
 *  1. hk_draw_indirect_count() rejects out_stride * maxDrawCount > UINT32_MAX
 *     with VK_ERROR_OUT_OF_POOL_MEMORY instead of truncating the pool size.
 *  2. hk_draw_indirect_count() and hk_CmdDrawIndirectByteCount2EXT() return
 *     without dispatching pre-graphics kernels to GPU VA 0 when hk_pool_alloc()
 *     fails on OOM.
 *  3. hk_CmdExecuteGeneratedCommandsEXT() rejects count * action.words * 4 >
 *     UINT32_MAX before allocating the libagx_dgc_select_actions() buffer.
 *  4. Counted action.only DGC passes actual avail_size_B (indirectAddressSize -
 *     action.offset_B, clamped to 0 on underflow) to hk_draw_indirect_count()
 *     so hk_vdm_truncate_common_eligible() cannot be bypassed by synthetic
 *     args_size_B.
 *  5. Graphics DGC passes full sequence coverage (including trailing non-action
 *     tokens in the final sequence, clamped to indirectAddressSize) to
 *     hk_cmd_begin_generated_draws().
 *  6. Precompiled libagx_predicate_indirect kernels compile cleanly with zero
 *     scratch across chips after 64-bit stride widening.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "libagx_shaders.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);          \
         abort();                                                              \
      }                                                                        \
   } while (0)

static bool fail_slow_pool_alloc;
static unsigned slow_pool_alloc_calls;
static uint32_t last_slow_pool_alloc_size;
static uint32_t last_slow_pool_alloc_align;

static unsigned cs_alloc_calls;
static uint32_t last_cs_alloc_size;

static unsigned dispatch_precomp_calls;
static enum libagx_program last_dispatch_precomp_prog;

static bool capture_begin_generated_draws;
static unsigned begin_generated_draws_calls;
static uint64_t begin_generated_draws_args[4];
static uint64_t begin_generated_draws_size[4];

struct agx_ptr __real_hk_pool_alloc_from_slow(struct hk_cmd_buffer *cmd,
                                              struct hk_uploader *uploader,
                                              uint32_t size, uint32_t alignment,
                                              enum hk_cmd_bo_type type);
struct agx_ptr __wrap_hk_pool_alloc_from_slow(struct hk_cmd_buffer *cmd,
                                              struct hk_uploader *uploader,
                                              uint32_t size, uint32_t alignment,
                                              enum hk_cmd_bo_type type);

struct agx_ptr
__wrap_hk_pool_alloc_from_slow(struct hk_cmd_buffer *cmd,
                               struct hk_uploader *uploader, uint32_t size,
                               uint32_t alignment, enum hk_cmd_bo_type type)
{
   slow_pool_alloc_calls++;
   last_slow_pool_alloc_size = size;
   last_slow_pool_alloc_align = alignment;
   if (fail_slow_pool_alloc) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return (struct agx_ptr){0};
   }
   return __real_hk_pool_alloc_from_slow(cmd, uploader, size, alignment, type);
}

struct agx_ptr __real_hk_pool_cs_alloc(struct hk_cmd_buffer *cmd,
                                       uint32_t size, uint32_t alignment);
struct agx_ptr __wrap_hk_pool_cs_alloc(struct hk_cmd_buffer *cmd,
                                       uint32_t size, uint32_t alignment);

struct agx_ptr
__wrap_hk_pool_cs_alloc(struct hk_cmd_buffer *cmd, uint32_t size,
                        uint32_t alignment)
{
   cs_alloc_calls++;
   last_cs_alloc_size = size;
   if (fail_slow_pool_alloc) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return (struct agx_ptr){0};
   }
   return __real_hk_pool_cs_alloc(cmd, size, alignment);
}

void __real_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);
void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);

void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t data_size)
{
   dispatch_precomp_calls++;
   last_dispatch_precomp_prog = idx;
   __real_hk_dispatch_precomp(cmd, grid, barrier, idx, data, data_size);
}

void __real_hk_cmd_begin_generated_draws(struct hk_cmd_buffer *cmd,
                                         uint64_t args, uint64_t args_size_B,
                                         uint64_t count);
void __wrap_hk_cmd_begin_generated_draws(struct hk_cmd_buffer *cmd,
                                         uint64_t args, uint64_t args_size_B,
                                         uint64_t count);

void
__wrap_hk_cmd_begin_generated_draws(struct hk_cmd_buffer *cmd, uint64_t args,
                                    uint64_t args_size_B, uint64_t count)
{
   if (capture_begin_generated_draws) {
      if (begin_generated_draws_calls < ARRAY_SIZE(begin_generated_draws_args)) {
         begin_generated_draws_args[begin_generated_draws_calls] = args;
         begin_generated_draws_size[begin_generated_draws_calls] = args_size_B;
      }
      begin_generated_draws_calls++;
      return;
   }
   __real_hk_cmd_begin_generated_draws(cmd, args, args_size_B, count);
}

static void
reset_hooks(void)
{
   fail_slow_pool_alloc = false;
   slow_pool_alloc_calls = 0;
   last_slow_pool_alloc_size = 0;
   last_slow_pool_alloc_align = 0;
   cs_alloc_calls = 0;
   last_cs_alloc_size = 0;
   dispatch_precomp_calls = 0;
   last_dispatch_precomp_prog = 0;
   capture_begin_generated_draws = false;
   begin_generated_draws_calls = 0;
   memset(begin_generated_draws_args, 0, sizeof(begin_generated_draws_args));
   memset(begin_generated_draws_size, 0, sizeof(begin_generated_draws_size));
}

struct fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct hk_api_shader *vs;
   struct hk_cmd_bo main_bo;
   uint8_t *main_mem;
};

static void
fixture_init(struct fixture *f, enum agx_chip chip)
{
   memset(f, 0, sizeof(*f));
   f->main_mem = calloc(1, 256 * 1024);
   f->vs = calloc(1, sizeof(struct hk_api_shader) + 4 * sizeof(struct hk_shader));
   CHECK(f->main_mem && f->vs);

   f->inst.vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   f->inst.vk.base.client_visible = true;
   list_inithead(&f->inst.vk.debug_utils.callbacks);
   list_inithead(&f->inst.vk.debug_report.callbacks);
   f->pdev.vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   f->pdev.vk.base.client_visible = true;
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = chip;
   f->dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f->dev.vk.base.device = &f->dev.vk;
   f->dev.vk.base.client_visible = true;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = chip;

   f->pool.vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
   f->pool.vk.base.device = &f->dev.vk;
   f->pool.vk.alloc = *vk_default_allocator();

   f->cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f->cmd.vk.base.client_visible = true;
   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.vk.dynamic_graphics_state.vi = &f->cmd.state.gfx._dynamic_vi;
   f->cmd.vk.dynamic_graphics_state.ms.sample_locations =
      &f->cmd.state.gfx._dynamic_sl;
   f->cmd.vk.dynamic_graphics_state.ms.rasterization_samples =
      VK_SAMPLE_COUNT_1_BIT;
   f->cmd.state.gfx.render.tilebuffer.nr_samples = 1;
   f->cmd.vk.dynamic_graphics_state.ia.primitive_topology =
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

   list_inithead(&f->cmd.vdm_allocations);
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.streams.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.control_streams);

   f->main_bo.map = f->main_mem;
   f->main_bo.addr = 0x10000000ULL;
   f->main_bo.size = 256 * 1024;
   list_addtail(&f->main_bo.link, &f->cmd.uploader.main.bos);

   f->cmd.uploader.main.current_bo = &f->main_bo;
   f->cmd.uploader.main.map = f->main_mem;
   f->cmd.uploader.main.base = f->main_bo.addr;
   f->cmd.uploader.main.offset = 0;
   f->cmd.uploader.main.capacity = f->main_bo.size;

   f->vs->vk.stage = MESA_SHADER_VERTEX;
   f->cmd.state.gfx.shaders[MESA_SHADER_VERTEX] = f->vs;
}

static void
fixture_fini(struct fixture *f)
{
   free(f->vs);
   free(f->main_mem);
}

static void
test_indirect_count_overflow(void)
{
   /* Indexed (out_stride = 20): 20 * 0x0ccccccd = 0x100000004 (wraps to 4 B).
    * Non-indexed (out_stride = 16): 16 * 0x10000000 = 0x100000000 (wraps to 0),
    * 16 * 0x10000001 = 0x100000010 (wraps to 16 B). */
   static const struct {
      bool indexed;
      uint32_t max_draw_count;
      uint32_t stride;
   } overflow_cases[] = {
      {true, 0x0ccccccdu, 20},
      {true, UINT32_MAX, 20},
      {false, 0x10000000u, 16},
      {false, 0x10000001u, 16},
      {false, UINT32_MAX, 16},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(overflow_cases); ++i) {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G14G);
      reset_hooks();
      f.cmd.state.gfx.index.reads_ro_shadow = true;
      f.cmd.state.pre_gfx_reads_ro_shadow = false;

      const VkDrawIndirectCount2InfoKHR info = {
         .sType = VK_STRUCTURE_TYPE_DRAW_INDIRECT_COUNT_2_INFO_KHR,
         .addressRange = {
            .address = 0x20000000ULL,
            .size = 64,
            .stride = overflow_cases[i].stride,
         },
         .countAddressRange = {
            .address = 0x30000000ULL,
            .size = 4,
         },
         .maxDrawCount = overflow_cases[i].max_draw_count,
      };

      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
      if (overflow_cases[i].indexed)
         hk_CmdDrawIndexedIndirectCount2KHR(cb, &info);
      else
         hk_CmdDrawIndirectCount2KHR(cb, &info);

      CHECK(f.cmd.vk.record_result == VK_ERROR_OUT_OF_POOL_MEMORY);
      CHECK(f.cmd.uploader.main.offset == 0);
      CHECK(slow_pool_alloc_calls == 0);
      CHECK(dispatch_precomp_calls == 0);
      CHECK(!f.cmd.state.pre_gfx_reads_ro_shadow);
      fixture_fini(&f);
   }

   /* Exact max fitting counts pass the overflow check and reach hk_pool_alloc()
    * with 0xfffffff0 bytes; when allocation fails, no kernel is dispatched. */
   static const struct {
      bool indexed;
      uint32_t max_draw_count;
      uint32_t stride;
      uint32_t expect_size;
   } boundary_cases[] = {
      {true, 0x0cccccccu, 20, 0xfffffff0u},
      {false, 0x0fffffffu, 16, 0xfffffff0u},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(boundary_cases); ++i) {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G14G);
      reset_hooks();
      fail_slow_pool_alloc = true;
      f.cmd.state.gfx.index.reads_ro_shadow = true;
      f.cmd.state.pre_gfx_reads_ro_shadow = false;

      const VkDrawIndirectCount2InfoKHR info = {
         .sType = VK_STRUCTURE_TYPE_DRAW_INDIRECT_COUNT_2_INFO_KHR,
         .addressRange = {
            .address = 0x20000000ULL,
            .size = 64,
            .stride = boundary_cases[i].stride,
         },
         .countAddressRange = {
            .address = 0x30000000ULL,
            .size = 4,
         },
         .maxDrawCount = boundary_cases[i].max_draw_count,
      };

      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
      if (boundary_cases[i].indexed)
         hk_CmdDrawIndexedIndirectCount2KHR(cb, &info);
      else
         hk_CmdDrawIndirectCount2KHR(cb, &info);

      CHECK(slow_pool_alloc_calls == 1);
      CHECK(last_slow_pool_alloc_size == boundary_cases[i].expect_size);
      CHECK(f.cmd.vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
      CHECK(dispatch_precomp_calls == 0);
      CHECK(!f.cmd.state.pre_gfx_reads_ro_shadow);
      fixture_fini(&f);
   }
}

static void
test_indirect_count_oom(void)
{
   for (unsigned indexed = 0; indexed < 2; ++indexed) {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G14G);
      reset_hooks();
      /* Force hk_pool_alloc() onto hk_pool_alloc_from_slow() and fail it. */
      f.cmd.uploader.main.offset = f.cmd.uploader.main.capacity;
      fail_slow_pool_alloc = true;
      f.cmd.state.gfx.index.reads_ro_shadow = true;
      f.cmd.state.pre_gfx_reads_ro_shadow = false;

      const uint32_t stride = indexed ? 20u : 16u;
      const VkDrawIndirectCount2InfoKHR info = {
         .sType = VK_STRUCTURE_TYPE_DRAW_INDIRECT_COUNT_2_INFO_KHR,
         .addressRange = {
            .address = 0x20000000ULL,
            .size = 16, /* smaller than 4 draws so VDM truncate declines */
            .stride = stride,
         },
         .countAddressRange = {
            .address = 0x30000000ULL,
            .size = 4,
         },
         .maxDrawCount = 4,
      };

      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
      if (indexed)
         hk_CmdDrawIndexedIndirectCount2KHR(cb, &info);
      else
         hk_CmdDrawIndirectCount2KHR(cb, &info);

      CHECK(slow_pool_alloc_calls == 1);
      CHECK(last_slow_pool_alloc_size == 4u * stride);
      CHECK(f.cmd.vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
      CHECK(dispatch_precomp_calls == 0);
      CHECK(!f.cmd.state.pre_gfx_reads_ro_shadow);
      fixture_fini(&f);
   }
}

static void
test_indirect_byte_count_oom(void)
{
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G14G);
   reset_hooks();
   f.cmd.uploader.main.offset = f.cmd.uploader.main.capacity;
   fail_slow_pool_alloc = true;

   const VkBindTransformFeedbackBuffer2InfoEXT counter_info = {
      .sType = VK_STRUCTURE_TYPE_BIND_TRANSFORM_FEEDBACK_BUFFER_2_INFO_EXT,
      .addressRange = {.address = 0x20000000ULL, .size = 64},
   };

   hk_CmdDrawIndirectByteCount2EXT(hk_cmd_buffer_to_handle(&f.cmd), 1, 0,
                                   &counter_info, 0, 16);

   CHECK(slow_pool_alloc_calls == 1);
   CHECK(last_slow_pool_alloc_size == sizeof(VkDrawIndirectCommand));
   CHECK(f.cmd.vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   CHECK(dispatch_precomp_calls == 0);
   fixture_fini(&f);
}

static void
test_dgc_select_actions_overflow(void)
{
   /* 1. Counted compute dispatch DGC: 3 words = 12 B/seq, 0x15555556 * 12 wraps
    *    to 8 bytes without the 64-bit overflow check. */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G14G);
      reset_hooks();

      const VkIndirectCommandsLayoutTokenEXT token = {
         .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT,
         .type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT,
         .offset = 0,
      };
      const VkIndirectCommandsLayoutCreateInfoEXT lci = {
         .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT,
         .shaderStages = VK_SHADER_STAGE_COMPUTE_BIT,
         .indirectStride = 16,
         .tokenCount = 1,
         .pTokens = &token,
      };
      VkIndirectCommandsLayoutEXT layout = VK_NULL_HANDLE;
      CHECK(hk_CreateIndirectCommandsLayoutEXT(
               hk_device_to_handle(&f.dev), &lci, NULL, &layout) == VK_SUCCESS);

      const VkGeneratedCommandsInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_INFO_EXT,
         .shaderStages = VK_SHADER_STAGE_COMPUTE_BIT,
         .indirectCommandsLayout = layout,
         .indirectAddress = 0x20000000ULL,
         .indirectAddressSize = 64,
         .maxSequenceCount = 0x15555556u,
         .sequenceCountAddress = 0x30000000ULL,
      };
      hk_CmdExecuteGeneratedCommandsEXT(hk_cmd_buffer_to_handle(&f.cmd), false,
                                        &info);

      CHECK(f.cmd.vk.record_result == VK_ERROR_OUT_OF_POOL_MEMORY);
      CHECK(f.cmd.uploader.main.offset == 0);
      CHECK(slow_pool_alloc_calls == 0);
      CHECK(dispatch_precomp_calls == 0);

      hk_DestroyIndirectCommandsLayoutEXT(hk_device_to_handle(&f.dev), layout,
                                          NULL);
      fixture_fini(&f);
   }

   /* 2. Counted graphics DGC with push constant + indexed draw (20 B/seq) and
    *    SIMULTANEOUS_USE so VDM truncate declines: 0x0ccccccd * 20 wraps to 4. */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G14G);
      reset_hooks();
      f.cmd.usage_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;

      const VkIndirectCommandsPushConstantTokenEXT pc = {
         .updateRange = {VK_SHADER_STAGE_ALL_GRAPHICS, 0, 16},
      };
      const VkIndirectCommandsLayoutTokenEXT tokens[] = {
         {
            .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT,
            .type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT,
            .offset = 0,
            .data.pPushConstant = &pc,
         },
         {
            .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT,
            .type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_EXT,
            .offset = 16,
         },
      };
      const VkIndirectCommandsLayoutCreateInfoEXT lci = {
         .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT,
         .shaderStages = VK_SHADER_STAGE_ALL_GRAPHICS,
         .indirectStride = 36,
         .tokenCount = ARRAY_SIZE(tokens),
         .pTokens = tokens,
      };
      VkIndirectCommandsLayoutEXT layout = VK_NULL_HANDLE;
      CHECK(hk_CreateIndirectCommandsLayoutEXT(
               hk_device_to_handle(&f.dev), &lci, NULL, &layout) == VK_SUCCESS);

      const VkGeneratedCommandsInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_INFO_EXT,
         .shaderStages = VK_SHADER_STAGE_ALL_GRAPHICS,
         .indirectCommandsLayout = layout,
         .indirectAddress = 0x20000000ULL,
         .indirectAddressSize = 64,
         .maxSequenceCount = 0x0ccccccdu,
         .sequenceCountAddress = 0x30000000ULL,
      };
      hk_CmdExecuteGeneratedCommandsEXT(hk_cmd_buffer_to_handle(&f.cmd), false,
                                        &info);

      CHECK(f.cmd.vk.record_result == VK_ERROR_OUT_OF_POOL_MEMORY);
      CHECK(f.cmd.uploader.main.offset == 0);
      CHECK(slow_pool_alloc_calls == 0);
      CHECK(dispatch_precomp_calls == 0);

      hk_DestroyIndirectCommandsLayoutEXT(hk_device_to_handle(&f.dev), layout,
                                          NULL);
      fixture_fini(&f);
   }
}

static void
test_dgc_counted_action_only_avail_size(void)
{
   /* Layout: DRAW-only at offset 16, stride 32, maxSequenceCount = 4.
    * 4 draws require (4 - 1) * 32 + 16 = 112 bytes from args (base + 16), i.e.
    * indirectAddressSize >= 128 bytes. */
   static const struct {
      uint64_t indirect_size;
      bool expect_vdm_truncate;
   } cases[] = {
      /* Smaller than action.offset_B (16): avail_size_B must clamp to 0 (no
       * uint64 underflow) and reject VDM truncate. */
      {8, false},
      /* Smaller than 112 B needed from action.offset_B: must reject VDM
       * truncate instead of passing synthetic args_size_B = 112. */
      {64, false},
      {124, false},
      /* Exact fit (128 - 16 == 112): eligible for VDM truncate. */
      {128, true},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G14G);
      reset_hooks();
      /* Exhaust main & streams uploaders and fail slow alloc so we can observe
       * cleanly which path hk_draw_indirect_count() chose:
       * - VDM truncate calls hk_cmd_buffer_get_cs() -> allocates on streams
       *   uploader (or fails CS creation, never requesting 64 B on main).
       * - Rejected VDM truncate falls back to hk_pool_alloc(cmd, 4 * 16, 4) on
       *   cmd->uploader.main with size == 64. */
      f.cmd.uploader.main.offset = f.cmd.uploader.main.capacity;
      fail_slow_pool_alloc = true;

      const VkIndirectCommandsLayoutTokenEXT token = {
         .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT,
         .type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_EXT,
         .offset = 16,
      };
      const VkIndirectCommandsLayoutCreateInfoEXT lci = {
         .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT,
         .shaderStages = VK_SHADER_STAGE_ALL_GRAPHICS,
         .indirectStride = 32,
         .tokenCount = 1,
         .pTokens = &token,
      };
      VkIndirectCommandsLayoutEXT layout = VK_NULL_HANDLE;
      CHECK(hk_CreateIndirectCommandsLayoutEXT(
               hk_device_to_handle(&f.dev), &lci, NULL, &layout) == VK_SUCCESS);

      const VkGeneratedCommandsInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_INFO_EXT,
         .shaderStages = VK_SHADER_STAGE_ALL_GRAPHICS,
         .indirectCommandsLayout = layout,
         .indirectAddress = 0x20000000ULL,
         .indirectAddressSize = cases[i].indirect_size,
         .maxSequenceCount = 4,
         .sequenceCountAddress = 0x30000000ULL,
      };
      hk_CmdExecuteGeneratedCommandsEXT(hk_cmd_buffer_to_handle(&f.cmd), false,
                                        &info);

      if (cases[i].expect_vdm_truncate) {
         /* Entered hk_draw_indirect_count_vdm_truncate() -> get_cs() ->
          * hk_cs_create() -> hk_pool_cs_alloc() (and never fell back to the
          * 64-byte predicate buffer allocation). */
         CHECK(cs_alloc_calls == 1);
         CHECK(last_cs_alloc_size == hk_cs_root_size(AGX_CHIP_G14G, false));
         CHECK(slow_pool_alloc_calls == 0);
      } else {
         /* Rejected VDM truncate -> fell back to libagx_predicate_indirect
          * pool allocation of 4 * 16 = 64 bytes (alignment 4). */
         CHECK(cs_alloc_calls == 0);
         CHECK(slow_pool_alloc_calls == 1);
         CHECK(last_slow_pool_alloc_size == 4u * 16u);
         CHECK(last_slow_pool_alloc_align == 4u);
      }
      CHECK(dispatch_precomp_calls == 0);

      /* Free any hk_cs allocated by hk_cmd_buffer_get_cs() on the truncate path. */
      list_for_each_entry_safe(struct hk_cs, cs, &f.cmd.control_streams, node) {
         list_del(&cs->node);
         vk_free(&f.pool.vk.alloc, cs);
      }

      hk_DestroyIndirectCommandsLayoutEXT(hk_device_to_handle(&f.dev), layout,
                                          NULL);
      fixture_fini(&f);
   }
}

static void
test_dgc_trailing_token_xfer_coverage(void)
{
   /* Layout with DRAW at offset 0 (16 B) followed by a trailing PUSH_CONSTANT
    * token at offset 16 (16 B), stride = 32. Previously
    * hk_cmd_begin_generated_draws() only received action.offset_B + args_size_B
    * = (count - 1) * 32 + 16, missing the trailing 16 B push constant in the
    * final sequence. */
   static const struct {
      uint32_t stride;
      uint32_t count;
      uint64_t indirect_size;
      uint64_t expect_span;
   } cases[] = {
      /* 4 sequences * 32 B = 128 B (old code gave 112 B, missing [112, 128)). */
      {32, 4, 128, 128},
      /* 1 sequence * 32 B = 32 B (old code gave 16 B, missing [16, 32)). */
      {32, 1, 32, 32},
      /* Buffer smaller than count * stride: clamped to indirectAddressSize. */
      {32, 100, 128, 128},
      /* Buffer larger than count * stride: clamped to count * stride. */
      {32, 4, 512, 128},
      /* Zero stride (count == 1): covers indirectAddressSize. */
      {0, 1, 64, 64},
   };

   const uint64_t base = 0x20000000ULL;

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G14G);
      reset_hooks();
      /* Intercept the cross-TU call from hk_generated_commands.c to
       * hk_cmd_begin_generated_draws() so the exact [args, args + size_B)
       * span passed into hk_xfer_check_draw() is checked regardless of
       * compiler intra-TU inlining. */
      capture_begin_generated_draws = true;
      /* Stop cleanly on the first pool allocation inside
       * hk_generated_token_sequences(). */
      f.cmd.uploader.main.offset = f.cmd.uploader.main.capacity;
      fail_slow_pool_alloc = true;

      const VkIndirectCommandsPushConstantTokenEXT pc = {
         .updateRange = {VK_SHADER_STAGE_ALL_GRAPHICS, 0, 16},
      };
      const VkIndirectCommandsLayoutTokenEXT tokens[] = {
         {
            .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT,
            .type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_EXT,
            .offset = 0,
         },
         {
            .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT,
            .type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT,
            .offset = 16,
            .data.pPushConstant = &pc,
         },
      };
      const VkIndirectCommandsLayoutCreateInfoEXT lci = {
         .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT,
         .shaderStages = VK_SHADER_STAGE_ALL_GRAPHICS,
         .indirectStride = cases[i].stride,
         .tokenCount = ARRAY_SIZE(tokens),
         .pTokens = tokens,
      };
      VkIndirectCommandsLayoutEXT layout = VK_NULL_HANDLE;
      CHECK(hk_CreateIndirectCommandsLayoutEXT(
               hk_device_to_handle(&f.dev), &lci, NULL, &layout) == VK_SUCCESS);

      const VkGeneratedCommandsInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_INFO_EXT,
         .shaderStages = VK_SHADER_STAGE_ALL_GRAPHICS,
         .indirectCommandsLayout = layout,
         .indirectAddress = base,
         .indirectAddressSize = cases[i].indirect_size,
         .maxSequenceCount = cases[i].count,
         .sequenceCountAddress = 0,
      };
      hk_CmdExecuteGeneratedCommandsEXT(hk_cmd_buffer_to_handle(&f.cmd), false,
                                        &info);

      CHECK(begin_generated_draws_calls == 1);
      CHECK(begin_generated_draws_args[0] == base);
      CHECK(begin_generated_draws_size[0] == cases[i].expect_span);

      hk_DestroyIndirectCommandsLayoutEXT(hk_device_to_handle(&f.dev), layout,
                                          NULL);
      fixture_fini(&f);
   }
}

static void
test_predicate_indirect_precomp(void)
{
   static const uint32_t *const *const tables[] = {
      libagx_g13g,
      libagx_g17p,
      libagx_g17g,
      libagx_g18g,
   };
   static const enum libagx_program progs[] = {
      LIBAGX_PREDICATE_INDIRECT_0,
      LIBAGX_PREDICATE_INDIRECT_1,
   };

   for (unsigned t = 0; t < ARRAY_SIZE(tables); ++t) {
      for (unsigned p = 0; p < ARRAY_SIZE(progs); ++p) {
         const struct agx_precompiled_kernel_info *info =
            (const void *)tables[t][progs[p]];
         CHECK(info != NULL);
         CHECK(info->main_size > 0 && info->nr_gprs > 0);
         CHECK(info->workgroup_size[0] == 32);
         CHECK(info->scratch_size == 0);
      }
   }
}

int
main(void)
{
   setvbuf(stdout, NULL, _IOLBF, 0);
   test_indirect_count_overflow();
   printf("ok   indirect_count_overflow\n");
   test_indirect_count_oom();
   printf("ok   indirect_count_oom\n");
   test_indirect_byte_count_oom();
   printf("ok   indirect_byte_count_oom\n");
   test_dgc_select_actions_overflow();
   printf("ok   dgc_select_actions_overflow\n");
   test_dgc_counted_action_only_avail_size();
   printf("ok   dgc_counted_action_only_avail_size\n");
   test_dgc_trailing_token_xfer_coverage();
   printf("ok   dgc_trailing_token_xfer_coverage\n");
   test_predicate_indirect_precomp();
   printf("ok   predicate_indirect_precomp\n");
   printf("PASS hk_indirect_count_overflow\n");
   return 0;
}
