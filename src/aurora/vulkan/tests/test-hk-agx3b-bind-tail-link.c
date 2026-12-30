/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Regression tests for G17P VDM stream-link / HAL200 bind-tail invariants:
 * 1. hk_agx3_close_dangling_bind_tail() emits the 4-byte draw_state_offset and
 *    8-byte VDM_STREAM_LINK in place without rolling the CS chunk and
 *    invalidates cached bind-tail, restart-index, and VDM vertex state; with
 *    less than 16 bytes left it records an error and writes nothing.
 * 2. hk_g17p_emit_indirect_record(..., republishes=false),
 *    hk_agx3_emit_indirect_multi(..., republishes=false), and
 *    hk_g17p_reemit_bind_tail_after_link() (hk_draw_indirect_count2()) all
 *    re-emit the HAL200 bind tail + draw_state_offset after a VDM chunk
 *    rollover clears cs->g17p_bind_tail.valid.
 * 3. hk_emit_robust_index() marks cs->stream_linked, marks target's stream_only
 *    BO, and invalidates cs->g17p_bind_tail.valid on G17P.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_vdm_index_list_core.h"
#include "../hk_cmd_draw.c"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);          \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct bind_tail_fixture {
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct hk_cs cs;
   struct hk_cs pre_cs;
   struct hk_api_shader *dummy_vs;
   struct hk_shader dummy_fs;
   struct hk_cmd_bo stream_bo;
   struct hk_cmd_bo streams_bo;
   struct hk_cmd_bo main_bo;
   uint8_t *stream_mem;
   uint8_t *streams_mem;
   uint8_t *main_mem;
};

static void
fixture_init(struct bind_tail_fixture *f, size_t stream_size,
             size_t stream_used)
{
   memset(f, 0, sizeof(*f));
   f->stream_mem = calloc(1, stream_size);
   f->streams_mem = calloc(1, 256 * 1024);
   f->main_mem = calloc(1, 256 * 1024);
   f->dummy_vs = calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
   CHECK(f->stream_mem && f->streams_mem && f->main_mem && f->dummy_vs);
   f->dummy_vs->vk.stage = MESA_SHADER_VERTEX;

   f->pdev.dev.chip = AGX_CHIP_G17P;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = AGX_CHIP_G17P;

   f->pool.vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
   f->pool.vk.base.device = &f->dev.vk;
   f->pool.vk.alloc = *vk_default_allocator();

   f->cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.vk.dynamic_graphics_state.vi = &f->cmd.state.gfx._dynamic_vi;
   f->cmd.vk.dynamic_graphics_state.ms.sample_locations =
      &f->cmd.state.gfx._dynamic_sl;
   f->cmd.vk.dynamic_graphics_state.vp.viewport_count = 1;
   f->cmd.vk.dynamic_graphics_state.generation = 1;

   list_inithead(&f->cmd.vdm_allocations);
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.streams.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.control_streams);

   /* Place BOs inside the G17P compact VDM window so
    * agx_g17p_vdm_payload_compact() resolves addresses directly. */
   f->stream_bo.map = f->stream_mem;
   f->stream_bo.addr = AGX_G17P_VDM_USER_BASE + 0x100000ULL;
   f->stream_bo.size = (uint32_t)stream_size;
   f->stream_bo.stream_only = true;
   f->stream_bo.stream_linked = false;
   list_addtail(&f->stream_bo.link, &f->cmd.uploader.main.bos);

   f->streams_bo.map = f->streams_mem;
   f->streams_bo.addr = AGX_G17P_VDM_USER_BASE + 0x300000ULL;
   f->streams_bo.size = 256 * 1024;
   f->streams_bo.stream_only = true;
   f->streams_bo.stream_linked = false;
   list_addtail(&f->streams_bo.link, &f->cmd.uploader.streams.bos);

   f->cmd.uploader.streams.current_bo = &f->streams_bo;
   f->cmd.uploader.streams.map = f->streams_mem;
   f->cmd.uploader.streams.base = f->streams_bo.addr;
   f->cmd.uploader.streams.offset = 0;
   f->cmd.uploader.streams.capacity = f->streams_bo.size;

   f->main_bo.map = f->main_mem;
   f->main_bo.addr = AGX_G17P_VDM_USER_BASE + 0x200000ULL;
   f->main_bo.size = 256 * 1024;
   f->main_bo.stream_only = false;
   list_addtail(&f->main_bo.link, &f->cmd.uploader.main.bos);

   f->cmd.uploader.main.current_bo = &f->main_bo;
   f->cmd.uploader.main.map = f->main_mem;
   f->cmd.uploader.main.base = f->main_bo.addr;
   f->cmd.uploader.main.offset = 0;
   f->cmd.uploader.main.capacity = f->main_bo.size;

   f->cs.cmd = &f->cmd;
   f->cs.type = HK_CS_VDM;
   f->cs.tib.sample_size_B = 4;
   f->cs.start = f->stream_mem;
   f->cs.current = f->stream_mem + stream_used;
   f->cs.end = f->stream_mem + stream_size;
   f->cs.chunk.cpu = f->stream_mem;
   f->cs.chunk.gpu = f->stream_bo.addr;
   f->cs.scissor = UTIL_DYNARRAY_INIT;
   f->cs.depth_bias = UTIL_DYNARRAY_INIT;
   void *sc = util_dynarray_grow_bytes(&f->cs.scissor, 1, AGX_SCISSOR_LENGTH);
   void *db =
      util_dynarray_grow_bytes(&f->cs.depth_bias, 1, AGX_DEPTH_BIAS_LENGTH);
   memset(sc, 0, AGX_SCISSOR_LENGTH);
   memset(db, 0, AGX_DEPTH_BIAS_LENGTH);

   f->cs.g17p_draw_state.offset = 0x100;
   f->cs.g17p_draw_state.scissor_size = f->cs.scissor.size;
   f->cs.g17p_draw_state.depth_bias_size = f->cs.depth_bias.size;
   f->cs.g17p_draw_state.viewport_count = 1;

   f->pre_cs.cmd = &f->cmd;
   f->pre_cs.type = HK_CS_CDM;
   f->cmd.current_cs.gfx = &f->cs;
   f->cmd.current_cs.pre_gfx = &f->pre_cs;

   /* Prepare a valid HAL200 bind tail matching cmd->state.gfx. */
   f->cmd.state.gfx.shaders[MESA_SHADER_VERTEX] = f->dummy_vs;
   f->cmd.state.gfx.topology = AGX_PRIMITIVE_TRIANGLES;
   struct hk_g17p_prepared_bind_tail *prepared =
      &f->cmd.state.gfx.g17p_bind_tail;
   prepared->valid = true;
   prepared->fs_record_in_tail_valid = true;
   prepared->shaders[MESA_SHADER_VERTEX] = f->dummy_vs;
   prepared->fragment_shader = &f->dummy_fs;
   prepared->fragment_dma_set_index = -1;
   prepared->dynamic_generation = 1;
   prepared->topology = AGX_PRIMITIVE_TRIANGLES;
   prepared->viewport_count = 1;
   prepared->tail.length = AGX_VDM_HAL200_BIND_TAIL_LENGTH;
   const uint32_t tail_hdr = UINT32_C(0x00000500);
   memcpy(prepared->tail.bytes, &tail_hdr, sizeof(tail_hdr));
   prepared->tail.bytes[4] = 0x42;

   const uint64_t tail_va = 0x1234;
   f->cmd.state.gfx.g17p_bind_tail_memo.valid = true;
   f->cmd.state.gfx.g17p_bind_tail_memo.state_compact = tail_va;

   f->cs.g17p_bind_tail.valid = true;
   f->cs.g17p_bind_tail.state_compact = tail_va;
   f->cs.g17p_bind_tail.scissor_size = f->cs.scissor.size;
   f->cs.g17p_bind_tail.depth_bias_size = f->cs.depth_bias.size;
   f->cs.g17p_bind_tail.viewport_count = 1;
   f->cs.restart_index_set = true;
   f->cs.agx3_vdm_vs_emitted_valid = true;
   f->cs.stream_linked = false;
}

static void
fixture_fini(struct bind_tail_fixture *f)
{
   hk_gfx_free_caches(&f->cmd.state.gfx);
   util_dynarray_fini(&f->cs.scissor);
   util_dynarray_fini(&f->cs.depth_bias);
   free(f->dummy_vs);
   free(f->stream_mem);
   free(f->streams_mem);
   free(f->main_mem);
}

static void
test_close_dangling_bind_tail(void)
{
   struct bind_tail_fixture f;
   /* Exactly 16 bytes remaining so any stray rollover would fail. */
   fixture_init(&f, 256, 256 - 16);

   uint8_t *before = f.cs.current;
   hk_agx3_close_dangling_bind_tail(&f.cmd, &f.cs, true);

   CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
   CHECK(f.cs.chunk.cpu == f.stream_mem);
   CHECK(f.cs.current == before + 4 + AGX_VDM_STREAM_LINK_CORE_LENGTH);
   CHECK(f.cs.stream_linked);
   CHECK(!f.cs.g17p_bind_tail.valid);
   CHECK(!f.cs.restart_index_set);
   CHECK(!f.cs.agx3_vdm_vs_emitted_valid);
   CHECK(f.cmd.state.gfx.dirty & HK_DIRTY_VARYINGS);

   fixture_fini(&f);
}

static void
test_close_dangling_bind_tail_full_stream(void)
{
   struct bind_tail_fixture f;
   /* 8 bytes left: too few for the selector and the link. */
   fixture_init(&f, 256, 256 - 8);

   uint8_t *before = f.cs.current;
   hk_agx3_close_dangling_bind_tail(&f.cmd, &f.cs, true);

   CHECK(vk_command_buffer_has_error(&f.cmd.vk));
   CHECK(f.cs.chunk.cpu == f.stream_mem);
   CHECK(f.cs.current == before);
   CHECK(!f.cs.stream_linked);

   fixture_fini(&f);
}

static void
test_indirect_record_rollover_reemits_bind_tail(void)
{
   struct bind_tail_fixture f;
   /* Leave less than HK_GFX_DRAW_RESERVATION + link + padding so
    * hk_ensure_cs_has_space() rolls into a new 64 KiB chunk. */
   fixture_init(&f, 4096, 4096 - 1024);

   uint8_t *old_chunk = f.cs.chunk.cpu;
   struct agx_draw draw = agx_draw_indirect(UINT64_C(0x600000));
   hk_g17p_emit_indirect_record(&f.cmd, 1, draw, false /* republishes */,
                                true /* continuing */, NULL /* batch */);

   CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
   CHECK(f.cs.chunk.cpu != old_chunk);
   CHECK(f.cs.stream_linked);
   CHECK(f.cs.chunk_only_linked);
   CHECK(!f.stream_bo.stream_linked);
   CHECK(f.cs.g17p_bind_tail.valid);

   /* New chunk must begin with the 68-byte HAL200 bind tail, followed by the
    * 4-byte draw_state_offset selector, followed by the 12-byte non-indexed
    * indirect draw record. */
   const uint8_t *new_chunk = f.cs.chunk.cpu;
   CHECK(memcmp(new_chunk, f.cmd.state.gfx.g17p_bind_tail.tail.bytes,
                AGX_VDM_HAL200_BIND_TAIL_LENGTH) == 0);
   uint32_t selector = 0;
   memcpy(&selector, new_chunk + AGX_VDM_HAL200_BIND_TAIL_LENGTH, 4);
   CHECK(selector == f.cs.g17p_draw_state.offset);
   CHECK((size_t)((uint8_t *)f.cs.current - new_chunk) ==
         AGX_VDM_HAL200_BIND_TAIL_LENGTH + 4 + 12);

   fixture_fini(&f);
}

static void
check_indirect_multi_rollover(size_t stream_size, size_t stream_used,
                              uint32_t count)
{
   struct bind_tail_fixture f;
   fixture_init(&f, stream_size, stream_used);

   /* The last draw that fits the reservation still writes only its body. */
   const size_t min_fit = HK_GFX_DRAW_RESERVATION + AGX_VDM_STREAM_LINK_LENGTH +
                          HK_CS_SPACE_PADDING;
   const size_t body_size = AGX_VDM_HAL200_INDIRECT_NONINDEXED_DRAW_LENGTH -
                            AGX_VDM_HAL200_DRAW_STATE_POINTER_LENGTH;
   CHECK(stream_size - stream_used >= min_fit);
   const uint32_t before_link =
      1 + (stream_size - stream_used - min_fit) / body_size;
   CHECK(before_link < count);

   /* hk_draw_indirect_inner() consumes at least two draws before trying
    * the fast loop. Make the first address after the link carry into the
    * high word.
    */
   const uint32_t start = 2;
   const uint32_t stride = sizeof(VkDrawIndirectCommand);
   const uint64_t buffer = (UINT64_C(1) << 32) - (before_link + start) * stride;
   const uint8_t *first = f.cs.current;
   struct agx_draw draw = agx_draw_indirect(buffer);
   const uint64_t first_addr = hk_cs_current_addr(&f.cs);
   /* Room for one run only, so the list also has to move to the heap. */
   struct libagx_vdm_draw_span stack_spans[1];
   struct hk_vdm_span_list spans = {
      .spans = stack_spans,
      .stack_spans = stack_spans,
      .cap = ARRAY_SIZE(stack_spans),
   };
   const uint32_t next = hk_agx3_emit_indirect_multi_spans(
      &f.cmd, &draw, buffer, stride, start, start + count, NULL, &spans);

   CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
   CHECK(next == start + count);
   CHECK(f.cs.stats.cmds == count);
   CHECK(f.cs.chunk.cpu != f.stream_mem);
   CHECK(f.cs.stream_linked);
   CHECK(f.cs.chunk_only_linked);
   CHECK(!f.stream_bo.stream_linked);
   CHECK(f.cs.g17p_bind_tail.valid);

   uint64_t target;
   CHECK(agx_vdm_stream_link_core_unpack(
      f.dev.dev.chip, first + before_link * body_size,
      AGX_VDM_STREAM_LINK_CORE_LENGTH, &target));
   CHECK(target + AGX_G17P_VDM_USER_BASE == f.cs.chunk.gpu);

   /* Exactly one tail and selector precede the remaining draws. */
   const uint8_t *new_chunk = f.cs.chunk.cpu;
   CHECK(memcmp(new_chunk, f.cmd.state.gfx.g17p_bind_tail.tail.bytes,
                AGX_VDM_HAL200_BIND_TAIL_LENGTH) == 0);
   uint32_t selector = 0;
   const uint8_t *second = new_chunk + AGX_VDM_HAL200_BIND_TAIL_LENGTH;
   memcpy(&selector, second, sizeof(selector));
   CHECK(selector == f.cs.g17p_draw_state.offset);
   second += sizeof(selector);
   CHECK(f.cs.current == second + (count - before_link) * body_size);

   for (uint32_t i = 0; i < count; ++i) {
      const uint8_t *body = i < before_link
                               ? first + i * body_size
                               : second + (i - before_link) * body_size;
      struct agx_vdm_index_list_indirect_nonindexed_info decoded;
      CHECK(agx_vdm_index_list_indirect_nonindexed_unpack(f.dev.dev.chip, body,
                                                          body_size, &decoded));
      CHECK(decoded.primitive == AGX_PRIMITIVE_TRIANGLES);
      CHECK(decoded.indirect_buffer == buffer + (start + i) * stride);
   }

   /* Every record starts where the list says, and the one after the link
    * includes the bind tail. */
   CHECK(spans.count > 1 && spans.spans != stack_spans);
   uint32_t noted = 0;
   for (uint32_t s = 0; s < spans.count; ++s) {
      const struct libagx_vdm_draw_span *span = &spans.spans[s];
      CHECK(span->first == start + noted);
      for (uint32_t i = 0; i < span->count; ++i, ++noted) {
         const uint64_t expected =
            noted < before_link    ? first_addr + noted * body_size
            : noted == before_link ? f.cs.chunk.gpu
                                   : f.cs.chunk.gpu + (second - new_chunk) +
                                        (noted - before_link) * body_size;
         CHECK(span->base_addr + (uint64_t)i * span->stride == expected);
      }
   }
   CHECK(noted == count);
   if (spans.spans != stack_spans)
      free(spans.spans);

   fixture_fini(&f);
}

static void
test_indirect_multi_rollover_reemits_bind_tail(void)
{
   /* Leave exactly one reservation so the second record forces a link. */
   const size_t min_fit = HK_GFX_DRAW_RESERVATION + AGX_VDM_STREAM_LINK_LENGTH +
                          HK_CS_SPACE_PADDING;
   check_indirect_multi_rollover(HK_G17P_VDM_ROOT_SIZE,
                                 HK_G17P_VDM_ROOT_SIZE - min_fit, 3);
   /* Start with an empty 64 KiB chunk and force a link within one call. */
   check_indirect_multi_rollover(HK_CS_ROOT_SIZE, 0, 5000);
}

static void
test_indirect_count2_rollover_reemits_bind_tail_and_selector(void)
{
   struct bind_tail_fixture f;
   fixture_init(&f, 4096, 4096 - 1024);

   uint8_t *old_chunk = f.cs.chunk.cpu;
   hk_ensure_cs_has_space(&f.cmd, &f.cs, HK_GFX_DRAW_RESERVATION);
   CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
   CHECK(f.cs.chunk.cpu != old_chunk);
   CHECK(!f.cs.g17p_bind_tail.valid);

   CHECK(hk_g17p_reemit_bind_tail_after_link(&f.cmd, &f.cs, true, NULL));
   CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
   CHECK(f.cs.g17p_bind_tail.valid);

   const uint8_t *new_chunk = f.cs.chunk.cpu;
   CHECK(memcmp(new_chunk, f.cmd.state.gfx.g17p_bind_tail.tail.bytes,
                AGX_VDM_HAL200_BIND_TAIL_LENGTH) == 0);
   uint32_t selector = 0;
   memcpy(&selector, new_chunk + AGX_VDM_HAL200_BIND_TAIL_LENGTH, 4);
   CHECK(selector == f.cs.g17p_draw_state.offset);
   CHECK((size_t)((uint8_t *)f.cs.current - new_chunk) ==
         AGX_VDM_HAL200_BIND_TAIL_LENGTH + 4);

   /* Second call with valid bind tail must be a no-op. */
   uint8_t *after = f.cs.current;
   CHECK(hk_g17p_reemit_bind_tail_after_link(&f.cmd, &f.cs, true, NULL));
   CHECK(f.cs.current == after);

   fixture_fini(&f);
}

static void
test_robust_index_marks_stream_linked_and_invalidates_tail(void)
{
   struct bind_tail_fixture f;
   fixture_init(&f, 32768, 256);

   struct hk_robust_index_batch batch = {
      .chunk_size = 4,
      .capacity = 4,
      .jobs = {.cpu = f.main_mem, .gpu = f.main_bo.addr},
      .cs = &f.cs,
   };
   struct agx_draw draw = agx_draw_indexed_indirect(
      UINT64_C(0x600000), UINT64_C(0x700000), 64, AGX_INDEX_SIZE_U16, false);

   CHECK(!f.cs.stream_linked);
   CHECK(!f.stream_bo.stream_linked);
   CHECK(f.cs.g17p_bind_tail.valid);

   hk_emit_robust_index(&f.cmd, &f.cs, draw, AGX_PRIMITIVE_TRIANGLES, false,
                        &batch);

   CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
   CHECK(f.cs.stream_linked);
   CHECK(f.stream_bo.stream_linked);
   CHECK(!f.cs.g17p_bind_tail.valid);
   CHECK(batch.count == 1);

   fixture_fini(&f);
}

static void
test_external_vdm_links_clear_chunk_only_linked(void)
{
   /* 1. hk_g17p_queue_mesh_skip_link() clears chunk_only_linked. */
   {
      struct bind_tail_fixture f;
      fixture_init(&f, 32768, 256);

      struct hk_cs pre_cs = {
         .type = HK_CS_CDM,
         .cmd = &f.cmd,
         .g17p_mesh_skip_pending =
            {
               .jobs = {.cpu = f.main_mem, .gpu = f.main_bo.addr},
               .capacity = 4,
            },
      };
      f.cmd.current_cs.pre_gfx = &pre_cs;
      f.cs.stream_linked = true;
      f.cs.chunk_only_linked = true;

      uint8_t *patch_cpu = f.cs.current;
      uint64_t patch_addr = hk_cs_current_addr(&f.cs);
      f.cs.current += 32;

      hk_g17p_queue_mesh_skip_link(&f.cmd, &f.cs, patch_cpu, patch_addr,
                                   UINT64_C(0x600000), 0, 0, 0, 0);

      CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
      CHECK(f.cs.stream_linked);
      CHECK(!f.cs.chunk_only_linked);
      CHECK(f.stream_bo.stream_linked);
      CHECK(pre_cs.g17p_mesh_skip_pending.count == 1);

      f.cmd.current_cs.pre_gfx = NULL;
      fixture_fini(&f);
   }

   /* 2. hk_emit_robust_index() clears chunk_only_linked. */
   {
      struct bind_tail_fixture f;
      fixture_init(&f, 32768, 256);

      struct hk_robust_index_batch batch = {
         .chunk_size = 4,
         .capacity = 4,
         .jobs = {.cpu = f.main_mem, .gpu = f.main_bo.addr},
         .cs = &f.cs,
      };
      struct agx_draw draw = agx_draw_indexed_indirect(
         UINT64_C(0x600000), UINT64_C(0x700000), 64, AGX_INDEX_SIZE_U16, false);

      f.cs.stream_linked = true;
      f.cs.chunk_only_linked = true;

      hk_emit_robust_index(&f.cmd, &f.cs, draw, AGX_PRIMITIVE_TRIANGLES, false,
                           &batch);

      CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
      CHECK(f.cs.stream_linked);
      CHECK(!f.cs.chunk_only_linked);

      fixture_fini(&f);
   }

   /* 3. hk_agx3_close_dangling_bind_tail() clears chunk_only_linked. */
   {
      struct bind_tail_fixture f;
      fixture_init(&f, 256, 256 - 16);

      f.cs.stream_linked = true;
      f.cs.chunk_only_linked = true;

      hk_agx3_close_dangling_bind_tail(&f.cmd, &f.cs, true);

      CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
      CHECK(f.cs.stream_linked);
      CHECK(!f.cs.chunk_only_linked);

      fixture_fini(&f);
   }
}

static void
test_fs_ppp_inline_patch_and_header_parity(void)
{
   const enum agx_chip chips[] = {AGX_CHIP_G15G, AGX_CHIP_G16G, AGX_CHIP_G17P};
   const uint64_t progs[] = {
      UINT64_C(0x000000100040),
      UINT64_C(0x000080200080),
      UINT64_C(0x00ff40300fc0),
      UINT64_C(0x000000100040), /* cache hit */
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct bind_tail_fixture f;
      fixture_init(&f, 4096, 0);
      f.pdev.dev.chip = chips[c];
      f.dev.dev.chip = chips[c];
      f.cmd.uploader.vdm.map = f.main_mem;
      f.cmd.uploader.vdm.base = UINT64_C(0x00800000);
      f.cmd.uploader.vdm.vdm_alias = AGX_G17P_VDM_ALIAS_BASE + 0x1000;
      f.cmd.uploader.vdm.capacity = 256 * 1024;
      f.cmd.uploader.vdm.offset = 0;
      uint32_t vdm_base_compact = 0;
      CHECK(agx_g17p_vdm_alias_compact_inline(f.cmd.uploader.vdm.vdm_alias,
                                              &vdm_base_compact));

      struct hk_graphics_state *gfx = &f.cmd.state.gfx;
      gfx->g17p_bind_tail_memo.fs_fields = (struct agx_ppp_hal200_fragment_fields){
         .resource_counts = UINT32_C(0x00030000),
         .varying_table = UINT64_C(0x0000123456789000),
         .unknown_0c = UINT32_C(0x00000124),
         .stage_program = progs[0],
         .stage_program_template = UINT32_C(0x00000048),
         .flags = UINT32_C(0x00000005),
      };
      gfx->g17p_bind_tail_memo.fs_record_words[0] = 0;

      uint8_t out_buf[64];
      uint64_t first_record_gpu = 0;
      for (unsigned p = 0; p < ARRAY_SIZE(progs); ++p) {
         uint8_t *out = out_buf;
         const uint32_t off_before = f.cmd.uploader.vdm.offset;
         CHECK(hk_g17p_emit_fs_ppp_update(&f.cmd, &f.cs, &out, progs[p]));
         CHECK(out == out_buf + AGX_VDM_PPP_STATE_CORE_LENGTH);
         CHECK(f.cs.g17p_bind_tail.fs_program == progs[p]);
         CHECK(gfx->g17p_bind_tail_memo.fs_record_words[0] ==
               util_cpu_to_le32(AGX_PPP_HAL200_FS_HEADER));

         uint64_t decoded_ptr = 0;
         uint32_t decoded_words = 0;
         CHECK(agx_vdm_ppp_state_core_unpack(chips[c], out_buf,
                                             AGX_VDM_PPP_STATE_CORE_LENGTH,
                                             &decoded_ptr, &decoded_words));
         CHECK(decoded_words == AGX_PPP_HAL200_FS_LENGTH / 4u);

         struct agx_ppp_hal200_fragment_fields expected_fields =
            gfx->g17p_bind_tail_memo.fs_fields;
         expected_fields.stage_program = progs[p];
         struct agx_ppp_hal200_graphics_core expected_rec;
         CHECK(agx_ppp_hal200_fragment_core_pack(chips[c], &expected_fields,
                                                 &expected_rec));
         struct agx_vdm_ppp_state_core expected_ppp;
         CHECK(agx_vdm_ppp_state_core_pack(chips[c], decoded_ptr,
                                           expected_rec.length / 4u,
                                           &expected_ppp));
         CHECK(memcmp(out_buf, expected_ppp.bytes, expected_ppp.length) == 0);

         if (p == 0) {
            first_record_gpu = decoded_ptr;
            CHECK(f.cmd.uploader.vdm.offset > off_before);
         } else if (p == 3) {
            /* Repeat of progs[0] must hit PPP record cache without allocating. */
            CHECK(f.cmd.uploader.vdm.offset == off_before);
            CHECK(decoded_ptr == first_record_gpu);
         } else {
            CHECK(f.cmd.uploader.vdm.offset > off_before);
         }

         const uint32_t bo_off = (uint32_t)decoded_ptr - vdm_base_compact;
         CHECK(memcmp(f.main_mem + bo_off, expected_rec.bytes,
                      expected_rec.length) == 0);
      }

      /* Unaligned and out-of-range stage_program must fail cleanly. */
      uint8_t *out_err = out_buf;
      CHECK(!hk_g17p_emit_fs_ppp_update(&f.cmd, &f.cs, &out_err,
                                        UINT64_C(0x100041)));
      CHECK(!hk_g17p_emit_fs_ppp_update(&f.cmd, &f.cs, &out_err,
                                        UINT64_C(1) << 48));
      CHECK(out_err == out_buf);

      fixture_fini(&f);
   }
}

static void
test_ppp_record_cache_single_hash_slot(void)
{
   struct bind_tail_fixture f;
   fixture_init(&f, 4096, 0);

   const uint8_t rec_a[28] = {
      0x01, 0x02, 0x03, 0x04, 0x10, 0x20, 0x30, 0x40,
      0xaa, 0xbb, 0xcc, 0xdd, 0x11, 0x22, 0x33, 0x44,
      0x55, 0x66, 0x77, 0x88, 0x99, 0x00, 0xab, 0xcd,
      0xef, 0x01, 0x23, 0x45,
   };
   const uint8_t rec_b[8] = {0xde, 0xad, 0xbe, 0xef, 0x01, 0x02, 0x03, 0x04};

   uint32_t slot_a = HK_PPP_RECORD_CACHE_SIZE;
   uint64_t gpu = 0;
   /* Cold miss still returns exact hash slot for single-hash insert. */
   CHECK(!f.cmd.used_ppp_record_cache);
   CHECK(!hk_ppp_record_cache_lookup_slot(&f.cmd, rec_a, sizeof(rec_a),
                                          &slot_a, &gpu));
   CHECK(slot_a == hk_ppp_record_cache_slot(rec_a, sizeof(rec_a)));
   CHECK(slot_a < HK_PPP_RECORD_CACHE_SIZE);

   hk_ppp_record_cache_insert_slot(&f.cmd, slot_a, rec_a, sizeof(rec_a),
                                   UINT64_C(0x10000));
   CHECK(f.cmd.used_ppp_record_cache);

   uint32_t slot_a2 = HK_PPP_RECORD_CACHE_SIZE;
   CHECK(hk_ppp_record_cache_lookup_slot(&f.cmd, rec_a, sizeof(rec_a),
                                         &slot_a2, &gpu));
   CHECK(slot_a2 == slot_a && gpu == UINT64_C(0x10000));

   uint64_t gpu_wrapper = 0;
   CHECK(hk_ppp_record_cache_lookup(&f.cmd, rec_a, sizeof(rec_a), &gpu_wrapper));
   CHECK(gpu_wrapper == UINT64_C(0x10000));

   /* Second record inserts via slot and hits cleanly. */
   uint32_t slot_b = HK_PPP_RECORD_CACHE_SIZE;
   CHECK(!hk_ppp_record_cache_lookup_slot(&f.cmd, rec_b, sizeof(rec_b),
                                          &slot_b, &gpu));
   CHECK(slot_b == hk_ppp_record_cache_slot(rec_b, sizeof(rec_b)));
   hk_ppp_record_cache_insert_slot(&f.cmd, slot_b, rec_b, sizeof(rec_b),
                                   UINT64_C(0x20000));
   CHECK(hk_ppp_record_cache_lookup(&f.cmd, rec_b, sizeof(rec_b), &gpu_wrapper));
   CHECK(gpu_wrapper == UINT64_C(0x20000));

   /* Invalid lengths fail closed with out-of-range slot. */
   uint32_t bad_slot = 0;
   CHECK(!hk_ppp_record_cache_lookup_slot(&f.cmd, rec_a, 0, &bad_slot, &gpu));
   CHECK(bad_slot == HK_PPP_RECORD_CACHE_SIZE);
   CHECK(!hk_ppp_record_cache_lookup_slot(&f.cmd, rec_a,
                                          HK_PPP_RECORD_MAX_BYTES + 1,
                                          &bad_slot, &gpu));
   CHECK(bad_slot == HK_PPP_RECORD_CACHE_SIZE);

   fixture_fini(&f);
}

static void
test_emit_native_bind_tail_dyn_gen_match(void)
{
   struct bind_tail_fixture f;
   fixture_init(&f, 4096, 0);
   f.cmd.uploader.vdm.map = f.main_mem;
   f.cmd.uploader.vdm.base = UINT64_C(0x00800000);
   f.cmd.uploader.vdm.vdm_alias = AGX_G17P_VDM_ALIAS_BASE + 0x1000;
   f.cmd.uploader.vdm.capacity = 256 * 1024;
   f.cmd.uploader.vdm.offset = 0;

   struct hk_graphics_state *gfx = &f.cmd.state.gfx;
   struct vk_dynamic_graphics_state *dyn = &f.cmd.vk.dynamic_graphics_state;
   struct hk_g17p_prepared_bind_tail *prepared = &gfx->g17p_bind_tail;

   struct hk_api_shader *vs_api =
      calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
   struct hk_api_shader *fs_api =
      calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 0));
   struct hk_linked_shader linked_fs = {0};
   CHECK(vs_api != NULL && fs_api != NULL);
   vs_api->vk.stage = MESA_SHADER_VERTEX;
   vs_api->variants[HK_VS_VARIANT_HW].compiled = true;
   fs_api->vk.stage = MESA_SHADER_FRAGMENT;
   fs_api->variants[0].compiled = true;
   gfx->shaders[MESA_SHADER_VERTEX] = vs_api;
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs_api;
   gfx->linked[MESA_SHADER_FRAGMENT] = &linked_fs;

   const uint64_t fs_prog0 = UINT64_C(0x000000200040);
   const uint64_t fs_prog1 = UINT64_C(0x000000200080);
   dyn->ds.stencil.front.reference = 0x2a;
   dyn->ds.stencil.back.reference = 0x3b;
   dyn->rs.depth_bias.enable = false;
   gfx->object_type = AGX_OBJECT_TYPE_TRIANGLE;

   prepared->shaders[MESA_SHADER_VERTEX] = vs_api;
   prepared->shaders[MESA_SHADER_FRAGMENT] = fs_api;
   prepared->linked_fs = &linked_fs;
   prepared->fragment_shader = &fs_api->variants[0];
   prepared->fragment_program = fs_prog0;
   prepared->object_type = AGX_OBJECT_TYPE_TRIANGLE;
   prepared->cull_word = UINT32_C(0x00010000);
   prepared->stencil_ref = hk_g17p_pack_stencil_ref(dyn);
   prepared->stencil_masks = hk_g17p_pack_stencil_masks(&f.cmd);
   prepared->depth_bias_enable = hk_g17p_depth_bias_enabled(&f.cmd);
   hk_g17p_bind_tail_dyn_capture(dyn, &gfx->g17p_bind_tail_dyn);

   gfx->g17p_bind_tail_memo.fs = &fs_api->variants[0];
   gfx->g17p_bind_tail_memo.hw_vs = &vs_api->variants[HK_VS_VARIANT_HW];
   gfx->g17p_bind_tail_memo.fs_fields = (struct agx_ppp_hal200_fragment_fields){
      .resource_counts = UINT32_C(0x00010000),
      .varying_table = UINT64_C(0x0000001000000000),
      .stage_program = fs_prog0,
      .stage_program_template = UINT32_C(0x00000040),
   };
   struct agx_ppp_hal200_graphics_core init_fs_rec;
   CHECK(agx_ppp_hal200_fragment_core_pack(AGX_CHIP_G17P,
                                           &gfx->g17p_bind_tail_memo.fs_fields,
                                           &init_fs_rec));
   memcpy(gfx->g17p_bind_tail_memo.fs_record_words, init_fs_rec.bytes,
          sizeof(gfx->g17p_bind_tail_memo.fs_record_words));
   gfx->g17p_bind_tail_memo.cull_word = prepared->cull_word;
   gfx->g17p_bind_tail_memo.stencil_ref = prepared->stencil_ref;
   gfx->g17p_bind_tail_memo.stencil_masks = prepared->stencil_masks;
   gfx->g17p_bind_tail_memo.depth_bias_enable = prepared->depth_bias_enable;
   gfx->g17p_bind_tail_memo.viewport_valid = true;

   f.cs.g17p_bind_tail.fs_program = fs_prog0;
   f.cs.g17p_bind_tail.cull_word = prepared->cull_word;
   f.cs.g17p_bind_tail.stencil_ref = prepared->stencil_ref;
   f.cs.g17p_bind_tail.stencil_masks = prepared->stencil_masks;
   f.cs.g17p_bind_tail.depth_bias_enable = prepared->depth_bias_enable;

   uint8_t out_buf[128];
   uint8_t *out = out_buf;
   bool tail_emitted = true;

   /* 1. Identical state with dyn_gen_match: elides tail completely (0 bytes). */
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, true,
                                       &tail_emitted));
   CHECK(!tail_emitted && out == out_buf);

   /* 2. CS has stale fs_program while prepared matches and dyn_gen_match is
    * true: skips redundant state_matches + stencil/depth_bias packing and
    * emits only the 8-byte FS PPP update. */
   f.cs.g17p_bind_tail.fs_program = fs_prog1;
   out = out_buf;
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, true,
                                       &tail_emitted));
   CHECK(!tail_emitted);
   CHECK(out == out_buf + AGX_VDM_PPP_STATE_CORE_LENGTH);
   CHECK(f.cs.g17p_bind_tail.fs_program == fs_prog0);

   /* 3. Advance dyn->generation and change stencil reference: !dyn_gen_match
    * repacks stencil_ref and emits only the 8-byte PRIMARY_FACE PPP update. */
   dyn->ds.stencil.front.reference = 0x77;
   dyn->generation++;
   out = out_buf;
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, true,
                                       &tail_emitted));
   CHECK(!tail_emitted);
   CHECK(out == out_buf + AGX_VDM_PPP_STATE_CORE_LENGTH);
   CHECK(prepared->dynamic_generation == dyn->generation);
   CHECK(prepared->stencil_ref == hk_g17p_pack_stencil_ref(dyn));
   CHECK(f.cs.g17p_bind_tail.stencil_ref == prepared->stencil_ref);

   /* 4. Immediate repeat with matching dyn->generation elides everything. */
   out = out_buf;
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, true,
                                       &tail_emitted));
   CHECK(!tail_emitted && out == out_buf);

   free(vs_api);
   free(fs_api);
   fixture_fini(&f);
}

static void
test_g17p_bind_tail_cache_multi_pso_and_invalidation(void)
{
   struct bind_tail_fixture f;
   fixture_init(&f, 4096, 0);
   f.dev.dev.shader_base = UINT64_C(0x100000000);
   f.dev.dev.params.num_clusters_total = 1;
   f.cmd.uploader.vdm.map = f.main_mem;
   f.cmd.uploader.vdm.base = UINT64_C(0x00800000);
   f.cmd.uploader.vdm.vdm_alias = AGX_G17P_VDM_ALIAS_BASE + 0x1000;
   f.cmd.uploader.vdm.capacity = 256 * 1024;
   f.cmd.uploader.vdm.offset = 0;

   uint8_t *ioto_mem = calloc(1, 64 * 1024);
   CHECK(ioto_mem != NULL);
   struct agx_va arena_va = {.addr = f.dev.dev.shader_base + 0x20000,
                             .size_B = 64 * 1024};
   struct agx_bo arena_bo = {
      .dev = &f.dev.dev, .va = &arena_va, .size = 64 * 1024, .refcnt = 1};
   struct agx_va shader_va = {.addr = f.dev.dev.shader_base + 0x40000,
                              .size_B = 4096};
   struct agx_bo shader_bo = {
      .dev = &f.dev.dev, .va = &shader_va, .size = 4096, .refcnt = 1};
   f.cmd.ioto = (struct hk_ioto_arena){
      .bo = &arena_bo,
      .map = ioto_mem,
      .base = arena_va.addr,
      .capacity = 64 * 1024,
   };

   struct hk_graphics_state *gfx = &f.cmd.state.gfx;
   struct vk_dynamic_graphics_state *dyn = &f.cmd.vk.dynamic_graphics_state;
   gfx->g17p_bind_tail.valid = false;
   gfx->g17p_bind_tail_memo.valid = false;
   f.cs.g17p_bind_tail.valid = false;

   struct hk_api_shader *vs_a =
      calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
   struct hk_api_shader *fs_a =
      calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 0));
   struct hk_api_shader *vs_b =
      calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
   struct hk_api_shader *fs_b =
      calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 0));
   CHECK(vs_a && fs_a && vs_b && fs_b);

   struct hk_linked_shader linked_fs_a = {0};
   struct hk_linked_shader linked_fs_b = {0};
   struct hk_api_shader *vss[2] = {vs_a, vs_b};
   struct hk_api_shader *fss[2] = {fs_a, fs_b};
   struct hk_linked_shader *lfs[2] = {&linked_fs_a, &linked_fs_b};
   for (unsigned i = 0; i < 2; ++i) {
      vss[i]->vk.stage = MESA_SHADER_VERTEX;
      vss[i]->variants[HK_VS_VARIANT_HW].compiled = true;
      vss[i]->variants[HK_VS_VARIANT_HW].info.stage = MESA_SHADER_VERTEX;
      vss[i]->variants[HK_VS_VARIANT_HW].b.info.stage = MESA_SHADER_VERTEX;
      vss[i]->variants[HK_VS_VARIANT_HW].info.uvs.size = 4 + i * 4;

      fss[i]->vk.stage = MESA_SHADER_FRAGMENT;
      fss[i]->variants[0].compiled = true;
      fss[i]->variants[0].info.stage = MESA_SHADER_FRAGMENT;
      fss[i]->variants[0].b.info.stage = MESA_SHADER_FRAGMENT;
      fss[i]->variants[0].b.info.depth_layout = FRAG_DEPTH_LAYOUT_UNCHANGED;
      fss[i]->variants[0].b.info.agx3_uniform_halfs_valid = true;

      lfs[i]->b.bo = &shader_bo;
      lfs[i]->b.entry_offset = 0x80 + i * 0x100;
      lfs[i]->b.size = 256;
      lfs[i]->b.nr_gprs = 16;
      lfs[i]->b.g17p_compiler_d_valid = true;
      lfs[i]->b.g17p_compiler_d = 16;
   }

   gfx->render.cr.width = 128;
   gfx->render.cr.height = 128;
   gfx->render.area = (VkRect2D){.extent = {128, 128}};
   gfx->render.layer_count = 1;
   gfx->render.g17p_rt0_layout_supported = true;
   gfx->render.tilebuffer = (struct agx_tilebuffer_layout){
      .tile_size = 32 * 32,
      .sample_size_B = 8,
      .nr_samples = 1,
      .max_sample_size_B = 64,
      .max_samples_per_tile = 2048,
      .max_bytes_per_tile = 32768,
   };
   gfx->object_type = AGX_OBJECT_TYPE_TRIANGLE;
   gfx->topology = AGX_PRIMITIVE_TRIANGLES;

   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   dyn->vp.viewport_count = 1;
   dyn->vp.viewports[0] = (VkViewport){
      .x = 0.0f,
      .y = 0.0f,
      .width = 128.0f,
      .height = 128.0f,
      .minDepth = 0.0f,
      .maxDepth = 1.0f,
   };
   dyn->vp.scissor_count = 1;
   dyn->vp.scissors[0] = (VkRect2D){.extent = {128, 128}};
   dyn->rs.line.width = 1.0f;
   dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   dyn->rs.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
   dyn->ms.rasterization_samples = 1;

   uint8_t tail_a1[128], tail_a2[128], tail_b1[128], tail_b2[128], tail_b3[128];
   uint8_t *out;
   bool tail_emitted = false;

   /* 1. PSO A build: allocates VDM state and populates g17p_bind_tail_cache. */
   gfx->shaders[MESA_SHADER_VERTEX] = vs_a;
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs_a;
   gfx->linked[MESA_SHADER_FRAGMENT] = &linked_fs_a;
   out = tail_a1;
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, false,
                                       &tail_emitted));
   CHECK(tail_emitted && out - tail_a1 == AGX_VDM_HAL200_BIND_TAIL_LENGTH);
   const uint32_t vdm_after_a1 = f.cmd.uploader.vdm.offset;
   CHECK(vdm_after_a1 > 0 && gfx->g17p_bind_tail_cache_gen != 0);

   /* 2. Switch to PSO B: misses cache, builds and caches PSO B. */
   gfx->shaders[MESA_SHADER_VERTEX] = vs_b;
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs_b;
   gfx->linked[MESA_SHADER_FRAGMENT] = &linked_fs_b;
   out = tail_b1;
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, false,
                                       &tail_emitted));
   CHECK(tail_emitted && out - tail_b1 == AGX_VDM_HAL200_BIND_TAIL_LENGTH);
   const uint32_t vdm_after_b1 = f.cmd.uploader.vdm.offset;
   CHECK(vdm_after_b1 > vdm_after_a1);

   /* 3. Switch back to PSO A: Case A EXACT HIT in g17p_bind_tail_cache ->
    * ZERO VDM pool allocation and byte-for-byte identical tail bytes! */
   gfx->shaders[MESA_SHADER_VERTEX] = vs_a;
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs_a;
   gfx->linked[MESA_SHADER_FRAGMENT] = &linked_fs_a;
   out = tail_a2;
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, false,
                                       &tail_emitted));
   CHECK(tail_emitted && out - tail_a2 == AGX_VDM_HAL200_BIND_TAIL_LENGTH);
   CHECK(f.cmd.uploader.vdm.offset == vdm_after_b1);
   CHECK(memcmp(tail_a1, tail_a2, AGX_VDM_HAL200_BIND_TAIL_LENGTH) == 0);

   /* 4. Switch to PSO B with changed cull_mode: Case B STRUCTURAL HIT clones
    * and patches only the cull record and re-inserts the new variant. */
   gfx->shaders[MESA_SHADER_VERTEX] = vs_b;
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs_b;
   gfx->linked[MESA_SHADER_FRAGMENT] = &linked_fs_b;
   dyn->rs.cull_mode = VK_CULL_MODE_FRONT_BIT;
   dyn->generation++;
   out = tail_b2;
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, false,
                                       &tail_emitted));
   CHECK(tail_emitted && out - tail_b2 == AGX_VDM_HAL200_BIND_TAIL_LENGTH);
   const uint32_t vdm_after_b2 = f.cmd.uploader.vdm.offset;
   CHECK(vdm_after_b2 > vdm_after_b1);
   CHECK(gfx->g17p_bind_tail_dyn.cull_mode == VK_CULL_MODE_FRONT_BIT);

   /* Revisiting PSO A (back to BACK_BIT) and then PSO B (FRONT_BIT) both hit
    * Case A exact with zero extra VDM pool growth! */
   gfx->shaders[MESA_SHADER_VERTEX] = vs_a;
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs_a;
   gfx->linked[MESA_SHADER_FRAGMENT] = &linked_fs_a;
   dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   dyn->generation++;
   out = tail_a2;
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, false,
                                       &tail_emitted));
   CHECK(f.cmd.uploader.vdm.offset == vdm_after_b2);
   CHECK(memcmp(tail_a1, tail_a2, AGX_VDM_HAL200_BIND_TAIL_LENGTH) == 0);

   gfx->shaders[MESA_SHADER_VERTEX] = vs_b;
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs_b;
   gfx->linked[MESA_SHADER_FRAGMENT] = &linked_fs_b;
   dyn->rs.cull_mode = VK_CULL_MODE_FRONT_BIT;
   dyn->generation++;
   out = tail_b3;
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, false,
                                       &tail_emitted));
   CHECK(f.cmd.uploader.vdm.offset == vdm_after_b2);
   CHECK(memcmp(tail_b2, tail_b3, AGX_VDM_HAL200_BIND_TAIL_LENGTH) == 0);

   /* 5. Negative: viewport change MUST miss cache and rebuild fresh VDM state. */
   gfx->shaders[MESA_SHADER_VERTEX] = vs_a;
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs_a;
   gfx->linked[MESA_SHADER_FRAGMENT] = &linked_fs_a;
   dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   dyn->vp.viewports[0].width = 64.0f;
   dyn->generation++;
   out = tail_a2;
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, false,
                                       &tail_emitted));
   const uint32_t vdm_after_vp = f.cmd.uploader.vdm.offset;
   CHECK(vdm_after_vp > vdm_after_b2);

   /* 6. Negative: conservative rasterization change MUST miss cache. */
   dyn->vp.viewports[0].width = 128.0f;
   dyn->rs.conservative_mode = VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT;
   dyn->generation++;
   out = tail_a2;
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, false,
                                       &tail_emitted));
   const uint32_t vdm_after_cr = f.cmd.uploader.vdm.offset;
   CHECK(vdm_after_cr > vdm_after_vp);
   dyn->rs.conservative_mode = VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT;
   dyn->generation++;

   /* 6b. Disabled stencil test with changed stencil reference: must NOT alias
    * the old stencil_ref entry (which would break prepared->stencil_ref parity
    * with hk_g17p_pack_stencil_ref(dyn) on a subsequent incremental draw).
    * First draw with reference=0x42 takes Case B (clones & patches), follow-up
    * allow_incremental=true draw with unchanged dyn->generation succeeds with
    * zero spurious PRIMARY_FACE emit, and revisiting reference=0x42 hits Case A
    * exact with zero VDM allocation. */
   dyn->ds.stencil.test_enable = false;
   dyn->ds.stencil.front.reference = 0x42;
   dyn->generation++;
   gfx->g17p_bind_tail.valid = false;
   out = tail_a2;
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, false,
                                       &tail_emitted));
   const uint32_t vdm_after_sref = f.cmd.uploader.vdm.offset;
   CHECK(vdm_after_sref > vdm_after_cr);
   CHECK(gfx->g17p_bind_tail.stencil_ref == hk_g17p_pack_stencil_ref(dyn));
   CHECK(f.cs.g17p_bind_tail.stencil_ref == gfx->g17p_bind_tail.stencil_ref);

   /* Follow-up incremental draw while reference == 0x42 and dyn->generation is
    * unchanged (force prepared_matched == false via descriptor_generation):
    * must hit the dyn_gen_match assert cleanly with 0 PPP bytes emitted. */
   gfx->descriptors.generation++;
   out = tail_a2;
   tail_emitted = true;
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, true,
                                       &tail_emitted));
   CHECK(!tail_emitted && out == tail_a2);
   CHECK(f.cmd.uploader.vdm.offset == vdm_after_sref);

   /* Revisit reference == 0x42 after forcing prepared miss: hits Case A exact
    * with 0 VDM bytes allocated. */
   gfx->g17p_bind_tail.valid = false;
   out = tail_a2;
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, false,
                                       &tail_emitted));
   CHECK(f.cmd.uploader.vdm.offset == vdm_after_sref);
   dyn->ds.stencil.front.reference = 0;
   dyn->generation++;

   /* 6c. Negative (pass-merged unmasked depth_att.vk_format): with
    * active_depth == false (depth_att.iview == NULL or inactive) and
    * depth_bias enabled, changing raw render.depth_att.vk_format MUST miss
    * g17p_bind_tail_cache and rebuild with updated depth_bias_raw. */
   dyn->rs.depth_bias.enable = true;
   dyn->rs.depth_bias.constant_factor = 2.0f;
   dyn->rs.depth_bias.slope_factor = 1.0f;
   dyn->generation++;
   gfx->render.depth_att.iview = NULL;
   gfx->render.depth_att.vk_format = VK_FORMAT_D16_UNORM;
   gfx->g17p_bind_tail.valid = false;
   gfx->g17p_bind_tail_memo.valid = false;
   out = tail_a2;
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, false,
                                       &tail_emitted));
   const uint32_t vdm_after_db16 = f.cmd.uploader.vdm.offset;
   CHECK(vdm_after_db16 > vdm_after_sref);
   uint8_t dbias_d16[AGX_DEPTH_BIAS_LENGTH];
   memcpy(dbias_d16, gfx->g17p_bind_tail.depth_bias[0], sizeof(dbias_d16));

   gfx->render.depth_att.vk_format = VK_FORMAT_D32_SFLOAT;
   gfx->g17p_bind_tail.valid = false;
   gfx->g17p_bind_tail_memo.valid = false;
   out = tail_a2;
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, false,
                                       &tail_emitted));
   const uint32_t vdm_after_db32 = f.cmd.uploader.vdm.offset;
   CHECK(vdm_after_db32 > vdm_after_db16);
   CHECK(memcmp(dbias_d16, gfx->g17p_bind_tail.depth_bias[0],
                sizeof(dbias_d16)) != 0);
   dyn->rs.depth_bias.enable = false;
   gfx->render.depth_att.vk_format = VK_FORMAT_UNDEFINED;
   dyn->generation++;

   /* 7. Negative: O(1) hk_gfx_invalidate_bind_tail_cache() drops all cached
    * entries so revisiting PSO A rebuilds cleanly. */
   const uint32_t gen_before = gfx->g17p_bind_tail_cache_gen;
   hk_gfx_invalidate_bind_tail_cache(gfx);
   CHECK(gfx->g17p_bind_tail_cache_gen != gen_before);
   gfx->g17p_bind_tail.valid = false;
   gfx->g17p_bind_tail_memo.valid = false;
   f.cs.g17p_bind_tail.valid = false;
   out = tail_a2;
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, false,
                                       &tail_emitted));
   CHECK(f.cmd.uploader.vdm.offset > vdm_after_db32);

   hk_g17p_linked_graphics_cache_finish(&f.dev, &linked_fs_a);
   hk_g17p_linked_graphics_cache_finish(&f.dev, &linked_fs_b);
   free(vs_a);
   free(fs_a);
   free(vs_b);
   free(fs_b);
   free(ioto_mem);
   fixture_fini(&f);
   printf("PASS test_g17p_bind_tail_cache_multi_pso_and_invalidation\n");
}

static uint32_t
tail_pair_offset(const uint8_t *tail_bytes, unsigned pair_idx)
{
   uint32_t le_val = 0;
   memcpy(&le_val, tail_bytes + 4 + 8 * pair_idx, sizeof(le_val));
   return util_le32_to_cpu(le_val);
}

static void
test_zero_clone_bind_tail_and_depth_bias_decoupling(void)
{
   struct bind_tail_fixture f;
   fixture_init(&f, 4096, 0);
   f.dev.dev.shader_base = UINT64_C(0x100000000);
   f.dev.dev.params.num_clusters_total = 1;
   f.cmd.uploader.vdm.map = f.main_mem;
   f.cmd.uploader.vdm.base = UINT64_C(0x00800000);
   f.cmd.uploader.vdm.vdm_alias = AGX_G17P_VDM_ALIAS_BASE + 0x1000;
   f.cmd.uploader.vdm.capacity = 256 * 1024;
   f.cmd.uploader.vdm.offset = 0;

   uint8_t *ioto_mem = calloc(1, 64 * 1024);
   CHECK(ioto_mem != NULL);
   struct agx_va arena_va = {.addr = f.dev.dev.shader_base + 0x20000,
                             .size_B = 64 * 1024};
   struct agx_bo arena_bo = {
      .dev = &f.dev.dev, .va = &arena_va, .size = 64 * 1024, .refcnt = 1};
   struct agx_va shader_va = {.addr = f.dev.dev.shader_base + 0x40000,
                              .size_B = 4096};
   struct agx_bo shader_bo = {
      .dev = &f.dev.dev, .va = &shader_va, .size = 4096, .refcnt = 1};
   f.cmd.ioto = (struct hk_ioto_arena){
      .bo = &arena_bo,
      .map = ioto_mem,
      .base = arena_va.addr,
      .capacity = 64 * 1024,
   };

   struct hk_graphics_state *gfx = &f.cmd.state.gfx;
   struct vk_dynamic_graphics_state *dyn = &f.cmd.vk.dynamic_graphics_state;
   gfx->g17p_bind_tail.valid = false;
   gfx->g17p_bind_tail_memo.valid = false;
   f.cs.g17p_bind_tail.valid = false;

   struct hk_api_shader *vs_a =
      calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
   struct hk_api_shader *fs_a =
      calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 0));
   CHECK(vs_a && fs_a);
   vs_a->vk.stage = MESA_SHADER_VERTEX;
   vs_a->variants[HK_VS_VARIANT_HW].compiled = true;
   vs_a->variants[HK_VS_VARIANT_HW].info.stage = MESA_SHADER_VERTEX;
   vs_a->variants[HK_VS_VARIANT_HW].b.info.stage = MESA_SHADER_VERTEX;
   vs_a->variants[HK_VS_VARIANT_HW].info.uvs.size = 4;

   fs_a->vk.stage = MESA_SHADER_FRAGMENT;
   fs_a->variants[0].compiled = true;
   fs_a->variants[0].info.stage = MESA_SHADER_FRAGMENT;
   fs_a->variants[0].b.info.stage = MESA_SHADER_FRAGMENT;
   fs_a->variants[0].b.info.depth_layout = FRAG_DEPTH_LAYOUT_UNCHANGED;
   fs_a->variants[0].b.info.agx3_uniform_halfs_valid = true;

   struct hk_linked_shader linked_fs_a = {0};
   linked_fs_a.b.bo = &shader_bo;
   linked_fs_a.b.entry_offset = 0x80;
   linked_fs_a.b.size = 256;
   linked_fs_a.b.nr_gprs = 16;
   linked_fs_a.b.g17p_compiler_d_valid = true;
   linked_fs_a.b.g17p_compiler_d = 16;

   gfx->shaders[MESA_SHADER_VERTEX] = vs_a;
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs_a;
   gfx->linked[MESA_SHADER_FRAGMENT] = &linked_fs_a;
   gfx->render.cr.width = 128;
   gfx->render.cr.height = 128;
   gfx->render.area = (VkRect2D){.extent = {128, 128}};
   gfx->render.layer_count = 1;
   gfx->render.depth_att.vk_format = VK_FORMAT_D32_SFLOAT;
   gfx->render.g17p_rt0_layout_supported = true;
   gfx->render.tilebuffer = (struct agx_tilebuffer_layout){
      .tile_size = 32 * 32,
      .sample_size_B = 8,
      .nr_samples = 1,
      .max_sample_size_B = 64,
      .max_samples_per_tile = 2048,
      .max_bytes_per_tile = 32768,
   };
   gfx->object_type = AGX_OBJECT_TYPE_TRIANGLE;
   gfx->topology = AGX_PRIMITIVE_TRIANGLES;

   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   dyn->vp.viewport_count = 1;
   dyn->vp.viewports[0] = (VkViewport){
      .width = 128.0f, .height = 128.0f, .minDepth = 0.0f, .maxDepth = 1.0f,
   };
   dyn->vp.scissor_count = 1;
   dyn->vp.scissors[0] = (VkRect2D){.extent = {128, 128}};
   dyn->rs.line.width = 1.0f;
   dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   dyn->rs.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
   dyn->rs.depth_bias.enable = true;
   dyn->rs.depth_bias.constant_factor = 1.0f;
   dyn->rs.depth_bias.slope_factor = 1.0f;
   dyn->rs.depth_bias.clamp = 0.0f;
   dyn->ms.rasterization_samples = 1;

   uint8_t tail0[128], tail1[128], tail2[128];
   uint8_t *out = tail0;
   bool tail_emitted = false;

   /* Initial build populates g17p_bind_tail_cache with contiguous state block. */
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, false,
                                       &tail_emitted));
   CHECK(tail_emitted);
   const uint32_t base_state_compact = gfx->g17p_bind_tail_memo.state_compact;
   const uint8_t *base_state_cpu = gfx->g17p_bind_tail_memo.state_cpu;
   const uint32_t base_state_size = gfx->g17p_bind_tail_memo.state_size;
   const uint64_t base_fs_prog = gfx->g17p_bind_tail.fragment_program;
   const uint32_t vdm_after_init = f.cmd.uploader.vdm.offset;
   CHECK(base_state_size >= 128);

   /* 1. Numeric depth_bias factor decoupling: changing constant/slope/clamp on
    * the same depth format hits g17p_bind_tail_cache with ZERO VDM alloc,
    * appends updated 12B depth_bias to cs->depth_bias, and updates
    * g17p_bind_tail_dyn. */
   dyn->rs.depth_bias.constant_factor = 2.5f;
   dyn->rs.depth_bias.slope_factor = 1.75f;
   dyn->rs.depth_bias.clamp = 0.25f;
   dyn->generation++;
   const size_t dbias_size_before = f.cs.depth_bias.size;
   out = tail1;
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, false,
                                       &tail_emitted));
   CHECK(tail_emitted);
   CHECK(f.cmd.uploader.vdm.offset == vdm_after_init);
   CHECK(memcmp(tail0, tail1, AGX_VDM_HAL200_BIND_TAIL_LENGTH) == 0);
   CHECK(f.cs.depth_bias.size == dbias_size_before + AGX_DEPTH_BIAS_LENGTH);
   CHECK(gfx->g17p_bind_tail_dyn.depth_bias_constant_raw == fui(2.5f));
   CHECK(gfx->g17p_bind_tail_dyn.depth_bias_slope_raw == fui(1.75f));
   CHECK(gfx->g17p_bind_tail_dyn.depth_bias_clamp_raw == fui(0.25f));
   const uint32_t expect_db[3] = {
      util_cpu_to_le32(fui(2.5f / hk_depth_bias_factor(
                                     VK_FORMAT_D32_SFLOAT, false,
                                     VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT))),
      util_cpu_to_le32(fui(1.75f)),
      util_cpu_to_le32(fui(0.25f)),
   };
   CHECK(memcmp(gfx->g17p_bind_tail.depth_bias[0], expect_db,
                sizeof(expect_db)) == 0);

   /* 2. Zero-clone structural patch on cull_mode change: allocates ONLY a
    * 64B-aligned standalone cull record (< base_state_size), keeps pairs 0..6
    * and state_compact/state_cpu unchanged, and patches only pair 7. */
   dyn->rs.cull_mode = VK_CULL_MODE_FRONT_BIT;
   dyn->generation++;
   gfx->g17p_bind_tail.valid = false;
   out = tail1;
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, false,
                                       &tail_emitted));
   CHECK(tail_emitted);
   const uint32_t vdm_after_cull = f.cmd.uploader.vdm.offset;
   CHECK(vdm_after_cull > vdm_after_init);
   CHECK(vdm_after_cull - vdm_after_init < base_state_size);
   CHECK(gfx->g17p_bind_tail_memo.state_compact == base_state_compact);
   CHECK(gfx->g17p_bind_tail_memo.state_cpu == base_state_cpu);
   for (unsigned p = 0; p < 7; ++p)
      CHECK(tail_pair_offset(tail1, p) == tail_pair_offset(tail0, p));
   CHECK(tail_pair_offset(tail1, 7) != tail_pair_offset(tail0, 7));

   /* 3. Streaming 8 distinct FS programs via zero-clone memo path: each
    * allocates < base_state_size, patches only pair 1, and skips 4-way cache
    * re-insert so revisiting original base_fs_prog still hits Case A exact
    * with ZERO VDM bytes allocated! */
   dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   dyn->generation++;
   for (unsigned i = 0; i < 8; ++i) {
      const uint32_t vdm_before = f.cmd.uploader.vdm.offset;
      const uint64_t stream_fs = base_fs_prog + (uint64_t)(i + 1) * 0x40u;
      CHECK(hk_g17p_build_native_bind_tail(&f.cmd, &f.cs, &gfx->g17p_bind_tail,
                                           stream_fs));
      const uint32_t vdm_delta = f.cmd.uploader.vdm.offset - vdm_before;
      CHECK(vdm_delta > 0 && vdm_delta < base_state_size);
      CHECK(gfx->g17p_bind_tail_memo.state_compact == base_state_compact);
      CHECK(gfx->g17p_bind_tail.fragment_program == stream_fs);
   }

   /* Revisit original PSO with base_fs_prog and BACK_BIT: Case A exact hit! */
   gfx->g17p_bind_tail.valid = false;
   const uint32_t vdm_before_revisit = f.cmd.uploader.vdm.offset;
   out = tail2;
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, false,
                                       &tail_emitted));
   CHECK(tail_emitted);
   CHECK(f.cmd.uploader.vdm.offset == vdm_before_revisit);
   CHECK(memcmp(tail0, tail2, AGX_VDM_HAL200_BIND_TAIL_LENGTH) == 0);

   /* 4. Full-clone fallback after zero-clone patch: first patch pair 7 via
    * zero-clone, then enable m5_superset.tracking and rebuild via memo path ->
    * allocates full base_state_size and reconstructs all 8 contiguous pairs
    * relative to the new state_compact (never stale delta on standalone pair 7). */
   dyn->rs.cull_mode = VK_CULL_MODE_NONE;
   dyn->generation++;
   CHECK(hk_g17p_build_native_bind_tail(&f.cmd, &f.cs, &gfx->g17p_bind_tail,
                                        base_fs_prog));
   CHECK(gfx->g17p_bind_tail_memo.state_compact == base_state_compact);
   CHECK(tail_pair_offset(gfx->g17p_bind_tail.tail.bytes, 7) !=
         base_state_compact + 0x6cu);

   f.cmd.m5_superset.tracking = true;
   f.cmd.m5_superset.cs = &f.cs;
   const uint32_t vdm_before_clone = f.cmd.uploader.vdm.offset;
   CHECK(hk_g17p_build_native_bind_tail(&f.cmd, &f.cs, &gfx->g17p_bind_tail,
                                        base_fs_prog + 0x400u));
   f.cmd.m5_superset.tracking = false;
   f.cmd.m5_superset.cs = NULL;
   CHECK(f.cmd.uploader.vdm.offset - vdm_before_clone >= base_state_size);
   const uint32_t cloned_group = gfx->g17p_bind_tail_memo.state_compact;
   CHECK(cloned_group != base_state_compact);
   CHECK(tail_pair_offset(gfx->g17p_bind_tail.tail.bytes, 0) ==
         cloned_group + AGX_G17P_BIND_GROUP_BYTES +
            (uint32_t)gfx->g17p_bind_tail_memo.viewport_length);
   CHECK(tail_pair_offset(gfx->g17p_bind_tail.tail.bytes, 1) ==
         cloned_group + 0x00u);
   CHECK(tail_pair_offset(gfx->g17p_bind_tail.tail.bytes, 2) ==
         cloned_group + 0x1cu);
   CHECK(tail_pair_offset(gfx->g17p_bind_tail.tail.bytes, 3) ==
         cloned_group + 0x30u);
   CHECK(tail_pair_offset(gfx->g17p_bind_tail.tail.bytes, 4) ==
         cloned_group + 0x4cu);
   CHECK(tail_pair_offset(gfx->g17p_bind_tail.tail.bytes, 5) ==
         cloned_group + AGX_G17P_BIND_GROUP_BYTES);
   CHECK(tail_pair_offset(gfx->g17p_bind_tail.tail.bytes, 6) ==
         cloned_group + 0x60u);
   CHECK(tail_pair_offset(gfx->g17p_bind_tail.tail.bytes, 7) ==
         cloned_group + 0x6cu);

   /* 5. Negative: disabling depth_bias_enable MUST miss bind-tail cache. */
   dyn->rs.depth_bias.enable = false;
   dyn->generation++;
   gfx->g17p_bind_tail.valid = false;
   gfx->g17p_bind_tail_memo.valid = false;
   const uint32_t vdm_before_db_off = f.cmd.uploader.vdm.offset;
   out = tail2;
   CHECK(hk_g17p_emit_native_bind_tail(&f.cmd, &f.cs, &out, false, false,
                                       &tail_emitted));
   CHECK(f.cmd.uploader.vdm.offset - vdm_before_db_off >= base_state_size);

   hk_g17p_linked_graphics_cache_finish(&f.dev, &linked_fs_a);
   free(vs_a);
   free(fs_a);
   free(ioto_mem);
   fixture_fini(&f);
   printf("PASS test_zero_clone_bind_tail_and_depth_bias_decoupling\n");
}

int
main(void)
{
   test_close_dangling_bind_tail();
   test_close_dangling_bind_tail_full_stream();
   test_indirect_record_rollover_reemits_bind_tail();
   test_indirect_multi_rollover_reemits_bind_tail();
   test_indirect_count2_rollover_reemits_bind_tail_and_selector();
   test_robust_index_marks_stream_linked_and_invalidates_tail();
   test_external_vdm_links_clear_chunk_only_linked();
   test_fs_ppp_inline_patch_and_header_parity();
   test_ppp_record_cache_single_hash_slot();
   test_emit_native_bind_tail_dyn_gen_match();
   test_g17p_bind_tail_cache_multi_pso_and_invalidation();
   test_zero_clone_bind_tail_and_depth_bias_decoupling();
   return 0;
}
