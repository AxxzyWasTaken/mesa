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

#undef NDEBUG
#include <assert.h>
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
   f->dummy_vs = calloc(1, sizeof(struct hk_api_shader) +
                              sizeof(struct hk_shader));
   CHECK(f->stream_mem && f->streams_mem && f->main_mem && f->dummy_vs);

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
   const uint32_t next = hk_agx3_emit_indirect_multi(
      &f.cmd, &draw, buffer, stride, start, start + count, NULL);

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

int
main(void)
{
   test_close_dangling_bind_tail();
   test_close_dangling_bind_tail_full_stream();
   test_indirect_record_rollover_reemits_bind_tail();
   test_indirect_multi_rollover_reemits_bind_tail();
   test_indirect_count2_rollover_reemits_bind_tail_and_selector();
   test_robust_index_marks_stream_linked_and_invalidates_tail();
   return 0;
}
