/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "hk_cmd_buffer.h"
#include "hk_frame_anatomy.h"

void *
hk_cmd_buffer_emit_cs_jump(struct hk_cmd_buffer *cmd, void *current,
                           uint64_t target, bool vdm)
{
   return current;
}

void
hk_cmd_buffer_move_sparse_sites(struct hk_cmd_buffer *cmd,
                                const void *from, const void *from_end,
                                uint8_t *to, size_t skip)
{
}

bool
hk_drm_attachment_set_add(struct hk_drm_attachment_set *set,
                          uint64_t pointer, uint64_t size)
{
   return true;
}

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         return 1;                                                             \
      }                                                                        \
   } while (0)

static int
test_shader_hash(void)
{
   const uint32_t binary[] = {5, 0xabc, 17};
   const uint32_t replacement[] = {5, 0xabc, 18};
   struct hk_shader shader = {.code_ptr = binary, .code_size = sizeof(binary)};
   struct hk_cs cs = {.type = HK_CS_CDM};
   hk_shader_init_anatomy_hash(&shader, binary, false);
   CHECK(!shader.anatomy_hash_valid && !shader.anatomy_hash);
   hk_frame_anatomy_note_fs(&cs, &shader);

   /* The uncached device-init path and the cached path emit identical records. */
   char original[512], cached[512], expected[32];
   hk_frame_anatomy_format_compute(original, sizeof(original), NULL, 1, 0, 0,
                                   &cs, false, 0);
   const uint32_t hash = _mesa_hash_data(binary, sizeof(binary));
   snprintf(expected, sizeof(expected), " cs=%08x:d1:", hash);
   CHECK(strstr(original, expected));
   hk_shader_init_anatomy_hash(&shader, binary, true);
   CHECK(shader.anatomy_hash_valid && shader.anatomy_hash == hash);

   /* A sampled submit must not need to read the uploaded code again. */
   shader.code_ptr = NULL;
   hk_frame_anatomy_format_compute(cached, sizeof(cached), NULL, 1, 0, 0,
                                   &cs, false, 0);
   CHECK(!strcmp(cached, original));

   /* Zero is a valid hash. */
   shader.anatomy_hash = 0;
   hk_frame_anatomy_format_compute(cached, sizeof(cached), NULL, 1, 0, 0,
                                   &cs, false, 0);
   CHECK(strstr(cached, " cs=00000000:d1:"));

   /* A copied shader with a different program must use the new binary. */
   struct hk_shader layout = shader;
   layout.code_ptr = replacement;
   hk_shader_init_anatomy_hash(&layout, replacement, true);
   CHECK(layout.anatomy_hash_valid);
   CHECK(layout.anatomy_hash == _mesa_hash_data(replacement, sizeof(replacement)));
   hk_shader_init_anatomy_hash(&layout, NULL, true);
   CHECK(!layout.anatomy_hash_valid);

   shader.code_size = 0;
   hk_shader_init_anatomy_hash(&shader, NULL, true);
   CHECK(!shader.anatomy_hash_valid);
   hk_frame_anatomy_format_compute(cached, sizeof(cached), NULL, 1, 0, 0,
                                   &cs, false, 0);
   CHECK(strstr(cached, " cs=00000000:d1:"));
   return 0;
}

static int
test_rt_ops(void)
{
   enum { NONE, CLEAR, LOAD, STORE };
   const VkAttachmentLoadOp load = VK_ATTACHMENT_LOAD_OP_LOAD;
   const VkAttachmentLoadOp clear = VK_ATTACHMENT_LOAD_OP_CLEAR;
   const VkAttachmentLoadOp any = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
   const VkAttachmentStoreOp store = VK_ATTACHMENT_STORE_OP_STORE;
   const VkAttachmentStoreOp discard = VK_ATTACHMENT_STORE_OP_DONT_CARE;
#define OPS(...) hk_frame_anatomy_encode_op(true, __VA_ARGS__)
   const struct {
      uint8_t bg, eot;
      const char *expected;
   } cases[] = {
      {OPS(LOAD, load, store), OPS(STORE, load, store), "LS:LS"},
      {OPS(CLEAR, clear, store), OPS(STORE, clear, store), "CS:CS"},
      {OPS(CLEAR, clear, discard), OPS(NONE, clear, discard), "C-:CD"},
      {OPS(NONE, any, VK_ATTACHMENT_STORE_OP_NONE),
       OPS(NONE, any, VK_ATTACHMENT_STORE_OP_NONE), "--:DN"},
      /* The background is of a pass that discards the attachment, the end of
       * tile of a later one that continues it and stores. */
      {OPS(NONE, any, discard), OPS(STORE, load, store), "-S:DS"},
      /* The driver left out the store. */
      {OPS(NONE, load, store), 0, "--:LS"},
      {0, 0, "??:??"},
   };
#undef OPS
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      char shown[HK_FA_RT_OPS_SIZE];
      hk_frame_anatomy_format_rt_ops(shown, cases[i].bg, cases[i].eot);
      CHECK(!strcmp(shown, cases[i].expected));
   }
   return 0;
}

int
main(void)
{
   CHECK(test_shader_hash() == 0);
   CHECK(test_rt_ops() == 0);

   /* 1. Ordinary compute stream: rq=0 m5_rq=0 and no M5 RT phase tags. */
   struct hk_cs plain = {0};
   plain.stats.cmds = 2;
   plain.stats.calls = 2;
   char buf[1024];
   hk_frame_anatomy_format_compute(buf, sizeof(buf), NULL, 1, 0, 0, &plain,
                                   false, 0);
   CHECK(strstr(buf, " rq=0 m5_rq=0 ") != NULL);
   CHECK(strstr(buf, "m5_rt_trace_rays=") == NULL);
   CHECK(strstr(buf, "m5_rt_inline_rq=") == NULL);
   CHECK(strstr(buf, "m5_as_build=") == NULL);
   CHECK(strstr(buf, "m5_as_update=") == NULL);
   CHECK(strstr(buf, "strong_tails=") == NULL);
   CHECK(strstr(buf, "bar_in=") == NULL);
   CHECK(strstr(buf, "bar_ro=") == NULL);
   CHECK(strstr(buf, "bar_flush=") == NULL);
   CHECK(strstr(buf, " rt=1") == NULL);

   /* Classic AS work may carry neither an RQ table nor M5 phase counts. */
   plain.as_build = true;
   hk_frame_anatomy_format_compute(buf, sizeof(buf), NULL, 1, 0, 0, &plain,
                                   false, 0);
   CHECK(strstr(buf, " rq=0 m5_rq=0 ") != NULL);
   CHECK(strstr(buf, " rt=1 as_build=1") != NULL);
   plain.as_build = false;

   /* 2. M5 native ray-query + TraceRays stream (gen1_native_rq == false):
    * rq=1 and m5_rq=1 must both be set, and TraceRays must not double-count
    * as inline ray queries. */
   struct hk_cs m5_tr = {0};
   m5_tr.m5_native_rq = true;
   m5_tr.stats.cmds = 3;
   m5_tr.stats.calls = 3;
   m5_tr.stats.flushes = 1;
   m5_tr.anatomy_m5_strong_tails = 2;
   hk_frame_anatomy_note_m5_rt(&m5_tr, true, true, 0);
   hk_frame_anatomy_note_m5_rt(&m5_tr, true, false, 0);
   hk_frame_anatomy_note_m5_rt(&m5_tr, false, true, 0);
   CHECK(m5_tr.anatomy_m5_rt_trace_rays == 2);
   CHECK(m5_tr.anatomy_m5_rt_inline_rq == 1);
   CHECK(m5_tr.anatomy_m5_as_build == 0);
   CHECK(m5_tr.anatomy_m5_as_update == 0);

   hk_frame_anatomy_format_compute(buf, sizeof(buf), NULL, 2, 0, 1, &m5_tr,
                                   false, 0);
   CHECK(strstr(buf, " rq=1 m5_rq=1 ") != NULL);
   CHECK(strstr(buf, " m5_rt_trace_rays=2") != NULL);
   CHECK(strstr(buf, " flushes=1 ") != NULL);
   CHECK(strstr(buf, " m5_strong_tails=2") != NULL);
   CHECK(strstr(buf, " m5_rt_inline_rq=1") != NULL);
   CHECK(strstr(buf, "m5_as_build=") == NULL);
   CHECK(strstr(buf, "m5_as_update=") == NULL);

   /* 3. M5 AS build and update phase tracking (including precomp dispatches). */
   struct hk_cmd_buffer cmd = {0};
   struct hk_cs as_cs = {0};
   as_cs.cmd = &cmd;
   cmd.state.anatomy_as_mode = HK_FA_AS_MODE_BUILD;
   hk_frame_anatomy_note_m5_rt(&as_cs, false, false, cmd.state.anatomy_as_mode);
   hk_frame_anatomy_note_precomp(&as_cs, 7, agx_1d(64));
   cmd.state.anatomy_as_mode = HK_FA_AS_MODE_UPDATE;
   hk_frame_anatomy_note_m5_rt(&as_cs, false, false, cmd.state.anatomy_as_mode);
   cmd.state.anatomy_as_mode = HK_FA_AS_MODE_BUILD | HK_FA_AS_MODE_UPDATE;
   hk_frame_anatomy_note_precomp(&as_cs, 8, agx_1d(32));
   CHECK(as_cs.anatomy_m5_as_build == 3);
   CHECK(as_cs.anatomy_m5_as_update == 2);

   hk_frame_anatomy_format_compute(buf, sizeof(buf), NULL, 3, 0, 2, &as_cs,
                                   false, 0);
   CHECK(strstr(buf, " rq=0 m5_rq=0 ") != NULL);
   CHECK(strstr(buf, " m5_as_build=3") != NULL);
   CHECK(strstr(buf, " m5_as_update=2") != NULL);

   /* 4. Merging two compute streams preserves m5_native_rq and sums all 4
    * M5 RT phase counters. */
   uint8_t a_bytes[64] = {0}, b_bytes[64] = {0};
   struct hk_cs a = {0}, b = {0};
   a.cmd = &cmd;
   a.type = HK_CS_CDM;
   a.start = a.current = a_bytes;
   a.end = a_bytes + sizeof(a_bytes);
   a.anatomy_m5_as_build = 2;
   a.anatomy_m5_rt_inline_rq = 1;
   a.anatomy_m5_strong_tails = 1;
   a.anatomy_strong_tails = 3;
   a.anatomy_bar_in = 2;
   a.anatomy_bar_reads_only = 1;
   a.anatomy_bar_flush_alias = 1;
   a.anatomy_api_barriers = 1;
   a.anatomy_api_img = 1;
   a.anatomy_api_src = 0x1;

   b.cmd = &cmd;
   b.type = HK_CS_CDM;
   b.start = b.current = b_bytes;
   b.end = b_bytes + sizeof(b_bytes);
   b.m5_native_rq = true;
   b.anatomy_m5_rt_trace_rays = 3;
   b.anatomy_m5_rt_inline_rq = 4;
   b.anatomy_m5_as_build = 1;
   b.anatomy_m5_as_update = 5;
   b.anatomy_m5_strong_tails = 2;
   b.anatomy_strong_tails = 4;
   b.anatomy_bar_in = 5;
   b.anatomy_bar_reads_only = 2;
   b.anatomy_bar_flush_images = 2;
   b.anatomy_bar_flush_other = 1;
   b.anatomy_api_barriers = 6;
   b.anatomy_api_mem = 6;
   b.anatomy_api_src = 0x2;

   a.placement_ops = 128;
   a.pack_dispatches = 1;
   b.sib_indirect = true;
   hk_cs_merge_cdm_until(&a, &b, b.current);
   CHECK(a.pack_dispatches == 1);
   CHECK(a.placement_ops == 0);
   CHECK(a.m5_native_rq);
   CHECK(a.anatomy_m5_rt_trace_rays == 3);
   CHECK(a.anatomy_m5_rt_inline_rq == 5);
   CHECK(a.anatomy_m5_as_build == 3);
   CHECK(a.anatomy_m5_as_update == 5);
   CHECK(a.anatomy_m5_strong_tails == 3);

   /* The flushes of a merged stream only compare with its barriers if both
    * streams' barriers are carried over. */
   CHECK(a.anatomy_strong_tails == 7);
   CHECK(a.anatomy_bar_in == 7);
   CHECK(a.anatomy_api_barriers == 7);
   CHECK(a.anatomy_api_mem == 6 && a.anatomy_api_img == 1);
   CHECK(a.anatomy_api_src == 0x3);
   hk_frame_anatomy_format_compute(buf, sizeof(buf), NULL, 4, 0, 0, &a, false,
                                   0);
   CHECK(strstr(buf, " strong_tails=7 bar_in=7 bar_ro=3 "
                     "bar_flush=alias:1,images:2,other:1") != NULL);

   printf("hk frame anatomy m5 rt tagging: ok\n");
   return 0;
}
