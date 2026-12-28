/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * GPU-built AGX3+ graphics Device Generated Commands (libagx_build_dgc_vdm_batch)
 * tests:
 *  A. Host-simulated kernel coverage: count=0/1/<max/==max/>max/multi-WG,
 *     conditional rendering predicate (pred x inverted), heterogeneous 4-job
 *     batch (direct-push, GPU-local root copy + VB + SEQUENCE_INDEX, HAL200
 *     7-dw & HAL300 6-dw FS PPP, lazy-twin own_roots_out, AGX3D RAW32 relocs,
 *     and multi-slice seq_offset > 0).
 *  B. End-to-end HK_LAZY_TWIN_SITE_AGX3_DGC_FS submit-time atomic 8-byte
 *     fs_desc patching under the no-op DRM shim across G16G (M4), G17P
 *     (A18 Pro), G17S (M5), and G18G (M6): zero dead libagx_dgc_root entries,
 *     no-op before custom-border flip, atomic swap after flip, shared-roots
 *     reuse + direct-push/own-roots upgrade, post-patch VDM+PPP verification,
 *     and simultaneous-use idempotency.
 *  C. BeamNG-scale 995-call / ~77,610-sequence recording test exercising
 *     HK_DGC_VDM_BATCH_DESCS auto-flush and verifying O(1) CPU-mapped upload
 *     memory per call.
 */

#undef NDEBUG
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_abi.h"
#include "aurora/lib/agx_ioto_load_core.h"
#include "aurora/lib/agx_ppp_hal200_graphics_core.h"
#include "aurora/lib/agx_ppp_hal300_graphics_core.h"
#include "aurora/lib/agx_vdm_barrier_core.h"
#include "aurora/lib/agx_vdm_decode_core.h"
#include "aurora/lib/agx_vdm_index_list_core.h"
#include "aurora/lib/agx_vdm_state_core.h"
#include "aurora/lib/agx_vdm_state_update_core.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_generated_commands_shaders.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "libagx/generated_commands.h"
#include "util/os_time.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s: %s\n", __FILE__, __LINE__,           \
                 test_name, #cond);                                            \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static const char *test_name = "setup";

/*
 * #version 450
 * layout(set = 0, binding = 0) uniform texture2D tex0;
 * layout(set = 0, binding = 1) uniform sampler samp0;
 * layout(location = 0) in vec4 color;
 * layout(push_constant) uniform Push {
 *    vec4 scale;
 *    uint sequence;
 *    uint pad0;
 *    uint pad1;
 *    uint pad2;
 *    vec4 tint;
 * } push;
 * layout(location = 0) out vec4 out_color;
 * void main()
 * {
 *    out_color = texture(sampler2D(tex0, samp0), color.xy) * push.tint;
 * }
 */
static const uint32_t sampled_tint_fragment_code[] = {
   0x07230203, 0x00010600, 0x0008000b, 0x00000024, 0x00000000, 0x00020011,
   0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x000a000f, 0x00000004,
   0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000c, 0x00000010,
   0x00000015, 0x0000001d, 0x00030010, 0x00000004, 0x00000007, 0x00040047,
   0x00000009, 0x0000001e, 0x00000000, 0x00040047, 0x0000000c, 0x00000021,
   0x00000000, 0x00040047, 0x0000000c, 0x00000022, 0x00000000, 0x00040047,
   0x00000010, 0x00000021, 0x00000001, 0x00040047, 0x00000010, 0x00000022,
   0x00000000, 0x00040047, 0x00000015, 0x0000001e, 0x00000000, 0x00030047,
   0x0000001b, 0x00000002, 0x00050048, 0x0000001b, 0x00000000, 0x00000023,
   0x00000000, 0x00050048, 0x0000001b, 0x00000001, 0x00000023, 0x00000010,
   0x00050048, 0x0000001b, 0x00000002, 0x00000023, 0x00000014, 0x00050048,
   0x0000001b, 0x00000003, 0x00000023, 0x00000018, 0x00050048, 0x0000001b,
   0x00000004, 0x00000023, 0x0000001c, 0x00050048, 0x0000001b, 0x00000005,
   0x00000023, 0x00000020, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
   0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007,
   0x00000006, 0x00000004, 0x00040020, 0x00000008, 0x00000003, 0x00000007,
   0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x00090019, 0x0000000a,
   0x00000006, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001,
   0x00000000, 0x00040020, 0x0000000b, 0x00000000, 0x0000000a, 0x0004003b,
   0x0000000b, 0x0000000c, 0x00000000, 0x0002001a, 0x0000000e, 0x00040020,
   0x0000000f, 0x00000000, 0x0000000e, 0x0004003b, 0x0000000f, 0x00000010,
   0x00000000, 0x0003001b, 0x00000012, 0x0000000a, 0x00040020, 0x00000014,
   0x00000001, 0x00000007, 0x0004003b, 0x00000014, 0x00000015, 0x00000001,
   0x00040017, 0x00000016, 0x00000006, 0x00000002, 0x00040015, 0x0000001a,
   0x00000020, 0x00000000, 0x0008001e, 0x0000001b, 0x00000007, 0x0000001a,
   0x0000001a, 0x0000001a, 0x0000001a, 0x00000007, 0x00040020, 0x0000001c,
   0x00000009, 0x0000001b, 0x0004003b, 0x0000001c, 0x0000001d, 0x00000009,
   0x00040015, 0x0000001e, 0x00000020, 0x00000001, 0x0004002b, 0x0000001e,
   0x0000001f, 0x00000005, 0x00040020, 0x00000020, 0x00000009, 0x00000007,
   0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
   0x00000005, 0x0004003d, 0x0000000a, 0x0000000d, 0x0000000c, 0x0004003d,
   0x0000000e, 0x00000011, 0x00000010, 0x00050056, 0x00000012, 0x00000013,
   0x0000000d, 0x00000011, 0x0004003d, 0x00000007, 0x00000017, 0x00000015,
   0x0007004f, 0x00000016, 0x00000018, 0x00000017, 0x00000017, 0x00000000,
   0x00000001, 0x00050057, 0x00000007, 0x00000019, 0x00000013, 0x00000018,
   0x00050041, 0x00000020, 0x00000021, 0x0000001d, 0x0000001f, 0x0004003d,
   0x00000007, 0x00000022, 0x00000021, 0x00050085, 0x00000007, 0x00000023,
   0x00000019, 0x00000022, 0x0003003e, 0x00000009, 0x00000023, 0x000100fd,
   0x00010038,
};

static void *
alloc_aligned_zero(size_t align, size_t size)
{
   void *p = NULL;
   const size_t alloc_size = size ? ALIGN_POT(size, align) : align;
   CHECK(posix_memalign(&p, align, alloc_size) == 0 && p != NULL);
   memset(p, 0, alloc_size);
   return p;
}

static uint64_t
decode_ldimm_long_pair(const uint8_t *code, uint32_t offset, uint64_t dest_lo,
                       uint64_t dest_hi)
{
   uint64_t w0 = 0, w1 = 0;
   memcpy(&w0, code + offset, 8);
   memcpy(&w1, code + offset + 8, 8);
   const uint64_t mask = agx_ioto_load_ldimm_long_immediate(~0u);
   CHECK((w0 & ~mask) == dest_lo);
   CHECK((w1 & ~mask) == dest_hi);

   uint32_t lo = 0, hi = 0;
   for (unsigned b = 0; b < 32; ++b) {
      if ((w0 & agx_ioto_load_ldimm_long_immediate(1u << b)) != 0)
         lo |= 1u << b;
      if ((w1 & agx_ioto_load_ldimm_long_immediate(1u << b)) != 0)
         hi |= 1u << b;
   }
   return (uint64_t)lo | ((uint64_t)hi << 32);
}

static void
run_wgs(const uint64_t *descs, const struct libagx_dgc_vdm_wg *wgs,
        uint32_t wg_count)
{
   for (uint32_t wg = 0; wg < wg_count; ++wg)
      libagx_build_dgc_vdm_wg_host(descs, wgs, wg_count, wg);
}

struct host_seq {
   uint32_t scale[4];
   uint32_t pad0;
   uint32_t tint[4];
   VkBindVertexBufferIndirectCommandEXT vb;
   VkDrawIndirectCommand draw;
   VkDrawIndexedIndirectCommand draw_indexed;
};

static void
build_host_vdm_template(enum agx_chip chip, bool with_vs, bool with_fs,
                        bool indexed, uint32_t *tmpl_out,
                        uint32_t *record_dwords_out, uint32_t *vs_off_out,
                        uint32_t *vs_raw_tmpl_out, uint32_t *fs_ppp_off_out,
                        uint32_t *ind_off_out)
{
   uint8_t *dst = (uint8_t *)tmpl_out;
   uint32_t pos = 0;
   *vs_off_out = UINT32_MAX;
   *vs_raw_tmpl_out = 0;
   *fs_ppp_off_out = UINT32_MAX;

   if (with_vs) {
      struct agx_vdm_state_update upd;
      const struct agx_vdm_state_update_template_info tinfo = {
         .pipeline = 0x40,
         .raw_state_load_count_12 = 1,
         .raw_state_load_count_18 = 2,
         .raw_vs_output_count_0 = 1,
         .raw_vs_output_count_2 = 1,
         .variant = AGX_VDM_STATE_UPDATE_TEMPLATE_00,
         .raw_active_context_selector = UINT32_MAX,
      };
      CHECK(agx_vdm_state_update_template_pack(chip, &tinfo, &upd));
      *vs_off_out = pos / 4u + 2u;
      *vs_raw_tmpl_out = tinfo.raw_state_load_count_18 << 3;
      memcpy(dst + pos, upd.bytes, upd.length);
      pos += upd.length;
   }

   if (with_fs) {
      *fs_ppp_off_out = pos / 4u;
      memset(dst + pos, 0, AGX_VDM_PPP_STATE_CORE_LENGTH);
      pos += AGX_VDM_PPP_STATE_CORE_LENGTH;
   }

   const enum agx_chip draw_chip = agx_vdm_index_list_record_chip(chip);
   const uint32_t body_off = pos;
   if (indexed) {
      struct agx_vdm_index_list_indirect_indexed enc;
      const struct agx_vdm_index_list_indirect_indexed_info info = {
         .primitive = 0x6, /* triangles */
         .restart_enable = false,
         .index_size = AGX_VDM_INDEX_LIST_INDEX_SIZE_U16,
         .index_buffer = 0x100000000ull,
         .indirect_buffer = 0x123400000ull,
         .restart_index = 0xffff,
         .index_buffer_size_word = 63,
      };
      CHECK(agx_vdm_index_list_indirect_indexed_pack(draw_chip, &info, &enc));
      memcpy(dst + pos, enc.bytes, enc.length);
      pos += enc.length;
      *ind_off_out = body_off / 4u + 4u;
   } else {
      struct agx_vdm_index_list_indirect_nonindexed enc;
      const struct agx_vdm_index_list_indirect_nonindexed_info info = {
         .primitive = 0x6,
         .indirect_buffer = 0x123400000ull,
      };
      CHECK(agx_vdm_index_list_indirect_nonindexed_pack(draw_chip, &info, &enc));
      memcpy(dst + pos, enc.bytes, enc.length);
      pos += enc.length;
      *ind_off_out = body_off / 4u + 1u;
   }

   CHECK((pos % 4u) == 0);
   *record_dwords_out = pos / 4u;
}

static void
test_host_counts_and_conditional(void)
{
   test_name = "host: counts, multi-WG, conditional rendering";

   const uint32_t max_counts[] = {5, 5, 5, 5, 64, 65, 256, 300};
   const uint32_t raw_counts[] = {0, 1, 3, 15, 64, 65, 256, 300};

   for (unsigned tc = 0; tc < ARRAY_SIZE(max_counts); ++tc) {
      const uint32_t max_c = max_counts[tc];
      const uint32_t raw_c = raw_counts[tc];
      const uint32_t eff_c = MIN2(max_c, raw_c);

      struct host_seq *seqs = calloc(max_c, sizeof(*seqs));
      CHECK(seqs != NULL);
      for (uint32_t i = 0; i < max_c; ++i) {
         seqs[i].scale[0] = 0x1000u + i;
         seqs[i].draw = (VkDrawIndirectCommand){3u + i, 1u, i, 0u};
      }

      uint32_t vdm_tmpl[40] = {0};
      uint32_t rec_dw = 0, vs_off = 0, vs_raw = 0, fs_off = 0, ind_off = 0;
      build_host_vdm_template(AGX_CHIP_G16G, true, false, false, vdm_tmpl,
                              &rec_dw, &vs_off, &vs_raw, &fs_off, &ind_off);

      const uint32_t total_wgs = DIV_ROUND_UP(max_c, LIBAGX_DGC_VDM_SEQS_PER_WG);
      const uint32_t chunk_seqs = MIN2(max_c, LIBAGX_DGC_VDM_SEQS_PER_WG);
      const uint32_t chunk_vdm_stride_B = (uint32_t)ALIGN_POT(
         (size_t)chunk_seqs * rec_dw * 4u + 8u, 16u);
      const size_t sub_vdm_bytes = (size_t)total_wgs * chunk_vdm_stride_B;

      uint8_t vs_tmpl[64];
      memset(vs_tmpl, 0xaa, sizeof(vs_tmpl));
      uint8_t *vs_out = alloc_aligned_zero(64, (size_t)max_c * 64u);
      uint8_t *sub_vdm = alloc_aligned_zero(16, sub_vdm_bytes);
      memset(sub_vdm, 0x55, sub_vdm_bytes);

      const uint64_t dest_lo = agx_ioto_load_ldimm_long_dest(4);
      const uint64_t dest_hi = agx_ioto_load_ldimm_long_dest(6);
      uint32_t count_val = raw_c;
      const uint64_t sub_vdm_compact = 0x0000000100000000ull;
      const uint64_t return_compact = 0x0000001234567890ull;

      struct libagx_dgc_vdm_desc desc = {
         .in_buffer = (uintptr_t)seqs,
         .count_buffer = (uintptr_t)&count_val,
         .vdm_template = (uintptr_t)vdm_tmpl,
         .sub_vdm = (uintptr_t)sub_vdm,
         .sub_vdm_compact = sub_vdm_compact,
         .return_link_compact = return_compact,
         .vs_ioto_template = (uintptr_t)vs_tmpl,
         .vs_ioto_out = (uintptr_t)vs_out,
         .in_stride_B = sizeof(*seqs),
         .action_offset_B = offsetof(struct host_seq, draw),
         .param_offset_B = offsetof(VkDrawIndirectCommand, firstVertex),
         .max_count = max_c,
         .vdm_record_dwords = rec_dw,
         .vdm_vs_pipe_word_off = vs_off,
         .vdm_vs_pipe_raw_tmpl = vs_raw,
         .vdm_fs_ppp_word_off = UINT32_MAX,
         .vdm_indirect_word_off = ind_off,
         .chunk_vdm_stride_B = chunk_vdm_stride_B,
         .vs_ioto_copy_dwords = sizeof(vs_tmpl) / 4u,
         .vs_ioto_stride_B = 64u,
         .vs_reloc_count = 2u,
         .vs_relocs =
            {
               {
                  .dest_lo = dest_lo,
                  .dest_hi = dest_hi,
                  .delta = offsetof(struct host_seq, scale),
                  .offset = 8,
                  .kind = LIBAGX_DGC_IOTO_RELOC_DIRECT_PUSH,
               },
               {
                  .dest_lo = dest_lo,
                  .dest_hi = dest_hi,
                  .delta = 0,
                  .offset = 24,
                  .kind = LIBAGX_DGC_IOTO_RELOC_DRAW_PARAMS,
               },
            },
      };

      struct libagx_dgc_vdm_wg wgs[16];
      CHECK(total_wgs <= ARRAY_SIZE(wgs));
      for (uint32_t w = 0; w < total_wgs; ++w)
         wgs[w] = (struct libagx_dgc_vdm_wg){
            .job_idx = 0, .seq_base = w * LIBAGX_DGC_VDM_SEQS_PER_WG};

      const uint64_t descs[1] = {(uintptr_t)&desc};
      run_wgs(descs, wgs, total_wgs);

      if (eff_c == 0u) {
         struct agx_vdm_decoded_record link;
         CHECK(agx_vdm_decode_one(AGX_CHIP_G16G, sub_vdm, 8u, &link));
         CHECK(link.kind == AGX_VDM_RECORD_STREAM_LINK);
         CHECK(link.data.stream_link.target == return_compact);
      } else {
         const uint32_t active_wgs =
            DIV_ROUND_UP(eff_c, LIBAGX_DGC_VDM_SEQS_PER_WG);
         for (uint32_t w = 0; w < active_wgs; ++w) {
            const uint32_t base = w * LIBAGX_DGC_VDM_SEQS_PER_WG;
            const uint32_t n = MIN2(eff_c - base, LIBAGX_DGC_VDM_SEQS_PER_WG);
            const uint8_t *chunk = sub_vdm + (size_t)w * chunk_vdm_stride_B;
            for (uint32_t j = 0; j < n; ++j) {
               const uint32_t i = base + j;
               const uint8_t *prog = vs_out + (size_t)i * 64u;
               CHECK(decode_ldimm_long_pair(prog, 8, dest_lo, dest_hi) ==
                     (uintptr_t)&seqs[i].scale[0]);
               CHECK(decode_ldimm_long_pair(prog, 24, dest_lo, dest_hi) ==
                     (uintptr_t)&seqs[i].draw.firstVertex);

               const uint8_t *vdm = chunk + (size_t)j * rec_dw * 4u;
               struct agx_vdm_decoded_record r0, r1;
               CHECK(agx_vdm_decode_one(AGX_CHIP_G16G, vdm, rec_dw * 4u, &r0));
               CHECK(r0.kind == AGX_VDM_RECORD_STATE_UPDATE);
               CHECK(r0.data.state_update.pipeline == (uintptr_t)prog);
               CHECK(agx_vdm_decode_one(AGX_CHIP_G16G, vdm + r0.length,
                                        rec_dw * 4u - r0.length, &r1));
               CHECK(r1.kind == AGX_VDM_RECORD_INDEX_LIST_INDIRECT_NONINDEXED);
               CHECK(r1.data.index_list_indirect_nonindexed.indirect_buffer ==
                     (uintptr_t)&seqs[i].draw);
            }
            struct agx_vdm_decoded_record link;
            CHECK(agx_vdm_decode_one(
               AGX_CHIP_G16G, chunk + (size_t)n * rec_dw * 4u, 8u, &link));
            CHECK(link.kind == AGX_VDM_RECORD_STREAM_LINK);
            const uint64_t expected_target =
               (w + 1u == active_wgs)
                  ? return_compact
                  : (sub_vdm_compact + (uint64_t)(w + 1u) * chunk_vdm_stride_B);
            CHECK(link.data.stream_link.target == expected_target);
         }
      }

      /* Conditional rendering matrix (pred = 0/1 x inverted = 0/1) on small case. */
      if (tc == 2) {
         struct agx_vdm_decoded_record link;
         for (uint32_t pred = 0; pred <= 1; ++pred) {
            for (uint32_t inv = 0; inv <= 1; ++inv) {
               const bool active = (pred != 0) != (inv != 0);
               memset(sub_vdm, 0x55, sub_vdm_bytes);
               memset(vs_out, 0x33, (size_t)max_c * 64u);
               uint32_t pred_val = pred;
               desc.predicate_buffer = (uintptr_t)&pred_val;
               desc.predicate_inverted = inv;
               run_wgs(descs, wgs, total_wgs);

               const uint32_t expect_c = active ? eff_c : 0u;
               CHECK(agx_vdm_decode_one(
                  AGX_CHIP_G16G, sub_vdm + (size_t)expect_c * rec_dw * 4u, 8u,
                  &link));
               CHECK(link.kind == AGX_VDM_RECORD_STREAM_LINK);
               CHECK(link.data.stream_link.target == return_compact);
               if (!active) {
                  /* Inactive predicate must not touch VS Ioto output. */
                  CHECK(vs_out[0] == 0x33);
               }
            }
         }
      }

      free(sub_vdm);
      free(vs_out);
      free(seqs);
   }
   printf("ok   %s\n", test_name);
}

static void
test_host_heterogeneous_batch(void)
{
   test_name = "host: heterogeneous 4-job batch (root/VB/HAL200/HAL300/RAW32/slice)";

   enum { MAX_SEQS = 32 };
   struct host_seq seqs[MAX_SEQS];
   memset(seqs, 0, sizeof(seqs));
   for (uint32_t i = 0; i < MAX_SEQS; ++i) {
      for (unsigned j = 0; j < 4; ++j) {
         seqs[i].scale[j] = 0x100u * i + j;
         seqs[i].tint[j] = 0x200u * i + j;
      }
      seqs[i].vb = (VkBindVertexBufferIndirectCommandEXT){
         .bufferAddress = 0x20000000ull + i * 0x100ull,
         .size = 256u + 16u * i,
         .stride = 32u + 4u * (i & 3u),
      };
      seqs[i].draw = (VkDrawIndirectCommand){3u + i, 1u, i, 0u};
      seqs[i].draw_indexed = (VkDrawIndexedIndirectCommand){3u + i, 1u, 0u, (int32_t)i, 0u};
   }

   struct hk_root_descriptor_table base_root;
   memset(&base_root, 0, sizeof(base_root));
   base_root.root_desc_addr = 0xdeadbeef00000000ull;
   for (unsigned i = 0; i < 16; ++i) {
      const uint32_t v = 0x99990000u | i;
      memcpy(base_root.push + i * 4u, &v, 4);
   }
   const uint32_t root_size = sizeof(base_root);
   const uint32_t root_stride = ALIGN_POT(root_size, 16u);

   struct libagx_dgc_desc dgc_desc = {
      .sequences = (uintptr_t)seqs,
      .zero_page = 0x40000000ull,
      .stride_B = sizeof(seqs[0]),
      .push_offset_B = hk_root_descriptor_offset(push),
      .attrib_base_offset_B = hk_root_descriptor_offset(draw.attrib_base),
      .attrib_clamp_offset_B = hk_root_descriptor_offset(draw.attrib_clamps),
      .attrib_stride_offset_B = hk_root_descriptor_offset(draw.attrib_strides),
      .push_count = 9,
      .attrib_count = 1,
      .stride_in_base = 1,
      .attribs =
         {
            {
               .src_dw = offsetof(struct host_seq, vb) / 4u,
               .slot = 0,
               .elsize_B = 16,
               .offset_B = 8,
            },
         },
   };
   for (uint32_t j = 0; j < 4; ++j) {
      dgc_desc.push[j] = (struct libagx_dgc_push){
         .src_dw = offsetof(struct host_seq, scale) / 4u + j,
         .dst_dw = j,
      };
      dgc_desc.push[5 + j] = (struct libagx_dgc_push){
         .src_dw = offsetof(struct host_seq, tint) / 4u + j,
         .dst_dw = 8 + j,
      };
   }
   dgc_desc.push[4] = (struct libagx_dgc_push){
      .src_dw = LIBAGX_DGC_SEQUENCE_INDEX,
      .dst_dw = 4,
   };

   const uint64_t dest_lo = agx_ioto_load_ldimm_long_dest(4);
   const uint64_t dest_hi = agx_ioto_load_ldimm_long_dest(6);
   uint8_t ioto_tmpl[64];
   memset(ioto_tmpl, 0x11, sizeof(ioto_tmpl));

   /* Job 0: HAL200 direct-push VS-only. */
   uint32_t vdm_t0[40], rec_dw0, vs_off0, vs_raw0, fs_off0, ind_off0;
   build_host_vdm_template(AGX_CHIP_G16G, true, false, false, vdm_t0, &rec_dw0,
                           &vs_off0, &vs_raw0, &fs_off0, &ind_off0);
   uint32_t *sub0 = calloc(6u * rec_dw0 + 2u, 4);
   uint8_t *vs0 = alloc_aligned_zero(64, 6u * 64u);

   /* Job 1: HAL200 GPU-local roots + VB + seq_index + 7-dw FS PPP. */
   uint32_t vdm_t1[40], rec_dw1, vs_off1, vs_raw1, fs_off1, ind_off1;
   build_host_vdm_template(AGX_CHIP_G16G, true, true, true, vdm_t1, &rec_dw1,
                           &vs_off1, &vs_raw1, &fs_off1, &ind_off1);
   uint32_t *sub1 = calloc(5u * rec_dw1 + 2u, 4);
   uint8_t *roots1 = alloc_aligned_zero(64, 5u * root_stride);
   uint8_t *vs1 = alloc_aligned_zero(64, 5u * 64u);
   uint8_t *fs1_ioto = alloc_aligned_zero(64, 5u * 64u);
   uint32_t *fs1_ppp = alloc_aligned_zero(64, 5u * 32u);
   struct libagx_dgc_fs_desc fs1_desc = {
      .ioto_template = (uintptr_t)ioto_tmpl,
      .ioto_out = (uintptr_t)fs1_ioto,
      .ioto_copy_dwords = 16,
      .ioto_stride_B = 64,
      .ppp_dwords = 7,
      .ppp_pipe_raw_tmpl = 0x18u,
      .ppp_words = {0xaaaa0001u, 0xaaaa0002u, 0xaaaa0003u, 0xaaaa0004u, 0, 0,
                    0xaaaa0007u},
      .reloc_count = 1,
      .relocs = {{.dest_lo = dest_lo,
                  .dest_hi = dest_hi,
                  .delta = hk_root_descriptor_offset(push) + 32u,
                  .offset = 16,
                  .kind = LIBAGX_DGC_IOTO_RELOC_SEQ_ROOT}},
   };

   /* Job 2: HAL300 G17G 6-dw FS PPP + independent own_roots_out (lazy-twin style). */
   uint32_t vdm_t2[40], rec_dw2, vs_off2, vs_raw2, fs_off2, ind_off2;
   build_host_vdm_template(AGX_CHIP_G17G, false, true, false, vdm_t2, &rec_dw2,
                           &vs_off2, &vs_raw2, &fs_off2, &ind_off2);
   uint32_t *sub2 = calloc(4u * rec_dw2 + 2u, 4);
   uint8_t *own_roots2 = alloc_aligned_zero(64, 4u * root_stride);
   uint8_t *fs2_ioto = alloc_aligned_zero(64, 4u * 64u);
   uint32_t *fs2_ppp = alloc_aligned_zero(64, 4u * 32u);
   struct libagx_dgc_fs_desc fs2_desc = {
      .ioto_template = (uintptr_t)ioto_tmpl,
      .ioto_out = (uintptr_t)fs2_ioto,
      .own_base_root = (uintptr_t)&base_root,
      .own_roots_out = (uintptr_t)own_roots2,
      .own_root_size_B = root_size,
      .own_root_stride_B = root_stride,
      .ioto_copy_dwords = 16,
      .ioto_stride_B = 64,
      .ppp_dwords = 6,
      .ppp_pipe_raw_tmpl = 0x20u,
      .ppp_words = {0xbbbb0001u, 0xbbbb0002u, 0xbbbb0003u, 0xbbbb0004u, 0, 0, 0},
      .reloc_count = 1,
      .relocs = {{.dest_lo = dest_lo,
                  .dest_hi = dest_hi,
                  .delta = hk_root_descriptor_offset(push) + 32u,
                  .offset = 16,
                  .kind = LIBAGX_DGC_IOTO_RELOC_SEQ_ROOT}},
   };

   /* Job 3: AGX3D G18G RAW32 reloc + seq_offset=17 slice. */
   uint32_t vdm_t3[40], rec_dw3, vs_off3, vs_raw3, fs_off3, ind_off3;
   build_host_vdm_template(AGX_CHIP_G18G, true, false, false, vdm_t3, &rec_dw3,
                           &vs_off3, &vs_raw3, &fs_off3, &ind_off3);
   uint32_t *sub3 = calloc(5u * rec_dw3 + 2u, 4);
   uint8_t *vs3 = alloc_aligned_zero(64, 5u * 64u);
   uint32_t count3 = 20; /* seq_offset=17 => effective count = 3 */

   struct libagx_dgc_vdm_desc job_descs[4] = {
      {
         .in_buffer = (uintptr_t)seqs,
         .vdm_template = (uintptr_t)vdm_t0,
         .sub_vdm = (uintptr_t)sub0,
         .sub_vdm_compact = 0x20000000ull,
         .return_link_compact = 0x10000100ull,
         .vs_ioto_template = (uintptr_t)ioto_tmpl,
         .vs_ioto_out = (uintptr_t)vs0,
         .in_stride_B = sizeof(seqs[0]),
         .action_offset_B = offsetof(struct host_seq, draw),
         .param_offset_B = offsetof(VkDrawIndirectCommand, firstVertex),
         .max_count = 6,
         .vdm_record_dwords = rec_dw0,
         .vdm_vs_pipe_word_off = vs_off0,
         .vdm_vs_pipe_raw_tmpl = vs_raw0,
         .vdm_fs_ppp_word_off = UINT32_MAX,
         .vdm_indirect_word_off = ind_off0,
         .chunk_vdm_stride_B = (uint32_t)ALIGN_POT(6u * rec_dw0 * 4u + 8u, 16u),
         .vs_ioto_copy_dwords = 16,
         .vs_ioto_stride_B = 64,
         .vs_reloc_count = 1,
         .vs_relocs = {{.dest_lo = dest_lo,
                        .dest_hi = dest_hi,
                        .delta = offsetof(struct host_seq, scale),
                        .offset = 8,
                        .kind = LIBAGX_DGC_IOTO_RELOC_DIRECT_PUSH}},
      },
      {
         .in_buffer = (uintptr_t)seqs,
         .dgc_desc = (uintptr_t)&dgc_desc,
         .base_root = (uintptr_t)&base_root,
         .roots_out = (uintptr_t)roots1,
         .vdm_template = (uintptr_t)vdm_t1,
         .sub_vdm = (uintptr_t)sub1,
         .sub_vdm_compact = 0x20010000ull,
         .return_link_compact = 0x10000200ull,
         .vs_ioto_template = (uintptr_t)ioto_tmpl,
         .vs_ioto_out = (uintptr_t)vs1,
         .fs_desc = (uintptr_t)&fs1_desc,
         .fs_ppp_out = (uintptr_t)fs1_ppp,
         .fs_ppp_compact = 0x0000000200001000ull,
         .in_stride_B = sizeof(seqs[0]),
         .action_offset_B = offsetof(struct host_seq, draw_indexed),
         .param_offset_B = offsetof(VkDrawIndexedIndirectCommand, vertexOffset),
         .max_count = 5,
         .base_root_size_B = root_size,
         .root_stride_B = root_stride,
         .vdm_record_dwords = rec_dw1,
         .vdm_vs_pipe_word_off = vs_off1,
         .vdm_vs_pipe_raw_tmpl = vs_raw1,
         .vdm_fs_ppp_word_off = fs_off1,
         .vdm_indirect_word_off = ind_off1,
         .fs_ppp_stride_B = 32,
         .chunk_vdm_stride_B = (uint32_t)ALIGN_POT(5u * rec_dw1 * 4u + 8u, 16u),
         .vs_ioto_copy_dwords = 16,
         .vs_ioto_stride_B = 64,
         .vs_reloc_count = 1,
         .vs_relocs = {{.dest_lo = dest_lo,
                        .dest_hi = dest_hi,
                        .delta = hk_root_descriptor_offset(push),
                        .offset = 8,
                        .kind = LIBAGX_DGC_IOTO_RELOC_SEQ_ROOT}},
      },
      {
         .in_buffer = (uintptr_t)seqs,
         .dgc_desc = (uintptr_t)&dgc_desc,
         .vdm_template = (uintptr_t)vdm_t2,
         .sub_vdm = (uintptr_t)sub2,
         .sub_vdm_compact = 0x20020000ull,
         .return_link_compact = 0x10000300ull,
         .fs_desc = (uintptr_t)&fs2_desc,
         .fs_ppp_out = (uintptr_t)fs2_ppp,
         .fs_ppp_compact = 0x0000000300002000ull,
         .in_stride_B = sizeof(seqs[0]),
         .action_offset_B = offsetof(struct host_seq, draw),
         .param_offset_B = offsetof(VkDrawIndirectCommand, firstVertex),
         .max_count = 4,
         .vdm_record_dwords = rec_dw2,
         .vdm_vs_pipe_word_off = UINT32_MAX,
         .vdm_fs_ppp_word_off = fs_off2,
         .vdm_indirect_word_off = ind_off2,
         .fs_ppp_stride_B = 32,
         .chunk_vdm_stride_B = (uint32_t)ALIGN_POT(4u * rec_dw2 * 4u + 8u, 16u),
      },
      {
         .in_buffer = (uintptr_t)seqs,
         .count_buffer = (uintptr_t)&count3,
         .vdm_template = (uintptr_t)vdm_t3,
         .sub_vdm = (uintptr_t)sub3,
         .sub_vdm_compact = 0x20030000ull,
         .return_link_compact = 0x10000400ull,
         .vs_ioto_template = (uintptr_t)ioto_tmpl,
         .vs_ioto_out = (uintptr_t)vs3,
         .in_stride_B = sizeof(seqs[0]),
         .action_offset_B = offsetof(struct host_seq, draw),
         .param_offset_B = offsetof(VkDrawIndirectCommand, firstVertex),
         .max_count = 5,
         .seq_offset = 17,
         .vdm_record_dwords = rec_dw3,
         .vdm_vs_pipe_word_off = vs_off3,
         .vdm_vs_pipe_raw_tmpl = vs_raw3,
         .vdm_fs_ppp_word_off = UINT32_MAX,
         .vdm_indirect_word_off = ind_off3,
         .chunk_vdm_stride_B = (uint32_t)ALIGN_POT(5u * rec_dw3 * 4u + 8u, 16u),
         .vs_ioto_copy_dwords = 16,
         .vs_ioto_stride_B = 64,
         .vs_reloc_count = 1,
         .vs_relocs = {{.delta = offsetof(struct host_seq, scale),
                        .offset = 10, /* deliberately unaligned mod 4! */
                        .kind = LIBAGX_DGC_IOTO_RELOC_DIRECT_PUSH,
                        .short_mask = LIBAGX_DGC_IOTO_RELOC_RAW32}},
      },
   };

   const uint64_t descs[4] = {
      (uintptr_t)&job_descs[0],
      (uintptr_t)&job_descs[1],
      (uintptr_t)&job_descs[2],
      (uintptr_t)&job_descs[3],
   };
   const struct libagx_dgc_vdm_wg wgs[4] = {
      {.job_idx = 0, .seq_base = 0},
      {.job_idx = 1, .seq_base = 0},
      {.job_idx = 2, .seq_base = 0},
      {.job_idx = 3, .seq_base = 0},
   };
   run_wgs(descs, wgs, 4);

   /* Verify Job 1 (HAL200 roots + VB + seq_index + 7-dw FS PPP). */
   for (uint32_t i = 0; i < 5; ++i) {
      const struct hk_root_descriptor_table *r =
         (const struct hk_root_descriptor_table *)(roots1 + (size_t)i * root_stride);
      CHECK(r->root_desc_addr == (uintptr_t)r);
      uint32_t push_dw[16];
      memcpy(push_dw, r->push, sizeof(push_dw));
      for (unsigned j = 0; j < 4; ++j) {
         CHECK(push_dw[j] == seqs[i].scale[j]);
         CHECK(push_dw[8 + j] == seqs[i].tint[j]);
      }
      CHECK(push_dw[4] == i);
      CHECK(r->draw.attrib_strides[0] == seqs[i].vb.stride);
      const uint64_t expected_base =
         (seqs[i].vb.bufferAddress + 8u) |
         ((uint64_t)seqs[i].vb.stride << AGX_ABI_VBO_BASE_STRIDE_SHIFT);
      CHECK(r->draw.attrib_base[0] == expected_base);

      CHECK(decode_ldimm_long_pair(vs1 + (size_t)i * 64u, 8, dest_lo,
                                   dest_hi) ==
            (uintptr_t)r + hk_root_descriptor_offset(push));
      CHECK(decode_ldimm_long_pair(fs1_ioto + (size_t)i * 64u, 16, dest_lo,
                                   dest_hi) ==
            (uintptr_t)r + hk_root_descriptor_offset(push) + 32u);

      const uint32_t *ppp = fs1_ppp + (size_t)i * 8u;
      CHECK(ppp[0] == 0xaaaa0001u && ppp[6] == 0xaaaa0007u);
      uint64_t fs_va = 0;
      uint32_t fs_tmpl = 0;
      CHECK(agx_vdm_state_vertex_pipeline_pair_unpack(AGX_CHIP_G16G, &ppp[4],
                                                      8u, &fs_va, &fs_tmpl));
      CHECK(fs_va == (uintptr_t)(fs1_ioto + (size_t)i * 64u));
      CHECK(fs_tmpl == 0x18u);
   }

   /* Verify Job 2 (HAL300 6-dw FS PPP + independent own_roots_out). */
   for (uint32_t i = 0; i < 4; ++i) {
      const struct hk_root_descriptor_table *r =
         (const struct hk_root_descriptor_table *)(own_roots2 +
                                                   (size_t)i * root_stride);
      CHECK(r->root_desc_addr == (uintptr_t)r);
      uint32_t push_dw[16];
      memcpy(push_dw, r->push, sizeof(push_dw));
      CHECK(push_dw[8] == seqs[i].tint[0] && push_dw[4] == i);
      CHECK(decode_ldimm_long_pair(fs2_ioto + (size_t)i * 64u, 16, dest_lo,
                                   dest_hi) ==
            (uintptr_t)r + hk_root_descriptor_offset(push) + 32u);

      const uint32_t *ppp = fs2_ppp + (size_t)i * 8u;
      CHECK(ppp[0] == 0xbbbb0001u && ppp[3] == 0xbbbb0004u);
      uint64_t fs_va = 0;
      uint32_t fs_tmpl = 0;
      CHECK(agx_vdm_state_vertex_pipeline_pair_unpack(AGX_CHIP_G17G, &ppp[4],
                                                      8u, &fs_va, &fs_tmpl));
      CHECK(fs_va == (uintptr_t)(fs2_ioto + (size_t)i * 64u));
      CHECK(fs_tmpl == 0x20u);

      struct agx_vdm_decoded_record r0;
      CHECK(agx_vdm_decode_one(
         AGX_CHIP_G17G, (const uint8_t *)(sub2 + (size_t)i * rec_dw2),
         rec_dw2 * 4u, &r0));
      CHECK(r0.kind == AGX_VDM_RECORD_PPP_STATE_UPDATE);
      CHECK(r0.data.ppp_state_update.size_words == 6);
      CHECK(r0.data.ppp_state_update.pointer ==
            0x0000000300002000ull + (uint64_t)i * 32u);
   }

   /* Verify Job 3 (AGX3D unaligned RAW32 reloc + seq_offset=17 slice, count=3). */
   for (uint32_t i = 0; i < 3; ++i) {
      const uint32_t gseq = 17u + i;
      uint32_t raw32 = 0;
      memcpy(&raw32, vs3 + (size_t)i * 64u + 10u, 4);
      CHECK(raw32 == (uint32_t)(uintptr_t)&seqs[gseq].scale[0]);

      struct agx_vdm_decoded_record r0, r1;
      const uint8_t *vdm = (const uint8_t *)(sub3 + (size_t)i * rec_dw3);
      CHECK(agx_vdm_decode_one(AGX_CHIP_G18G, vdm, rec_dw3 * 4u, &r0));
      CHECK(agx_vdm_decode_one(AGX_CHIP_G18G, vdm + r0.length,
                               rec_dw3 * 4u - r0.length, &r1));
      CHECK(r1.kind == AGX_VDM_RECORD_INDEX_LIST_INDIRECT_NONINDEXED);
      CHECK(r1.data.index_list_indirect_nonindexed.indirect_buffer ==
            (uintptr_t)&seqs[gseq].draw);
   }
   struct agx_vdm_decoded_record link3;
   CHECK(agx_vdm_decode_one(AGX_CHIP_G18G,
                            (const uint8_t *)(sub3 + 3u * rec_dw3), 8u,
                            &link3));
   CHECK(link3.kind == AGX_VDM_RECORD_STREAM_LINK);
   CHECK(link3.data.stream_link.target == 0x10000400ull);

   free(vs3);
   free(sub3);
   free(fs2_ppp);
   free(fs2_ioto);
   free(own_roots2);
   free(sub2);
   free(fs1_ppp);
   free(fs1_ioto);
   free(vs1);
   free(roots1);
   free(sub1);
   free(vs0);
   free(sub0);
   printf("ok   %s\n", test_name);
}

static void
test_host_compaction_and_empty_chunks(void)
{
   test_name = "host: zero-prim compaction, empty-chunk stream links, global_seq";

   uint32_t vdm_tmpl[40] = {0};
   uint32_t rec_dw = 0, vs_off = 0, vs_raw = 0, fs_off = 0, ind_off = 0;
   build_host_vdm_template(AGX_CHIP_G16G, true, true, true, vdm_tmpl, &rec_dw,
                           &vs_off, &vs_raw, &fs_off, &ind_off);

   struct hk_root_descriptor_table base_root;
   memset(&base_root, 0, sizeof(base_root));
   base_root.root_desc_addr = 0xdeadbeef00000000ull;
   const uint32_t root_size = sizeof(base_root);
   const uint32_t root_stride = ALIGN_POT(root_size, 16u);

   const uint64_t dest_lo = agx_ioto_load_ldimm_long_dest(4);
   const uint64_t dest_hi = agx_ioto_load_ldimm_long_dest(6);
   uint8_t ioto_tmpl[64];
   memset(ioto_tmpl, 0x22, sizeof(ioto_tmpl));

   /* 1. Single all-empty chunk (32 seqs: indexCount==0, instanceCount==0, both==0):
    *    must emit one 8-byte Stream Link at offset 0 -> return_link_compact and
    *    write zero bytes to roots, VS/FS Ioto, and FS PPP outputs. */
   {
      const uint32_t max_c = 32u;
      struct host_seq seqs[32];
      memset(seqs, 0, sizeof(seqs));
      for (uint32_t i = 0; i < max_c; ++i) {
         if ((i % 3u) == 0u)
            seqs[i].draw_indexed = (VkDrawIndexedIndirectCommand){0u, 2u, 0u, 0, 0u};
         else if ((i % 3u) == 1u)
            seqs[i].draw_indexed = (VkDrawIndexedIndirectCommand){12u, 0u, 0u, 0, 0u};
         else
            seqs[i].draw_indexed = (VkDrawIndexedIndirectCommand){0u, 0u, 0u, 0, 0u};
      }
      struct libagx_dgc_desc dgc_desc = {
         .sequences = (uintptr_t)seqs,
         .zero_page = 0x40000000ull,
         .stride_B = sizeof(seqs[0]),
         .push_offset_B = hk_root_descriptor_offset(push),
         .push_count = 1,
         .push = {{.src_dw = LIBAGX_DGC_SEQUENCE_INDEX, .dst_dw = 4}},
      };

      const uint32_t chunk_stride =
         (uint32_t)ALIGN_POT((size_t)max_c * rec_dw * 4u + 8u, 16u);
      uint8_t *sub_vdm = alloc_aligned_zero(16, chunk_stride);
      uint8_t *roots_out = alloc_aligned_zero(64, (size_t)max_c * root_stride);
      uint8_t *vs_out = alloc_aligned_zero(64, (size_t)max_c * 64u);
      uint8_t *fs_out = alloc_aligned_zero(64, (size_t)max_c * 64u);
      uint8_t *fs_ppp = alloc_aligned_zero(64, (size_t)max_c * 64u);
      memset(sub_vdm, 0x5a, chunk_stride);
      memset(roots_out, 0x3c, (size_t)max_c * root_stride);
      memset(vs_out, 0x3c, (size_t)max_c * 64u);
      memset(fs_out, 0x3c, (size_t)max_c * 64u);
      memset(fs_ppp, 0x3c, (size_t)max_c * 64u);

      struct libagx_dgc_fs_desc fs_desc = {
         .ioto_template = (uintptr_t)ioto_tmpl,
         .ioto_out = (uintptr_t)fs_out,
         .ioto_copy_dwords = 16,
         .ioto_stride_B = 64,
         .ppp_dwords = 7,
         .ppp_pipe_raw_tmpl = 0x18u,
         .ppp_words = {1, 2, 3, 4, 0, 0, 7},
      };
      const uint64_t ret_target = 0x0000000512340000ull;
      struct libagx_dgc_vdm_desc desc = {
         .sub_vdm = (uintptr_t)sub_vdm,
         .sub_vdm_compact = 0x0000000400000000ull,
         .vdm_template = (uintptr_t)vdm_tmpl,
         .in_buffer = (uintptr_t)seqs,
         .return_link_compact = ret_target,
         .dgc_desc = (uintptr_t)&dgc_desc,
         .base_root = (uintptr_t)&base_root,
         .roots_out = (uintptr_t)roots_out,
         .vs_ioto_out = (uintptr_t)vs_out,
         .vs_ioto_template = (uintptr_t)ioto_tmpl,
         .fs_ppp_out = (uintptr_t)fs_ppp,
         .fs_ppp_compact = 0x0000000410000000ull,
         .fs_desc = (uintptr_t)&fs_desc,
         .max_count = max_c,
         .in_stride_B = sizeof(seqs[0]),
         .action_offset_B = offsetof(struct host_seq, draw_indexed),
         .param_offset_B = offsetof(VkDrawIndexedIndirectCommand, vertexOffset),
         .base_root_size_B = root_size,
         .root_stride_B = root_stride,
         .vs_ioto_copy_dwords = 16,
         .vs_ioto_stride_B = 64,
         .vdm_record_dwords = rec_dw,
         .vdm_vs_pipe_word_off = vs_off,
         .vdm_vs_pipe_raw_tmpl = vs_raw,
         .vdm_fs_ppp_word_off = fs_off,
         .vdm_indirect_word_off = ind_off,
         .fs_ppp_stride_B = 64,
         .chunk_vdm_stride_B = chunk_stride,
      };
      const uint64_t descs[1] = {(uintptr_t)&desc};
      const struct libagx_dgc_vdm_wg wg = {.job_idx = 0, .seq_base = 0};
      run_wgs(descs, &wg, 1);

      struct agx_vdm_decoded_record link;
      CHECK(agx_vdm_decode_one(AGX_CHIP_G16G, sub_vdm, 8u, &link));
      CHECK(link.kind == AGX_VDM_RECORD_STREAM_LINK);
      CHECK(link.data.stream_link.target == ret_target);
      for (size_t b = 8u; b < chunk_stride; ++b)
         CHECK(sub_vdm[b] == 0x5a);
      for (size_t b = 0; b < (size_t)max_c * root_stride; ++b)
         CHECK(roots_out[b] == 0x3c);
      for (size_t b = 0; b < (size_t)max_c * 64u; ++b) {
         CHECK(vs_out[b] == 0x3c);
         CHECK(fs_out[b] == 0x3c);
         CHECK(fs_ppp[b] == 0x3c);
      }

      free(fs_ppp);
      free(fs_out);
      free(vs_out);
      free(roots_out);
      free(sub_vdm);
   }

   /* 2. Single-live chunk at lane 0, middle lane 15, lane 31, and full 32-live. */
   const uint32_t single_patterns[] = {0u, 15u, 31u, 32u /* all 32 live */};
   for (unsigned pi = 0; pi < ARRAY_SIZE(single_patterns); ++pi) {
      const uint32_t pat = single_patterns[pi];
      struct host_seq seqs[32];
      memset(seqs, 0, sizeof(seqs));
      for (uint32_t i = 0; i < 32u; ++i) {
         seqs[i].scale[0] = 0x7000u + i;
         if (pat == 32u || i == pat) {
            seqs[i].draw_indexed =
               (VkDrawIndexedIndirectCommand){6u + i, 2u, 0u, (int32_t)i, 0u};
         }
      }
      struct libagx_dgc_desc dgc_desc = {
         .sequences = (uintptr_t)seqs,
         .zero_page = 0x40000000ull,
         .stride_B = sizeof(seqs[0]),
         .push_offset_B = hk_root_descriptor_offset(push),
         .push_count = 2,
         .push =
            {
               {.src_dw = offsetof(struct host_seq, scale) / 4u, .dst_dw = 0},
               {.src_dw = LIBAGX_DGC_SEQUENCE_INDEX, .dst_dw = 4},
            },
      };
      const uint32_t chunk_stride =
         (uint32_t)ALIGN_POT(32u * rec_dw * 4u + 8u, 16u);
      uint8_t *sub_vdm = alloc_aligned_zero(16, chunk_stride);
      uint8_t *roots_out = alloc_aligned_zero(64, 32u * root_stride);
      uint8_t *vs_out = alloc_aligned_zero(64, 32u * 64u);
      uint8_t *fs_out = alloc_aligned_zero(64, 32u * 64u);
      uint8_t *fs_ppp = alloc_aligned_zero(64, 32u * 64u);
      memset(roots_out, 0x7e, 32u * root_stride);
      memset(vs_out, 0x7e, 32u * 64u);

      struct libagx_dgc_fs_desc fs_desc = {
         .ioto_template = (uintptr_t)ioto_tmpl,
         .ioto_out = (uintptr_t)fs_out,
         .ioto_copy_dwords = 16,
         .ioto_stride_B = 64,
         .ppp_dwords = 7,
         .ppp_pipe_raw_tmpl = 0x18u,
         .ppp_words = {1, 2, 3, 4, 0, 0, 7},
      };
      const uint64_t ret_target = 0x0000000600001000ull;
      struct libagx_dgc_vdm_desc desc = {
         .sub_vdm = (uintptr_t)sub_vdm,
         .sub_vdm_compact = 0x0000000610000000ull,
         .vdm_template = (uintptr_t)vdm_tmpl,
         .in_buffer = (uintptr_t)seqs,
         .return_link_compact = ret_target,
         .dgc_desc = (uintptr_t)&dgc_desc,
         .base_root = (uintptr_t)&base_root,
         .roots_out = (uintptr_t)roots_out,
         .vs_ioto_out = (uintptr_t)vs_out,
         .vs_ioto_template = (uintptr_t)ioto_tmpl,
         .fs_ppp_out = (uintptr_t)fs_ppp,
         .fs_ppp_compact = 0x0000000620000000ull,
         .fs_desc = (uintptr_t)&fs_desc,
         .max_count = 32u,
         .in_stride_B = sizeof(seqs[0]),
         .action_offset_B = offsetof(struct host_seq, draw_indexed),
         .param_offset_B = offsetof(VkDrawIndexedIndirectCommand, vertexOffset),
         .base_root_size_B = root_size,
         .root_stride_B = root_stride,
         .vs_ioto_copy_dwords = 16,
         .vs_ioto_stride_B = 64,
         .vdm_record_dwords = rec_dw,
         .vdm_vs_pipe_word_off = vs_off,
         .vdm_vs_pipe_raw_tmpl = vs_raw,
         .vdm_fs_ppp_word_off = fs_off,
         .vdm_indirect_word_off = ind_off,
         .fs_ppp_stride_B = 64,
         .chunk_vdm_stride_B = chunk_stride,
      };
      const uint64_t descs[1] = {(uintptr_t)&desc};
      const struct libagx_dgc_vdm_wg wg = {.job_idx = 0, .seq_base = 0};
      run_wgs(descs, &wg, 1);

      const uint32_t expected_live = (pat == 32u) ? 32u : 1u;
      for (uint32_t c = 0; c < expected_live; ++c) {
         const uint32_t orig_seq = (pat == 32u) ? c : pat;
         const struct hk_root_descriptor_table *r =
            (const struct hk_root_descriptor_table *)(roots_out +
                                                      (size_t)c * root_stride);
         uint32_t push_dw[16];
         memcpy(push_dw, r->push, sizeof(push_dw));
         CHECK(push_dw[0] == seqs[orig_seq].scale[0]);
         CHECK(push_dw[4] == orig_seq); /* ORIGINAL seq, NOT compacted slot c! */

         const uint8_t *vdm = sub_vdm + (size_t)c * rec_dw * 4u;
         struct agx_vdm_decoded_record r0, r1, r2;
         CHECK(agx_vdm_decode_one(AGX_CHIP_G16G, vdm, rec_dw * 4u, &r0));
         CHECK(r0.kind == AGX_VDM_RECORD_STATE_UPDATE);
         CHECK(r0.data.state_update.pipeline == (uintptr_t)(vs_out + (size_t)c * 64u));
         CHECK(agx_vdm_decode_one(AGX_CHIP_G16G, vdm + r0.length,
                                  rec_dw * 4u - r0.length, &r1));
         CHECK(r1.kind == AGX_VDM_RECORD_PPP_STATE_UPDATE);
         CHECK(agx_vdm_decode_one(AGX_CHIP_G16G, vdm + r0.length + r1.length,
                                  rec_dw * 4u - r0.length - r1.length, &r2));
         CHECK(r2.kind == AGX_VDM_RECORD_INDEX_LIST_INDIRECT_INDEXED);
         CHECK(r2.data.index_list_indirect_indexed.indirect_buffer ==
               (uintptr_t)&seqs[orig_seq].draw_indexed);
      }
      struct agx_vdm_decoded_record link;
      CHECK(agx_vdm_decode_one(
         AGX_CHIP_G16G, sub_vdm + (size_t)expected_live * rec_dw * 4u, 8u,
         &link));
      CHECK(link.kind == AGX_VDM_RECORD_STREAM_LINK);
      CHECK(link.data.stream_link.target == ret_target);
      for (uint32_t c = expected_live; c < 32u; ++c) {
         CHECK(roots_out[(size_t)c * root_stride] == 0x7e);
         CHECK(vs_out[(size_t)c * 64u] == 0x7e);
      }

      free(fs_ppp);
      free(fs_out);
      free(vs_out);
      free(roots_out);
      free(sub_vdm);
   }

   /* 3. Multi-chunk (4 WGs) with seq_offset=17, count_buffer=114 (eff_c=97:
    *    chunk 0 = mixed empty/live, chunk 1 = ALL empty, chunk 2 = all 32 live,
    *    chunk 3 = 1 live at lane 0 + OOB garbage at seq >= 97). Walk the VDM
    *    Stream Links end-to-end just like hardware VDM. */
   {
      const uint32_t seq_offset = 17u;
      const uint32_t max_c = 110u; /* 4 WGs */
      const uint32_t raw_count = seq_offset + 97u; /* eff_c = 97 -> 4 active chunks */
      const uint32_t eff_c = 97u;
      const uint32_t total_seqs = seq_offset + max_c;

      struct host_seq *seqs = calloc(total_seqs, sizeof(*seqs));
      CHECK(seqs != NULL);
      uint32_t expected_live_seqs[110];
      uint32_t expected_live_count = 0;

      for (uint32_t g = 0; g < total_seqs; ++g) {
         for (unsigned j = 0; j < 4; ++j) {
            seqs[g].scale[j] = 0x1000u * g + j;
            seqs[g].tint[j] = 0x2000u * g + j;
         }
         seqs[g].vb = (VkBindVertexBufferIndirectCommandEXT){
            .bufferAddress = 0x50000000ull + (uint64_t)g * 0x100ull,
            .size = 512u,
            .stride = 32u,
         };
         if (g < seq_offset)
            continue;
         const uint32_t seq = g - seq_offset;
         if (seq >= eff_c) {
            /* Past count_buffer: non-zero garbage MUST NOT be emitted. */
            seqs[g].draw_indexed =
               (VkDrawIndexedIndirectCommand){0xdeadbeefu, 0xbeefu, 0u, 0, 0u};
            continue;
         }
         bool is_live = false;
         if (seq < 32u) {
            /* Chunk 0: mixed pattern including lane 0, lane 31, gaps, count==0, inst==0. */
            if (seq == 0u || seq == 3u || seq == 7u || seq == 16u ||
                seq == 29u || seq == 31u)
               is_live = true;
            else if ((seq & 1u) != 0u)
               seqs[g].draw_indexed = (VkDrawIndexedIndirectCommand){0u, 3u, 0u, 0, 0u};
            else
               seqs[g].draw_indexed = (VkDrawIndexedIndirectCommand){9u, 0u, 0u, 0, 0u};
         } else if (seq < 64u) {
            /* Chunk 1: ALL EMPTY (must collapse to single 8-byte Stream Link!). */
            is_live = false;
            seqs[g].draw_indexed = (VkDrawIndexedIndirectCommand){0u, 1u, 0u, 0, 0u};
         } else if (seq < 96u) {
            /* Chunk 2: ALL 32 LIVE. */
            is_live = true;
         } else {
            /* Chunk 3 (seq == 96): 1 LIVE at lane 0. */
            is_live = true;
         }
         if (is_live) {
            seqs[g].draw_indexed =
               (VkDrawIndexedIndirectCommand){3u + seq, 1u + (seq & 3u), 0u,
                                              (int32_t)g, 0u};
            expected_live_seqs[expected_live_count++] = seq;
         }
      }

      struct libagx_dgc_desc dgc_desc = {
         .sequences = (uintptr_t)seqs,
         .zero_page = 0x40000000ull,
         .stride_B = sizeof(seqs[0]),
         .push_offset_B = hk_root_descriptor_offset(push),
         .attrib_base_offset_B = hk_root_descriptor_offset(draw.attrib_base),
         .attrib_clamp_offset_B = hk_root_descriptor_offset(draw.attrib_clamps),
         .attrib_stride_offset_B = hk_root_descriptor_offset(draw.attrib_strides),
         .push_count = 3,
         .attrib_count = 1,
         .push =
            {
               {.src_dw = offsetof(struct host_seq, scale) / 4u, .dst_dw = 0},
               {.src_dw = LIBAGX_DGC_SEQUENCE_INDEX, .dst_dw = 4},
               {.src_dw = offsetof(struct host_seq, tint) / 4u, .dst_dw = 8},
            },
         .attribs = {{.src_dw = offsetof(struct host_seq, vb) / 4u,
                      .slot = 0,
                      .elsize_B = 16,
                      .offset_B = 0}},
      };

      const uint32_t total_wgs = DIV_ROUND_UP(max_c, LIBAGX_DGC_VDM_SEQS_PER_WG);
      CHECK(total_wgs == 4u);
      const uint32_t chunk_stride =
         (uint32_t)ALIGN_POT(32u * rec_dw * 4u + 8u, 16u);
      uint8_t *sub_vdm = alloc_aligned_zero(16, (size_t)total_wgs * chunk_stride);
      uint8_t *roots_out = alloc_aligned_zero(64, (size_t)max_c * root_stride);
      uint8_t *vs_out = alloc_aligned_zero(64, (size_t)max_c * 64u);
      uint8_t *fs_out = alloc_aligned_zero(64, (size_t)max_c * 64u);
      uint8_t *fs_ppp = alloc_aligned_zero(64, (size_t)max_c * 64u);
      memset(sub_vdm, 0x55, (size_t)total_wgs * chunk_stride);
      memset(roots_out, 0x66, (size_t)max_c * root_stride);
      memset(vs_out, 0x66, (size_t)max_c * 64u);
      memset(fs_out, 0x66, (size_t)max_c * 64u);
      memset(fs_ppp, 0x66, (size_t)max_c * 64u);

      struct libagx_dgc_fs_desc fs_desc = {
         .ioto_template = (uintptr_t)ioto_tmpl,
         .ioto_out = (uintptr_t)fs_out,
         .ioto_copy_dwords = 16,
         .ioto_stride_B = 64,
         .ppp_dwords = 7,
         .ppp_pipe_raw_tmpl = 0x18u,
         .ppp_words = {1, 2, 3, 4, 0, 0, 7},
         .reloc_count = 1,
         .relocs = {{.dest_lo = dest_lo,
                     .dest_hi = dest_hi,
                     .delta = hk_root_descriptor_offset(push) + 32u,
                     .offset = 16,
                     .kind = LIBAGX_DGC_IOTO_RELOC_SEQ_ROOT}},
      };

      const uint64_t sub_vdm_compact = 0x0000000700000000ull;
      const uint64_t ret_target = 0x0000000800000000ull;
      uint32_t count_val = raw_count;
      struct libagx_dgc_vdm_desc desc = {
         .sub_vdm = (uintptr_t)sub_vdm,
         .sub_vdm_compact = sub_vdm_compact,
         .vdm_template = (uintptr_t)vdm_tmpl,
         .in_buffer = (uintptr_t)seqs,
         .count_buffer = (uintptr_t)&count_val,
         .return_link_compact = ret_target,
         .dgc_desc = (uintptr_t)&dgc_desc,
         .base_root = (uintptr_t)&base_root,
         .roots_out = (uintptr_t)roots_out,
         .vs_ioto_out = (uintptr_t)vs_out,
         .vs_ioto_template = (uintptr_t)ioto_tmpl,
         .fs_ppp_out = (uintptr_t)fs_ppp,
         .fs_ppp_compact = 0x0000000720000000ull,
         .fs_desc = (uintptr_t)&fs_desc,
         .max_count = max_c,
         .seq_offset = seq_offset,
         .in_stride_B = sizeof(seqs[0]),
         .action_offset_B = offsetof(struct host_seq, draw_indexed),
         .param_offset_B = offsetof(VkDrawIndexedIndirectCommand, vertexOffset),
         .base_root_size_B = root_size,
         .root_stride_B = root_stride,
         .vs_ioto_copy_dwords = 16,
         .vs_ioto_stride_B = 64,
         .vs_reloc_count = 2,
         .vs_relocs =
            {
               {.dest_lo = dest_lo,
                .dest_hi = dest_hi,
                .delta = hk_root_descriptor_offset(push),
                .offset = 8,
                .kind = LIBAGX_DGC_IOTO_RELOC_SEQ_ROOT},
               {.dest_lo = dest_lo,
                .dest_hi = dest_hi,
                .delta = 0,
                .offset = 24,
                .kind = LIBAGX_DGC_IOTO_RELOC_DRAW_PARAMS},
            },
         .vdm_record_dwords = rec_dw,
         .vdm_vs_pipe_word_off = vs_off,
         .vdm_vs_pipe_raw_tmpl = vs_raw,
         .vdm_fs_ppp_word_off = fs_off,
         .vdm_indirect_word_off = ind_off,
         .fs_ppp_stride_B = 64,
         .chunk_vdm_stride_B = chunk_stride,
      };
      const uint64_t descs[1] = {(uintptr_t)&desc};
      struct libagx_dgc_vdm_wg wgs[4];
      for (uint32_t w = 0; w < 4u; ++w)
         wgs[w] = (struct libagx_dgc_vdm_wg){.job_idx = 0, .seq_base = w * 32u};
      run_wgs(descs, wgs, 4u);

      /* Walk the VDM Stream Links from chunk 0 to ret_target. */
      uint32_t cur_chunk = 0u;
      uint32_t seen_draws = 0u;
      uint32_t chunk_live_counts[4] = {0, 0, 0, 0};
      for (;;) {
         CHECK(cur_chunk < 4u);
         const uint8_t *chunk_ptr = sub_vdm + (size_t)cur_chunk * chunk_stride;
         size_t pos = 0;
         for (;;) {
            struct agx_vdm_decoded_record r;
            CHECK(agx_vdm_decode_one(AGX_CHIP_G16G, chunk_ptr + pos,
                                     chunk_stride - pos, &r));
            if (r.kind == AGX_VDM_RECORD_STREAM_LINK) {
               if (r.data.stream_link.target == ret_target) {
                  CHECK(cur_chunk == 3u);
                  goto walk_done;
               }
               const uint64_t next_target =
                  sub_vdm_compact + (uint64_t)(cur_chunk + 1u) * chunk_stride;
               CHECK(r.data.stream_link.target == next_target);
               cur_chunk++;
               break;
            }

            CHECK(seen_draws < expected_live_count);
            const uint32_t orig_seq = expected_live_seqs[seen_draws];
            const uint32_t global_seq = seq_offset + orig_seq;
            const uint32_t out_slot =
               cur_chunk * 32u + chunk_live_counts[cur_chunk];

            CHECK(r.kind == AGX_VDM_RECORD_STATE_UPDATE);
            CHECK(r.data.state_update.pipeline ==
                  (uintptr_t)(vs_out + (size_t)out_slot * 64u));
            pos += r.length;

            struct agx_vdm_decoded_record pr;
            CHECK(agx_vdm_decode_one(AGX_CHIP_G16G, chunk_ptr + pos,
                                     chunk_stride - pos, &pr));
            CHECK(pr.kind == AGX_VDM_RECORD_PPP_STATE_UPDATE);
            CHECK(pr.data.ppp_state_update.pointer ==
                  desc.fs_ppp_compact + (uint64_t)out_slot * 64u);
            pos += pr.length;

            struct agx_vdm_decoded_record dr;
            CHECK(agx_vdm_decode_one(AGX_CHIP_G16G, chunk_ptr + pos,
                                     chunk_stride - pos, &dr));
            CHECK(dr.kind == AGX_VDM_RECORD_INDEX_LIST_INDIRECT_INDEXED);
            CHECK(dr.data.index_list_indirect_indexed.indirect_buffer ==
                  (uintptr_t)&seqs[global_seq].draw_indexed);
            pos += dr.length;

            const struct hk_root_descriptor_table *root =
               (const struct hk_root_descriptor_table *)(roots_out +
                                                         (size_t)out_slot *
                                                            root_stride);
            CHECK(root->root_desc_addr == (uintptr_t)root);
            uint32_t push_dw[16];
            memcpy(push_dw, root->push, sizeof(push_dw));
            CHECK(push_dw[0] == seqs[global_seq].scale[0]);
            CHECK(push_dw[4] == global_seq);
            CHECK(push_dw[8] == seqs[global_seq].tint[0]);
            CHECK(root->draw.attrib_base[0] == seqs[global_seq].vb.bufferAddress);

            CHECK(decode_ldimm_long_pair(vs_out + (size_t)out_slot * 64u, 8,
                                         dest_lo, dest_hi) ==
                  (uintptr_t)root + hk_root_descriptor_offset(push));
            CHECK(decode_ldimm_long_pair(vs_out + (size_t)out_slot * 64u, 24,
                                         dest_lo, dest_hi) ==
                  (uintptr_t)&seqs[global_seq].draw_indexed.vertexOffset);
            CHECK(decode_ldimm_long_pair(fs_out + (size_t)out_slot * 64u, 16,
                                         dest_lo, dest_hi) ==
                  (uintptr_t)root + hk_root_descriptor_offset(push) + 32u);

            chunk_live_counts[cur_chunk]++;
            seen_draws++;
         }
      }
walk_done:
      CHECK(seen_draws == expected_live_count);
      CHECK(chunk_live_counts[0] == 6u);
      CHECK(chunk_live_counts[1] == 0u);
      CHECK(chunk_live_counts[2] == 32u);
      CHECK(chunk_live_counts[3] == 1u);

      /* Chunk 1 was all empty: zero root/Ioto/PPP writes in slots 32..63. */
      for (uint32_t s = 32u; s < 64u; ++s) {
         CHECK(roots_out[(size_t)s * root_stride] == 0x66);
         CHECK(vs_out[(size_t)s * 64u] == 0x66);
         CHECK(fs_out[(size_t)s * 64u] == 0x66);
         CHECK(fs_ppp[(size_t)s * 64u] == 0x66);
      }
      /* Unused tail slots in chunk 0 (slots 6..31) and chunk 3 (slots 97..109) untouched. */
      for (uint32_t s = 6u; s < 32u; ++s)
         CHECK(roots_out[(size_t)s * root_stride] == 0x66);
      for (uint32_t s = 97u; s < max_c; ++s)
         CHECK(roots_out[(size_t)s * root_stride] == 0x66);

      free(fs_ppp);
      free(fs_out);
      free(vs_out);
      free(roots_out);
      free(sub_vdm);
      free(seqs);
   }

   printf("ok   %s\n", test_name);
}

/* ==========================================================================
 * Part B & C: Real Vulkan device tests under libasahi_noop_drm_shim
 * ========================================================================== */

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static struct hk_device *g_dev;
static VkDevice g_device;
static PFN_vkGetDeviceProcAddr g_gdpa;

static PFN_vkVoidFunction
proc(const char *cmd_name)
{
   PFN_vkVoidFunction p = g_gdpa(g_device, cmd_name);
   if (!p) {
      fprintf(stderr, "FAIL no %s\n", cmd_name);
      exit(1);
   }
   return p;
}
#define PROC(name) ((PFN_vk##name)proc("vk" #name))

static const void *
cpu_address_cmd(struct hk_cmd_buffer *cmd, uint64_t gpu, uint32_t size)
{
   struct hk_uploader *const uploaders[] = {
      &cmd->uploader.main,
      &cmd->uploader.root,
      &cmd->uploader.usc,
   };
   for (unsigned u = 0; u < ARRAY_SIZE(uploaders); ++u) {
      if (!uploaders[u]->bos.next)
         continue;
      list_for_each_entry(struct hk_cmd_bo, bo, &uploaders[u]->bos, link) {
         if (gpu >= bo->addr && gpu + size <= bo->addr + bo->size)
            return (const uint8_t *)bo->map + (gpu - bo->addr);
      }
   }
   util_dynarray_foreach(&cmd->lazy_twin_bos, struct agx_bo *, it) {
      struct agx_bo *bo = *it;
      if (bo && bo->va && gpu >= bo->va->addr &&
          gpu + size <= bo->va->addr + bo->size) {
         const uint8_t *map = agx_bo_map(bo);
         CHECK(map != NULL);
         return map + (gpu - bo->va->addr);
      }
   }
   CHECK(!"GPU address not found in command buffer upload/lazy-twin BOs");
   return NULL;
}

static uint64_t
cpu_mapped_upload_bytes(struct hk_cmd_buffer *cmd)
{
   const struct hk_uploader *uploaders[] = {
      &cmd->uploader.main,
      &cmd->uploader.usc,
      &cmd->uploader.root,
      &cmd->uploader.streams,
   };
   uint64_t total = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(uploaders); ++i) {
      if (!uploaders[i]->bos.next)
         continue;
      list_for_each_entry(struct hk_cmd_bo, bo, &uploaders[i]->bos, link)
         total += bo->size;
   }
   return total;
}

struct dev_seq {
   float scale[4];
   uint32_t index;
   uint32_t pad[3];
   float tint[4];
   VkBindVertexBufferIndirectCommandEXT vb;
   VkDrawIndirectCommand draw;
   VkDrawIndexedIndirectCommand draw_indexed;
};

static VkPipelineShaderStageCreateInfo
make_stage(VkShaderStageFlagBits stage, const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule mod;
   CHECK(PROC(CreateShaderModule)(g_device, &info, NULL, &mod) == VK_SUCCESS);
   return (VkPipelineShaderStageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = stage,
      .module = mod,
      .pName = "main",
   };
}

static VkPipeline
make_gfx_pipeline(VkPipelineLayout pl, const uint32_t *fs_code, size_t fs_size)
{
   static const VkVertexInputBindingDescription binds[] = {
      {1, 16, VK_VERTEX_INPUT_RATE_VERTEX},
      {4, 16, VK_VERTEX_INPUT_RATE_VERTEX},
   };
   static const VkVertexInputAttributeDescription attrs[] = {
      {0, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
      {2, 4, VK_FORMAT_R16G16_SFLOAT, 8},
   };
   const VkPipelineCreateFlags2CreateInfo flags = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
      .flags = VK_PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT,
   };
   const VkPipelineShaderStageCreateInfo stages[2] = {
      make_stage(VK_SHADER_STAGE_VERTEX_BIT, vertex_code, sizeof(vertex_code)),
      make_stage(VK_SHADER_STAGE_FRAGMENT_BIT, fs_code, fs_size),
   };
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      .vertexBindingDescriptionCount = ARRAY_SIZE(binds),
      .pVertexBindingDescriptions = binds,
      .vertexAttributeDescriptionCount = ARRAY_SIZE(attrs),
      .pVertexAttributeDescriptions = attrs,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkViewport vp_rect = {.width = 64, .height = 64, .maxDepth = 1};
   const VkRect2D scissor = {.extent = {64, 64}};
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &vp_rect,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .lineWidth = 1,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendAttachmentState att = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &att,
   };
   static const VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
   const VkPipelineRenderingCreateInfo rend = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .pNext = &flags,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &fmt,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rend,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .layout = pl,
   };
   VkPipeline pipe;
   CHECK(PROC(CreateGraphicsPipelines)(g_device, VK_NULL_HANDLE, 1, &info, NULL,
                                       &pipe) == VK_SUCCESS);
   PROC(DestroyShaderModule)(g_device, stages[0].module, NULL);
   PROC(DestroyShaderModule)(g_device, stages[1].module, NULL);
   return pipe;
}

static void
simulate_and_verify_patched_desc(struct hk_cmd_buffer *cmd,
                                 const struct libagx_dgc_vdm_desc *orig,
                                 uint8_t *buf_map, uint64_t buf_gpu,
                                 bool indexed, uint32_t expected_count)
{
   struct libagx_dgc_vdm_desc sim = *orig;
   sim.in_buffer = (uintptr_t)(buf_map + (orig->in_buffer - buf_gpu));
   sim.count_buffer =
      orig->count_buffer
         ? (uintptr_t)(buf_map + (orig->count_buffer - buf_gpu))
         : 0;
   sim.vdm_template = (uintptr_t)cpu_address_cmd(cmd, orig->vdm_template,
                                                 orig->vdm_record_dwords * 4u);

   const size_t vdm_words =
      (size_t)orig->max_count * orig->vdm_record_dwords + 2u;
   uint32_t *sub_vdm = calloc(vdm_words, sizeof(uint32_t));
   CHECK(sub_vdm != NULL);
   sim.sub_vdm = (uintptr_t)sub_vdm;

   struct libagx_dgc_desc dgc_copy = {0};
   uint8_t *roots_host = NULL;
   if (orig->dgc_desc) {
      memcpy(&dgc_copy, cpu_address_cmd(cmd, orig->dgc_desc, sizeof(dgc_copy)),
             sizeof(dgc_copy));
      dgc_copy.sequences = (uintptr_t)(buf_map + (dgc_copy.sequences - buf_gpu));
      dgc_copy.count =
         dgc_copy.count ? (uintptr_t)(buf_map + (dgc_copy.count - buf_gpu)) : 0;
      sim.dgc_desc = (uintptr_t)&dgc_copy;
   }
   if (orig->roots_out) {
      sim.base_root = (uintptr_t)cpu_address_cmd(cmd, orig->base_root,
                                                 orig->base_root_size_B);
      roots_host =
         alloc_aligned_zero(64, (size_t)orig->max_count * orig->root_stride_B);
      sim.roots_out = (uintptr_t)roots_host;
   }

   uint8_t *vs_host = NULL;
   if (orig->vs_ioto_out) {
      sim.vs_ioto_template = (uintptr_t)cpu_address_cmd(
         cmd, orig->vs_ioto_template, orig->vs_ioto_copy_dwords * 4u);
      vs_host =
         alloc_aligned_zero(64, (size_t)orig->max_count * orig->vs_ioto_stride_B);
      sim.vs_ioto_out = (uintptr_t)vs_host;
   }

   struct libagx_dgc_fs_desc fs_orig = {0}, fs_sim = {0};
   uint8_t *fs_ioto_host = NULL;
   uint8_t *fs_ppp_host = NULL;
   uint8_t *own_roots_host = NULL;
   CHECK(orig->fs_desc != 0);
   memcpy(&fs_orig, cpu_address_cmd(cmd, orig->fs_desc, sizeof(fs_orig)),
          sizeof(fs_orig));
   fs_sim = fs_orig;
   fs_sim.ioto_template = (uintptr_t)cpu_address_cmd(
      cmd, fs_orig.ioto_template, fs_orig.ioto_copy_dwords * 4u);
   fs_ioto_host =
      alloc_aligned_zero(64, (size_t)orig->max_count * fs_orig.ioto_stride_B);
   fs_ppp_host =
      alloc_aligned_zero(64, (size_t)orig->max_count * orig->fs_ppp_stride_B);
   fs_sim.ioto_out = (uintptr_t)fs_ioto_host;
   sim.fs_ppp_out = (uintptr_t)fs_ppp_host;
   if (fs_orig.own_roots_out) {
      fs_sim.own_base_root = (uintptr_t)cpu_address_cmd(
         cmd, fs_orig.own_base_root, fs_orig.own_root_size_B);
      own_roots_host = alloc_aligned_zero(
         64, (size_t)orig->max_count * fs_orig.own_root_stride_B);
      fs_sim.own_roots_out = (uintptr_t)own_roots_host;
   }
   sim.fs_desc = (uintptr_t)&fs_sim;

   const uint64_t descs[1] = {(uintptr_t)&sim};
   const struct libagx_dgc_vdm_wg wg = {.job_idx = 0, .seq_base = 0};
   run_wgs(descs, &wg, 1);

   const enum agx_chip chip = g_dev->dev.chip;
   for (uint32_t i = 0; i < expected_count; ++i) {
      const uint8_t *seq_vdm =
         (const uint8_t *)(sub_vdm + (size_t)i * orig->vdm_record_dwords);
      size_t pos = 0;
      const size_t seq_B = (size_t)orig->vdm_record_dwords * 4u;

      if (orig->vdm_vs_pipe_word_off != UINT32_MAX) {
         struct agx_vdm_decoded_record r;
         CHECK(agx_vdm_decode_one(chip, seq_vdm + pos, seq_B - pos, &r));
         CHECK(r.kind == AGX_VDM_RECORD_STATE_UPDATE);
         CHECK(r.data.state_update.pipeline ==
               (uintptr_t)vs_host + (uint64_t)i * orig->vs_ioto_stride_B);
         pos += r.length;
      }

      struct agx_vdm_decoded_record pr;
      CHECK(agx_vdm_decode_one(chip, seq_vdm + pos, seq_B - pos, &pr));
      CHECK(pr.kind == AGX_VDM_RECORD_PPP_STATE_UPDATE);
      CHECK(pr.data.ppp_state_update.pointer ==
            orig->fs_ppp_compact + (uint64_t)i * orig->fs_ppp_stride_B);
      CHECK(pr.data.ppp_state_update.size_words == fs_orig.ppp_dwords);
      pos += pr.length;

      const uint32_t *ppp_w =
         (const uint32_t *)(fs_ppp_host + (size_t)i * orig->fs_ppp_stride_B);
      uint64_t fs_pipe_va = 0;
      uint32_t fs_pipe_tmpl = 0;
      CHECK(agx_vdm_state_vertex_pipeline_pair_unpack(
         chip, &ppp_w[4], 8u, &fs_pipe_va, &fs_pipe_tmpl));
      CHECK(fs_pipe_va ==
            (uintptr_t)fs_ioto_host + (uint64_t)i * fs_orig.ioto_stride_B);
      CHECK(fs_pipe_tmpl == fs_orig.ppp_pipe_raw_tmpl);

      struct agx_vdm_decoded_record dr;
      CHECK(agx_vdm_decode_one(chip, seq_vdm + pos, seq_B - pos, &dr));
      CHECK(dr.kind == (indexed ? AGX_VDM_RECORD_INDEX_LIST_INDIRECT_INDEXED
                                : AGX_VDM_RECORD_INDEX_LIST_INDIRECT_NONINDEXED));
      pos += dr.length;
      CHECK(pos == seq_B);

      if (own_roots_host) {
         const struct hk_root_descriptor_table *r =
            (const struct hk_root_descriptor_table *)(own_roots_host +
                                                      (size_t)i *
                                                         fs_orig.own_root_stride_B);
         CHECK(r->root_desc_addr == (uintptr_t)r);
      }
   }

   struct agx_vdm_decoded_record lr;
   CHECK(agx_vdm_decode_one(
      chip,
      (const uint8_t *)(sub_vdm +
                        (size_t)expected_count * orig->vdm_record_dwords),
      8u, &lr));
   CHECK(lr.kind == AGX_VDM_RECORD_STREAM_LINK);
   CHECK(lr.data.stream_link.target == orig->return_link_compact);

   free(own_roots_host);
   free(fs_ppp_host);
   free(fs_ioto_host);
   free(vs_host);
   free(roots_host);
   free(sub_vdm);
}

static void
test_device_lazy_twin_and_beamng_scale(void)
{
   test_name = "device: setup";
   PFN_vkGetInstanceProcAddr gipa = vk_icdGetInstanceProcAddr;
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_4,
   };
   const VkInstanceCreateInfo inst_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(create_instance(&inst_info, NULL, &instance) == VK_SUCCESS);
#define IPROC(name) ((PFN_vk##name)gipa(instance, "vk" #name))
   uint32_t pdev_count = 1;
   VkPhysicalDevice pdev;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &pdev_count, &pdev) >=
            VK_SUCCESS &&
         pdev_count == 1);

   const float prio = 1.0f;
   const VkDeviceQueueCreateInfo qinfo = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   VkPhysicalDeviceCustomBorderColorFeaturesEXT border_f = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT,
      .customBorderColors = VK_TRUE,
      .customBorderColorWithoutFormat = VK_TRUE,
   };
   VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT dgc_f = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_FEATURES_EXT,
      .pNext = &border_f,
      .deviceGeneratedCommands = VK_TRUE,
   };
   VkPhysicalDeviceVulkan14Features f14 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES,
      .pNext = &dgc_f,
      .maintenance5 = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &f14,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &f13,
      .bufferDeviceAddress = VK_TRUE,
      .descriptorIndexing = VK_TRUE,
      .descriptorBindingSampledImageUpdateAfterBind = VK_TRUE,
      .descriptorBindingPartiallyBound = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures2 f2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f12,
      .features.multiDrawIndirect = VK_TRUE,
   };
   static const char *const exts[] = {
      VK_EXT_DEVICE_GENERATED_COMMANDS_EXTENSION_NAME,
      VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME,
   };
   const VkDeviceCreateInfo dinfo = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f2,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qinfo,
      .enabledExtensionCount = ARRAY_SIZE(exts),
      .ppEnabledExtensionNames = exts,
   };
   CHECK(IPROC(CreateDevice)(pdev, &dinfo, NULL, &g_device) == VK_SUCCESS);
   g_gdpa = IPROC(GetDeviceProcAddr);
   g_dev = hk_device_from_handle(g_device);
   printf("%s\n", agx_chip_name(g_dev->dev.chip));

   /* Shared buffer (sequences + count + dummy VB/IB). */
   const VkDeviceSize buf_size = 256u * 1024u;
   VkBuffer buf;
   VkDeviceMemory buf_mem;
   const VkBufferCreateInfo binfo = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = buf_size,
      .usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
               VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
               VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   CHECK(PROC(CreateBuffer)(g_device, &binfo, NULL, &buf) == VK_SUCCESS);
   VkMemoryRequirements breq;
   PROC(GetBufferMemoryRequirements)(g_device, buf, &breq);
   const VkMemoryAllocateFlagsInfo bflags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   VkPhysicalDeviceMemoryProperties mem_props;
   IPROC(GetPhysicalDeviceMemoryProperties)(pdev, &mem_props);
   uint32_t host_mem_type = UINT32_MAX;
   for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
      if ((breq.memoryTypeBits & (1u << i)) &&
          (mem_props.memoryTypes[i].propertyFlags &
           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
         host_mem_type = i;
         break;
      }
   }
   CHECK(host_mem_type != UINT32_MAX);
   const VkMemoryAllocateInfo balloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &bflags,
      .allocationSize = breq.size,
      .memoryTypeIndex = host_mem_type,
   };
   CHECK(PROC(AllocateMemory)(g_device, &balloc, NULL, &buf_mem) == VK_SUCCESS);
   CHECK(PROC(BindBufferMemory)(g_device, buf, buf_mem, 0) == VK_SUCCESS);
   uint8_t *buf_map = NULL;
   CHECK(PROC(MapMemory)(g_device, buf_mem, 0, VK_WHOLE_SIZE, 0,
                         (void **)&buf_map) == VK_SUCCESS);
   memset(buf_map, 0, buf_size);
   const VkBufferDeviceAddressInfo bda_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = buf,
   };
   const uint64_t buf_gpu = PROC(GetBufferDeviceAddress)(g_device, &bda_info);

   struct dev_seq *seqs = (struct dev_seq *)buf_map;
   for (unsigned i = 0; i < 128; ++i) {
      for (unsigned j = 0; j < 4; ++j) {
         seqs[i].scale[j] = 1.0f + i + 0.1f * j;
         seqs[i].tint[j] = 0.25f * (j + 1) + i;
      }
      seqs[i].vb = (VkBindVertexBufferIndirectCommandEXT){
         .bufferAddress = buf_gpu + 163840u,
         .size = 4096u,
         .stride = 16u,
      };
      seqs[i].draw = (VkDrawIndirectCommand){3, 1, i, 0};
      seqs[i].draw_indexed = (VkDrawIndexedIndirectCommand){3, 1, 0, i, 0};
   }
   const uint32_t count_off = 128u * 1024u;
   *(uint32_t *)(buf_map + count_off) = 4u;

   /* Color attachment + sampled texture image. */
   VkImage img;
   VkDeviceMemory img_mem;
   VkImageView img_view;
   const VkImageCreateInfo iinfo = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {64, 64, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   CHECK(PROC(CreateImage)(g_device, &iinfo, NULL, &img) == VK_SUCCESS);
   VkMemoryRequirements ireq;
   PROC(GetImageMemoryRequirements)(g_device, img, &ireq);
   const VkMemoryAllocateInfo ialloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = ireq.size,
      .memoryTypeIndex = ffs(ireq.memoryTypeBits) - 1,
   };
   CHECK(PROC(AllocateMemory)(g_device, &ialloc, NULL, &img_mem) == VK_SUCCESS);
   CHECK(PROC(BindImageMemory)(g_device, img, img_mem, 0) == VK_SUCCESS);
   const VkImageViewCreateInfo ivinfo = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   CHECK(PROC(CreateImageView)(g_device, &ivinfo, NULL, &img_view) == VK_SUCCESS);

   /* UPDATE_AFTER_BIND descriptor set (tex0 + samp0) -> real late_desc_lazy_twin FS! */
   const VkDescriptorSetLayoutBinding dsl_binds[2] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
      {1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
   };
   const VkDescriptorBindingFlags bind_flags[2] = {
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
   };
   const VkDescriptorSetLayoutBindingFlagsCreateInfo bf_info = {
      .sType =
         VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = 2,
      .pBindingFlags = bind_flags,
   };
   const VkDescriptorSetLayoutCreateInfo dsl_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &bf_info,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
      .bindingCount = 2,
      .pBindings = dsl_binds,
   };
   VkDescriptorSetLayout dsl;
   CHECK(PROC(CreateDescriptorSetLayout)(g_device, &dsl_info, NULL, &dsl) ==
         VK_SUCCESS);

   const VkDescriptorPoolSize dp_sizes[2] = {
      {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1},
      {VK_DESCRIPTOR_TYPE_SAMPLER, 1},
   };
   const VkDescriptorPoolCreateInfo dp_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
      .maxSets = 1,
      .poolSizeCount = 2,
      .pPoolSizes = dp_sizes,
   };
   VkDescriptorPool dpool;
   CHECK(PROC(CreateDescriptorPool)(g_device, &dp_info, NULL, &dpool) ==
         VK_SUCCESS);
   VkDescriptorSet dset;
   const VkDescriptorSetAllocateInfo dsa = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool,
      .descriptorSetCount = 1,
      .pSetLayouts = &dsl,
   };
   CHECK(PROC(AllocateDescriptorSets)(g_device, &dsa, &dset) == VK_SUCCESS);

   const VkSamplerCreateInfo norm_samp_info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
   };
   VkSampler norm_samp;
   CHECK(PROC(CreateSampler)(g_device, &norm_samp_info, NULL, &norm_samp) ==
         VK_SUCCESS);

   const VkDescriptorImageInfo tex_di = {
      .imageView = img_view,
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkDescriptorImageInfo samp_di = {.sampler = norm_samp};
   const VkWriteDescriptorSet writes[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = dset,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &tex_di,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = dset,
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
         .pImageInfo = &samp_di,
      },
   };
   PROC(UpdateDescriptorSets)(g_device, 2, writes, 0, NULL);

   const VkPushConstantRange pcr = {VK_SHADER_STAGE_ALL_GRAPHICS, 0, 64};
   const VkPipelineLayoutCreateInfo pl_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &dsl,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &pcr,
   };
   VkPipelineLayout pl;
   CHECK(PROC(CreatePipelineLayout)(g_device, &pl_info, NULL, &pl) == VK_SUCCESS);

   VkCommandPool cpool;
   const VkCommandPoolCreateInfo cp_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(g_device, &cp_info, NULL, &cpool) == VK_SUCCESS);

   /* ---- Part B: HK_LAZY_TWIN_SITE_AGX3_DGC_FS submit-time patching ---- */
   test_name = "device: HK_LAZY_TWIN_SITE_AGX3_DGC_FS submit-time patching";
   struct hk_physical_device *hk_pdev = hk_device_physical(g_dev);
   CHECK(!p_atomic_read(&hk_pdev->border_emulation));
   VkPipeline lazy_pipe = make_gfx_pipeline(
      pl, sampled_tint_fragment_code, sizeof(sampled_tint_fragment_code));

   const VkIndirectCommandsPushConstantTokenEXT scale_tok = {
      .updateRange = {VK_SHADER_STAGE_ALL_GRAPHICS, 0, 16}};
   const VkIndirectCommandsPushConstantTokenEXT idx_tok = {
      .updateRange = {VK_SHADER_STAGE_ALL_GRAPHICS, 16, 4}};
   const VkIndirectCommandsPushConstantTokenEXT tint_tok = {
      .updateRange = {VK_SHADER_STAGE_ALL_GRAPHICS, 32, 16}};

   /* Layout B1: push + seq_index + tint + indexed draw (shared roots_out != 0). */
   const VkIndirectCommandsLayoutTokenEXT b1_toks[4] = {
      {.sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT,
       .type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT,
       .offset = offsetof(struct dev_seq, scale),
       .data.pPushConstant = &scale_tok},
      {.sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT,
       .type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_SEQUENCE_INDEX_EXT,
       .offset = offsetof(struct dev_seq, index),
       .data.pPushConstant = &idx_tok},
      {.sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT,
       .type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT,
       .offset = offsetof(struct dev_seq, tint),
       .data.pPushConstant = &tint_tok},
      {.sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT,
       .type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_EXT,
       .offset = offsetof(struct dev_seq, draw_indexed)},
   };
   const VkIndirectCommandsLayoutCreateInfoEXT b1_linfo = {
      .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT,
      .shaderStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
      .indirectStride = sizeof(struct dev_seq),
      .pipelineLayout = pl,
      .tokenCount = ARRAY_SIZE(b1_toks),
      .pTokens = b1_toks,
   };
   VkIndirectCommandsLayoutEXT b1_layout;
   CHECK(PROC(CreateIndirectCommandsLayoutEXT)(g_device, &b1_linfo, NULL,
                                               &b1_layout) == VK_SUCCESS);

   /* Layout B2: push + tint + draw (direct-push, roots_out == 0). */
   const VkIndirectCommandsLayoutTokenEXT b2_toks[3] = {
      b1_toks[0],
      b1_toks[2],
      {.sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT,
       .type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_EXT,
       .offset = offsetof(struct dev_seq, draw)},
   };
   const VkIndirectCommandsLayoutCreateInfoEXT b2_linfo = {
      .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT,
      .shaderStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
      .indirectStride = sizeof(struct dev_seq),
      .pipelineLayout = pl,
      .tokenCount = ARRAY_SIZE(b2_toks),
      .pTokens = b2_toks,
   };
   VkIndirectCommandsLayoutEXT b2_layout;
   CHECK(PROC(CreateIndirectCommandsLayoutEXT)(g_device, &b2_linfo, NULL,
                                               &b2_layout) == VK_SUCCESS);

   VkCommandBuffer cbs[3];
   const VkCommandBufferAllocateInfo cb_ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cpool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = ARRAY_SIZE(cbs),
   };
   CHECK(PROC(AllocateCommandBuffers)(g_device, &cb_ai, cbs) == VK_SUCCESS);

   uint64_t orig_fs_desc_gpu[3] = {0, 0, 0};
   uint64_t vdm_desc_gpu[3] = {0, 0, 0};
   uint64_t eager_fs_desc_gpu = 0;
   for (unsigned c = 0; c < ARRAY_SIZE(cbs); ++c) {
      const bool simultaneous = (c == 2);
      const VkCommandBufferBeginInfo bi = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = simultaneous ? VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT
                               : 0,
      };
      CHECK(PROC(BeginCommandBuffer)(cbs[c], &bi) == VK_SUCCESS);
      const VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = img_view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rinfo = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea.extent = {64, 64},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      PROC(CmdBeginRendering)(cbs[c], &rinfo);
      PROC(CmdBindPipeline)(cbs[c], VK_PIPELINE_BIND_POINT_GRAPHICS, lazy_pipe);
      PROC(CmdBindDescriptorSets)(cbs[c], VK_PIPELINE_BIND_POINT_GRAPHICS, pl,
                                  0, 1, &dset, 0, NULL);
      uint32_t zeros[16] = {0};
      PROC(CmdPushConstants)(cbs[c], pl, VK_SHADER_STAGE_ALL_GRAPHICS, 0, 64,
                             zeros);
      const VkBuffer vbs[4] = {buf, buf, buf, buf};
      const VkDeviceSize vbo[4] = {163840, 167936, 172032, 176128};
      PROC(CmdBindVertexBuffers)(cbs[c], 1, 4, vbs, vbo);
      PROC(CmdBindIndexBuffer)(cbs[c], buf, 180224, VK_INDEX_TYPE_UINT16);

      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cbs[c]);
      CHECK(cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT]->late_desc_lazy_twin);

      const VkGeneratedCommandsPipelineInfoEXT gp = {
         .sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_PIPELINE_INFO_EXT,
         .pipeline = lazy_pipe,
      };
      const VkGeneratedCommandsInfoEXT ginfo = {
         .sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_INFO_EXT,
         .pNext = &gp,
         .shaderStages = VK_SHADER_STAGE_ALL_GRAPHICS,
         .indirectCommandsLayout = c == 1 ? b2_layout : b1_layout,
         .indirectAddress = buf_gpu,
         .indirectAddressSize = sizeof(struct dev_seq) * 5u,
         .maxSequenceCount = 5u,
         .sequenceCountAddress = buf_gpu + count_off,
      };
      PROC(CmdExecuteGeneratedCommandsEXT)(cbs[c], false, &ginfo);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));

      struct hk_cs *pre = cmd->current_cs.pre_gfx;
      CHECK(pre != NULL);
      CHECK(pre->dgc_vdm_pending.desc_count == 1);
      CHECK(pre->dgc_vdm_pending.wg_count == 1);
      CHECK(pre->dgc_patch_pending.count == 0);
      CHECK(pre->vdm_truncate_pending.count == 0);

      vdm_desc_gpu[c] = ((const uint64_t *)pre->dgc_vdm_pending.descs.cpu)[0];
      const struct libagx_dgc_vdm_desc *vdesc =
         cpu_address_cmd(cmd, vdm_desc_gpu[c], sizeof(*vdesc));
      CHECK(vdesc->fs_desc != 0);
      if (c != 1)
         CHECK(vdesc->roots_out != 0);
      orig_fs_desc_gpu[c] = vdesc->fs_desc;

      unsigned dgc_fs_sites = 0;
      util_dynarray_foreach(&cmd->lazy_twin_sites, struct hk_lazy_twin_site, s) {
         /* Zero dead libagx_dgc_root reservations anywhere in GPU-built DGC! */
         CHECK(s->generated_root == NULL);
         if (s->kind == HK_LAZY_TWIN_SITE_AGX3_DGC_FS)
            dgc_fs_sites++;
      }
      CHECK(dgc_fs_sites == 1);

      PROC(CmdEndRendering)(cbs[c]);
      CHECK(PROC(EndCommandBuffer)(cbs[c]) == VK_SUCCESS);

      if (simultaneous) {
         /* SIMULTANEOUS_USE_BIT command buffers are eagerly patched at
          * vkEndCommandBuffer so concurrent submits never mutate them. */
         CHECK(vdesc->fs_desc != 0 && vdesc->fs_desc != orig_fs_desc_gpu[c]);
         eager_fs_desc_gpu = vdesc->fs_desc;
         simulate_and_verify_patched_desc(cmd, vdesc, buf_map, buf_gpu, true,
                                          4u);
      } else {
         /* Before custom-border flip, submit-time patch must be a clean no-op. */
         CHECK(hk_cmd_buffer_patch_lazy_twin_sites(cmd, false) == VK_SUCCESS);
         CHECK(vdesc->fs_desc == orig_fs_desc_gpu[c]);
      }
   }

   /* Now trigger real custom-border emulation via Vulkan API. */
   const VkSamplerCustomBorderColorCreateInfoEXT custom_bc = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
      .customBorderColor.float32 = {1.0f, 0.0f, 0.5f, 1.0f},
      .format = VK_FORMAT_R8G8B8A8_UNORM,
   };
   const VkSamplerCreateInfo custom_samp_info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .pNext = &custom_bc,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
   };
   VkSampler custom_samp;
   CHECK(PROC(CreateSampler)(g_device, &custom_samp_info, NULL, &custom_samp) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&hk_pdev->border_emulation));

   /* Update the UPDATE_AFTER_BIND descriptor set with the custom-border
    * sampler so scoped border tracking triggers submit-time patching. */
   const VkDescriptorImageInfo custom_samp_di = {.sampler = custom_samp};
   const VkWriteDescriptorSet custom_write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = dset,
      .dstBinding = 1,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
      .pImageInfo = &custom_samp_di,
   };
   PROC(UpdateDescriptorSets)(g_device, 1, &custom_write, 0, NULL);

   for (unsigned c = 0; c < 2; ++c) {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cbs[c]);
      CHECK(hk_cmd_buffer_patch_lazy_twin_sites(cmd, false) == VK_SUCCESS);

      const struct libagx_dgc_vdm_desc *vdesc =
         cpu_address_cmd(cmd, vdm_desc_gpu[c], sizeof(*vdesc));
      const uint64_t patched_fs_desc = vdesc->fs_desc;
      CHECK(patched_fs_desc != 0 && patched_fs_desc != orig_fs_desc_gpu[c]);

      const struct libagx_dgc_fs_desc *fdesc =
         cpu_address_cmd(cmd, patched_fs_desc, sizeof(*fdesc));
      if (c == 0)
         CHECK(fdesc->own_roots_out == 0); /* reused shared roots_out */

      /* Simulate the patched GPU-built DGC job and decode all outputs. */
      simulate_and_verify_patched_desc(cmd, vdesc, buf_map, buf_gpu, c == 0, 4u);

      /* Repeated submit must be idempotent. */
      CHECK(hk_cmd_buffer_patch_lazy_twin_sites(cmd, false) == VK_SUCCESS);
      CHECK(vdesc->fs_desc == patched_fs_desc);
   }

   /* Simultaneous-use CB already patched at EndCommandBuffer must stay immutable. */
   {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cbs[2]);
      CHECK(hk_cmd_buffer_patch_lazy_twin_sites(cmd, false) == VK_SUCCESS);
      const struct libagx_dgc_vdm_desc *vdesc =
         cpu_address_cmd(cmd, vdm_desc_gpu[2], sizeof(*vdesc));
      CHECK(vdesc->fs_desc == eager_fs_desc_gpu);
   }
   printf("ok   %s\n", test_name);

   PROC(FreeCommandBuffers)(g_device, cpool, ARRAY_SIZE(cbs), cbs);
   PROC(DestroySampler)(g_device, custom_samp, NULL);

   /* ---- Part C: BeamNG-scale 995-call / ~77,610-sequence stress test ---- */
   test_name = "device: BeamNG-scale 995-call / 77,610-seq recording";
   VkPipeline plain_pipe =
      make_gfx_pipeline(pl, plain_fragment_code, sizeof(plain_fragment_code));

   for (unsigned variant = 0; variant < 2; ++variant) {
      const bool direct_push = (variant == 1);
      VkCommandBuffer cb;
      const VkCommandBufferAllocateInfo one_ai = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = cpool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      };
      CHECK(PROC(AllocateCommandBuffers)(g_device, &one_ai, &cb) == VK_SUCCESS);
      const VkCommandBufferBeginInfo bi = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      };
      CHECK(PROC(BeginCommandBuffer)(cb, &bi) == VK_SUCCESS);
      const VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = img_view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rinfo = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea.extent = {64, 64},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      PROC(CmdBeginRendering)(cb, &rinfo);
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, plain_pipe);
      uint32_t zeros[16] = {0};
      PROC(CmdPushConstants)(cb, pl, VK_SHADER_STAGE_ALL_GRAPHICS, 0, 64,
                             zeros);
      const VkBuffer vbs[4] = {buf, buf, buf, buf};
      const VkDeviceSize vbo[4] = {163840, 167936, 172032, 176128};
      PROC(CmdBindVertexBuffers)(cb, 1, 4, vbs, vbo);
      PROC(CmdBindIndexBuffer)(cb, buf, 180224, VK_INDEX_TYPE_UINT16);

      const VkGeneratedCommandsPipelineInfoEXT gp = {
         .sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_PIPELINE_INFO_EXT,
         .pipeline = plain_pipe,
      };
      const VkGeneratedCommandsInfoEXT ginfo = {
         .sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_INFO_EXT,
         .pNext = &gp,
         .shaderStages = VK_SHADER_STAGE_ALL_GRAPHICS,
         .indirectCommandsLayout = direct_push ? b2_layout : b1_layout,
         .indirectAddress = buf_gpu,
         .indirectAddressSize = sizeof(struct dev_seq) * 78u,
         .maxSequenceCount = 78u,
         .sequenceCountAddress = buf_gpu + count_off,
      };

      const int64_t t0 = os_time_get_nano();
      for (unsigned call = 0; call < 995u; ++call)
         PROC(CmdExecuteGeneratedCommandsEXT)(cb, false, &ginfo);
      const int64_t t1 = os_time_get_nano();

      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      struct hk_cs *pre = cmd->current_cs.pre_gfx;
      CHECK(pre != NULL);
      /* 995 > HK_DGC_VDM_BATCH_DESCS (512): auto-flush (and any ioto-block
       * render-split retry) keeps pending descriptors bounded cleanly. */
      CHECK(pre->dgc_vdm_pending.desc_count > 0 &&
            pre->dgc_vdm_pending.desc_count <= 512u);
      CHECK(pre->dgc_patch_pending.count == 0);
      CHECK(pre->vdm_truncate_pending.count == 0);

      PROC(CmdEndRendering)(cb);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      CHECK(pre->dgc_vdm_pending.wg_count == 0);

      const uint64_t cpu_bytes = cpu_mapped_upload_bytes(cmd);
      CHECK(cpu_bytes < 8ull * 1024ull * 1024ull);
      printf("ok   %s (%s): 995 calls / 77610 seqs in %.2f ms, %" PRIu64
             " KiB CPU-mapped upload\n",
             test_name, direct_push ? "direct-push" : "gpu-roots",
             (double)(t1 - t0) / 1e6, cpu_bytes / 1024u);

      PROC(FreeCommandBuffers)(g_device, cpool, 1, &cb);
   }

   /* ---- Part D: Invariant FS hoisting across VB tokens + multi-chunk compaction ---- */
   test_name = "device: invariant FS hoisting (VB + VS-push) & multi-chunk compaction";
   {
      const VkIndirectCommandsVertexBufferTokenEXT vb_tok = {
         .vertexBindingUnit = 1,
      };
      /* Layout D1: VB(1) + VS-only push(scale 0..16) + seq_index(16..20) +
       * DRAW_INDEXED. Neither plain_pipe nor sampled_tint_fragment_code reads
       * vertex input or push bytes 0..20, so FS PPP/Ioto MUST be hoisted! */
      const VkIndirectCommandsLayoutTokenEXT d1_toks[4] = {
         {.sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT,
          .type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_VERTEX_BUFFER_EXT,
          .offset = offsetof(struct dev_seq, vb),
          .data.pVertexBuffer = &vb_tok},
         b1_toks[0],
         b1_toks[1],
         b1_toks[3],
      };
      const VkIndirectCommandsLayoutCreateInfoEXT d1_linfo = {
         .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT,
         .shaderStages =
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
         .indirectStride = sizeof(struct dev_seq),
         .pipelineLayout = pl,
         .tokenCount = ARRAY_SIZE(d1_toks),
         .pTokens = d1_toks,
      };
      VkIndirectCommandsLayoutEXT d1_layout;
      CHECK(PROC(CreateIndirectCommandsLayoutEXT)(g_device, &d1_linfo, NULL,
                                                  &d1_layout) == VK_SUCCESS);

      /* Layout D2: VB(1) + scale(0..16) + tint(32..48) + DRAW_INDEXED.
       * sampled_tint_fragment_code DOES read push.tint (32..48), so FS MUST
       * remain dynamic (fs_desc != 0) on lazy_pipe. */
      const VkIndirectCommandsLayoutTokenEXT d2_toks[4] = {
         d1_toks[0],
         b1_toks[0],
         b1_toks[2],
         b1_toks[3],
      };
      const VkIndirectCommandsLayoutCreateInfoEXT d2_linfo = {
         .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT,
         .shaderStages =
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
         .indirectStride = sizeof(struct dev_seq),
         .pipelineLayout = pl,
         .tokenCount = ARRAY_SIZE(d2_toks),
         .pTokens = d2_toks,
      };
      VkIndirectCommandsLayoutEXT d2_layout;
      CHECK(PROC(CreateIndirectCommandsLayoutEXT)(g_device, &d2_linfo, NULL,
                                                  &d2_layout) == VK_SUCCESS);

      /* Populate 70 sequences: chunk 0 mixed live/empty, chunk 1 all empty,
       * chunk 2 sparse live (seqs 64 & 69). */
      const uint32_t d_max = 70u;
      *(uint32_t *)(buf_map + count_off) = d_max;
      uint32_t expect_live[70];
      uint32_t expect_n = 0;
      for (uint32_t i = 0; i < d_max; ++i) {
         bool live = false;
         if (i < 32u)
            live = (i == 0u || i == 5u || i == 31u);
         else if (i < 64u)
            live = false;
         else
            live = (i == 64u || i == 69u);

         if (live) {
            seqs[i].draw_indexed =
               (VkDrawIndexedIndirectCommand){3u + i, 1u, 0u, (int32_t)i, 0u};
            expect_live[expect_n++] = i;
         } else {
            seqs[i].draw_indexed =
               (i & 1u) ? (VkDrawIndexedIndirectCommand){0u, 1u, 0u, 0, 0u}
                        : (VkDrawIndexedIndirectCommand){6u, 0u, 0u, 0, 0u};
         }
      }

      /* Test 3 cases:
       *  0: plain_pipe + d1_layout (VB + VS-push -> static FS hoisted!)
       *  1: lazy_pipe  + d1_layout (textured FS reading set 0 + push.tint,
       *                             unaffected by VB/scale/seq -> static FS hoisted!)
       *  2: lazy_pipe  + d2_layout (VB + push.tint -> FS dynamic, fs_desc != 0!) */
      for (unsigned mode = 0; mode < 3u; ++mode) {
         const bool expect_fs_dynamic = (mode == 2u);
         VkPipeline use_pipe = (mode == 0u) ? plain_pipe : lazy_pipe;
         VkIndirectCommandsLayoutEXT use_layout =
            (mode == 2u) ? d2_layout : d1_layout;

         VkCommandBuffer cb;
         const VkCommandBufferAllocateInfo one_ai = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = cpool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
         };
         CHECK(PROC(AllocateCommandBuffers)(g_device, &one_ai, &cb) ==
               VK_SUCCESS);
         const VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         };
         CHECK(PROC(BeginCommandBuffer)(cb, &bi) == VK_SUCCESS);
         const VkRenderingAttachmentInfo att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = img_view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         const VkRenderingInfo rinfo = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea.extent = {64, 64},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &att,
         };
         PROC(CmdBeginRendering)(cb, &rinfo);
         PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, use_pipe);
         if (mode != 0u) {
            PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl,
                                        0, 1, &dset, 0, NULL);
         }
         uint32_t zeros[16] = {0};
         PROC(CmdPushConstants)(cb, pl, VK_SHADER_STAGE_ALL_GRAPHICS, 0, 64,
                                zeros);
         const VkBuffer vbs[4] = {buf, buf, buf, buf};
         const VkDeviceSize vbo[4] = {163840, 167936, 172032, 176128};
         PROC(CmdBindVertexBuffers)(cb, 1, 4, vbs, vbo);
         PROC(CmdBindIndexBuffer)(cb, buf, 180224, VK_INDEX_TYPE_UINT16);

         const VkGeneratedCommandsPipelineInfoEXT gp = {
            .sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_PIPELINE_INFO_EXT,
            .pipeline = use_pipe,
         };
         const VkGeneratedCommandsInfoEXT ginfo = {
            .sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_INFO_EXT,
            .pNext = &gp,
            .shaderStages = VK_SHADER_STAGE_ALL_GRAPHICS,
            .indirectCommandsLayout = use_layout,
            .indirectAddress = buf_gpu,
            .indirectAddressSize = sizeof(struct dev_seq) * d_max,
            .maxSequenceCount = d_max,
            .sequenceCountAddress = buf_gpu + count_off,
         };
         PROC(CmdExecuteGeneratedCommandsEXT)(cb, false, &ginfo);

         VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
         CHECK(!vk_command_buffer_has_error(&cmd->vk));
         struct hk_cs *pre = cmd->current_cs.pre_gfx;
         CHECK(pre != NULL);
         CHECK(pre->dgc_vdm_pending.desc_count == 1u);
         CHECK(pre->dgc_vdm_pending.wg_count == 3u);

         const uint64_t desc_gpu =
            ((const uint64_t *)pre->dgc_vdm_pending.descs.cpu)[0];
         const struct libagx_dgc_vdm_desc *vdesc =
            cpu_address_cmd(cmd, desc_gpu, sizeof(*vdesc));
         CHECK(vdesc->roots_out != 0);
         CHECK(vdesc->sub_vdm_compact != 0 && vdesc->chunk_vdm_stride_B > 0);

         if (expect_fs_dynamic) {
            CHECK(vdesc->fs_desc != 0);
            CHECK(vdesc->fs_ppp_out != 0 && vdesc->fs_ppp_compact != 0);
            CHECK(vdesc->vdm_fs_ppp_word_off != UINT32_MAX);
         } else {
            CHECK(vdesc->fs_desc == 0);
            CHECK(vdesc->fs_ppp_out == 0 && vdesc->fs_ppp_compact == 0);
            CHECK(vdesc->vdm_fs_ppp_word_off == UINT32_MAX);
            unsigned dgc_fs_sites = 0;
            util_dynarray_foreach(&cmd->lazy_twin_sites,
                                  struct hk_lazy_twin_site, s) {
               if (s->kind == HK_LAZY_TWIN_SITE_AGX3_DGC_FS)
                  dgc_fs_sites++;
            }
            CHECK(dgc_fs_sites == 0u);
         }

         /* Simulate all 3 WGs of the driver-emitted descriptor when static-FS
          * (mode 0 & 1) and verify multi-chunk Stream Link compaction +
          * original SEQUENCE_INDEX preservation! */
         if (!expect_fs_dynamic) {
            struct libagx_dgc_vdm_desc sim = *vdesc;
            sim.in_buffer = (uintptr_t)(buf_map + (vdesc->in_buffer - buf_gpu));
            sim.count_buffer =
               (uintptr_t)(buf_map + (vdesc->count_buffer - buf_gpu));
            sim.vdm_template = (uintptr_t)cpu_address_cmd(
               cmd, vdesc->vdm_template, vdesc->vdm_record_dwords * 4u);

            const size_t sub_B = 3u * (size_t)vdesc->chunk_vdm_stride_B;
            uint8_t *sub_vdm = alloc_aligned_zero(16, sub_B);
            sim.sub_vdm = (uintptr_t)sub_vdm;

            struct libagx_dgc_desc dgc_copy = {0};
            memcpy(&dgc_copy,
                   cpu_address_cmd(cmd, vdesc->dgc_desc, sizeof(dgc_copy)),
                   sizeof(dgc_copy));
            dgc_copy.sequences =
               (uintptr_t)(buf_map + (dgc_copy.sequences - buf_gpu));
            dgc_copy.count =
               (uintptr_t)(buf_map + (dgc_copy.count - buf_gpu));
            sim.dgc_desc = (uintptr_t)&dgc_copy;
            sim.base_root = (uintptr_t)cpu_address_cmd(
               cmd, vdesc->base_root, vdesc->base_root_size_B);
            uint8_t *roots_host =
               alloc_aligned_zero(64, (size_t)d_max * vdesc->root_stride_B);
            memset(roots_host, 0x77, (size_t)d_max * vdesc->root_stride_B);
            sim.roots_out = (uintptr_t)roots_host;

            uint8_t *vs_host = NULL;
            if (vdesc->vs_ioto_out) {
               sim.vs_ioto_template = (uintptr_t)cpu_address_cmd(
                  cmd, vdesc->vs_ioto_template,
                  vdesc->vs_ioto_copy_dwords * 4u);
               vs_host = alloc_aligned_zero(
                  64, (size_t)d_max * vdesc->vs_ioto_stride_B);
               sim.vs_ioto_out = (uintptr_t)vs_host;
            }

            const uint64_t descs_h[1] = {(uintptr_t)&sim};
            const struct libagx_dgc_vdm_wg wgs_h[3] = {
               {.job_idx = 0, .seq_base = 0u},
               {.job_idx = 0, .seq_base = 32u},
               {.job_idx = 0, .seq_base = 64u},
            };
            run_wgs(descs_h, wgs_h, 3u);

            const enum agx_chip chip = g_dev->dev.chip;
            uint32_t cur_chunk = 0u;
            uint32_t seen = 0u;
            uint32_t per_chunk_live[3] = {0, 0, 0};
            for (;;) {
               const uint8_t *chunk =
                  sub_vdm + (size_t)cur_chunk * vdesc->chunk_vdm_stride_B;
               size_t pos = 0;
               for (;;) {
                  struct agx_vdm_decoded_record r;
                  CHECK(agx_vdm_decode_one(chip, chunk + pos,
                                           vdesc->chunk_vdm_stride_B - pos,
                                           &r));
                  if (r.kind == AGX_VDM_RECORD_STREAM_LINK) {
                     if (r.data.stream_link.target ==
                         vdesc->return_link_compact) {
                        CHECK(cur_chunk == 2u);
                        goto d_walk_done;
                     }
                     CHECK(r.data.stream_link.target ==
                           vdesc->sub_vdm_compact +
                              (uint64_t)(cur_chunk + 1u) *
                                 vdesc->chunk_vdm_stride_B);
                     cur_chunk++;
                     break;
                  }
                  CHECK(seen < expect_n);
                  const uint32_t orig_seq = expect_live[seen];
                  const uint32_t out_slot =
                     cur_chunk * 32u + per_chunk_live[cur_chunk];

                  if (vdesc->vdm_vs_pipe_word_off != UINT32_MAX) {
                     CHECK(r.kind == AGX_VDM_RECORD_STATE_UPDATE);
                     CHECK(r.data.state_update.pipeline ==
                           (uintptr_t)vs_host +
                              (uint64_t)out_slot * vdesc->vs_ioto_stride_B);
                     pos += r.length;
                     CHECK(agx_vdm_decode_one(chip, chunk + pos,
                                              vdesc->chunk_vdm_stride_B - pos,
                                              &r));
                  }
                  /* Static FS hoisted: NEVER a PPP State Update record! */
                  CHECK(r.kind == AGX_VDM_RECORD_INDEX_LIST_INDIRECT_INDEXED);
                  CHECK(r.data.index_list_indirect_indexed.indirect_buffer ==
                        sim.in_buffer + (uint64_t)orig_seq * sizeof(struct dev_seq) +
                           offsetof(struct dev_seq, draw_indexed));
                  pos += r.length;

                  const struct hk_root_descriptor_table *root =
                     (const struct hk_root_descriptor_table *)(roots_host +
                                                               (size_t)out_slot *
                                                                  vdesc->root_stride_B);
                  uint32_t push_dw[16];
                  memcpy(push_dw, root->push, sizeof(push_dw));
                  CHECK(push_dw[4] == orig_seq);

                  per_chunk_live[cur_chunk]++;
                  seen++;
               }
            }
d_walk_done:
            CHECK(seen == expect_n);
            CHECK(per_chunk_live[0] == 3u);
            CHECK(per_chunk_live[1] == 0u);
            CHECK(per_chunk_live[2] == 2u);
            /* Chunk 1 empty: slots 32..63 untouched in roots_host. */
            for (uint32_t s = 32u; s < 64u; ++s)
               CHECK(roots_host[(size_t)s * vdesc->root_stride_B] == 0x77);

            free(vs_host);
            free(roots_host);
            free(sub_vdm);
         }

         PROC(CmdEndRendering)(cb);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         PROC(FreeCommandBuffers)(g_device, cpool, 1, &cb);
      }

      PROC(DestroyIndirectCommandsLayoutEXT)(g_device, d2_layout, NULL);
      PROC(DestroyIndirectCommandsLayoutEXT)(g_device, d1_layout, NULL);
   }
   printf("ok   %s\n", test_name);

   PROC(DestroyPipeline)(g_device, lazy_pipe, NULL);
   PROC(DestroyPipeline)(g_device, plain_pipe, NULL);
   PROC(DestroyIndirectCommandsLayoutEXT)(g_device, b2_layout, NULL);
   PROC(DestroyIndirectCommandsLayoutEXT)(g_device, b1_layout, NULL);
   PROC(DestroyCommandPool)(g_device, cpool, NULL);
   PROC(DestroyPipelineLayout)(g_device, pl, NULL);
   PROC(DestroySampler)(g_device, norm_samp, NULL);
   PROC(DestroyDescriptorPool)(g_device, dpool, NULL);
   PROC(DestroyDescriptorSetLayout)(g_device, dsl, NULL);
   PROC(DestroyImageView)(g_device, img_view, NULL);
   PROC(DestroyImage)(g_device, img, NULL);
   PROC(FreeMemory)(g_device, img_mem, NULL);
   PROC(DestroyBuffer)(g_device, buf, NULL);
   PROC(FreeMemory)(g_device, buf_mem, NULL);
   IPROC(DestroyDevice)(g_device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
}

/* Reference dword-by-dword relocation oracle for verifying the 2-pass
 * vectorized libagx_dgc_copy_and_reloc_ioto() across arbitrary offsets,
 * RAW32/short/long encodings, overlapping/shared-dword relocs, and tails. */
static void
ref_copy_and_reloc_ioto(uint32_t *dst, const uint32_t *src,
                        uint32_t copy_dwords,
                        const struct libagx_dgc_ioto_reloc *relocs,
                        uint32_t reloc_count, uint64_t params_va,
                        uint64_t seq_root, uint64_t seq_va)
{
   for (uint32_t k = 0u; k < copy_dwords; ++k) {
      uint32_t w = src[k];
      const uint32_t byte_off = k * 4u;
      for (uint32_t r = 0u; r < reloc_count; ++r) {
         const struct libagx_dgc_ioto_reloc rel = relocs[r];
         const uint32_t lo_off = rel.offset;
         const uint64_t base =
            libagx_dgc_reloc_base(rel.kind, params_va, seq_root, seq_va) +
            rel.delta;
         if (rel.short_mask & LIBAGX_DGC_IOTO_RELOC_RAW32) {
            w = libagx_dgc_ioto_patch_raw32_dword(w, byte_off, lo_off,
                                                  (uint32_t)base);
            continue;
         }
         const bool low_short = (rel.short_mask & 1u) != 0u;
         const bool hi_short = (rel.short_mask & 2u) != 0u;
         const uint32_t hi_off = lo_off + (low_short ? 2u : 8u);
         const uint32_t lo_imm = (uint32_t)base;
         const uint32_t hi_imm = (uint32_t)(base >> 32);
         const uint64_t lo_word =
            low_short
               ? 0u
               : (rel.dest_lo | libagx_dgc_ioto_ldimm_long_immediate(lo_imm));
         const uint64_t hi_word =
            hi_short
               ? 0u
               : (rel.dest_hi | libagx_dgc_ioto_ldimm_long_immediate(hi_imm));
         w = libagx_dgc_ioto_patch_dword(w, byte_off, lo_off, low_short,
                                         lo_word, lo_imm);
         w = libagx_dgc_ioto_patch_dword(w, byte_off, hi_off, hi_short, hi_word,
                                         hi_imm);
      }
      dst[k] = w;
   }
}

static void
test_host_reloc_and_vector_edge_cases(void)
{
   test_name = "host: 2-pass Ioto reloc, vectorized root copy, 32-wide WG boundary";

   /* 1. Exhaustive Ioto copy+reloc checks against reference oracle. */
   uint32_t tmpl[32], got[36], ref[36];
   for (uint32_t i = 0; i < ARRAY_SIZE(tmpl); ++i)
      tmpl[i] = 0xa5000000u ^ (i * 0x01010101u);

   const uint64_t params_va = UINT64_C(0x0000123456789ab0);
   const uint64_t seq_root = UINT64_C(0x0000007fedcba980);
   const uint64_t seq_va = UINT64_C(0x0000001020304050);

   /* Zero relocs across non-multiple-of-4 copy_dwords + canary protection. */
   const uint32_t lengths[] = {0, 1, 2, 3, 4, 5, 7, 15, 19, 32};
   for (unsigned li = 0; li < ARRAY_SIZE(lengths); ++li) {
      const uint32_t n = lengths[li];
      for (uint32_t i = 0; i < ARRAY_SIZE(got); ++i)
         got[i] = ref[i] = 0xdeadbeefu;
      libagx_dgc_copy_and_reloc_ioto((uintptr_t)got, (uintptr_t)tmpl, n, NULL,
                                     0, params_va, seq_root, seq_va);
      ref_copy_and_reloc_ioto(ref, tmpl, n, NULL, 0, params_va, seq_root,
                              seq_va);
      CHECK(memcmp(got, ref, sizeof(got)) == 0);
      for (uint32_t i = n; i < ARRAY_SIZE(got); ++i)
         CHECK(got[i] == 0xdeadbeefu);
   }

   /* Mixed RAW32 (all 4 alignments + straddling end + OOB), short/long ldimm
    * at offset%4 == 0 and 2, and two short relocs sharing one 32-bit dword. */
   const struct libagx_dgc_ioto_reloc relocs[] = {
      /* RAW32 at byte offsets 0, 5, 10, 15 */
      {.delta = 0x11, .offset = 0, .kind = LIBAGX_DGC_IOTO_RELOC_DRAW_PARAMS,
       .short_mask = LIBAGX_DGC_IOTO_RELOC_RAW32},
      {.delta = 0x22, .offset = 5, .kind = LIBAGX_DGC_IOTO_RELOC_SEQ_ROOT,
       .short_mask = LIBAGX_DGC_IOTO_RELOC_RAW32},
      {.delta = 0x33, .offset = 10, .kind = LIBAGX_DGC_IOTO_RELOC_DIRECT_PUSH,
       .short_mask = LIBAGX_DGC_IOTO_RELOC_RAW32},
      {.delta = 0x44, .offset = 15, .kind = LIBAGX_DGC_IOTO_RELOC_DRAW_PARAMS,
       .short_mask = LIBAGX_DGC_IOTO_RELOC_RAW32},
      /* Long+long at 2-byte unaligned offset 22 */
      {.dest_lo = UINT64_C(0x0000000100000005),
       .dest_hi = UINT64_C(0x0000000200000009),
       .delta = 0x100, .offset = 22, .kind = LIBAGX_DGC_IOTO_RELOC_SEQ_ROOT,
       .short_mask = 0},
      /* Short+long at offset 40 */
      {.dest_lo = 0, .dest_hi = UINT64_C(0x000000030000000d),
       .delta = 0x200, .offset = 40, .kind = LIBAGX_DGC_IOTO_RELOC_DIRECT_PUSH,
       .short_mask = 1},
      /* Long+short at offset 54 */
      {.dest_lo = UINT64_C(0x0000000400000011), .dest_hi = 0,
       .delta = 0x300, .offset = 54, .kind = LIBAGX_DGC_IOTO_RELOC_DRAW_PARAMS,
       .short_mask = 2},
      /* Two short+short relocs sharing dword 17 (bytes 68..71) and sequential
       * overwrite order check on byte 70. */
      {.delta = 0x12, .offset = 68, .kind = LIBAGX_DGC_IOTO_RELOC_SEQ_ROOT,
       .short_mask = 3},
      {.delta = 0x77, .offset = 70, .kind = LIBAGX_DGC_IOTO_RELOC_DIRECT_PUSH,
       .short_mask = 3},
      /* Straddling end of copy_dwords=19 (76 bytes) at byte 74 + OOB at 80. */
      {.delta = 0x55, .offset = 74, .kind = LIBAGX_DGC_IOTO_RELOC_DRAW_PARAMS,
       .short_mask = LIBAGX_DGC_IOTO_RELOC_RAW32},
      {.delta = 0x66, .offset = 80, .kind = LIBAGX_DGC_IOTO_RELOC_DRAW_PARAMS,
       .short_mask = LIBAGX_DGC_IOTO_RELOC_RAW32},
   };
   for (unsigned li = 0; li < ARRAY_SIZE(lengths); ++li) {
      const uint32_t n = lengths[li];
      for (uint32_t i = 0; i < ARRAY_SIZE(got); ++i)
         got[i] = ref[i] = 0xfeedfaceu;
      libagx_dgc_copy_and_reloc_ioto((uintptr_t)got, (uintptr_t)tmpl, n, relocs,
                                     ARRAY_SIZE(relocs), params_va, seq_root,
                                     seq_va);
      ref_copy_and_reloc_ioto(ref, tmpl, n, relocs, ARRAY_SIZE(relocs),
                              params_va, seq_root, seq_va);
      CHECK(memcmp(got, ref, sizeof(got)) == 0);
      for (uint32_t i = n; i < ARRAY_SIZE(got); ++i)
         CHECK(got[i] == 0xfeedfaceu);
   }

   /* 2. Vectorized root copy across odd/small sizes and 8B vs 16B alignment. */
   uint32_t base_root_buf[20];
   uint32_t dst_root_buf[20];
   for (uint32_t i = 0; i < ARRAY_SIZE(base_root_buf); ++i)
      base_root_buf[i] = 0x33000000u + i;
   struct libagx_dgc_desc dgc_desc = {
      .push_offset_B = 8,
      .push_count = 1,
      .push = {{.dst_dw = 0, .src_dw = 1}},
   };
   const uint32_t seq_data[4] = {0x11111111u, 0x22222222u, 0x33333333u,
                                 0x44444444u};
   const uint32_t root_sizes[] = {0, 4, 8, 12, 16, 20, 24, 28, 32, 60};
   for (unsigned align_off = 0; align_off <= 2; align_off += 2) {
      for (unsigned si = 0; si < ARRAY_SIZE(root_sizes); ++si) {
         const uint32_t sz = root_sizes[si];
         const uint32_t dws = sz >> 2;
         for (uint32_t i = 0; i < ARRAY_SIZE(dst_root_buf); ++i)
            dst_root_buf[i] = 0xcafebabeu;
         const uint64_t src_va = (uintptr_t)(base_root_buf + align_off);
         const uint64_t dst_va = (uintptr_t)dst_root_buf;
         libagx_dgc_copy_root_and_patch(&dgc_desc, seq_data, 7, src_va, dst_va,
                                        sz);
         for (uint32_t k = 0; k < dws; ++k) {
            uint32_t exp = base_root_buf[align_off + k];
            if (dws >= 2 && k == 0)
               exp = (uint32_t)dst_va;
            else if (dws >= 2 && k == 1)
               exp = (uint32_t)(dst_va >> 32);
            else if (k == 2)
               exp = seq_data[1];
            CHECK(dst_root_buf[k] == exp);
         }
         for (uint32_t k = dws; k < ARRAY_SIZE(dst_root_buf); ++k)
            CHECK(dst_root_buf[k] == 0xcafebabeu);
      }
   }

   /* 3. Workgroup boundary at LIBAGX_DGC_VDM_SEQS_PER_WG (32) with odd VDM
    *    record size (7 dwords), static VS/FS offsets (0xffffffffu), and both
    *    HAL300 (6-dw) and HAL200 (7-dw) FS PPP records. */
   const uint32_t seq_count = LIBAGX_DGC_VDM_SEQS_PER_WG + 1u;
   uint32_t vdm_tmpl[7] = {0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70};
   const uint32_t chunk_stride_B =
      (uint32_t)ALIGN_POT(LIBAGX_DGC_VDM_SEQS_PER_WG * 7u * 4u + 8u, 16u);
   uint8_t *sub_vdm = alloc_aligned_zero(16, 2u * chunk_stride_B);
   uint8_t in_buf[40 * 32];
   uint8_t fs_ppp_buf[40 * 64];
   uint32_t fs_ioto_tmpl[8] = {1, 2, 3, 4, 5, 6, 7, 8};
   uint8_t fs_ioto_out[40 * 64];
   memset(in_buf, 0, sizeof(in_buf));
   for (uint32_t s = 0; s < seq_count; ++s) {
      uint32_t *draw_w = (uint32_t *)(in_buf + (size_t)s * 32u + 8u);
      draw_w[0] = 3u + s;
      draw_w[1] = 1u;
   }

   for (uint32_t ppp_dws = 6u; ppp_dws <= 7u; ++ppp_dws) {
      memset(sub_vdm, 0xcc, 2u * chunk_stride_B);
      memset(fs_ppp_buf, 0xdd, sizeof(fs_ppp_buf));
      memset(fs_ioto_out, 0, sizeof(fs_ioto_out));
      struct libagx_dgc_fs_desc fs_desc = {
         .ioto_out = (uintptr_t)fs_ioto_out,
         .ioto_template = (uintptr_t)fs_ioto_tmpl,
         .ioto_copy_dwords = 8,
         .ioto_stride_B = 64,
         .ppp_dwords = ppp_dws,
         .ppp_pipe_raw_tmpl = 0x00123456u,
         .ppp_words = {0xaa0, 0xaa1, 0xaa2, 0xaa3, 0xdead0, 0xdead1, 0xaa6},
      };
      struct libagx_dgc_vdm_desc desc = {
         .sub_vdm = (uintptr_t)sub_vdm,
         .sub_vdm_compact = UINT64_C(0x30000000),
         .vdm_template = (uintptr_t)vdm_tmpl,
         .in_buffer = (uintptr_t)in_buf,
         .return_link_compact = UINT64_C(0x1234567890),
         .fs_ppp_out = (uintptr_t)fs_ppp_buf,
         .fs_ppp_compact = UINT64_C(0x20000000),
         .fs_desc = (uintptr_t)&fs_desc,
         .max_count = seq_count,
         .in_stride_B = 32,
         .action_offset_B = 8,
         .vdm_record_dwords = 7,
         .vdm_vs_pipe_word_off = 0xffffffffu,
         .vdm_fs_ppp_word_off = 2,
         .vdm_indirect_word_off = 5,
         .fs_ppp_stride_B = 64,
         .chunk_vdm_stride_B = chunk_stride_B,
      };
      const uint64_t descs[1] = {(uintptr_t)&desc};
      const struct libagx_dgc_vdm_wg wgs[2] = {
         {.job_idx = 0, .seq_base = 0},
         {.job_idx = 0, .seq_base = LIBAGX_DGC_VDM_SEQS_PER_WG},
      };
      run_wgs(descs, wgs, 2);

      for (uint32_t s = 0; s < seq_count; ++s) {
         const uint32_t wg_idx = s / LIBAGX_DGC_VDM_SEQS_PER_WG;
         const uint32_t lane = s % LIBAGX_DGC_VDM_SEQS_PER_WG;
         const uint32_t *rec =
            (const uint32_t *)(sub_vdm + (size_t)wg_idx * chunk_stride_B +
                               (size_t)lane * 7u * 4u);
         CHECK(rec[0] == vdm_tmpl[0] && rec[1] == vdm_tmpl[1] &&
               rec[4] == vdm_tmpl[4]);
         const uint64_t ppp_c = desc.fs_ppp_compact + (uint64_t)s * 64u;
         CHECK(rec[2] == ((ppp_dws << 8) | (uint32_t)((ppp_c >> 32) & 0xffu)));
         CHECK(rec[3] == (uint32_t)ppp_c);
         const uint64_t draw_va = desc.in_buffer + (uint64_t)s * 32u + 8u;
         CHECK(rec[5] == (uint32_t)((draw_va >> 32) & 0xffffu));
         CHECK(rec[6] == ((uint32_t)draw_va & 0xfffffffcu));

         const uint32_t *ppp = (const uint32_t *)(fs_ppp_buf + (size_t)s * 64u);
         const uint64_t fs_va = fs_desc.ioto_out + (uint64_t)s * 64u;
         for (uint32_t k = 0; k < 4u; ++k)
            CHECK(ppp[k] == fs_desc.ppp_words[k]);
         CHECK(ppp[4] == (fs_desc.ppp_pipe_raw_tmpl |
                          (uint32_t)(((fs_va >> 38) & 0x3ffu) << 22)));
         CHECK(ppp[5] == (uint32_t)(fs_va >> 6));
         if (ppp_dws == 7u)
            CHECK(ppp[6] == fs_desc.ppp_words[6]);
      }
      const uint32_t *link0 =
         (const uint32_t *)(sub_vdm + LIBAGX_DGC_VDM_SEQS_PER_WG * 7u * 4u);
      const uint64_t next_chunk_compact = desc.sub_vdm_compact + chunk_stride_B;
      CHECK(link0[0] == (0x80000000u | (uint32_t)(next_chunk_compact >> 32)));
      CHECK(link0[1] == (uint32_t)next_chunk_compact);

      const uint32_t *ret =
         (const uint32_t *)(sub_vdm + chunk_stride_B + 1u * 7u * 4u);
      CHECK(ret[0] == (0x80000000u | (uint32_t)(desc.return_link_compact >> 32)));
      CHECK(ret[1] == (uint32_t)desc.return_link_compact);
   }
   free(sub_vdm);

   printf("ok   %s\n", test_name);
}

int
main(void)
{
   setvbuf(stdout, NULL, _IOLBF, 0);
   test_host_counts_and_conditional();
   test_host_heterogeneous_batch();
   test_host_compaction_and_empty_chunks();
   test_host_reloc_and_vector_edge_cases();
   test_device_lazy_twin_and_beamng_scale();
   return 0;
}
