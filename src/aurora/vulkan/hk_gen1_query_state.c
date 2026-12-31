/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_cmd_buffer.h"
#include "hk_acceleration_structure.h"
#include "hk_nir_vertex_preamble.h"
#include "aurora/lib/agx_scs_layout.h"
#include "util/u_debug.h"
#include <string.h>

#define HK_GEN1_RQ_UNIFORM_BYTES         256u
#define HK_GEN1_RQ_CONTEXT_OFFSET        96u
#define HK_GEN1_RQ_MAX_CONTEXT_WORDS                                           \
   ((HK_GEN1_RQ_UNIFORM_BYTES - HK_GEN1_RQ_CONTEXT_OFFSET) / sizeof(uint32_t))

/* The generated runtime writes traversal state with stscs, into the kernel's
 * per-kick SCS allocation. The user image supplies only global-load data;
 * mutable AS tables and launch contexts have their own allocations. Keep a
 * command-buffer reference just as we do for the runtime code and IFT.
 */
uint64_t
hk_gen1_query_state(struct hk_cmd_buffer *cmd,
                    const struct agx_scs_layout_gen2 *scs)
{
   if (!cmd)
      return 0;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!dev)
      return 0;

   const bool compact =
      scs && scs->packed == UINT64_C(0x0058000060010070);
   struct agx_bo *cached =
      compact ? dev->gen1_rq_compact_state : dev->gen1_rq_state;
   if (!cached || !cached->va || !cached->va->addr)
      return 0;

   hk_cmd_buffer_retain_bo(cmd, cached);
   return cached->va->addr;
}

/* Upload the compact 40-half (80-byte) uniform block plus launch context
 * (at byte 96, up to 40 dwords) a Gen1 native ray query reads, for both
 * compute and graphics launches:
 *   u4..u7   request flags (0x4000000000 for candidate mode, 0 for compact)
 *   u8..u11  warp save-area SCS base (0x6000)
 *   u12..u15 per-thread payload SCS base (0x8000)
 *   u16..u19 default BVH selector (1)
 *   u20..u23 launch context pointer (u.gpu + HK_GEN1_RQ_CONTEXT_OFFSET)
 *   u24..u25 traversal status SCS offset (0x100)
 *   u26      16-bit candidate intersect_ray context constant (0x0006)
 *   u28      16-bit compact intersect_ray context constant (0x0001)
 *   u32..u35 hardware fixed AS-table base VA (intersect_ray KV(49, 32))
 *
 * The generated runtime programs load their own constants from constants_va
 * and SCS[0x6000] rather than the caller's uniform file, so caller uniforms
 * u40..u511 remain free for root descriptors, heaps, and preamble promotion.
 * Graphics launches also publish the packed SCS layout through a profile pointer.
 */
bool
hk_gen1_upload_rq_uniforms_ex(struct hk_cmd_buffer *cmd, uint32_t *context,
                              unsigned context_words, bool profile,
                              bool candidates,
                              struct agx3_ioto_uniform_range *range)
{
   if (!cmd || !context || !range)
      return false;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!dev)
      return false;

   const unsigned min_context_words = profile ? 28u : 21u;
   if (context_words < min_context_words ||
       context_words > HK_GEN1_RQ_MAX_CONTEXT_WORDS)
      return false;

   const uint64_t packed = hk_gen1_ray_query_scs_layout_for(candidates);
   struct agx_scs_layout_gen2 scs;
   if (!agx_scs_layout_gen1_init(packed, &scs)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }
   const uint64_t state = hk_gen1_query_state(cmd, &scs);
   if (!state)
      return false;

   struct agx_ptr u = hk_pool_alloc(cmd, HK_GEN1_RQ_UNIFORM_BYTES, 16);
   if (!u.cpu || !u.gpu || u.gpu > UINT64_MAX - HK_GEN1_RQ_CONTEXT_OFFSET)
      return false;

   uint64_t table = hk_gen1_upload_as_table(cmd);
   if (!table)
      return false;

   struct agx_ptr p = {0};
   if (profile) {
      p = hk_pool_alloc(cmd, sizeof(packed), 8);
      if (!p.cpu || !p.gpu)
         return false;
   }

   memset(u.cpu, 0, HK_GEN1_RQ_UNIFORM_BYTES);
   const uint64_t request = candidates ? UINT64_C(0x0000004000000000) : 0;
   const uint64_t savebase = UINT64_C(0x0000000000006000);
   const uint64_t payload = UINT64_C(0x0000000000008000);
   const uint64_t bvh = UINT64_C(0x0000000000000001);
   const uint64_t ctx = u.gpu + HK_GEN1_RQ_CONTEXT_OFFSET;
   const uint32_t status = UINT32_C(0x00000100);
   const uint16_t intersect_ctx =
      candidates ? UINT16_C(0x0006) : UINT16_C(0x0001);
   const unsigned intersect_ctx_half =
      candidates ? HK_GEN1_RQ_CANDIDATE_CONTEXT_UNIFORM
                 : HK_GEN1_RQ_COMPACT_CONTEXT_UNIFORM;

   memcpy((uint8_t *)u.cpu + 4 * 2, &request, sizeof(request));
   memcpy((uint8_t *)u.cpu + 8 * 2, &savebase, sizeof(savebase));
   memcpy((uint8_t *)u.cpu + 12 * 2, &payload, sizeof(payload));
   memcpy((uint8_t *)u.cpu + 16 * 2, &bvh, sizeof(bvh));
   memcpy((uint8_t *)u.cpu + 20 * 2, &ctx, sizeof(ctx));
   memcpy((uint8_t *)u.cpu + 24 * 2, &status, sizeof(status));
   memcpy((uint8_t *)u.cpu + intersect_ctx_half * 2, &intersect_ctx,
          sizeof(intersect_ctx));
   memcpy((uint8_t *)u.cpu + 32 * 2, &table, sizeof(table));

   context[2] = packed;
   context[3] = packed >> 32;
   context[20] = scs.end[5];
   if (profile) {
      memcpy(p.cpu, &packed, sizeof(packed));
      context[9] = 0;
      memcpy(context + 10, &p.gpu, sizeof(p.gpu));
      context[14] = context[15] = 0;
      context[26] = context[27] = 0;
   }
   memcpy(context + 12, &table, sizeof(table));
   memcpy((uint8_t *)u.cpu + HK_GEN1_RQ_CONTEXT_OFFSET, context,
          (size_t)context_words * sizeof(*context));
   *range = (struct agx3_ioto_uniform_range){
      .start_halfs = 0,
      .size_halfs = HK_NATIVE_QUERY_STATE_HALFS,
      .address = u.gpu,
   };
   hk_cmd_buffer_retain_bo(cmd, dev->gen1_rq_code);
   hk_cmd_buffer_retain_bo(cmd, dev->gen1_rq_ift);
   return true;
}

bool
hk_gen1_upload_rq_uniforms(struct hk_cmd_buffer *cmd, uint32_t *context,
                           unsigned context_words, bool profile,
                           struct agx3_ioto_uniform_range *range)
{
   return hk_gen1_upload_rq_uniforms_ex(cmd, context, context_words, profile,
                                        true, range);
}

bool
hk_gen1_upload_fragment_query_state(struct hk_cmd_buffer *cmd, bool vertex_stage,
                                    struct agx3_ioto_uniform_range *range)
{
   if (!cmd || !range)
      return false;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!dev)
      return false;

   /* The M5 intersector takes three device pointers from fixed uniforms. */
   if (!vertex_stage && hk_m5_fragment_rq(dev)) {
      if (!cmd->current_cs.gfx || !dev->m5_rt.as_table_uniform->va)
         return false;

      *range = (struct agx3_ioto_uniform_range){
         .start_halfs = HK_M5_RT_UNIFORM_BASE,
         .size_halfs = HK_M5_RT_UNIFORM_HALFS,
         .address = dev->m5_rt.as_table_uniform->va->addr,
      };
      hk_cmd_buffer_retain_bo(cmd, dev->m5_rt.as_table_uniform);
      cmd->current_cs.gfx->gen1_native_fragment_rq = true;
      return true;
   }

   if (!dev->gen1_native_rq ||
       cmd->state.gfx.render.tilebuffer.nr_samples > 1) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }
   if (!cmd->current_cs.gfx)
      return false;

   uint32_t context[30] = {[17] = 0x6f};
   if (!hk_gen1_upload_rq_uniforms(cmd, context, ARRAY_SIZE(context), true,
                                   range))
      return false;
   if (vertex_stage)
      cmd->current_cs.gfx->gen1_native_vertex_rq = true;
   else
      cmd->current_cs.gfx->gen1_native_fragment_rq = true;
   return true;
}
