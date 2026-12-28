/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Exercise the production query uploader with CPU-backed allocation and BO
 * reference fixtures. No DRM device or GPU execution is required.
 */
#include "hk_acceleration_structure.h"
#include "hk_cmd_buffer.h"
#include "hk_nir_vertex_preamble.h"
#include "aurora/lib/agx_scs_layout.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#undef NDEBUG
#include <assert.h>

static const uint64_t packed = UINT64_C(0x0130000060010070);
static const uint64_t table = UINT64_C(0x4321000000);
static void *allocations[16];
static uint32_t allocation_sizes[16];
static unsigned allocation_count, retained_count;
static uint32_t last_size, last_alignment;
static bool fail_alloc;
static uint64_t override_alloc_gpu;

#define CANARY_BYTES 64u
#define CANARY_BYTE  0x5au

struct agx_ptr
hk_pool_alloc_from_slow(struct hk_cmd_buffer *cmd, struct hk_uploader *uploader,
                        uint32_t size, uint32_t alignment,
                        enum hk_cmd_bo_type type)
{
   assert(type == HK_CMD_BO_MAIN);
   last_size = size;
   last_alignment = alignment;
   if (fail_alloc)
      return (struct agx_ptr){0};

   assert(allocation_count < ARRAY_SIZE(allocations));
   void *map = malloc((size_t)size + CANARY_BYTES);
   assert(map);
   /* Uninitialized pool memory must never leak into the uniform block. */
   memset(map, 0xa5, size);
   memset((uint8_t *)map + size, CANARY_BYTE, CANARY_BYTES);
   allocations[allocation_count] = map;
   allocation_sizes[allocation_count] = size;
   allocation_count++;
   const uint64_t gpu = override_alloc_gpu
                           ? override_alloc_gpu
                           : UINT64_C(0x3000000000) +
                                allocation_count * UINT64_C(0x1000000);
   return (struct agx_ptr){
      .cpu = map,
      .gpu = gpu,
   };
}

void
hk_cmd_buffer_retain_bo(struct hk_cmd_buffer *cmd, struct agx_bo *bo)
{
   assert(bo == hk_cmd_buffer_device(cmd)->gen1_rq_state ||
          bo == hk_cmd_buffer_device(cmd)->gen1_rq_compact_state ||
          bo == hk_cmd_buffer_device(cmd)->gen1_rq_code ||
          bo == hk_cmd_buffer_device(cmd)->gen1_rq_ift);
   retained_count++;
}

uint64_t
hk_gen1_ray_query_scs_layout_for(bool candidates)
{
   return candidates ? packed : UINT64_C(0x0058000060010070);
}

uint64_t
hk_gen1_upload_as_table(struct hk_cmd_buffer *cmd)
{
   return table;
}

VkResult
__vk_errorf(const void *obj, VkResult error, const char *file, int line,
            const char *format, ...)
{
   return error;
}

static bool
allocation_canaries_intact(void)
{
   for (unsigned i = 0; i < allocation_count; ++i) {
      const uint8_t *tail = (const uint8_t *)allocations[i] + allocation_sizes[i];
      for (unsigned j = 0; j < CANARY_BYTES; ++j) {
         if (tail[j] != CANARY_BYTE)
            return false;
      }
   }
   return true;
}

static void
reset_allocations(void)
{
   for (unsigned i = 0; i < allocation_count; ++i)
      free(allocations[i]);
   allocation_count = retained_count = 0;
}

static uint64_t
read64(const void *ptr)
{
   uint64_t value;
   memcpy(&value, ptr, sizeof(value));
   return value;
}

static uint16_t
read16(const void *ptr)
{
   uint16_t value;
   memcpy(&value, ptr, sizeof(value));
   return value;
}

static int
check_null_guards(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   struct hk_cs *cs = calloc(1, sizeof(*cs));
   assert(dev && cmd && cs);
   cmd->vk.base.device = &dev->vk;
   cmd->current_cs.gfx = cs;
   dev->gen1_native_rq = true;

   struct agx_scs_layout_gen2 scs;
   assert(agx_scs_layout_gen1_init(packed, &scs));
   uint32_t context[30] = {0};
   struct agx3_ioto_uniform_range range = {
      .start_halfs = 7, .size_halfs = 9, .address = UINT64_C(0x1234),
   };

   reset_allocations();
   if (hk_gen1_query_state(NULL, &scs) != 0) {
      fprintf(stderr, "FAIL: hk_gen1_query_state accepted NULL cmd\n");
      return 1;
   }
   if (hk_gen1_query_state(cmd, NULL) != 0) {
      fprintf(stderr, "FAIL: hk_gen1_query_state accepted NULL scs\n");
      return 1;
   }
   if (hk_gen1_query_state(cmd, &scs) != 0) {
      fprintf(stderr, "FAIL: hk_gen1_query_state accepted missing state BO\n");
      return 1;
   }

   struct agx_bo bo_no_va = {0};
   dev->gen1_rq_state = &bo_no_va;
   if (hk_gen1_query_state(cmd, &scs) != 0 || retained_count != 0) {
      fprintf(stderr, "FAIL: hk_gen1_query_state accepted state BO with NULL va\n");
      return 1;
   }

   struct agx_va zero_va = {.addr = 0};
   struct agx_bo bo_zero_va = {.va = &zero_va};
   dev->gen1_rq_state = &bo_zero_va;
   if (hk_gen1_query_state(cmd, &scs) != 0 || retained_count != 0) {
      fprintf(stderr, "FAIL: hk_gen1_query_state accepted zero VA or retained BO\n");
      return 1;
   }

   struct agx_va valid_va = {.addr = UINT64_C(0x4567000000)};
   struct agx_bo valid_bo = {.va = &valid_va};
   dev->gen1_rq_state = &valid_bo;
   if (hk_gen1_upload_rq_uniforms(NULL, context, ARRAY_SIZE(context), false, &range) ||
       hk_gen1_upload_rq_uniforms(cmd, NULL, ARRAY_SIZE(context), false, &range) ||
       hk_gen1_upload_rq_uniforms(cmd, context, ARRAY_SIZE(context), false, NULL)) {
      fprintf(stderr, "FAIL: hk_gen1_upload_rq_uniforms accepted NULL pointer\n");
      return 1;
   }
   if (hk_gen1_upload_fragment_query_state(NULL, false, &range) ||
       hk_gen1_upload_fragment_query_state(cmd, false, NULL)) {
      fprintf(stderr, "FAIL: hk_gen1_upload_fragment_query_state accepted NULL pointer\n");
      return 1;
   }
   if (allocation_count != 0 || retained_count != 0 ||
       range.address != UINT64_C(0x1234)) {
      fprintf(stderr, "FAIL: NULL-guard rejection left side effects\n");
      return 1;
   }

   reset_allocations();
   free(cs);
   free(cmd);
   free(dev);
   return 0;
}

static int
check_context_overflow(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(dev && cmd);
   cmd->vk.base.device = &dev->vk;

   struct agx_va va = {.addr = UINT64_C(0x4567000000)};
   struct agx_bo bo = {.va = &va}, code = {0}, ift = {0};
   dev->gen1_rq_state = &bo;
   dev->gen1_rq_code = &code;
   dev->gen1_rq_ift = &ift;
   dev->gen1_native_rq = true;

   uint32_t big_ctx[44];
   for (unsigned i = 0; i < ARRAY_SIZE(big_ctx); ++i)
      big_ctx[i] = 0x11220000u + i;
   struct agx3_ioto_uniform_range range = {
      .start_halfs = 5, .size_halfs = 6, .address = UINT64_C(0xbeef),
   };

   reset_allocations();
   const bool ret_41 =
      hk_gen1_upload_rq_uniforms(cmd, big_ctx, 41, false, &range);
   const bool canary_ok = allocation_canaries_intact();
   const bool ret_wrap = hk_gen1_upload_rq_uniforms(
      cmd, big_ctx, (UINT_MAX / sizeof(uint32_t)) + 2u, false, &range);
   const bool ok = !ret_41 && !ret_wrap && canary_ok &&
                   allocation_count == 0 && retained_count == 0 &&
                   range.address == UINT64_C(0xbeef);
   reset_allocations();
   free(cmd);
   free(dev);
   if (!ok) {
      fprintf(stderr,
              "FAIL: context_words > 40 overflowed 512-byte uniform buffer "
              "(ret_41=%d ret_wrap=%d canary_ok=%d)\n",
              ret_41, ret_wrap, canary_ok);
      return 1;
   }
   return 0;
}

static int
check_context_underflow(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(dev && cmd);
   cmd->vk.base.device = &dev->vk;

   struct agx_va va = {.addr = UINT64_C(0x4567000000)};
   struct agx_bo bo = {.va = &va}, code = {0}, ift = {0};
   dev->gen1_rq_state = &bo;
   dev->gen1_rq_code = &code;
   dev->gen1_rq_ift = &ift;

   const uint32_t guard = 0xdeadbeefu;
   struct agx3_ioto_uniform_range range = {
      .start_halfs = 1, .size_halfs = 2, .address = UINT64_C(0xabcd),
   };

   /* Case 1: every upload writes context[20], needs >= 21 words. */
   uint32_t buf[32];
   for (unsigned i = 0; i < ARRAY_SIZE(buf); ++i)
      buf[i] = guard;
   reset_allocations();
   if (hk_gen1_upload_rq_uniforms(cmd, buf, 20, false, &range) ||
       buf[20] != guard || allocation_count != 0 || retained_count != 0) {
      fprintf(stderr, "FAIL: short context (20 words) wrote OOB into context[20]\n");
      reset_allocations();
      free(cmd);
      free(dev);
      return 1;
   }

   /* Case 2: profile path writes context[26..27], needs >= 28 words. */
   for (unsigned i = 0; i < ARRAY_SIZE(buf); ++i)
      buf[i] = guard;
   reset_allocations();
   if (hk_gen1_upload_rq_uniforms(cmd, buf, 24, true, &range) ||
       buf[26] != guard || buf[27] != guard || allocation_count != 0 ||
       retained_count != 0 || range.address != UINT64_C(0xabcd)) {
      fprintf(stderr, "FAIL: short context (24 words, profile) wrote OOB into context[26..27]\n");
      reset_allocations();
      free(cmd);
      free(dev);
      return 1;
   }

   reset_allocations();
   free(cmd);
   free(dev);
   return 0;
}

static int
check_late_gfx_and_state_fail(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(dev && cmd);
   cmd->vk.base.device = &dev->vk;
   cmd->current_cs.gfx = NULL;
   dev->gen1_native_rq = true;

   struct agx_va va = {.addr = UINT64_C(0x4567000000)};
   struct agx_bo bo = {.va = &va}, code = {0}, ift = {0};
   dev->gen1_rq_state = &bo;
   dev->gen1_rq_code = &code;
   dev->gen1_rq_ift = &ift;

   struct agx3_ioto_uniform_range range = {
      .start_halfs = 3, .size_halfs = 4, .address = UINT64_C(0x9999),
   };

   /* Missing gfx CS must fail up front without pool allocations, BO retains,
    * or clobbering *range. */
   reset_allocations();
   if (hk_gen1_upload_fragment_query_state(cmd, false, &range) ||
       allocation_count != 0 || retained_count != 0 ||
       range.address != UINT64_C(0x9999)) {
      fprintf(stderr,
              "FAIL: NULL current_cs.gfx leaked allocs=%u retains=%u range=0x%llx\n",
              allocation_count, retained_count,
              (unsigned long long)range.address);
      reset_allocations();
      free(cmd);
      free(dev);
      return 1;
   }

   /* Failed hk_gen1_query_state() must not still allocate the 512-byte uniform
    * block. */
   dev->gen1_rq_state = NULL;
   uint32_t context[30] = {0};
   reset_allocations();
   const bool ok_u =
      hk_gen1_upload_rq_uniforms(cmd, context, ARRAY_SIZE(context), false, &range);
   if (ok_u || allocation_count != 0 || retained_count != 0 ||
       range.address != UINT64_C(0x9999)) {
      fprintf(stderr,
              "FAIL: failed query_state still allocated uniforms (allocs=%u)\n",
              allocation_count);
      reset_allocations();
      free(cmd);
      free(dev);
      return 1;
   }

   reset_allocations();
   free(cmd);
   free(dev);
   return 0;
}

static int
check_va_wraparound(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(dev && cmd);
   cmd->vk.base.device = &dev->vk;

   struct agx_va va = {.addr = UINT64_MAX - UINT64_C(0x1000)};
   struct agx_bo bo = {.va = &va}, code = {0}, ift = {0};
   dev->gen1_rq_state = &bo;
   dev->gen1_rq_code = &code;
   dev->gen1_rq_ift = &ift;

   uint32_t context[30] = {0};
   struct agx3_ioto_uniform_range range = {
      .start_halfs = 1, .size_halfs = 2, .address = UINT64_C(0x7777),
   };

   /* u.gpu + 96 (HK_GEN1_RQ_CONTEXT_OFFSET) wraps. */
   va.addr = UINT64_C(0x4567000000);
   override_alloc_gpu = UINT64_MAX - UINT64_C(50);
   reset_allocations();
   const bool wrapped_ctx =
      hk_gen1_upload_rq_uniforms(cmd, context, ARRAY_SIZE(context), false, &range);
   override_alloc_gpu = 0;
   if (wrapped_ctx || range.address != UINT64_C(0x7777)) {
      fprintf(stderr, "FAIL: u.gpu + 96 VA wraparound was accepted\n");
      reset_allocations();
      free(cmd);
      free(dev);
      return 1;
   }

   reset_allocations();
   free(cmd);
   free(dev);
   return 0;
}

int
main(int argc, char **argv)
{
   if (argc > 1) {
      if (!strcmp(argv[1], "--check-null-guards"))
         return check_null_guards();
      if (!strcmp(argv[1], "--check-context-overflow"))
         return check_context_overflow();
      if (!strcmp(argv[1], "--check-context-underflow"))
         return check_context_underflow();
      if (!strcmp(argv[1], "--check-late-gfx-and-state-fail"))
         return check_late_gfx_and_state_fail();
      if (!strcmp(argv[1], "--check-va-wraparound"))
         return check_va_wraparound();
      fprintf(stderr, "unknown option: %s\n", argv[1]);
      return 2;
   }
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   struct hk_cs *cs = calloc(1, sizeof(*cs));
   assert(dev && cmd && cs);
   cmd->vk.base.device = &dev->vk;
   cmd->current_cs.gfx = cs;
   dev->gen1_native_rq = true;

   struct agx_scs_layout_gen2 scs;
   assert(agx_scs_layout_gen1_init(packed, &scs));

   /* Shared storage is addressed without allocating or mapping it. A second
    * command buffer sees the same immutable template. */
   struct agx_va va = {.addr = UINT64_C(0x4567000000)};
   struct agx_bo bo = {.va = &va};
   struct agx_bo code = {0}, ift = {0};
   dev->gen1_rq_state = &bo;
   dev->gen1_rq_code = &code;
   dev->gen1_rq_ift = &ift;
   struct hk_cmd_buffer *other = calloc(1, sizeof(*other));
   assert(other);
   other->vk.base.device = &dev->vk;
   fail_alloc = true;
   assert(hk_gen1_query_state(cmd, &scs) == va.addr);
   assert(hk_gen1_query_state(other, &scs) == va.addr);
   assert(allocation_count == 0 && retained_count == 2);
   fail_alloc = false;

   /* The real fragment and vertex upload paths allocate only the compact
    * uniform/context block and the 8-byte profile, while retaining the device
    * state, runtime code, and IFT BOs. */
   struct agx3_ioto_uniform_range range;
   for (unsigned stage = 0; stage < 2; ++stage) {
      reset_allocations();
      assert(hk_gen1_upload_fragment_query_state(cmd, stage, &range));
      assert(allocation_count == 2);
      assert(allocation_sizes[0] == 256);
      assert(last_size == 8 && last_alignment == 8);
      const uint8_t *u = allocations[0];
      const uint32_t *uw = (const uint32_t *)u;
      assert(range.start_halfs == 0 &&
             range.size_halfs == HK_NATIVE_QUERY_STATE_HALFS);
      assert(read64(u + 4 * 2) == UINT64_C(0x0000004000000000));
      assert(read64(u + 8 * 2) == UINT64_C(0x6000));
      assert(read64(u + 12 * 2) == UINT64_C(0x8000));
      assert(read64(u + 16 * 2) == UINT64_C(1));
      assert(read64(u + 20 * 2) == range.address + 96);
      assert(uw[24 / 2] == 0x100);
      assert(read16(u + HK_GEN1_RQ_CANDIDATE_CONTEXT_UNIFORM * 2) == 0x0006);
      assert(read16(u + HK_GEN1_RQ_COMPACT_CONTEXT_UNIFORM * 2) == 0);
      assert(read64(u + 32 * 2) == table && read64(u + 96 + 48) == table);
      assert(read64(allocations[1]) == packed);
      assert(retained_count == 3); /* image, code, IFT */
   }
   assert(cs->gen1_native_fragment_rq && cs->gen1_native_vertex_rq);
   reset_allocations();

   /* Per-shader compact (88 B/thread, 0x0058) vs candidate (304 B/thread, 0x0130)
    * compute uniform upload selects the matching state BO, request word, and
    * intersect_ray context constant. */
   struct agx_va compact_va = {.addr = UINT64_C(0x4678000000)};
   struct agx_bo compact_bo = {.va = &compact_va};
   dev->gen1_rq_compact_state = &compact_bo;
   {
      uint32_t context[28] = {0};
      assert(hk_gen1_upload_rq_uniforms_ex(cmd, context, ARRAY_SIZE(context),
                                           false, false, &range));
      assert(allocation_count == 1 && retained_count == 3);
      assert(allocation_sizes[0] == 256);
      const uint8_t *u = allocations[0];
      const uint32_t *uw = (const uint32_t *)u;
      assert(range.start_halfs == 0 &&
             range.size_halfs == HK_NATIVE_QUERY_STATE_HALFS);
      assert(read64(u + 4 * 2) == 0);
      assert(read64(u + 8 * 2) == UINT64_C(0x6000));
      assert(read64(u + 12 * 2) == UINT64_C(0x8000));
      assert(read64(u + 16 * 2) == UINT64_C(1));
      assert(read64(u + 20 * 2) == range.address + 96);
      assert(uw[24 / 2] == 0x100);
      assert(read16(u + HK_GEN1_RQ_COMPACT_CONTEXT_UNIFORM * 2) == 0x0001);
      assert(read16(u + HK_GEN1_RQ_CANDIDATE_CONTEXT_UNIFORM * 2) == 0);
      assert(read64(u + 32 * 2) == table && read64(u + 96 + 48) == table);
      assert(context[2] == (uint32_t)UINT64_C(0x0058000060010070));
      assert(context[3] == (uint32_t)(UINT64_C(0x0058000060010070) >> 32));
      reset_allocations();

      memset(context, 0, sizeof(context));
      assert(hk_gen1_upload_rq_uniforms_ex(cmd, context, ARRAY_SIZE(context),
                                           false, true, &range));
      assert(allocation_count == 1 && retained_count == 3);
      u = allocations[0];
      uw = (const uint32_t *)u;
      assert(range.start_halfs == 0 &&
             range.size_halfs == HK_NATIVE_QUERY_STATE_HALFS);
      assert(read64(u + 4 * 2) == UINT64_C(0x0000004000000000));
      assert(read64(u + 8 * 2) == UINT64_C(0x6000));
      assert(read64(u + 12 * 2) == UINT64_C(0x8000));
      assert(read64(u + 16 * 2) == UINT64_C(1));
      assert(read64(u + 20 * 2) == range.address + 96);
      assert(uw[24 / 2] == 0x100);
      assert(read16(u + HK_GEN1_RQ_CANDIDATE_CONTEXT_UNIFORM * 2) == 0x0006);
      assert(read16(u + HK_GEN1_RQ_COMPACT_CONTEXT_UNIFORM * 2) == 0);
      assert(read64(u + 32 * 2) == table && read64(u + 96 + 48) == table);
      assert(context[2] == (uint32_t)UINT64_C(0x0130000060010070));
      assert(context[3] == (uint32_t)(UINT64_C(0x0130000060010070) >> 32));
      reset_allocations();
   }
   dev->gen1_rq_compact_state = NULL;

   fail_alloc = true;
   assert(!hk_gen1_upload_fragment_query_state(cmd, false, &range));
   assert(allocation_count == 0);
   fail_alloc = false;
   dev->gen1_native_rq = false;
   assert(!hk_gen1_upload_fragment_query_state(cmd, false, &range));
   assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
   assert(allocation_count == 0);

   puts("shared fragment/vertex upload: 256 uniform bytes + 8 profile bytes");
   free(other);
   free(cs);
   free(cmd);
   free(dev);

   assert(check_null_guards() == 0);
   assert(check_context_overflow() == 0);
   assert(check_context_underflow() == 0);
   assert(check_late_gfx_and_state_fail() == 0);
   assert(check_va_wraparound() == 0);
   return 0;
}
