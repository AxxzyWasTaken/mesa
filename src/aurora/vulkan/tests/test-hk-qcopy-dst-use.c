/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for hk_device_memory_note_qcopy_dst_use() atomic publication
 * ordering: mem->qcopy_dst_bind_gen must not become visible to concurrent
 * lockless readers before watch installation, bloom conflict demotion, and
 * BDA stream-end flush arming have completed.
 */
#undef NDEBUG
#include <assert.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hk_device.h"
#include "hk_device_memory.h"

static struct hk_device *
make_test_device(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   assert(dev != NULL);
   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->host_qcopy_enabled = true;
   simple_mtx_init(&dev->qcopy_dst_bind_lock, mtx_plain);
   simple_mtx_init(&dev->image_va_binds_lock, mtx_plain);
   return dev;
}

static void
destroy_test_device(struct hk_device *dev)
{
   simple_mtx_destroy(&dev->image_va_binds_lock);
   simple_mtx_destroy(&dev->qcopy_dst_bind_lock);
   free(dev);
}

static void
init_test_mem(struct hk_device_memory *mem, struct agx_bo *bo,
              struct agx_va *va, uint64_t addr, uint64_t size)
{
   memset(mem, 0, sizeof(*mem));
   memset(bo, 0, sizeof(*bo));
   memset(va, 0, sizeof(*va));
   va->addr = addr;
   va->size_B = size;
   bo->va = va;
   bo->size = size;
   mem->vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   mem->bo = bo;
   mem->cover_size = size;
}

static void
test_single_thread_invariants(void)
{
   struct hk_device *dev = make_test_device();

   /* 1. Ordinary clean slab: installs watch, sets bind gen, no demotion/BDA. */
   struct hk_device_memory mem;
   struct agx_bo bo;
   struct agx_va va;
   init_test_mem(&mem, &bo, &va, UINT64_C(0x10000000), 65536);

   uint64_t gen = hk_device_memory_note_qcopy_dst_use(dev, &mem);
   assert(gen == 1);
   assert(__atomic_load_n(&mem.qcopy_dst_bind_gen, __ATOMIC_ACQUIRE) == 1);
   assert(p_atomic_read(&mem.has_qcopy_dst_binding));
   assert(p_atomic_read(&mem.qcopy_dst_watched));
   assert(!p_atomic_read(&mem.qcopy_gpu_conflict_demoted));
   assert(!p_atomic_read(&dev->has_qcopy_dst_bda));
   assert(dev->qcopy_dst_watch_count == 1);
   assert(dev->qcopy_dst_watch[0].lo == va.addr);
   assert(dev->qcopy_dst_watch[0].hi == va.addr + va.size_B);
   assert((dev->qcopy_dst_watch_seq & 1u) == 0);

   /* Repeat call hits lockless fast path and returns the same gen. */
   assert(hk_device_memory_note_qcopy_dst_use(dev, &mem) == 1);
   assert(dev->qcopy_dst_watch_count == 1);

   hk_device_memory_unwatch_qcopy_dst(dev, &mem);
   assert(!p_atomic_read(&mem.qcopy_dst_watched));
   assert(dev->qcopy_dst_watch_count == 0);

   /* 2. Pre-registration bloom hit: demotes slab, bumps alias gen, removes
    *    watch, and does not arm has_qcopy_dst_bda even if BDA was queried. */
   struct hk_device_memory bloom_mem;
   struct agx_bo bloom_bo;
   struct agx_va bloom_va;
   init_test_mem(&bloom_mem, &bloom_bo, &bloom_va, UINT64_C(0x20000000), 65536);
   bloom_mem.qcopy_bda_queried = true;
   hk_device_memory_note_qcopy_gpu_bound_addr(dev, bloom_va.addr + 0x100);

   const uint32_t alias_before = p_atomic_read(&dev->qcopy_alias_gen);
   gen = hk_device_memory_note_qcopy_dst_use(dev, &bloom_mem);
   assert(gen == 2);
   assert(p_atomic_read(&bloom_mem.qcopy_gpu_conflict_demoted));
   assert(p_atomic_read(&dev->qcopy_alias_gen) == alias_before + 1);
   assert(!p_atomic_read(&bloom_mem.qcopy_dst_watched));
   assert(dev->qcopy_dst_watch_count == 0);
   assert(!p_atomic_read(&dev->has_qcopy_dst_bda));

   /* 3. Pre-registration BDA query without bloom conflict arms BDA flush. */
   struct hk_device_memory bda_mem;
   struct agx_bo bda_bo;
   struct agx_va bda_va;
   init_test_mem(&bda_mem, &bda_bo, &bda_va, UINT64_C(0x30000000), 65536);
   bda_mem.qcopy_bda_queried = true;

   gen = hk_device_memory_note_qcopy_dst_use(dev, &bda_mem);
   assert(gen == 3);
   assert(!p_atomic_read(&bda_mem.qcopy_gpu_conflict_demoted));
   assert(p_atomic_read(&bda_mem.qcopy_dst_watched));
   assert(p_atomic_read(&dev->has_qcopy_dst_bda));
   hk_device_memory_unwatch_qcopy_dst(dev, &bda_mem);

   /* 4. Watch table overflow sets qcopy_dst_watch_overflow and still publishes
    *    qcopy_dst_bind_gen cleanly. */
   struct hk_device_memory fill_mems[HK_QCOPY_DST_WATCH_MAX + 1];
   struct agx_bo fill_bos[HK_QCOPY_DST_WATCH_MAX + 1];
   struct agx_va fill_vas[HK_QCOPY_DST_WATCH_MAX + 1];
   for (unsigned i = 0; i <= HK_QCOPY_DST_WATCH_MAX; ++i) {
      init_test_mem(&fill_mems[i], &fill_bos[i], &fill_vas[i],
                    UINT64_C(0x40000000) + (uint64_t)i * 0x200000, 65536);
      uint64_t g = hk_device_memory_note_qcopy_dst_use(dev, &fill_mems[i]);
      assert(g > 0);
   }
   assert(__atomic_load_n(&dev->qcopy_dst_watch_overflow, __ATOMIC_ACQUIRE));
   assert(!p_atomic_read(&fill_mems[HK_QCOPY_DST_WATCH_MAX].qcopy_dst_watched));

   destroy_test_device(dev);
}

enum race_mode {
   RACE_BLOOM_DEMOTE,
   RACE_BDA_ARM,
};

struct race_ctx {
   struct hk_device *dev;
   enum race_mode mode;
   unsigned iters;
   pthread_barrier_t start_bar;
   pthread_barrier_t end_bar;
   struct hk_device_memory *cur_mem;
   uint32_t alias_before;
   unsigned violations;
};

static void *
race_reader_spin_fn(void *arg)
{
   struct race_ctx *ctx = arg;
   for (unsigned i = 0; i < ctx->iters; ++i) {
      pthread_barrier_wait(&ctx->start_bar);

      struct hk_device_memory *mem = ctx->cur_mem;
      uint64_t gen;
      do {
         gen = __atomic_load_n(&mem->qcopy_dst_bind_gen, __ATOMIC_ACQUIRE);
      } while (gen == 0);

      /* The instant mem->qcopy_dst_bind_gen is published via RELEASE/ACQUIRE,
       * every registration side effect MUST already be visible. */
      if (!p_atomic_read(&mem->has_qcopy_dst_binding))
         p_atomic_inc(&ctx->violations);

      if (ctx->mode == RACE_BLOOM_DEMOTE) {
         if (!p_atomic_read(&mem->qcopy_gpu_conflict_demoted) ||
             p_atomic_read(&ctx->dev->qcopy_alias_gen) <= ctx->alias_before ||
             p_atomic_read(&mem->qcopy_dst_watched))
            p_atomic_inc(&ctx->violations);
      } else {
         if (!p_atomic_read(&ctx->dev->has_qcopy_dst_bda) ||
             !p_atomic_read(&mem->qcopy_dst_watched) ||
             (__atomic_load_n(&ctx->dev->qcopy_dst_watch_seq, __ATOMIC_ACQUIRE) &
              1u) != 0 ||
             __atomic_load_n(&ctx->dev->qcopy_dst_watch_count,
                             __ATOMIC_ACQUIRE) == 0)
            p_atomic_inc(&ctx->violations);
      }

      pthread_barrier_wait(&ctx->end_bar);
   }
   return NULL;
}

static void *
race_reader_call_fn(void *arg)
{
   struct race_ctx *ctx = arg;
   for (unsigned i = 0; i < ctx->iters; ++i) {
      pthread_barrier_wait(&ctx->start_bar);

      struct hk_device_memory *mem = ctx->cur_mem;
      uint64_t gen = hk_device_memory_note_qcopy_dst_use(ctx->dev, mem);
      assert(gen != 0);

      if (ctx->mode == RACE_BLOOM_DEMOTE) {
         if (!p_atomic_read(&mem->qcopy_gpu_conflict_demoted) ||
             p_atomic_read(&ctx->dev->qcopy_alias_gen) <= ctx->alias_before ||
             p_atomic_read(&mem->qcopy_dst_watched))
            p_atomic_inc(&ctx->violations);
      } else {
         if (!p_atomic_read(&ctx->dev->has_qcopy_dst_bda) ||
             !p_atomic_read(&mem->qcopy_dst_watched))
            p_atomic_inc(&ctx->violations);
      }

      pthread_barrier_wait(&ctx->end_bar);
   }
   return NULL;
}

static void
run_publication_race(enum race_mode mode, unsigned iters)
{
   struct hk_device *dev = make_test_device();
   struct race_ctx ctx = {
      .dev = dev,
      .mode = mode,
      .iters = iters,
   };
   assert(!pthread_barrier_init(&ctx.start_bar, NULL, 3));
   assert(!pthread_barrier_init(&ctx.end_bar, NULL, 3));

   pthread_t th_spin, th_call;
   assert(!pthread_create(&th_spin, NULL, race_reader_spin_fn, &ctx));
   assert(!pthread_create(&th_call, NULL, race_reader_call_fn, &ctx));

   const uint64_t bloom_addr = UINT64_C(0x80000000);
   if (mode == RACE_BLOOM_DEMOTE)
      hk_device_memory_note_qcopy_gpu_bound_addr(dev, bloom_addr + 0x40);

   struct hk_device_memory mem;
   struct agx_bo bo;
   struct agx_va va;

   for (unsigned i = 0; i < iters; ++i) {
      if (mode == RACE_BLOOM_DEMOTE) {
         init_test_mem(&mem, &bo, &va, bloom_addr, 65536);
         ctx.alias_before = p_atomic_read(&dev->qcopy_alias_gen);
      } else {
         /* Use a fresh non-bloom VA each iteration and clear has_qcopy_dst_bda
          * between rounds while workers are quiesced at the barrier. */
         init_test_mem(&mem, &bo, &va,
                       UINT64_C(0x100000000) + (uint64_t)i * 0x10000, 65536);
         mem.qcopy_bda_queried = true;
         p_atomic_set(&dev->has_qcopy_dst_bda, false);
         dev->qcopy_dst_watch_count = 0;
         dev->qcopy_dst_watch_overflow = false;
      }
      ctx.cur_mem = &mem;

      pthread_barrier_wait(&ctx.start_bar);
      uint64_t gen = hk_device_memory_note_qcopy_dst_use(dev, &mem);
      assert(gen != 0);
      pthread_barrier_wait(&ctx.end_bar);

      if (mem.qcopy_dst_watched)
         hk_device_memory_unwatch_qcopy_dst(dev, &mem);
   }

   assert(!pthread_join(th_spin, NULL));
   assert(!pthread_join(th_call, NULL));
   assert(p_atomic_read(&ctx.violations) == 0);

   pthread_barrier_destroy(&ctx.start_bar);
   pthread_barrier_destroy(&ctx.end_bar);
   destroy_test_device(dev);
}

int
main(void)
{
   test_single_thread_invariants();
   run_publication_race(RACE_BLOOM_DEMOTE, 4000);
   run_publication_race(RACE_BDA_ARM, 4000);
   puts("PASS: hk_device_memory_note_qcopy_dst_use publishes bind_gen only after "
        "watch registration, bloom conflict demotion, and BDA flush arming");
   return 0;
}
