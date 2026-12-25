/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* agx_dev_native_compute_preamble(): the chip table's qualified chips, plus G15 whose
 * firmware takes the spill-carrying compute launch, which the kernel reports
 * as DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH. The HAL generation does not
 * decide it. */

#include "agx_bo.h"
#include "agx_device.h"
#include "agx_device_aurora.h"
#include "agx_linker.h"
#include "pool.h"

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned failures;
static unsigned checks;

#define CHECK(condition)                                                       \
   do {                                                                        \
      checks++;                                                                \
      if (!(condition)) {                                                      \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);       \
         failures++;                                                           \
      }                                                                        \
   } while (0)

static void
device(struct agx_device *dev, enum agx_chip chip, uint64_t features,
       uint32_t hal)
{
   *dev = (struct agx_device){0};
   dev->chip = chip;
   dev->params.features = features;
   dev->params.gpu_hal_generation = hal;
}

struct pool_mock_state {
   uint32_t next_handle;
   uint64_t next_va;
   unsigned alloc_calls;
   unsigned free_calls;
   bool alloc_va;
   bool alloc_fail;
};

static struct pool_mock_state pool_mock;

static struct agx_bo *
pool_mock_bo_alloc(struct agx_device *dev, size_t size, size_t align,
                   enum agx_bo_flags flags, struct agx_va *va)
{
   (void)va;
   pool_mock.alloc_calls++;
   if (pool_mock.alloc_fail || size > (64u * 1024u * 1024u))
      return NULL;

   const uint32_t handle = ++pool_mock.next_handle;
   simple_mtx_lock(&dev->bo_map_lock);
   struct agx_bo *bo = agx_lookup_bo(dev, handle);
   agx_include_bo_handle(dev, handle);
   simple_mtx_unlock(&dev->bo_map_lock);

   bo->dev = dev;
   bo->size = size;
   bo->align = align;
   bo->flags = flags;
   bo->handle = bo->uapi_handle = handle;
   bo->prime_fd = -1;
   if (pool_mock.alloc_va) {
      const uint64_t effective_align =
         align > AIL_PAGESIZE ? align : (uint64_t)AIL_PAGESIZE;
      bo->va = agx_va_alloc(dev, size, effective_align, AGX_VA_LOW, 0);
      if (!bo->va)
         abort();
   }
   return bo;
}

static void
pool_mock_bo_mmap(struct agx_device *dev, struct agx_bo *bo, void *fixed_addr,
                  size_t length)
{
   (void)dev;
   (void)fixed_addr;
   bo->_map_size = length ?: bo->size;
   bo->_map = calloc(1, bo->_map_size);
   if (!bo->_map)
      abort();
}

static void
pool_mock_bo_munmap(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   free(bo->_map);
   bo->_map = NULL;
   bo->_map_size = 0;
}

static void
pool_mock_bo_free(struct agx_device *dev, uint32_t handle)
{
   (void)dev;
   (void)handle;
   pool_mock.free_calls++;
}

static int
pool_mock_bo_madvise(struct agx_device *dev, uint32_t handle, bool dontneed,
                     bool *retained)
{
   (void)dev;
   (void)handle;
   (void)dontneed;
   if (retained)
      *retained = true;
   return 0;
}

static int
pool_mock_bo_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
                  uint32_t count)
{
   (void)dev;
   (void)ops;
   (void)count;
   return 0;
}

static void
pool_mock_device_init(struct agx_device *dev)
{
   memset(dev, 0, sizeof(*dev));
   memset(&pool_mock, 0, sizeof(pool_mock));
   pool_mock.alloc_va = true;
   /* Start on an odd 16 KiB page (0x10004000) so alignments > 16 KiB fail
    * unless agx_pool explicitly passes the requested alignment to bo_alloc. */
   pool_mock.next_va = UINT64_C(0x10004000);

   dev->fd = -1;
   dev->guard_size = AIL_PAGESIZE;
   dev->ops.bo_alloc = pool_mock_bo_alloc;
   dev->ops.bo_mmap = pool_mock_bo_mmap;
   dev->ops.bo_munmap = pool_mock_bo_munmap;
   dev->ops.bo_free = pool_mock_bo_free;
   dev->ops.bo_madvise = pool_mock_bo_madvise;
   dev->ops.bo_bind = pool_mock_bo_bind;

   simple_mtx_init(&dev->bo_map_lock, mtx_plain);
   simple_mtx_init(&dev->bo_cache.lock, mtx_plain);
   simple_mtx_init(&dev->vma_lock, mtx_plain);
   simple_mtx_init(&dev->usc_vma_lock, mtx_plain);
   util_sparse_array_init(&dev->bo_map, sizeof(struct agx_bo), 64);
   list_inithead(&dev->bo_cache.lru);
   for (unsigned i = 0; i < ARRAY_SIZE(dev->bo_cache.buckets); ++i)
      list_inithead(&dev->bo_cache.buckets[i]);
   util_vma_heap_init(&dev->main_heap, UINT64_C(0x10004000),
                      UINT64_C(0x40000000));
}

static void
pool_mock_device_finish(struct agx_device *dev)
{
   agx_bo_cache_evict_all(dev);
   util_vma_heap_finish(&dev->main_heap);
   util_sparse_array_finish(&dev->bo_map);
   simple_mtx_destroy(&dev->usc_vma_lock);
   simple_mtx_destroy(&dev->vma_lock);
   simple_mtx_destroy(&dev->bo_cache.lock);
   simple_mtx_destroy(&dev->bo_map_lock);
}

static void
check_pool_upload_shift_ub(void)
{
   struct agx_device dev;
   pool_mock_device_init(&dev);

   struct agx_pool pool;
   agx_pool_init(&pool, &dev, "pool-shift-ub", 0, false);

   /* Positive controls: small upload aligns to next POT; >16 KiB upload aligns
    * to page size and copies bytes intact. */
   const uint8_t small_src[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
   const uint64_t gpu_small = agx_pool_upload(&pool, small_src, sizeof(small_src));
   CHECK(gpu_small != 0 && (gpu_small & 15u) == 0 && !pool.failed);
   CHECK(pool.transient_bo && pool.transient_bo->_map &&
         memcmp(pool.transient_bo->_map, small_src, sizeof(small_src)) == 0);

   uint8_t *med_src = malloc(20000);
   CHECK(med_src != NULL);
   if (med_src) {
      memset(med_src, 0x3c, 20000);
      const uint64_t gpu_med = agx_pool_upload(&pool, med_src, 20000);
      CHECK(gpu_med != 0 && (gpu_med & (AIL_PAGESIZE - 1)) == 0 && !pool.failed);
      free(med_src);
   }

   /* Negative control: sizes > 1 GiB / 2 GiB / 4 GiB must not trigger C11
    * shift UB or 32-bit truncation in util_next_power_of_two(sz). */
   pool_mock.alloc_fail = true;
   const uint8_t dummy = 0x77;
   CHECK(agx_pool_upload(&pool, &dummy, (size_t)0x40000001u) == 0 && pool.failed);
   pool.failed = false;
   CHECK(agx_pool_upload(&pool, &dummy, (size_t)0x80000001u) == 0 && pool.failed);
   pool.failed = false;
   if (sizeof(size_t) > sizeof(uint32_t)) {
      CHECK(agx_pool_upload(&pool, &dummy, (size_t)1u << 32) == 0 && pool.failed);
   }

   agx_pool_cleanup(&pool);
   pool_mock_device_finish(&dev);
}

static void
check_pool_align_zero_and_large(void)
{
   struct agx_device dev;
   pool_mock_device_init(&dev);

   struct agx_pool pool;
   agx_pool_init(&pool, &dev, "pool-align", 0, false);

   /* Positive control: first 64B allocation sits at odd 16 KiB VA 0x10004000. */
   struct agx_bo *bo1 = NULL;
   struct agx_ptr p1 = agx_pool_alloc_aligned_with_bo(&pool, 64, 64, &bo1);
   CHECK(bo1 != NULL && p1.cpu != NULL && p1.gpu != 0 && !pool.failed);
   CHECK((p1.gpu & 63u) == 0);
   memset(p1.cpu, 0x5a, 64);

   /* Negative control A: alignment > 16 KiB (32 KiB) must not return a
    * 16 KiB-only VA from either the existing odd-page slab or a fresh slab. */
   struct agx_bo *bo2 = NULL;
   struct agx_ptr p2 = agx_pool_alloc_aligned_with_bo(&pool, 64, 32768, &bo2);
   CHECK(bo2 != NULL && p2.cpu != NULL && p2.gpu != 0 && !pool.failed);
   CHECK((p2.gpu & 32767u) == 0);
   CHECK(bo2->align >= 32768u);

   /* Negative control B: alignment == 0, non-POT, and oversized (> 2^30)
    * non-POT alignments must fail cleanly without shifting UB or overwriting
    * offset 0 of the active BO. */
   const uint8_t payload[16] = {0xa5};
   const size_t off_before = pool.transient_offset;
   struct agx_bo *bo_bad = bo2;
   CHECK(agx_pool_upload_aligned_with_bo(&pool, payload, sizeof(payload), 0,
                                         &bo_bad) == 0);
   CHECK(bo_bad == NULL && pool.failed && pool.transient_offset == off_before);

   pool.failed = false;
   bo_bad = bo2;
   CHECK(agx_pool_upload_aligned_with_bo(&pool, payload, sizeof(payload), 3,
                                         &bo_bad) == 0);
   CHECK(bo_bad == NULL && pool.failed && pool.transient_offset == off_before);

   pool.failed = false;
   bo_bad = bo2;
   CHECK(agx_pool_upload_aligned_with_bo(&pool, payload, sizeof(payload),
                                         0x80000001u, &bo_bad) == 0);
   CHECK(bo_bad == NULL && pool.failed && pool.transient_offset == off_before);

   pool.failed = false;
   struct agx_ptr sink = agx_pool_alloc_aligned_with_bo(&pool, 16, 0, &bo_bad);
   CHECK(sink.cpu != NULL && sink.gpu == 0 && bo_bad == NULL && pool.failed);
   CHECK(pool.transient_offset == off_before);

   /* Verify the original live allocation was never overwritten. */
   for (unsigned i = 0; i < 64; ++i)
      CHECK(((const uint8_t *)p1.cpu)[i] == 0x5a);

   agx_pool_cleanup(&pool);
   pool_mock_device_finish(&dev);
}

static void
check_pool_size_overflow_and_slab_bounds(void)
{
   struct agx_device dev;
   pool_mock_device_init(&dev);

   struct agx_pool pool;
   agx_pool_init(&pool, &dev, "pool-overflow", 0, false);

   /* Positive control 1: exact initial slab fill (offset + sz == 32 KiB)
    * fits in the existing BO without forcing an extra slab. */
   struct agx_bo *bo1 = NULL;
   struct agx_ptr p1 = agx_pool_alloc_aligned_with_bo(&pool, 64, 16, &bo1);
   CHECK(bo1 != NULL && p1.gpu != 0 && !pool.failed);
   CHECK(bo1->size == AGX_POOL_INITIAL_SLAB_SIZE);
   const unsigned allocs_after_first = pool_mock.alloc_calls;

   struct agx_bo *bo_exact = NULL;
   struct agx_ptr p_exact = agx_pool_alloc_aligned_with_bo(
      &pool, AGX_POOL_INITIAL_SLAB_SIZE - 64u, 16, &bo_exact);
   CHECK(bo_exact == bo1 && p_exact.gpu == p1.gpu + 64u && !pool.failed);
   CHECK(pool_mock.alloc_calls == allocs_after_first);

   /* Positive control 2: oversized slab (> 256 KiB) reuses its own trailing
    * page-aligned capacity up to bo->size instead of hardcoding 256 KiB. */
   struct agx_bo *bo_big = NULL;
   const size_t big_sz = 300u * 1024u;
   struct agx_ptr p_big = agx_pool_alloc_aligned_with_bo(&pool, big_sz, 16, &bo_big);
   CHECK(bo_big != NULL && bo_big != bo1 && p_big.gpu != 0 && !pool.failed);
   const unsigned allocs_after_big = pool_mock.alloc_calls;

   struct agx_bo *bo_tail = NULL;
   struct agx_ptr p_tail = agx_pool_alloc_aligned_with_bo(&pool, 64, 16, &bo_tail);
   CHECK(bo_tail == bo_big && p_tail.gpu == p_big.gpu + big_sz && !pool.failed);
   CHECK(pool_mock.alloc_calls == allocs_after_big);

   /* Negative control: size_t wraparound in offset + sz and ALIGN_POT(sz, 16K)
    * must be rejected before accessing the active BO or calling bo_alloc. */
   struct agx_pool ovf_pool;
   agx_pool_init(&ovf_pool, &dev, "pool-wrap", 0, false);
   struct agx_bo *bo_w = NULL;
   struct agx_ptr p_w = agx_pool_alloc_aligned_with_bo(&ovf_pool, 64, 16, &bo_w);
   CHECK(bo_w != NULL && p_w.gpu != 0 && !ovf_pool.failed);

   const uint8_t payload[16] = {0x11};
   const size_t off_before = ovf_pool.transient_offset;
   const unsigned allocs_before = pool_mock.alloc_calls;
   struct agx_bo *bo_ovf = bo_w;
   CHECK(agx_pool_upload_aligned_with_bo(&ovf_pool, payload,
                                         SIZE_MAX - off_before + 1, 16,
                                         &bo_ovf) == 0);
   CHECK(bo_ovf == NULL && ovf_pool.failed);
   CHECK(ovf_pool.transient_offset == off_before);
   CHECK(pool_mock.alloc_calls == allocs_before);

   ovf_pool.failed = false;
   bo_ovf = bo_w;
   CHECK(agx_pool_upload_aligned_with_bo(&ovf_pool, payload, SIZE_MAX - 8, 16,
                                         &bo_ovf) == 0);
   CHECK(bo_ovf == NULL && ovf_pool.failed);
   CHECK(ovf_pool.transient_offset == off_before);
   CHECK(pool_mock.alloc_calls == allocs_before);

   agx_pool_cleanup(&ovf_pool);
   agx_pool_cleanup(&pool);
   pool_mock_device_finish(&dev);
}

static void
check_pool_null_va_and_cleanup(void)
{
   struct agx_device dev;
   pool_mock_device_init(&dev);

   const uint8_t payload[16] = {0x42};

   /* Negative control A: NULL pool / NULL dev guards. */
   agx_pool_init(NULL, &dev, "null", 0, true);
   agx_pool_cleanup(NULL);
   CHECK(agx_pool_upload(NULL, payload, sizeof(payload)) == 0);
   struct agx_bo *bo_out = (struct agx_bo *)(uintptr_t)0x1;
   struct agx_ptr p_null = agx_pool_alloc_aligned_with_bo(NULL, 16, 16, &bo_out);
   CHECK(p_null.cpu == NULL && p_null.gpu == 0 && bo_out == NULL);

   struct agx_pool no_dev;
   agx_pool_init(&no_dev, NULL, "no-dev", 0, true);
   CHECK(agx_pool_upload_aligned(&no_dev, payload, sizeof(payload), 16) == 0);
   CHECK(no_dev.failed);
   agx_pool_cleanup(&no_dev);

   /* Negative control B: BO with va == NULL must be rejected cleanly without
    * crashing on bo->va->addr. */
   struct agx_pool pool;
   agx_pool_init(&pool, &dev, "pool-va-null", 0, false);
   pool_mock.alloc_va = false;
   CHECK(agx_pool_upload_aligned(&pool, payload, sizeof(payload), 16) == 0);
   CHECK(pool.failed && pool.transient_bo == NULL);

   /* Positive control: once VA allocation works again and the synthetic
    * VA-less BO is evicted from cache, the pool recovers cleanly. */
   agx_bo_cache_evict_all(&dev);
   pool_mock.alloc_va = true;
   pool.failed = false;
   const uint64_t ok_gpu =
      agx_pool_upload_aligned(&pool, payload, sizeof(payload), 16);
   CHECK(ok_gpu != 0 && !pool.failed && pool.transient_bo != NULL);

   /* Negative control C: NULL data with sz > 0 must not crash in memcpy or
    * advance transient_offset; sz == 0 with NULL data succeeds cleanly. */
   const size_t off_before = pool.transient_offset;
   CHECK(agx_pool_upload_aligned(&pool, NULL, 16, 16) == 0);
   CHECK(pool.failed && pool.transient_offset == off_before);
   pool.failed = false;
   const uint64_t zero_gpu = agx_pool_upload_aligned(&pool, NULL, 0, 16);
   CHECK(zero_gpu != 0 && !pool.failed);

   /* Negative control D: agx_pool_cleanup() must clear transient_bo and
    * transient_offset and be safe to call twice. */
   agx_pool_cleanup(&pool);
   CHECK(pool.transient_bo == NULL && pool.transient_offset == 0 && !pool.failed);
   agx_pool_cleanup(&pool);

   pool_mock_device_finish(&dev);
}

static void
check_pool_progressive_slabs(void)
{
   struct agx_device dev;
   pool_mock_device_init(&dev);

   /* 1. Lazy pool grows slabs progressively: 32 -> 64 -> 128 -> 256 -> 256 KiB. */
   struct agx_pool pool;
   agx_pool_init(&pool, &dev, "pool-progressive", 0, false);
   CHECK(pool.transient_bo == NULL && pool.next_slab_size == 32u * 1024u);

   const size_t expected_slabs[] = {
      32u * 1024u,
      64u * 1024u,
      128u * 1024u,
      256u * 1024u,
      256u * 1024u,
   };
   struct agx_bo *prev_bo = NULL;
   for (unsigned i = 0; i < ARRAY_SIZE(expected_slabs); ++i) {
      struct agx_bo *bo = NULL;
      struct agx_ptr p = agx_pool_alloc_aligned_with_bo(&pool, 64, 16, &bo);
      CHECK(bo != NULL && bo != prev_bo && p.gpu != 0 && !pool.failed);
      CHECK(bo->size == expected_slabs[i]);

      /* Fill the rest of this slab so the next iteration forces a new slab. */
      struct agx_bo *bo_rest = NULL;
      struct agx_ptr p_rest = agx_pool_alloc_aligned_with_bo(
         &pool, expected_slabs[i] - 64u, 16, &bo_rest);
      CHECK(bo_rest == bo && p_rest.gpu == p.gpu + 64u && !pool.failed);
      prev_bo = bo;
   }
   agx_pool_cleanup(&pool);
   CHECK(pool.next_slab_size == AGX_POOL_INITIAL_SLAB_SIZE);
   agx_bo_cache_evict_all(&dev);

   /* 2. prealloc=true starts with 32 KiB (not 256 KiB) and doubles to 64 KiB
    * when spilled, saving 224 KiB on small pools like agx_bg_eot. */
   struct agx_pool pre;
   agx_pool_init(&pre, &dev, "pool-prealloc", 0, true);
   CHECK(pre.transient_bo != NULL && pre.transient_bo->size == 32u * 1024u);
   CHECK(pre.next_slab_size == 64u * 1024u);
   const unsigned allocs_after_pre = pool_mock.alloc_calls;

   struct agx_bo *bo_small = NULL;
   struct agx_ptr p_small =
      agx_pool_alloc_aligned_with_bo(&pre, 16u * 1024u, 128, &bo_small);
   CHECK(bo_small == pre.transient_bo && p_small.gpu != 0 && !pre.failed);
   CHECK(pool_mock.alloc_calls == allocs_after_pre);

   struct agx_bo *bo_spill = NULL;
   struct agx_ptr p_spill =
      agx_pool_alloc_aligned_with_bo(&pre, 24u * 1024u, 128, &bo_spill);
   CHECK(bo_spill != NULL && bo_spill != bo_small && p_spill.gpu != 0 &&
         !pre.failed);
   CHECK(bo_spill->size == 64u * 1024u);
   agx_pool_cleanup(&pre);
   agx_bo_cache_evict_all(&dev);

   /* 3. A single allocation larger than the current progressive slab size
    * succeeds with an exact page-aligned BO while still advancing progression. */
   struct agx_pool big;
   agx_pool_init(&big, &dev, "pool-big-first", 0, false);
   struct agx_bo *bo_big = NULL;
   struct agx_ptr p_big =
      agx_pool_alloc_aligned_with_bo(&big, 96u * 1024u, 64, &bo_big);
   CHECK(bo_big != NULL && p_big.gpu != 0 && !big.failed);
   CHECK(bo_big->size == 96u * 1024u);
   CHECK(big.next_slab_size == 64u * 1024u);

   struct agx_bo *bo_next = NULL;
   struct agx_ptr p_next =
      agx_pool_alloc_aligned_with_bo(&big, 64, 64, &bo_next);
   CHECK(bo_next != NULL && bo_next != bo_big && p_next.gpu != 0 && !big.failed);
   CHECK(bo_next->size == 64u * 1024u);
   agx_pool_cleanup(&big);

   pool_mock_device_finish(&dev);
}

static uint8_t link_test_code_backing[65536];
static struct agx_va link_test_va;
static struct agx_bo link_test_bo;
static unsigned link_test_alloc_calls;

static struct agx_bo *
link_test_code_alloc(struct agx_device *dev, size_t size, uint32_t *offset)
{
   link_test_alloc_calls++;
   if (size > sizeof(link_test_code_backing))
      return NULL;
   memset(link_test_code_backing, 0xaa, size);
   link_test_va.addr = dev->shader_base;
   link_test_va.size_B = sizeof(link_test_code_backing);
   link_test_bo.dev = dev;
   link_test_bo.size = sizeof(link_test_code_backing);
   link_test_bo.va = &link_test_va;
   link_test_bo._map = link_test_code_backing;
   link_test_bo.refcnt = 10;
   *offset = 0;
   return &link_test_bo;
}

static void
check_fast_link_loads_varyings_and_prolog_offset(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };

   uint8_t main_bin[16];
   memset(main_bin, 0x11, sizeof(main_bin));

   /* Prolog with a 16-byte preamble prefix (0xde) before its 16-byte main body
    * (0x42) at main_offset = 16. */
   uint8_t prolog_bin[32];
   memset(prolog_bin, 0xde, 16);
   memset(prolog_bin + 16, 0x42, 16);

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      struct agx_device dev;
      memset(&dev, 0, sizeof(dev));
      dev.chip = chips[i];
      dev.shader_base = 0x100000000ull;
      dev.code_alloc = link_test_code_alloc;
      dev.params.num_clusters_total = 1;

      /* 1. Fragment shader with varying bindings in main -> USC_SHADER must
       * set loads_varyings=true to match OUTPUT_SELECT.varyings=true. */
      struct agx_shader_part main_part;
      memset(&main_part, 0, sizeof(main_part));
      main_part.binary = main_bin;
      main_part.info.stage = MESA_SHADER_FRAGMENT;
      main_part.info.main_size = sizeof(main_bin);
      main_part.info.nr_gprs = 8;
      main_part.info.varyings.fs.nr_bindings = 1;
      main_part.info.varyings.fs.nr_cf = 4;
      main_part.info.varyings.fs.bindings[0].cf_base = 0;
      main_part.info.varyings.fs.bindings[0].count = 4;
      main_part.info.varyings.fs.bindings[0].slot = VARYING_SLOT_VAR0;

      struct agx_linked_shader linked;
      memset(&linked, 0, sizeof(linked));
      link_test_alloc_calls = 0;
      CHECK(agx_fast_link(&linked, &dev, true, &main_part, NULL, NULL, 0,
                          NULL));
      CHECK(link_test_alloc_calls == 1);
      agx_unpack(NULL, linked.shader.opaque, USC_SHADER, shader_cfg);
      agx_unpack(NULL, linked.osel.opaque, OUTPUT_SELECT, osel_cfg);
      CHECK(shader_cfg.loads_varyings);
      CHECK(osel_cfg.varyings);
      CHECK(linked.cf.nr_bindings == 1);

      /* 2. Fragment shader with varyings only in prolog AND prolog main_offset
       * > 0 -> loads_varyings=true and linked code copies prolog + main_offset,
       * not the preamble bytes at prolog->binary + 0. */
      struct agx_shader_part no_vary_main = main_part;
      no_vary_main.info.varyings.fs.nr_bindings = 0;
      no_vary_main.info.varyings.fs.nr_cf = 0;

      struct agx_shader_part prolog_part;
      memset(&prolog_part, 0, sizeof(prolog_part));
      prolog_part.binary = prolog_bin;
      prolog_part.info.stage = MESA_SHADER_FRAGMENT;
      prolog_part.info.main_offset = 16;
      prolog_part.info.main_size = 16;
      prolog_part.info.nr_gprs = 8;
      prolog_part.info.varyings.fs.nr_bindings = 1;
      prolog_part.info.varyings.fs.nr_cf = 2;
      prolog_part.info.varyings.fs.bindings[0].cf_base = 0;
      prolog_part.info.varyings.fs.bindings[0].count = 2;
      prolog_part.info.varyings.fs.bindings[0].slot = VARYING_SLOT_CULL_DIST0;

      memset(&linked, 0, sizeof(linked));
      CHECK(agx_fast_link(&linked, &dev, true, &no_vary_main, &prolog_part,
                          NULL, 0, NULL));
      agx_unpack(NULL, linked.shader.opaque, USC_SHADER, p_shader_cfg);
      agx_unpack(NULL, linked.osel.opaque, OUTPUT_SELECT, p_osel_cfg);
      CHECK(p_shader_cfg.loads_varyings);
      CHECK(p_osel_cfg.varyings);
      CHECK(linked.cf.nr_bindings == 1);

      const uint8_t *linked_code = link_test_code_backing + linked.entry_offset;
      CHECK(memcmp(linked_code, prolog_bin + 16, 16) == 0);
      CHECK(memcmp(linked_code + 16, main_bin, sizeof(main_bin)) == 0);

      /* 3. Contrasting unaffected fast paths:
       *  - fragment with 0 varyings keeps loads_varyings=false
       *  - vertex shader keeps loads_varyings=false
       *  - overflowing bindings fail before calling code_alloc. */
      memset(&linked, 0, sizeof(linked));
      CHECK(agx_fast_link(&linked, &dev, true, &no_vary_main, NULL, NULL, 0,
                          NULL));
      agx_unpack(NULL, linked.shader.opaque, USC_SHADER, z_shader_cfg);
      agx_unpack(NULL, linked.osel.opaque, OUTPUT_SELECT, z_osel_cfg);
      CHECK(!z_shader_cfg.loads_varyings);
      CHECK(!z_osel_cfg.varyings);

      struct agx_shader_part vs_part = no_vary_main;
      vs_part.info.stage = MESA_SHADER_VERTEX;
      memset(&linked, 0, sizeof(linked));
      CHECK(agx_fast_link(&linked, &dev, false, &vs_part, NULL, NULL, 0, NULL));
      agx_unpack(NULL, linked.shader.opaque, USC_SHADER, vs_shader_cfg);
      CHECK(!vs_shader_cfg.loads_varyings);

      struct agx_shader_part overflow_main = main_part;
      overflow_main.info.varyings.fs.nr_bindings =
         ARRAY_SIZE(linked.cf.bindings);
      memset(&linked, 0, sizeof(linked));
      link_test_alloc_calls = 0;
      CHECK(!agx_fast_link(&linked, &dev, true, &overflow_main, &prolog_part,
                           NULL, 0, NULL));
      CHECK(link_test_alloc_calls == 0);
      CHECK(linked.bo == NULL);
   }
}

static void
check_fast_link_staging_and_container_lead(void)
{
   /* 1. Verify agx3_build_container_lead() byte-exact parity against scalar
    * reference for both 10-slot (G16G) and 6-slot (G17P) helper tables. */
   static const struct {
      enum agx_chip chip;
      unsigned cores_per_cluster;
      unsigned expected_slots;
   } lead_cases[] = {
      {AGX_CHIP_G16G, 0, 10},
      {AGX_CHIP_G17P, 6, 6},
      {AGX_CHIP_G17P, 10, 10},
   };
   static const uint8_t helper_term[16] = {
      0xf7, 0x03, 0xaa, 0x00, 0x8f, 0x02, 0x54, 0x01,
      0x06, 0x00, 0x06, 0x00, 0x06, 0x00, 0x06, 0x00,
   };
   for (unsigned c = 0; c < ARRAY_SIZE(lead_cases); ++c) {
      uint8_t actual[0x341], ref[0x340];
      memset(actual, 0xa5, sizeof(actual));
      memset(ref, 0, sizeof(ref));
      ref[0] = 0x40;
      ref[1] = 0x03;
      for (size_t o = 0x40u; o < sizeof(ref); o += 2u) {
         ref[o] = 0x06;
         ref[o + 1u] = 0x00;
      }
      const unsigned slots = lead_cases[c].expected_slots;
      for (unsigned t = 0; t < 2u; ++t) {
         const size_t base = 0x100u + (size_t)t * 0x100u;
         for (unsigned s = 0; s < slots; ++s) {
            uint8_t *rec = ref + base + (size_t)s * 0x10u;
            memset(rec, 0, 10u);
            rec[0] = 0x0f;
            rec[2] = 0x54;
            rec[3] = (uint8_t)((slots - s) * 0x10u);
         }
         memcpy(ref + base + (size_t)slots * 0x10u, helper_term, 16u);
         memcpy(ref + base + (size_t)(slots + 1u) * 0x10u, helper_term, 16u);
      }
      agx3_build_container_lead(actual, lead_cases[c].chip,
                                lead_cases[c].cores_per_cluster);
      CHECK(memcmp(actual, ref, sizeof(ref)) == 0);
      CHECK(actual[0x340] == 0xa5);
   }

   /* 2. Verify agx_fast_link stages and validates in host memory BEFORE
    * calling code_alloc on FLTNORM, UVS relocation, and container failures. */
   {
      uint8_t bad_bin[16];
      memset(bad_bin, 0x11, sizeof(bad_bin));

      struct agx_device dev;
      memset(&dev, 0, sizeof(dev));
      dev.chip = AGX_CHIP_G17P;
      dev.shader_base = 0x100000000ull;
      dev.code_alloc = link_test_code_alloc;
      dev.params.num_clusters_total = 1;

      struct agx_shader_part bad_fltnorm;
      memset(&bad_fltnorm, 0, sizeof(bad_fltnorm));
      bad_fltnorm.binary = bad_bin;
      bad_fltnorm.info.stage = MESA_SHADER_FRAGMENT;
      bad_fltnorm.info.main_size = sizeof(bad_bin);
      bad_fltnorm.info.nr_gprs = 8;
      bad_fltnorm.info.agx3_fltnorm_start = true;

      struct agx_linked_shader linked;
      memset(&linked, 0, sizeof(linked));
      link_test_alloc_calls = 0;
      CHECK(!agx_fast_link(&linked, &dev, true, &bad_fltnorm, NULL, NULL, 0,
                           NULL));
      CHECK(link_test_alloc_calls == 0);
      CHECK(linked.bo == NULL);

      struct agx_shader_part bad_uvs;
      memset(&bad_uvs, 0, sizeof(bad_uvs));
      bad_uvs.binary = bad_bin;
      bad_uvs.info.stage = MESA_SHADER_VERTEX;
      bad_uvs.info.main_size = sizeof(bad_bin);
      bad_uvs.info.nr_gprs = 8;
      bad_uvs.info.agx3_uvs_reloc_count = 1;

      memset(&linked, 0, sizeof(linked));
      link_test_alloc_calls = 0;
      CHECK(!agx_fast_link(&linked, &dev, false, &bad_uvs, NULL, NULL, 0,
                           NULL));
      CHECK(link_test_alloc_calls == 0);
      CHECK(linked.bo == NULL);

      struct agx_device bad_m5 = dev;
      bad_m5.chip = AGX_CHIP_G17S;
      bad_m5.params.num_clusters_total = 0;

      struct agx_shader_part plain_fs;
      memset(&plain_fs, 0, sizeof(plain_fs));
      plain_fs.binary = bad_bin;
      plain_fs.info.stage = MESA_SHADER_FRAGMENT;
      plain_fs.info.main_size = sizeof(bad_bin);
      plain_fs.info.nr_gprs = 8;

      memset(&linked, 0, sizeof(linked));
      link_test_alloc_calls = 0;
      CHECK(!agx_fast_link(&linked, &bad_m5, true, &plain_fs, NULL, NULL, 0,
                           NULL));
      CHECK(link_test_alloc_calls == 0);
      CHECK(linked.bo == NULL);
   }

   /* 3. Verify heap-staged (> 4096B) linking and exact zeroing of container
    * header tail + unaligned code padding tail against 0xaa-poisoned BOs. */
   {
      const enum agx_chip chips[] = {
         AGX_CHIP_G13G,
         AGX_CHIP_G17P,
         AGX_CHIP_G17S,
         AGX_CHIP_G18G,
      };
      const size_t code_sz = 5000u; /* > 4096B stack threshold, 56B align tail */
      const size_t aligned_sz = ALIGN_POT(code_sz, 64u);
      uint8_t *large_bin = malloc(code_sz);
      CHECK(large_bin != NULL);
      if (large_bin) {
         for (size_t j = 0; j < code_sz; ++j)
            large_bin[j] = (uint8_t)(j * 37u + 13u);

         for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
            struct agx_device dev;
            memset(&dev, 0, sizeof(dev));
            dev.chip = chips[i];
            dev.shader_base = 0x100000000ull;
            dev.code_alloc = link_test_code_alloc;
            dev.params.num_clusters_total = 2;
            dev.params.num_cores_per_cluster = 6;

            struct agx_shader_part main_part;
            memset(&main_part, 0, sizeof(main_part));
            main_part.binary = large_bin;
            main_part.info.stage = MESA_SHADER_FRAGMENT;
            main_part.info.main_size = code_sz;
            main_part.info.nr_gprs = 12;

            struct agx_linked_shader linked;
            memset(&linked, 0, sizeof(linked));
            link_test_alloc_calls = 0;
            CHECK(agx_fast_link(&linked, &dev, true, &main_part, NULL, NULL, 0,
                                NULL));
            CHECK(link_test_alloc_calls == 1);
            CHECK(linked.bo != NULL && linked.size == code_sz);
            const uint8_t *code_out =
               link_test_code_backing + linked.entry_offset;
            CHECK(memcmp(code_out, large_bin, code_sz) == 0);

            if (chips[i] != AGX_CHIP_G13G) {
               CHECK(linked.entry_offset >= 0x3c0u);
               const uint8_t *blk_hdr = code_out - 0x80u;
               const uint32_t expected_blk = (uint32_t)(0x80u + aligned_sz);
               const uint32_t got_blk = (uint32_t)blk_hdr[0] |
                                        ((uint32_t)blk_hdr[1] << 8) |
                                        ((uint32_t)blk_hdr[2] << 16) |
                                        ((uint32_t)blk_hdr[3] << 24);
               CHECK(got_blk == expected_blk);
               for (size_t z = 4u; z < 0x40u; ++z)
                  CHECK(blk_hdr[z] == 0);
               for (size_t z = code_sz; z < aligned_sz; ++z)
                  CHECK(code_out[z] == 0);
            }
         }
         free(large_bin);
      }
   }
}

int
main(int argc, char **argv)
{
   if (argc > 1) {
      if (!strcmp(argv[1], "--check-pool-upload-shift-ub")) {
         check_pool_upload_shift_ub();
      } else if (!strcmp(argv[1], "--check-pool-align-zero-and-large")) {
         check_pool_align_zero_and_large();
      } else if (!strcmp(argv[1], "--check-pool-size-overflow-and-slab-bounds")) {
         check_pool_size_overflow_and_slab_bounds();
      } else if (!strcmp(argv[1], "--check-pool-null-va-and-cleanup")) {
         check_pool_null_va_and_cleanup();
      } else if (!strcmp(argv[1], "--check-pool-progressive-slabs")) {
         check_pool_progressive_slabs();
      } else {
         fprintf(stderr, "unknown option: %s\n", argv[1]);
         return 2;
      }
      if (failures) {
         fprintf(stderr, "%s: %u of %u checks failed\n", argv[1], failures,
                 checks);
         return 1;
      }
      printf("%s: %u checks passed\n", argv[1], checks);
      return 0;
   }

   const uint64_t bit = DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
   struct agx_device dev;

   /* G15G: legacy firmware has no preamble and restricts ZLS compression to
    * single-sample, single-layer depth; the spill-carrying launch (27.2 / g16
    * runtime) turns preambles, native Mode-1 indirect groups, and full Gen9
    * ZLS compression on, whatever the HAL generation reports. */
   device(&dev, AGX_CHIP_G15G, 0, DRM_ASAHI_GPU_HAL_LEGACY);
   CHECK(!agx_dev_g15_spill_launch(&dev) &&
         !agx_dev_native_indirect_groups(&dev) &&
         agx_dev_g15_legacy_zls_compression_restricted(&dev) &&
         !agx_dev_native_compute_preamble(&dev) &&
         !agx_dev_native_graphics_preamble(&dev));
   device(&dev, AGX_CHIP_G15G, 0, DRM_ASAHI_GPU_HAL_200);
   CHECK(!agx_dev_g15_spill_launch(&dev) &&
         !agx_dev_native_indirect_groups(&dev) &&
         agx_dev_g15_legacy_zls_compression_restricted(&dev) &&
         !agx_dev_native_compute_preamble(&dev) &&
         !agx_dev_native_graphics_preamble(&dev));
   device(&dev, AGX_CHIP_G15G, bit, DRM_ASAHI_GPU_HAL_LEGACY);
   CHECK(agx_dev_g15_spill_launch(&dev) &&
         agx_dev_native_indirect_groups(&dev) &&
         !agx_dev_g15_legacy_zls_compression_restricted(&dev) &&
         agx_dev_native_compute_preamble(&dev) &&
         agx_dev_native_graphics_preamble(&dev));

   /* The other G15 parts follow the same firmware fact. */
   device(&dev, AGX_CHIP_G15S, 0, DRM_ASAHI_GPU_HAL_LEGACY);
   CHECK(!agx_dev_native_indirect_groups(&dev) &&
         agx_dev_g15_legacy_zls_compression_restricted(&dev) &&
         !agx_dev_native_compute_preamble(&dev) &&
         !agx_dev_native_graphics_preamble(&dev));
   device(&dev, AGX_CHIP_G15S, bit, DRM_ASAHI_GPU_HAL_LEGACY);
   CHECK(agx_dev_native_indirect_groups(&dev) &&
         !agx_dev_g15_legacy_zls_compression_restricted(&dev) &&
         agx_dev_native_compute_preamble(&dev) &&
         agx_dev_native_graphics_preamble(&dev));
   device(&dev, AGX_CHIP_G15C, 0, DRM_ASAHI_GPU_HAL_LEGACY);
   CHECK(!agx_dev_native_indirect_groups(&dev) &&
         agx_dev_g15_legacy_zls_compression_restricted(&dev));
   device(&dev, AGX_CHIP_G15C, bit, DRM_ASAHI_GPU_HAL_LEGACY);
   CHECK(agx_dev_native_indirect_groups(&dev) &&
         !agx_dev_g15_legacy_zls_compression_restricted(&dev));

   /* Qualified chips keep their preamble, native Mode-1 indirect groups, and
    * full Gen9 ZLS compression without the bit; the bit means nothing off
    * G15. */
   device(&dev, AGX_CHIP_G16G, 0, DRM_ASAHI_GPU_HAL_200);
   CHECK(agx_dev_native_compute_preamble(&dev) &&
         agx_dev_native_graphics_preamble(&dev) &&
         agx_dev_native_indirect_groups(&dev) &&
         !agx_dev_g15_spill_launch(&dev) &&
         !agx_dev_g15_legacy_zls_compression_restricted(&dev));
   device(&dev, AGX_CHIP_G17P, bit, DRM_ASAHI_GPU_HAL_200);
   CHECK(agx_dev_native_compute_preamble(&dev) &&
         agx_dev_native_graphics_preamble(&dev) &&
         agx_dev_native_indirect_groups(&dev) &&
         !agx_dev_g15_spill_launch(&dev) &&
         !agx_dev_g15_legacy_zls_compression_restricted(&dev));
   device(&dev, AGX_CHIP_G14G, bit, DRM_ASAHI_GPU_HAL_LEGACY);
   CHECK(!agx_dev_native_compute_preamble(&dev) &&
         !agx_dev_native_graphics_preamble(&dev) &&
         !agx_dev_native_indirect_groups(&dev) &&
         !agx_dev_g15_spill_launch(&dev) &&
         !agx_dev_g15_legacy_zls_compression_restricted(&dev));

   /* drm/asahi refuses a compute stream with a returning Stream Link on G15
    * and G16G, whatever features it reports; drm/aurora runs it there. The
    * later GPUs take it from both, and the AGX2 ones have no such record. */
   static const struct {
      enum agx_chip chip;
      bool asahi, aurora;
   } returning_link[] = {
      {AGX_CHIP_G13G, false, false}, {AGX_CHIP_G14X, false, false},
      {AGX_CHIP_G15G, false, true},  {AGX_CHIP_G15S, false, true},
      {AGX_CHIP_G15C, false, true},  {AGX_CHIP_G16G, false, true},
      {AGX_CHIP_G17P, true, true},   {AGX_CHIP_G17G, true, true},
      {AGX_CHIP_G17S, true, true},   {AGX_CHIP_G17C, true, true},
      {AGX_CHIP_G17D, true, true},
   };
   struct agx_aurora_v2_state aurora = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(returning_link); ++i) {
      device(&dev, returning_link[i].chip, ~UINT64_C(0),
             DRM_ASAHI_GPU_HAL_LEGACY);
      CHECK(agx_dev_cdm_returning_link(&dev) == returning_link[i].asahi);
      /* A guest cannot tell what its host runs. */
      dev.is_virtio = true;
      CHECK(agx_dev_cdm_returning_link(&dev) == returning_link[i].asahi);
      dev.is_virtio = false;
      dev.aurora_v2 = &aurora;
      CHECK(agx_dev_cdm_returning_link(&dev) == returning_link[i].aurora);
   }

   /* Device-aware epilog policy disables blend_dst_first once G15 advertises
    * native graphics preambles (27.2 firmware), matching G16G and G17P. */
   struct agx_fs_epilog_key ekey;
   memset(&ekey, 0, sizeof(ekey));
   device(&dev, AGX_CHIP_G15S, 0, DRM_ASAHI_GPU_HAL_LEGACY);
   agx_fs_epilog_apply_device_policy_dev(&dev, &ekey);
   CHECK(ekey.blend_dst_first);
   memset(&ekey, 0, sizeof(ekey));
   device(&dev, AGX_CHIP_G15S, bit, DRM_ASAHI_GPU_HAL_LEGACY);
   agx_fs_epilog_apply_device_policy_dev(&dev, &ekey);
   CHECK(!ekey.blend_dst_first);
   memset(&ekey, 0, sizeof(ekey));
   device(&dev, AGX_CHIP_G16G, 0, DRM_ASAHI_GPU_HAL_200);
   agx_fs_epilog_apply_device_policy_dev(&dev, &ekey);
   CHECK(!ekey.blend_dst_first);
   memset(&ekey, 0, sizeof(ekey));
   device(&dev, AGX_CHIP_G14G, 0, DRM_ASAHI_GPU_HAL_LEGACY);
   agx_fs_epilog_apply_device_policy_dev(&dev, &ekey);
   CHECK(!ekey.blend_dst_first);

   /* Packers accept a constant program on every native AGX3B chip. */
   CHECK(agx_chip_supports_cprog(AGX_CHIP_G15G) &&
         agx_chip_supports_cprog(AGX_CHIP_G15S) &&
         agx_chip_supports_cprog(AGX_CHIP_G16G) &&
         agx_chip_supports_cprog(AGX_CHIP_G17P) &&
         !agx_chip_supports_cprog(AGX_CHIP_G14G));

   check_pool_upload_shift_ub();
   check_pool_align_zero_and_large();
   check_pool_size_overflow_and_slab_bounds();
   check_pool_null_va_and_cleanup();
   check_pool_progressive_slabs();
   check_fast_link_loads_varyings_and_prolog_offset();
   check_fast_link_staging_and_container_lead();

   if (failures) {
      fprintf(stderr, "agx_dev_native_compute_preamble: %u of %u checks failed\n",
              failures, checks);
      return 1;
   }
   printf("agx_dev_native_compute_preamble: %u checks passed\n", checks);
   return 0;
}
