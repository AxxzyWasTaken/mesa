/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Native G17P ray-tracing state follows the logical device's enabled
 * features. The kernel-facing VA, BO and bind calls are replaced; the
 * production device-state initialization and shader cache key run as in the
 * driver. No DRM device or GPU is used.
 */
#include "hk_acceleration_structure.h"
#include "hk_device.h"
#include "hk_gen1_rt_indirect_contract.h"
#include "hk_physical_device.h"
#include "hk_private.h"
#include "hk_shader.h"
#include "aurora/compiler/agx3_rt_gen1_runtime_tables.h"
#include "aurora/lib/agx_device_aurora.h"
#include "aurora/lib/agx_scs_layout.h"

/* The driver headers see the same NDEBUG as the linked driver. */
#undef NDEBUG
#include <assert.h>
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RQ_CODE_ALIAS_VA UINT64_C(0x10010000000)
#define RQ_CODE_BYTES    11108352u
#define RQ_CODE_MAPS     630u
#define RQ_CODE_LABEL    "Gen1 ray query programs"

static unsigned failures;
static unsigned va_allocs, va_live, bo_creates, bo_live, binds, unbinds;
static unsigned code_bos, alias_attempts;
/* GPU-cached mappings, made at BO creation and by binds. */
static unsigned cached_code_bos, cached_code_binds;
static unsigned cached_other_bos, cached_other_binds;
static bool fail_code_alias;
static uint64_t next_va = UINT64_C(0x2000000000);

#define T(name, cond)                                                          \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL: %s\n", name);                                  \
         __atomic_fetch_add(&failures, 1, __ATOMIC_RELAXED);                   \
      }                                                                        \
   } while (0)

__typeof__(agx_va_alloc) __wrap_agx_va_alloc;
__typeof__(agx_va_free) __wrap_agx_va_free;
__typeof__(agx_bo_create) __wrap_agx_bo_create;
__typeof__(agx_bo_unreference) __wrap_agx_bo_unreference;
__typeof__(agx_bo_bind) __wrap_agx_bo_bind;
__typeof__(__vk_errorf) __wrap___vk_errorf;

struct agx_va *
__wrap_agx_va_alloc(struct agx_device *dev, uint64_t size_B, uint64_t align_B,
                    enum agx_va_flags flags, uint64_t fixed_va)
{
   __atomic_fetch_add(&va_allocs, 1, __ATOMIC_RELAXED);
   if (fixed_va == RQ_CODE_ALIAS_VA) {
      __atomic_fetch_add(&alias_attempts, 1, __ATOMIC_RELAXED);
      if (fail_code_alias)
         return NULL;
   }
   struct agx_va *va = calloc(1, sizeof(*va));
   assert(va);
   va->flags = flags;
   va->size_B = size_B;
   if (fixed_va) {
      va->addr = fixed_va;
   } else {
      const uint64_t aligned = ALIGN_POT(size_B, UINT64_C(0x4000));
      va->addr = __atomic_fetch_add(&next_va, aligned, __ATOMIC_RELAXED);
   }
   __atomic_fetch_add(&va_live, 1, __ATOMIC_RELAXED);
   return va;
}

void
__wrap_agx_va_free(struct agx_device *dev, struct agx_va *va, bool unbind)
{
   if (!va)
      return;
   const unsigned prev = __atomic_fetch_sub(&va_live, 1, __ATOMIC_RELAXED);
   assert(prev > 0);
   free(va);
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   __atomic_fetch_add(&bo_creates, 1, __ATOMIC_RELAXED);
   const bool code = label && !strcmp(label, RQ_CODE_LABEL);
   if (code)
      __atomic_fetch_add(&code_bos, 1, __ATOMIC_RELAXED);
   if (dev->aurora_v2 && agx_aurora_cache_mapping(flags))
      __atomic_fetch_add(code ? &cached_code_bos : &cached_other_bos, 1,
                         __ATOMIC_RELAXED);
   struct agx_bo *bo = calloc(1, sizeof(*bo));
   assert(bo);
   bo->size = size;
   bo->flags = flags;
   bo->dev = dev;
   bo->refcnt = 1;
   bo->label = label;
   bo->_map = calloc(1, size);
   assert(bo->_map);
   /* Initialization has to write all of a user image, zeros included. */
   if (label && strstr(label, "ray query user image"))
      memset(bo->_map, 0xa5, size);
   bo->va = calloc(1, sizeof(*bo->va));
   assert(bo->va);
   const uint64_t aligned = ALIGN_POT((uint64_t)size, UINT64_C(0x4000));
   bo->va->addr = __atomic_fetch_add(&next_va, aligned, __ATOMIC_RELAXED);
   bo->va->size_B = size;
   __atomic_fetch_add(&bo_live, 1, __ATOMIC_RELAXED);
   return bo;
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   if (!bo)
      return;
   const unsigned prev = __atomic_fetch_sub(&bo_live, 1, __ATOMIC_RELAXED);
   assert(prev > 0);
   free(bo->_map);
   free(bo->va);
   free(bo);
}

int
__wrap_agx_bo_bind(struct agx_device *dev, struct agx_bo *bo, uint64_t address,
                   size_t size, uint64_t offset, uint32_t flags)
{
   if (flags & DRM_ASAHI_BIND_UNBIND)
      __atomic_fetch_add(&unbinds, 1, __ATOMIC_RELAXED);
   else
      __atomic_fetch_add(&binds, 1, __ATOMIC_RELAXED);
   if (flags & AGX_BIND_CACHED) {
      const bool code = bo && bo->label && !strcmp(bo->label, RQ_CODE_LABEL);
      __atomic_fetch_add(code ? &cached_code_binds : &cached_other_binds, 1,
                         __ATOMIC_RELAXED);
   }
   return 0;
}

VkResult
__wrap___vk_errorf(const void *object, VkResult result, const char *file,
                   int line, const char *format, ...)
{
   return result;
}

static void
reset_counts(void)
{
   va_allocs = bo_creates = binds = unbinds = code_bos = alias_attempts = 0;
   cached_code_bos = cached_code_binds = 0;
   cached_other_bos = cached_other_binds = 0;
}

static struct hk_device *
new_device(enum agx_chip chip, uint64_t kernel_features,
           const struct vk_features *features)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   assert(dev);
   dev->dev.chip = chip;
   dev->dev.params.features = kernel_features;
   if (features)
      dev->vk.enabled_features = *features;
   return dev;
}

static bool
rt_state_absent(const struct hk_device *dev)
{
   return !dev->g17p_native_as && !dev->gen1_native_rq &&
          !dev->gen1_rq_code && !dev->gen1_rq_ift && !dev->gen1_rq_state &&
          !dev->gen1_rq_compact_state &&
          !dev->gen1_as_lock_ready;
}

/* What hk_gen1_rq_finish() releases. */
static bool
rt_resources_released(const struct hk_device *dev)
{
   return !dev->gen1_native_rq && !dev->gen1_rq_code && !dev->gen1_rq_ift &&
          !dev->gen1_rq_state && !dev->gen1_rq_compact_state &&
          !dev->gen1_rq_code_alias &&
          !dev->gen1_rq_maps && !dev->gen1_rq_bound_maps &&
          !dev->gen1_as_metadata &&
          !dev->gen1_as_addresses && !dev->gen1_as_lock_ready &&
          !dev->gen1_as_ids &&
          bo_live == 0 && va_live == 0;
}

/* Every member of the ray-tracing feature family, by offset. */
static const struct {
   const char *name;
   size_t offset;
} rt_features[] = {
#define F(x) {#x, offsetof(struct vk_features, x)}
   F(accelerationStructure),
   F(accelerationStructureCaptureReplay),
   F(accelerationStructureIndirectBuild),
   F(accelerationStructureHostCommands),
   F(descriptorBindingAccelerationStructureUpdateAfterBind),
   F(rayQuery),
   F(rayTraversalPrimitiveCulling),
   F(rayTracingPipeline),
   F(rayTracingPipelineShaderGroupHandleCaptureReplay),
   F(rayTracingPipelineShaderGroupHandleCaptureReplayMixed),
   F(rayTracingPipelineTraceRaysIndirect),
   F(pipelineLibraryGroupHandles),
   F(rayTracingMaintenance1),
   F(rayTracingPipelineTraceRaysIndirect2),
   F(rayTracingPositionFetch),
   F(rayTracingInvocationReorder),
#undef F
};

static struct vk_features
only(size_t offset)
{
   struct vk_features f;
   memset(&f, 0, sizeof(f));
   *(bool *)((uint8_t *)&f + offset) = true;
   return f;
}

/* Features with no ray-tracing meaning that an ordinary graphics client
 * enables. */
static struct vk_features
ordinary_features(void)
{
   struct vk_features f;
   memset(&f, 0, sizeof(f));
   f.robustBufferAccess = true;
   f.geometryShader = true;
   f.tessellationShader = true;
   f.samplerAnisotropy = true;
   f.bufferDeviceAddress = true;
   f.descriptorIndexing = true;
   f.timelineSemaphore = true;
   f.dynamicRendering = true;
   f.synchronization2 = true;
   return f;
}

static const uint64_t rt_kernel = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                                  DRM_ASAHI_FEATURE_RENDER_RAY_QUERY;

static void
test_feature_predicate(void)
{
   struct vk_features none;
   memset(&none, 0, sizeof(none));
   T("no feature enables ray tracing", !hk_rt_features_enabled(&none));
   struct vk_features ordinary = ordinary_features();
   T("ordinary features do not enable ray tracing",
     !hk_rt_features_enabled(&ordinary));
   for (unsigned i = 0; i < ARRAY_SIZE(rt_features); ++i) {
      struct vk_features f = only(rt_features[i].offset);
      if (!hk_rt_features_enabled(&f)) {
         fprintf(stderr, "FAIL: %s alone does not enable ray tracing\n",
                 rt_features[i].name);
         ++failures;
      }
   }
}

/* A device without ray-tracing features allocates and binds nothing for it
 * and leaves every flag that selects the render SCS reservation clear. */
static void
test_device_without_rt(const char *name, enum agx_chip chip, uint64_t kernel,
                       const struct vk_features *features)
{
   reset_counts();
   struct hk_device *dev = new_device(chip, kernel, features);
   const VkResult result = hk_device_init_accel_struct_state(dev);
   char what[160];
   snprintf(what, sizeof(what), "%s: init succeeds", name);
   T(what, result == VK_SUCCESS);
   snprintf(what, sizeof(what), "%s: no native ray-tracing state", name);
   T(what, rt_state_absent(dev));
   snprintf(what, sizeof(what), "%s: no VA, BO or bind", name);
   T(what, va_allocs == 0 && bo_creates == 0 && binds == 0);
   snprintf(what, sizeof(what), "%s: queue reserves no render SCS", name);
   T(what, !dev->gen1_native_rq);
   /* The software layout shares the 4-key Morton sort and H-PLOC tuning with
    * the native builders (hk_acceleration_structure.c). */
   snprintf(what, sizeof(what), "%s: software AS layout", name);
   T(what, dev->accel_struct_args.bvh_bounds_offset != 0x50 &&
              dev->accel_struct_args.has_update &&
              dev->accel_struct_args.morton_phase_dispatch &&
              dev->accel_struct_args.morton_sort_kvs_per_thread == 4 &&
              dev->accel_struct_args.hploc_shuffle_max_leaves == 4096 &&
              dev->accel_struct_args.hploc_short_search_tlas);
   hk_device_finish_accel_struct_state(dev);
   snprintf(what, sizeof(what), "%s: finish touches nothing", name);
   T(what, unbinds == 0 && rt_resources_released(dev) &&
              rt_state_absent(dev));
   free(dev);
}

/* Each ray-tracing feature alone reaches the native ray query image. The
 * fixed code alias is refused here, so initialization fails at its first
 * kernel-facing step and unwinds without leaks. */
static void
test_each_feature_requests_native_state(void)
{
   fail_code_alias = true;
   for (unsigned i = 0; i < ARRAY_SIZE(rt_features); ++i) {
      reset_counts();
      struct vk_features f = only(rt_features[i].offset);
      struct hk_device *dev = new_device(AGX_CHIP_G17P, rt_kernel, &f);
      const VkResult result = hk_device_init_accel_struct_state(dev);
      if (result != VK_ERROR_INITIALIZATION_FAILED || alias_attempts != 1 ||
          !dev->g17p_native_as || !rt_resources_released(dev)) {
         fprintf(stderr,
                 "FAIL: %s alone: result %d, alias attempts %u, live %u/%u\n",
                 rt_features[i].name, result, alias_attempts, bo_live,
                 va_live);
         ++failures;
      }
      free(dev);
   }
   fail_code_alias = false;
}

/* A user image holds the generated tables, the parameters of its own SCS
 * layout at 0x4000, and zeros up to the end of the BO. */
static bool
user_image_complete(const struct agx_bo *bo, uint64_t packed)
{
   const size_t table_bytes = AGX3_RT_GEN1_RUNTIME_USER_IMAGE_BYTES;
   struct agx_scs_layout_gen2 scs;
   uint8_t parameters[48];
   uint8_t *want = malloc(table_bytes);
   assert(want);
   assert(agx_scs_layout_gen1_init(packed, &scs));
   assert(agx3_rt_gen1_runtime_user_image(packed, want, table_bytes));
   agx_scs_layout_gen1_parameters(&scs, parameters);

   const uint8_t *image = bo->_map;
   bool ok = bo->size >= table_bytes && bo->size >= scs.end[12] &&
             !memcmp(image, want, table_bytes) &&
             !memcmp(image + 0x4000, parameters, sizeof(parameters));
   for (size_t i = table_bytes; ok && i < bo->size; ++i)
      ok = image[i] == 0;
   free(want);
   return ok;
}

/* With ray tracing enabled, initialization creates the full native state,
 * exactly as every G17P device with a capable kernel used to. The call that
 * device creation and destruction undo it with releases all of it. */
static void
test_device_with_rt(const char *name, const struct vk_features *features)
{
   reset_counts();
   struct hk_device *dev = new_device(AGX_CHIP_G17P, rt_kernel, features);
   const VkResult result = hk_device_init_accel_struct_state(dev);
   char what[160];
   snprintf(what, sizeof(what), "%s: init succeeds", name);
   T(what, result == VK_SUCCESS);
   snprintf(what, sizeof(what), "%s: native profile selected", name);
   T(what, dev->g17p_native_as && dev->gen1_native_rq);
   snprintf(what, sizeof(what), "%s: native AS build arguments", name);
   T(what, dev->accel_struct_args.bvh_bounds_offset == 0x50 &&
              dev->accel_struct_args.hploc_shuffle_max_leaves == 4096 &&
              dev->accel_struct_args.hploc_short_search_tlas);
   snprintf(what, sizeof(what), "%s: Morton keys fit threadgroup memory", name);
   T(what, dev->accel_struct_args.morton_sort_kvs_per_thread == 4 &&
              dev->accel_struct_args.morton_sort_workgroup_size *
                    dev->accel_struct_args.morton_sort_kvs_per_thread *
                    sizeof(struct key64_id_pair) <= HK_MAX_SHARED_SIZE);
   snprintf(what, sizeof(what), "%s: candidate and compact SCS layouts", name);
   T(what, hk_gen1_ray_query_scs_layout() ==
              UINT64_C(0x0130000060010070) &&
           hk_gen1_ray_query_scs_layout_for(true) ==
              UINT64_C(0x0130000060010070) &&
           hk_gen1_ray_query_scs_layout_for(false) ==
              UINT64_C(0x0058000060010070));
   snprintf(what, sizeof(what), "%s: user image contents", name);
   T(what, dev->gen1_rq_state && dev->gen1_rq_compact_state &&
              user_image_complete(dev->gen1_rq_state,
                                  UINT64_C(0x0130000060010070)) &&
              user_image_complete(dev->gen1_rq_compact_state,
                                  UINT64_C(0x0058000060010070)));
   snprintf(what, sizeof(what), "%s: ray query image and code binds", name);
   T(what, code_bos == 1 && dev->gen1_rq_code &&
              dev->gen1_rq_code->size == RQ_CODE_BYTES &&
              dev->gen1_rq_bound_maps == RQ_CODE_MAPS &&
              binds >= RQ_CODE_MAPS && alias_attempts == 1);
   snprintf(what, sizeof(what), "%s: user image and AS tables", name);
   T(what, dev->gen1_rq_ift && dev->gen1_rq_state && dev->gen1_rq_compact_state &&
              dev->gen1_as_lock_ready &&
              dev->gen1_as_metadata &&
              dev->gen1_as_addresses);
   snprintf(what, sizeof(what), "%s: native AS layout", name);
   T(what, dev->accel_struct_args.bvh_bounds_offset == 0x50 &&
              dev->accel_struct_args.has_update &&
              dev->accel_struct_args.morton_phase_dispatch);
   const unsigned bound = binds;
   hk_device_finish_accel_struct_state(dev);
   snprintf(what, sizeof(what), "%s: finish releases everything", name);
   T(what, rt_resources_released(dev) && unbinds >= RQ_CODE_MAPS &&
              unbinds <= bound);
   free(dev);
}

/* On drm/aurora, the intersector programs, write-once IFT and user state
 * images, GPU-only live AS metadata, and GPU-patched AS table pages are all
 * mapped GPU-cached; only the CPU-written creation-address table stays
 * uncached. On drm/asahi with cached binds, the never-CPU-mapped AS table and
 * live metadata pages are GPU-cached while CPU-initialized images stay
 * uncached; without cached binds, everything stays uncached. */
static void
test_code_is_gpu_cached(const struct vk_features *features)
{
   static const struct {
      const char *name;
      bool aurora;
      bool asahi_cached;
   } cases[] = {
      {"drm/aurora", true, false},
      {"drm/asahi (cached binds)", false, true},
      {"drm/asahi (uncached)", false, false},
   };
   const unsigned init_table_pages =
      DIV_ROUND_UP(HK_GEN1_AS_TABLE_ENTRIES,
                   16384u / HK_GEN1_AS_TABLE_ENTRY_BYTES);
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      reset_counts();
      const bool aurora = cases[i].aurora;
      const bool gpu_tables = aurora || cases[i].asahi_cached;
      struct agx_aurora_v2_state v2 = {0};
      struct hk_device *dev = new_device(AGX_CHIP_G17P, rt_kernel, features);
      dev->dev.aurora_v2 = aurora ? &v2 : NULL;
      dev->dev.asahi_cached_binds = cases[i].asahi_cached;
      const VkResult result = hk_device_init_accel_struct_state(dev);
      char what[160];
      snprintf(what, sizeof(what), "%s: init succeeds", cases[i].name);
      T(what, result == VK_SUCCESS && code_bos == 1 &&
                 dev->gen1_rq_bound_maps == RQ_CODE_MAPS);
      snprintf(what, sizeof(what), "%s: code BO mapping", cases[i].name);
      T(what, cached_code_bos == (aurora ? 1 : 0));
      snprintf(what, sizeof(what), "%s: fixed code binds", cases[i].name);
      T(what, cached_code_binds == (aurora ? RQ_CODE_MAPS : 0));
      snprintf(what, sizeof(what), "%s: GPU-patched AS table mode",
               cases[i].name);
      T(what, dev->gen1_as_table_gpu_patched == gpu_tables);
      snprintf(what, sizeof(what), "%s: read-only RT image cache flags",
               cases[i].name);
      T(what,
        (bool)(dev->gen1_rq_ift->flags & AGX_BO_GPU_CACHED) == aurora &&
           (bool)(dev->gen1_rq_state->flags & AGX_BO_GPU_CACHED) == aurora &&
           (bool)(dev->gen1_rq_compact_state->flags & AGX_BO_GPU_CACHED) ==
              aurora);
      snprintf(what, sizeof(what), "%s: sparse AS table/metadata/address flags",
               cases[i].name);
      T(what,
        (bool)(dev->gen1_as_metadata->flags & AGX_BO_GPU_CACHED) ==
           gpu_tables &&
           !(dev->gen1_as_addresses->flags & AGX_BO_GPU_CACHED));
      /* Expected GPU-cached non-code BOs (on drm/aurora):
       *   3 write-once RT images (IFT + state + compact_state)
       *   + 1 metadata page + init_table_pages AS table pages.
       * Expected GPU-cached non-code binds (on aurora or asahi_cached):
       *   1 metadata page + init_table_pages AS table pages;
       *   address page 0 stays uncached. */
      const unsigned expect_cached_other_bos =
         aurora ? (3u + 1u + init_table_pages) : 0u;
      const unsigned expect_cached_other_binds =
         gpu_tables ? (1u + init_table_pages) : 0u;
      snprintf(what, sizeof(what), "%s: non-code GPU-cached BO and bind counts",
               cases[i].name);
      T(what, cached_other_bos == expect_cached_other_bos &&
                 cached_other_binds == expect_cached_other_binds &&
                 binds == RQ_CODE_MAPS + 2u + init_table_pages);
      hk_gen1_rq_finish(dev);
      snprintf(what, sizeof(what), "%s: finish releases everything",
               cases[i].name);
      T(what, rt_resources_released(dev) && !dev->gen1_as_table_gpu_patched);
      free(dev);
   }
}

static void
hash(struct hk_physical_device *pdev, const struct vk_features *features,
     VkShaderStageFlags stages, blake3_hash out)
{
   hk_device_shader_ops.hash_state(&pdev->vk, NULL, features, stages, out);
}

/* Shader cache keys separate the two kinds of device on G17P. Every
 * ray-tracing feature selects the same compile, so all share one key. */
static void
test_cache_key(void)
{
   static const VkShaderStageFlags stages[] = {
      VK_SHADER_STAGE_COMPUTE_BIT,
      VK_SHADER_STAGE_GEOMETRY_BIT,
      VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
   };
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   assert(pdev);
   pdev->dev.chip = AGX_CHIP_G17P;
   pdev->dev.params.features = rt_kernel;

   struct vk_features none, ordinary = ordinary_features();
   memset(&none, 0, sizeof(none));
   for (unsigned s = 0; s < ARRAY_SIZE(stages); ++s) {
      blake3_hash plain, plain_again, rq, ordinary_hash, ordinary_rq;
      hash(pdev, &none, stages[s], plain);
      hash(pdev, &none, stages[s], plain_again);
      T("key is deterministic", !memcmp(plain, plain_again, sizeof(plain)));

      struct vk_features f = only(offsetof(struct vk_features, rayQuery));
      hash(pdev, &f, stages[s], rq);
      T("ray tracing changes the key", memcmp(plain, rq, sizeof(plain)));

      hash(pdev, &ordinary, stages[s], ordinary_hash);
      struct vk_features ordinary_with_rq = ordinary;
      ordinary_with_rq.rayQuery = true;
      hash(pdev, &ordinary_with_rq, stages[s], ordinary_rq);
      T("ray tracing changes an ordinary key",
        memcmp(ordinary_hash, ordinary_rq, sizeof(ordinary_hash)));

      for (unsigned i = 0; i < ARRAY_SIZE(rt_features); ++i) {
         blake3_hash other;
         f = only(rt_features[i].offset);
         hash(pdev, &f, stages[s], other);
         if (rt_features[i].offset ==
             offsetof(struct vk_features, rayTracingPositionFetch)) {
            if (!memcmp(plain, other, sizeof(plain)) ||
                !memcmp(rq, other, sizeof(rq))) {
               fprintf(stderr,
                       "FAIL: %s must key differently from plain and rayQuery\n",
                       rt_features[i].name);
               ++failures;
            }
         } else if (memcmp(rq, other, sizeof(rq))) {
            fprintf(stderr, "FAIL: %s keys differently from rayQuery\n",
                    rt_features[i].name);
            ++failures;
         }
      }
   }
   free(pdev);
}

struct concurrent_init_ctx {
   pthread_barrier_t barrier;
   const struct vk_features *features;
   const uint8_t *ref_code;
   const uint8_t *ref_ift;
   const uint8_t *ref_state;
   size_t ref_state_size;
   unsigned rounds;
};

static void *
concurrent_init_worker(void *arg)
{
   struct concurrent_init_ctx *ctx = arg;
   for (unsigned r = 0; r < ctx->rounds; ++r) {
      struct hk_device *dev = new_device(AGX_CHIP_G17P, rt_kernel, ctx->features);
      pthread_barrier_wait(&ctx->barrier);
      const VkResult result = hk_device_init_accel_struct_state(dev);
      T("concurrent RT init: succeeds", result == VK_SUCCESS);
      if (result == VK_SUCCESS) {
         T("concurrent RT init: code matches reference",
           dev->gen1_rq_code && dev->gen1_rq_code->size == RQ_CODE_BYTES &&
              memcmp(dev->gen1_rq_code->_map, ctx->ref_code, RQ_CODE_BYTES) == 0);
         T("concurrent RT init: IFT matches reference",
           dev->gen1_rq_ift && dev->gen1_rq_ift->size == 0x4000 &&
              memcmp(dev->gen1_rq_ift->_map, ctx->ref_ift, 0x4000) == 0);
         T("concurrent RT init: user state matches reference",
           dev->gen1_rq_state && dev->gen1_rq_state->size == ctx->ref_state_size &&
              memcmp(dev->gen1_rq_state->_map, ctx->ref_state,
                     ctx->ref_state_size) == 0);
      }
      hk_gen1_rq_finish(dev);
      free(dev);
   }
   return NULL;
}

/* Concurrent vkCreateDevice() calls with ray tracing enabled must not race on
 * shared scratch while generating or verifying the Gen1 runtime image. */
static void
test_concurrent_device_init(const struct vk_features *features)
{
   reset_counts();
   struct hk_device *ref = new_device(AGX_CHIP_G17P, rt_kernel, features);
   const VkResult ref_res = hk_device_init_accel_struct_state(ref);
   T("concurrent RT init: reference succeeds", ref_res == VK_SUCCESS);
   assert(ref_res == VK_SUCCESS && ref->gen1_rq_code && ref->gen1_rq_ift &&
          ref->gen1_rq_state);

   uint8_t *ref_code = malloc(RQ_CODE_BYTES);
   uint8_t *ref_ift = malloc(0x4000);
   const size_t ref_state_size = ref->gen1_rq_state->size;
   uint8_t *ref_state = malloc(ref_state_size);
   assert(ref_code && ref_ift && ref_state);
   memcpy(ref_code, ref->gen1_rq_code->_map, RQ_CODE_BYTES);
   memcpy(ref_ift, ref->gen1_rq_ift->_map, 0x4000);
   memcpy(ref_state, ref->gen1_rq_state->_map, ref_state_size);
   hk_gen1_rq_finish(ref);
   free(ref);

   enum { NUM_THREADS = 8, ROUNDS = 4 };
   struct concurrent_init_ctx ctx = {
      .features = features,
      .ref_code = ref_code,
      .ref_ift = ref_ift,
      .ref_state = ref_state,
      .ref_state_size = ref_state_size,
      .rounds = ROUNDS,
   };
   assert(pthread_barrier_init(&ctx.barrier, NULL, NUM_THREADS) == 0);

   pthread_t threads[NUM_THREADS];
   for (unsigned i = 0; i < NUM_THREADS; ++i)
      assert(pthread_create(&threads[i], NULL, concurrent_init_worker, &ctx) == 0);
   for (unsigned i = 0; i < NUM_THREADS; ++i)
      assert(pthread_join(threads[i], NULL) == 0);

   pthread_barrier_destroy(&ctx.barrier);
   T("concurrent RT init: no leaked BOs or VAs", bo_live == 0 && va_live == 0);
   free(ref_code);
   free(ref_ift);
   free(ref_state);
}

int
main(void)
{
   unsetenv("ASAHI_G17P_RT_DISABLE");

   test_feature_predicate();

   struct vk_features none = {0};
   struct vk_features ordinary = ordinary_features();
   struct vk_features rq = only(offsetof(struct vk_features, rayQuery));
   test_device_without_rt("G17P, no features", AGX_CHIP_G17P, rt_kernel,
                          &none);
   test_device_without_rt("G17P, ordinary features", AGX_CHIP_G17P,
                          rt_kernel, &ordinary);
   test_device_without_rt("G17P, ray query on a kernel without it",
                          AGX_CHIP_G17P,
                          DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS, &rq);
   test_device_without_rt("G13, ray query", AGX_CHIP_G13G, rt_kernel, &rq);

   test_each_feature_requests_native_state();

   test_device_with_rt("ray query", &rq);
   struct vk_features as =
      only(offsetof(struct vk_features, accelerationStructure));
   test_device_with_rt("acceleration structure", &as);
   struct vk_features pipeline =
      only(offsetof(struct vk_features, rayTracingPipeline));
   test_device_with_rt("ray tracing pipeline", &pipeline);
   struct vk_features ordinary_rq = ordinary;
   ordinary_rq.rayQuery = true;
   ordinary_rq.accelerationStructure = true;
   test_device_with_rt("ordinary features with ray query", &ordinary_rq);

   setenv("ASAHI_G17P_RT_DISABLE", "1", 1);
   test_device_with_rt("ray query ignores the retired environment opt-out", &rq);
   unsetenv("ASAHI_G17P_RT_DISABLE");

   test_code_is_gpu_cached(&rq);

   test_concurrent_device_init(&rq);

   test_cache_key();

   /* A noborder run must never replace border-enabled disk-cache entries. */
   unsetenv("HK_PERFTEST");
   uint64_t normal_env = hk_codegen_env_hash();
   setenv("HK_PERFTEST", "noborder", 1);
   T("noborder has a separate disk-cache identity",
     normal_env != hk_codegen_env_hash());
   unsetenv("HK_PERFTEST");
   T("normal disk-cache identity returns", normal_env == hk_codegen_env_hash());

   if (failures) {
      fprintf(stderr, "%u failure(s)\n", failures);
      return 1;
   }
   printf("hk_rt_on_demand: all checks passed\n");
   return 0;
}
