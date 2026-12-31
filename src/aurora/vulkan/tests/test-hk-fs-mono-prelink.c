/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * When the inline-blend program of a pipeline's fragment shader is compiled
 * (hk_prelink_pipeline_fragment(), hk_get_fast_linked()):
 * - creating the pipeline links the split program and compiles no second one,
 *   however often it is created and even if it never draws;
 * - the first draw gets that split program and queues the inline-blend one,
 *   once; later draws get the inline-blend program;
 * - that program is the one a replay compiles at pipeline creation, byte for
 *   byte.
 */
#include "aurora/compiler/agx_compile.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/hash_table.h"
#include "util/disk_cache.h"
#include "util/os_time.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "vk_alloc.h"
#include "vk_pipeline.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(ENABLE_SHADER_CACHE) && DETECT_OS_LINUX
#include <ftw.h>
#endif

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: chip %d: check failed: %s\n", __FILE__,       \
                 __LINE__, current_chip, #x);                                  \
         abort();                                                              \
      }                                                                        \
   } while (0)

static enum agx_chip current_chip;

struct fake_code_bo {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *data;
};

/* The background compile allocates from its own thread. */
static struct fake_code_bo fake_code_storage[512];
static uint32_t fake_code_next;

static struct agx_bo *
alloc_fake_bo(struct agx_device *dev, size_t size)
{
   const uint32_t index = p_atomic_inc_return(&fake_code_next) - 1;
   CHECK(index < ARRAY_SIZE(fake_code_storage));
   const size_t alloc_size = size ? ALIGN_POT(size, 4096) : 4096;
   struct fake_code_bo *slot = &fake_code_storage[index];
   memset(slot, 0, sizeof(*slot));
   slot->data = calloc(1, alloc_size);
   CHECK(slot->data);
   slot->va.addr = dev->shader_base + 0x100000 + (uint64_t)index * 0x100000;
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo._map = slot->data;
   return &slot->bo;
}

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint32_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint32_t *offset_out)
{
   *offset_out = 0;
   return alloc_fake_bo(&dev->dev, size);
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, unsigned size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   return alloc_fake_bo(dev, size);
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   (void)bo;
}

/* Gate only the optional worker, at the entry to the real AGX compiler.
 * Unlike a sleep-based test, the main thread knows the job has acquired its
 * budget and reached the backend before it supersedes the shader. */
enum mono_test_mode { MONO_TEST_OFF, MONO_TEST_CANCEL, MONO_TEST_RETRY,
                      MONO_TEST_REFUSE };
static uint32_t mono_mode, mono_entered, mono_release, mono_aborted;
static uint32_t mono_calls;
static _Thread_local bool mono_main_thread;

static unsigned
mono_test_begin(void)
{
   unsigned mode = p_atomic_read(&mono_mode);
   if (!mode || mono_main_thread)
      return MONO_TEST_OFF;
   p_atomic_inc(&mono_calls);
   if (mode == MONO_TEST_CANCEL) {
      p_atomic_set(&mono_entered, 1);
      const int64_t deadline = os_time_get_nano() + 10 * INT64_C(1000000000);
      while (!p_atomic_read(&mono_release) && os_time_get_nano() < deadline)
         os_time_sleep(1000);
      CHECK(p_atomic_read(&mono_release));
   }
   return mode;
}

static bool
mono_test_end(unsigned mode, bool ok, const struct agx_shader_part *out)
{
   if (mode == MONO_TEST_CANCEL && !ok && out->aborted)
      p_atomic_inc(&mono_aborted);
   return ok;
}

__typeof__(agx_compile_shader_nir) __real_agx_compile_shader_nir,
                                   __wrap_agx_compile_shader_nir;
__typeof__(agx_compile_shader_nir_preoptimized) __real_agx_compile_shader_nir_preoptimized,
                                                __wrap_agx_compile_shader_nir_preoptimized;
__typeof__(agx_compile_shader_nir_postopt) __real_agx_compile_shader_nir_postopt,
                                           __wrap_agx_compile_shader_nir_postopt;

bool
__wrap_agx_compile_shader_nir(nir_shader *nir, struct agx_shader_key *key,
                              struct agx_shader_part *out)
{
   unsigned mode = mono_test_begin();
   if (mode == MONO_TEST_REFUSE)
      return false; /* Inject a real (non-cancellation) backend refusal. */
   return mono_test_end(mode, __real_agx_compile_shader_nir(nir, key, out), out);
}

bool
__wrap_agx_compile_shader_nir_preoptimized(nir_shader *nir, struct agx_shader_key *key,
                                           struct agx_shader_part *out,
                                           bool epilog_has_alu, bool preamble_newly_enabled)
{
   unsigned mode = mono_test_begin();
   if (mode == MONO_TEST_REFUSE)
      return false;
   return mono_test_end(mode, __real_agx_compile_shader_nir_preoptimized(
      nir, key, out, epilog_has_alu, preamble_newly_enabled), out);
}

bool
__wrap_agx_compile_shader_nir_postopt(nir_shader *nir, struct agx_shader_key *key,
                                      struct agx_shader_part *out)
{
   unsigned mode = mono_test_begin();
   if (mode == MONO_TEST_REFUSE)
      return false;
   return mono_test_end(mode, __real_agx_compile_shader_nir_postopt(nir, key, out), out);
}

#if defined(ENABLE_SHADER_CACHE) && DETECT_OS_LINUX
static cache_key mono_first_key;
static bool mono_first_key_valid;
static uint32_t mono_negative;
__typeof__(disk_cache_get) __real_disk_cache_get, __wrap_disk_cache_get;
__typeof__(disk_cache_put) __real_disk_cache_put, __wrap_disk_cache_put;

void *
__wrap_disk_cache_get(struct disk_cache *cache, const cache_key key, size_t *size)
{
   if (p_atomic_read(&mono_mode) && !mono_main_thread && !mono_first_key_valid) {
      memcpy(mono_first_key, key, sizeof(mono_first_key));
      mono_first_key_valid = true;
   }
   return __real_disk_cache_get(cache, key, size);
}

void
__wrap_disk_cache_put(struct disk_cache *cache, const cache_key key,
                      const void *data, size_t size,
                      struct cache_item_metadata *metadata)
{
   if (p_atomic_read(&mono_mode) && !mono_main_thread &&
       size == 8 && !memcmp(data, "hkmonoN", 8))
      p_atomic_inc(&mono_negative);
   __real_disk_cache_put(cache, key, data, size, metadata);
}
#endif

/* A varying colour, so that the shader forms no uniform-colour program. */
static struct hk_api_shader *
compile_fs(struct hk_device *dev)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "varying");
   nir_variable *in = nir_variable_create(b.shader, nir_var_shader_in,
                                          glsl_vec4_type(), "in0");
   in->data.location = VARYING_SLOT_VAR0;
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "out0");
   out->data.location = FRAG_RESULT_DATA0;
   nir_def *colour = nir_load_var(&b, in);
   nir_store_var(&b, out, nir_fsin(&b, nir_fmul(&b, colour, colour)), 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
      .robustness = &vk_robustness_disabled,
   };
   struct vk_features features = {0};
   struct hk_api_shader *api = NULL;
   CHECK(hk_compile_shader(dev, &info, NULL, &features, &dev->vk.alloc, &api) ==
         VK_SUCCESS);
   return api;
}

/* What creating a pipeline with this shader and static state links. */
static void
prelink(struct hk_device *dev, struct hk_api_shader *api, bool blend)
{
   struct vk_render_pass_state rp = {
      .color_attachment_count = 1,
      .color_attachment_formats = {VK_FORMAT_R8G8B8A8_UNORM},
   };
   struct vk_multisample_state ms = {
      .rasterization_samples = 1,
      .sample_mask = 0xffff,
   };
   struct vk_color_blend_state cb = {
      .attachment_count = 1,
      .color_write_enables = 1,
      .attachments = {{
         .blend_enable = blend,
         .src_color_blend_factor = VK_BLEND_FACTOR_SRC_ALPHA,
         .dst_color_blend_factor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
         .color_blend_op = VK_BLEND_OP_ADD,
         .src_alpha_blend_factor = VK_BLEND_FACTOR_ONE,
         .dst_alpha_blend_factor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
         .alpha_blend_op = VK_BLEND_OP_ADD,
         .write_mask = 0xf,
      }},
   };
   struct vk_graphics_pipeline_state state = {.rp = &rp, .ms = &ms, .cb = &cb};
   hk_prelink_pipeline_fragment(dev, NULL, api, &state);
}

static struct hk_linked_shader *
only_variant(struct hk_shader *fs)
{
   CHECK(fs->linked.ht && _mesa_hash_table_num_entries(fs->linked.ht) == 1);
   return _mesa_hash_table_next_entry(fs->linked.ht, NULL)->data;
}

static unsigned
num_retired(const struct hk_shader *fs)
{
   return util_dynarray_num_elements(&fs->linked.retired,
                                     struct hk_linked_shader *);
}

static bool
same_code(const struct hk_linked_shader *a, const struct hk_linked_shader *b)
{
   return a->b.size == b->b.size && a->b.entry_offset == b->b.entry_offset &&
          !memcmp(a->b.bo->_map, b->b.bo->_map, a->b.size);
}

struct mono_queue_gate {
   mtx_t lock;
   cnd_t cond;
   bool started;
   bool release;
};

static void
mono_queue_gate_run(void *data, void *gdata, int thread_index)
{
   struct mono_queue_gate *gate = data;
   mtx_lock(&gate->lock);
   gate->started = true;
   cnd_broadcast(&gate->cond);
   while (!gate->release)
      cnd_wait(&gate->cond, &gate->lock);
   mtx_unlock(&gate->lock);
}

static void
check_blend(struct hk_device *dev, bool blend)
{
   /* A replay compiles the inline-blend program at creation. */
   dev->fs_mono_at_creation = true;
   struct hk_api_shader *replay = compile_fs(dev);
   struct hk_shader *replay_fs = hk_fs_variant(replay, 1);
   CHECK(replay_fs->g17p_mono_nir);
   prelink(dev, replay, blend);
   struct hk_linked_shader *inlined = only_variant(replay_fs);
   CHECK(!inlined->mono_on_draw && !inlined->mono_job);

   /* Anything else links the split program and leaves it at that. */
   dev->fs_mono_at_creation = false;
   struct hk_api_shader *api = compile_fs(dev);
   struct hk_shader *fs = hk_fs_variant(api, 1);
   prelink(dev, api, blend);
   struct hk_linked_shader *split = only_variant(fs);
   prelink(dev, api, blend);
   CHECK(only_variant(fs) == split);
   CHECK(split->mono_on_draw && !split->mono_job);
   CHECK(fs->linked.fast_count == 0);

   /* The first draw takes it and queues the other. */
   struct hk_fast_link_key_fs key = split->fast_key.fs;
   CHECK(!memcmp(&key, &inlined->fast_key.fs, sizeof(key)));
   CHECK(hk_get_fast_linked(dev, fs, &key) == split);
   CHECK(!split->mono_on_draw && split->mono_job);

   util_queue_finish(&dev->fs_mono_queue);
   struct hk_linked_shader *later = hk_get_fast_linked(dev, fs, &key);
   CHECK(later != split && later == only_variant(fs));
   CHECK(!later->mono_on_draw && !later->mono_job);
   CHECK(num_retired(fs) == 1);
   CHECK(same_code(later, inlined));

   /* Creating the pipeline again keeps the program. */
   prelink(dev, api, blend);
   CHECK(only_variant(fs) == later);

   hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &replay->vk, &dev->vk.alloc);

   /* Destroyed without a draw, and with its compile queued. */
   for (unsigned drawn = 0; drawn < 2; ++drawn) {
      api = compile_fs(dev);
      prelink(dev, api, blend);
      if (drawn)
         CHECK(hk_get_fast_linked(dev, hk_fs_variant(api, 1), &key));
      hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   }

   /* Once Tier 1 supersedes a Tier 0 shader, a draw does not queue an
    * inline-blend compile, and one already in the queue returns early while
    * leaving the split variant intact. */
   api = compile_fs(dev);
   fs = hk_fs_variant(api, 1);
   prelink(dev, api, blend);
   split = only_variant(fs);
   __atomic_store_n(&fs->tier1_superseded, true, __ATOMIC_RELEASE);
   CHECK(hk_get_fast_linked(dev, fs, &key) == split);
   CHECK(!split->mono_on_draw && !split->mono_job);
   CHECK(only_variant(fs) == split && num_retired(fs) == 0);
   hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);

   {
      struct mono_queue_gate gate = { 0 };
      CHECK(mtx_init(&gate.lock, mtx_plain) == thrd_success);
      CHECK(cnd_init(&gate.cond) == thrd_success);
      struct util_queue_fence gate_fence;
      util_queue_fence_init(&gate_fence);
      util_queue_add_job(&dev->fs_mono_queue, &gate, &gate_fence,
                         mono_queue_gate_run, NULL, 0);
      mtx_lock(&gate.lock);
      while (!gate.started)
         cnd_wait(&gate.cond, &gate.lock);
      mtx_unlock(&gate.lock);

      api = compile_fs(dev);
      fs = hk_fs_variant(api, 1);
      prelink(dev, api, blend);
      split = only_variant(fs);
      CHECK(hk_get_fast_linked(dev, fs, &key) == split);
      CHECK(!split->mono_on_draw && split->mono_job);

      __atomic_store_n(&fs->tier1_superseded, true, __ATOMIC_RELEASE);
      mtx_lock(&gate.lock);
      gate.release = true;
      cnd_broadcast(&gate.cond);
      mtx_unlock(&gate.lock);

      util_queue_finish(&dev->fs_mono_queue);
      CHECK(only_variant(fs) == split && num_retired(fs) == 0);
      hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
      util_queue_fence_destroy(&gate_fence);
      cnd_destroy(&gate.cond);
      mtx_destroy(&gate.lock);
   }

   /* With the unified background compile budget active and the single active
    * slot held by another pool, an fs_mono compile parks until released and
    * hk_fs_mono_drain() cancels a parked job immediately without waiting for
    * the held slot. */
   if (!blend && dev->bg_compile.initialized) {
      __atomic_store_n(&dev->bg_compile.last_submit_ns,
                       (uint64_t)os_time_get_nano(), __ATOMIC_RELAXED);
      CHECK(hk_device_bg_compile_acquire(dev, HK_BG_COMPILE_PRIO_NORMAL, NULL,
                                         NULL));

      api = compile_fs(dev);
      fs = hk_fs_variant(api, 1);
      prelink(dev, api, false);
      split = only_variant(fs);
      CHECK(hk_get_fast_linked(dev, fs, &key) == split);
      CHECK(!split->mono_on_draw && split->mono_job);

      /* Wait for the fs_mono worker to park on bg_compile.cnd. */
      const int64_t wait_park = os_time_get_nano() + 5 * INT64_C(1000000000);
      while (__atomic_load_n(&dev->bg_compile.high_waiters, __ATOMIC_RELAXED) ==
                0 &&
             os_time_get_nano() < wait_park)
         os_time_sleep(1000);
      CHECK(__atomic_load_n(&dev->bg_compile.high_waiters, __ATOMIC_RELAXED) ==
            1);

      /* Destroying the shader while the single slot is still held must wake
       * and drain the parked fs_mono job promptly without deadlocking. */
      hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
      CHECK(__atomic_load_n(&dev->bg_compile.high_waiters, __ATOMIC_RELAXED) ==
            0);

      /* A second shader completes cleanly once the held slot is released. */
      api = compile_fs(dev);
      fs = hk_fs_variant(api, 1);
      prelink(dev, api, false);
      split = only_variant(fs);
      CHECK(hk_get_fast_linked(dev, fs, &key) == split);
      while (__atomic_load_n(&dev->bg_compile.high_waiters, __ATOMIC_RELAXED) ==
                0 &&
             os_time_get_nano() < wait_park)
         os_time_sleep(1000);
      CHECK(__atomic_load_n(&dev->bg_compile.high_waiters, __ATOMIC_RELAXED) ==
            1);
      hk_device_bg_compile_release(dev);

      util_queue_finish(&dev->fs_mono_queue);
      struct hk_linked_shader *done = hk_get_fast_linked(dev, fs, &key);
      CHECK(done != split && done == only_variant(fs));
      hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
      __atomic_store_n(&dev->bg_compile.last_submit_ns, 0, __ATOMIC_RELAXED);
   }
}

#if defined(ENABLE_SHADER_CACHE) && DETECT_OS_LINUX
static int
remove_cache_entry(const char *path, const struct stat *st, int type, struct FTW *ftw)
{
   return remove(path);
}

static void
begin_mono_test(unsigned mode)
{
   mono_first_key_valid = false;
   p_atomic_set(&mono_calls, 0);
   p_atomic_set(&mono_entered, 0);
   p_atomic_set(&mono_release, 0);
   p_atomic_set(&mono_aborted, 0);
   p_atomic_set(&mono_negative, 0);
   p_atomic_set(&mono_mode, mode);
}

static void
check_cancel_compile(struct hk_device *dev)
{
   CHECK(dev->bg_compile.initialized);
   char cache_dir[] = "/tmp/hk-mono-cancel-XXXXXX";
   CHECK(mkdtemp(cache_dir));
   const char *old = getenv("MESA_SHADER_CACHE_DIR");
   char *saved = old ? strdup(old) : NULL;
   CHECK(!old || saved);
   CHECK(setenv("MESA_SHADER_CACHE_DIR", cache_dir, 1) == 0);
   struct disk_cache *cache = disk_cache_create("hk-mono-cancel", "test", 0);
   CHECK(cache);
   CHECK(!dev->vk.physical->disk_cache);
   dev->vk.physical->disk_cache = cache;
   mono_main_thread = true;
   dev->fs_mono_at_creation = false;

   struct hk_api_shader *api = compile_fs(dev);
   struct hk_shader *fs = hk_fs_variant(api, 1);
   prelink(dev, api, false);
   struct hk_linked_shader *split = only_variant(fs);
   struct hk_fast_link_key_fs key = split->fast_key.fs;
   CHECK(split->mono_on_draw && !split->mono_job);
   CHECK(split->b.size && split->b.bo && split->b.bo->_map);
   void *split_code = malloc(split->b.size);
   CHECK(split_code);
   memcpy(split_code, split->b.bo->_map, split->b.size);

   begin_mono_test(MONO_TEST_CANCEL);
   CHECK(hk_get_fast_linked(dev, fs, &key) == split);
   const int64_t deadline = os_time_get_nano() + 10 * INT64_C(1000000000);
   while (!p_atomic_read(&mono_entered) && os_time_get_nano() < deadline)
      os_time_sleep(1000);
   CHECK(p_atomic_read(&mono_entered));
   CHECK(__atomic_load_n(&dev->bg_compile.active, __ATOMIC_RELAXED) == 1);
   __atomic_store_n(&fs->tier1_superseded, true, __ATOMIC_RELEASE);
   p_atomic_set(&mono_release, 1);
   util_queue_finish(&dev->fs_mono_queue);
   CHECK(p_atomic_read(&mono_calls) == 1);
   CHECK(p_atomic_read(&mono_aborted) == 1);
   CHECK(!p_atomic_read(&mono_negative));
   CHECK(!__atomic_load_n(&dev->bg_compile.active, __ATOMIC_RELAXED));
   CHECK(only_variant(fs) == split && num_retired(fs) == 0);
   CHECK(hk_get_fast_linked(dev, fs, &key) == split);
   CHECK(!memcmp(split_code, split->b.bo->_map, split->b.size));
   free(split_code);
   CHECK(mono_first_key_valid);
   cache_key cancelled_key;
   memcpy(cancelled_key, mono_first_key, sizeof(cancelled_key));
   p_atomic_set(&mono_mode, MONO_TEST_OFF);
   hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   disk_cache_wait_for_idle(cache);
   size_t size = 0;
   void *data = disk_cache_get(cache, cancelled_key, &size);
   CHECK(!data);

   /* A new shader with the same key must actually compile, not read hkmonoN.
    * Existing prelink parity checks verify the resulting mono code. */
   api = compile_fs(dev);
   fs = hk_fs_variant(api, 1);
   prelink(dev, api, false);
   split = only_variant(fs);
   CHECK(!memcmp(&key, &split->fast_key.fs, sizeof(key)));
   CHECK(split->mono_on_draw);
   begin_mono_test(MONO_TEST_RETRY);
   CHECK(hk_get_fast_linked(dev, fs, &key) == split);
   util_queue_finish(&dev->fs_mono_queue);
   CHECK(mono_first_key_valid &&
         !memcmp(mono_first_key, cancelled_key, sizeof(cancelled_key)));
   CHECK(p_atomic_read(&mono_calls) > 0 && !p_atomic_read(&mono_negative));
   CHECK(!__atomic_load_n(&dev->bg_compile.active, __ATOMIC_RELAXED));
   CHECK(only_variant(fs) != split && num_retired(fs) == 1);
   p_atomic_set(&mono_mode, MONO_TEST_OFF);
   hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   disk_cache_wait_for_idle(cache);
   data = disk_cache_get(cache, cancelled_key, &size);
   CHECK(data && size > 8);
   free(data);

   /* Different blend key: inject non-aborting refusal, verify the durable
    * marker and that a subsequent identical shader skips recompilation. */
   api = compile_fs(dev);
   fs = hk_fs_variant(api, 1);
   prelink(dev, api, true);
   split = only_variant(fs);
   key = split->fast_key.fs;
   CHECK(split->mono_on_draw);
   begin_mono_test(MONO_TEST_REFUSE);
   CHECK(hk_get_fast_linked(dev, fs, &key) == split);
   util_queue_finish(&dev->fs_mono_queue);
   CHECK(mono_first_key_valid && p_atomic_read(&mono_calls) > 0);
   CHECK(p_atomic_read(&mono_negative) > 0);
   CHECK(!p_atomic_read(&mono_aborted));
   CHECK(!__atomic_load_n(&dev->bg_compile.active, __ATOMIC_RELAXED));
   CHECK(only_variant(fs) == split);
   cache_key refused_key;
   memcpy(refused_key, mono_first_key, sizeof(refused_key));
   p_atomic_set(&mono_mode, MONO_TEST_OFF);
   hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   disk_cache_wait_for_idle(cache);
   data = disk_cache_get(cache, refused_key, &size);
   CHECK(data && size == 8 && !memcmp(data, "hkmonoN", 8));
   free(data);

   api = compile_fs(dev);
   fs = hk_fs_variant(api, 1);
   prelink(dev, api, true);
   split = only_variant(fs);
   CHECK(!memcmp(&key, &split->fast_key.fs, sizeof(key)));
   CHECK(!split->mono_on_draw && !split->mono_job);
   begin_mono_test(MONO_TEST_RETRY);
   CHECK(hk_get_fast_linked(dev, fs, &key) == split);
   util_queue_finish(&dev->fs_mono_queue);
   CHECK(!p_atomic_read(&mono_calls));
   p_atomic_set(&mono_mode, MONO_TEST_OFF);
   hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   dev->vk.physical->disk_cache = NULL;
   disk_cache_destroy(cache);
   if (saved) {
      CHECK(setenv("MESA_SHADER_CACHE_DIR", saved, 1) == 0);
      free(saved);
   } else {
      CHECK(unsetenv("MESA_SHADER_CACHE_DIR") == 0);
   }
   CHECK(nftw(cache_dir, remove_cache_entry, 16, FTW_DEPTH | FTW_PHYS) == 0);
   mono_main_thread = false;
}
#endif

static void
check_chip(enum agx_chip chip)
{
   current_chip = chip;
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);
   hk_device_bg_compile_init(dev);
   dev->fs_mono_queue_ok =
      util_queue_init(&dev->fs_mono_queue, "fs_mono", 8, 1, 0, NULL);
   CHECK(dev->fs_mono_queue_ok);

   check_blend(dev, false);
   check_blend(dev, true);
#if defined(ENABLE_SHADER_CACHE) && DETECT_OS_LINUX
   if (chip == AGX_CHIP_G17P)
      check_cancel_compile(dev);
#endif

   hk_device_bg_compile_stop(dev);
   util_queue_destroy(&dev->fs_mono_queue);
   hk_device_bg_compile_finish(dev);
   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);
   for (unsigned i = 0; i < fake_code_next; ++i)
      free(fake_code_storage[i].data);
   fake_code_next = 0;
   free(dev);
   free(pdev);
   free(instance);
}

int
main(void)
{
   check_chip(AGX_CHIP_G15G);
   check_chip(AGX_CHIP_G16G);
   check_chip(AGX_CHIP_G17P);
   check_chip(AGX_CHIP_G17G);
   check_chip(AGX_CHIP_G17S);
   check_chip(AGX_CHIP_G18G);
   printf("hk_fs_mono_prelink: all checks passed\n");
   return 0;
}
