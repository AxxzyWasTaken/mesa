/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Verify per-context Gallium memory reductions:
 * 1. Lazy heap-allocated batch->stage_uniforms with single-slot reuse cache
 *    and OOM guards (cutting ~5.1 MiB per idle context).
 * 2. Progressive u_upload_mgr slab sizing (64 KiB -> 1 MiB), propagation
 *    through u_upload_clone() / u_threaded_context, and 5s idle trim.
 * 3. Lazy agx_bg_eot executable pool and thread-safe lazy ctx->timestamps
 *    allocation (only allocated on first timer query or AGX_DBG_STATS).
 */

#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <xf86drm.h>

#include "pipe/p_context.h"
#include "pipe/p_defines.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/os_time.h"
#include "util/u_inlines.h"
#include "util/u_threaded_context.h"
#include "util/u_upload_mgr.h"
#include "util/xmlconfig.h"

#include "agx_state.h"
/* after agx_state.h, as in the other gallium tests */
#include "agx_public.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%u: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

int
drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle)
{
   static uint32_t next_handle = 200;
   *handle = __atomic_fetch_add(&next_handle, 1, __ATOMIC_RELAXED);
   return 0;
}

int
drmSyncobjWait(int fd, uint32_t *handles, unsigned count, int64_t timeout,
               unsigned flags, uint32_t *first_signaled)
{
   if (first_signaled)
      *first_signaled = 0;
   return 0;
}

static int
submit_ok(struct agx_device *dev, struct drm_asahi_submit *submit,
          struct agx_submit_virt *virt)
{
   return 0;
}

static struct pipe_resource *
create_rt(struct pipe_screen *screen, unsigned width, unsigned height)
{
   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = width,
      .height0 = height,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *rt = screen->resource_create(screen, &templ);
   CHECK(rt != NULL);
   return rt;
}

static void
bind_fb(struct pipe_context *pctx, struct pipe_resource *rt)
{
   struct pipe_surface cbuf = {
      .format = rt->format,
      .texture = rt,
   };
   struct pipe_framebuffer_state fb = {
      .width = rt->width0,
      .height = rt->height0,
      .nr_cbufs = 1,
      .cbufs = {cbuf},
   };
   pctx->set_framebuffer_state(pctx, &fb);
}

static void
test_lazy_stage_uniforms(struct pipe_screen *screen)
{
   /* Moving stage_uniforms out of struct agx_batch shrinks agx_context from
    * ~5.56 MiB (128 * 6 * sizeof(agx_stage_uniforms) embedded inline) down to
    * ~695 KiB. */
   CHECK(sizeof(struct agx_batch) < 8 * 1024);
   CHECK(sizeof(struct agx_context) <
         (AGX_MAX_BATCHES * MESA_SHADER_STAGES *
          sizeof(struct agx_stage_uniforms)) /
            4);

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx != NULL);
   struct agx_context *ctx = agx_context(pctx);

   /* Fresh context allocates zero stage_uniforms arrays. */
   CHECK(ctx->stage_uniforms_cache == NULL);
   for (unsigned i = 0; i < AGX_MAX_BATCHES; ++i)
      CHECK(ctx->batches.slots[i].stage_uniforms == NULL);

   struct pipe_resource *rt1 = create_rt(screen, 16, 16);
   struct pipe_resource *rt2 = create_rt(screen, 32, 32);

   /* First active batch allocates stage_uniforms zero-initialized. */
   bind_fb(pctx, rt1);
   struct agx_batch *b1 = agx_get_batch(ctx);
   CHECK(b1 != NULL && b1->stage_uniforms != NULL);
   CHECK(b1->stage_uniforms[MESA_SHADER_FRAGMENT].texture_base == 0);
   struct agx_stage_uniforms *first_ptr = b1->stage_uniforms;
   b1->stage_uniforms[MESA_SHADER_FRAGMENT].texture_base = 0xdeadbeef00ULL;

   /* Second concurrent active batch gets its own distinct array. */
   bind_fb(pctx, rt2);
   struct agx_batch *b2 = agx_get_batch(ctx);
   CHECK(b2 != NULL && b2 != b1 && b2->stage_uniforms != NULL);
   CHECK(b2->stage_uniforms != first_ptr);

   /* Retiring both caches one slot and frees the extra one. */
   agx_batch_reset(ctx, b1);
   CHECK(b1->stage_uniforms == NULL);
   CHECK(ctx->stage_uniforms_cache == first_ptr);
   agx_batch_reset(ctx, b2);
   CHECK(b2->stage_uniforms == NULL);
   CHECK(ctx->stage_uniforms_cache == first_ptr);

   /* Next batch reuses the cached pointer and zeroes stale data. */
   bind_fb(pctx, rt1);
   struct agx_batch *b3 = agx_get_batch(ctx);
   CHECK(b3 != NULL && b3->stage_uniforms == first_ptr);
   CHECK(ctx->stage_uniforms_cache == NULL);
   CHECK(b3->stage_uniforms[MESA_SHADER_FRAGMENT].texture_base == 0);

   /* OOM guard: NULL stage_uniforms must not crash uniform setters. */
   struct agx_stage_uniforms *saved = b3->stage_uniforms;
   b3->stage_uniforms = NULL;
   agx_set_sampler_uniforms(b3, MESA_SHADER_FRAGMENT);
   agx_set_cbuf_uniforms(b3, MESA_SHADER_FRAGMENT);
   agx_set_ssbo_uniforms(b3, MESA_SHADER_FRAGMENT);
   b3->stage_uniforms = saved;

   agx_batch_reset(ctx, b3);
   CHECK(ctx->stage_uniforms_cache == first_ptr);

   /* Idle trim releases the single cached stage_uniforms array. */
   CHECK(agx_context_trim_idle_upload(
      ctx, ctx->upload_last_active_ns + AGX_CONTEXT_UPLOAD_IDLE_NS,
      AGX_CONTEXT_UPLOAD_IDLE_NS));
   CHECK(ctx->stage_uniforms_cache == NULL);

   pipe_resource_reference(&rt1, NULL);
   pipe_resource_reference(&rt2, NULL);
   pctx->destroy(pctx);
}

static void
test_progressive_upload_and_idle_trim(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx != NULL);
   struct agx_context *ctx = agx_context(pctx);

   /* Progressive doubling: 64 KiB -> 128 KiB -> 256 KiB -> 512 KiB -> 1 MiB. */
   const unsigned expected_sizes[] = {
      64u * 1024u, 128u * 1024u, 256u * 1024u, 512u * 1024u, 1024u * 1024u,
      1024u * 1024u,
   };
   struct pipe_resource *prev_buf = NULL;
   for (unsigned step = 0; step < ARRAY_SIZE(expected_sizes); ++step) {
      struct pipe_resource *buf = NULL;
      unsigned off = 0;
      void *ptr = NULL;
      unsigned alloc_sz = step == 0 ? 256u : expected_sizes[step - 1];
      u_upload_alloc_ref(pctx->stream_uploader, 0, alloc_sz, 16, &off, &buf,
                         &ptr);
      CHECK(buf != NULL && ptr != NULL);
      CHECK(buf->width0 == expected_sizes[step]);
      if (step > 0)
         CHECK(buf != prev_buf);
      pipe_resource_reference(&prev_buf, NULL);
      prev_buf = buf;
   }

   /* Immediate flush (< 5s) must keep the upload slab pinned (matching
    * test-agx-gallium-medium-fixes). */
   const int base_refs = prev_buf->reference.count;
   CHECK(base_refs >= 2);
   pctx->flush(pctx, NULL, 0);
   CHECK(prev_buf->reference.count == base_refs);

   /* Idle trim is a no-op before idle_ns elapses. */
   CHECK(!agx_context_trim_idle_upload(ctx, ctx->upload_last_active_ns,
                                       AGX_CONTEXT_UPLOAD_IDLE_NS));
   CHECK(prev_buf->reference.count == base_refs);

   /* Idle trim is also a no-op while a batch is active. */
   struct pipe_resource *rt = create_rt(screen, 16, 16);
   bind_fb(pctx, rt);
   struct agx_batch *active = agx_get_batch(ctx);
   CHECK(active != NULL);
   CHECK(!agx_context_trim_idle_upload(
      ctx, ctx->upload_last_active_ns + AGX_CONTEXT_UPLOAD_IDLE_NS,
      AGX_CONTEXT_UPLOAD_IDLE_NS));
   agx_batch_reset(ctx, active);

   /* Once idle >= 5s with no active/submitted batches, trim releases the 1 MiB
    * slab and resets progressive sizing back to 64 KiB. */
   CHECK(agx_context_trim_idle_upload(
      ctx, ctx->upload_last_active_ns + AGX_CONTEXT_UPLOAD_IDLE_NS,
      AGX_CONTEXT_UPLOAD_IDLE_NS));
   CHECK(prev_buf->reference.count == 1);
   pipe_resource_reference(&prev_buf, NULL);

   struct pipe_resource *fresh_buf = NULL;
   unsigned off = 0;
   void *ptr = NULL;
   u_upload_alloc_ref(pctx->stream_uploader, 0, 256, 16, &off, &fresh_buf, &ptr);
   CHECK(fresh_buf != NULL && ptr != NULL);
   CHECK(fresh_buf->width0 == AGX_STREAM_UPLOAD_INITIAL_SIZE_B);
   pipe_resource_reference(&fresh_buf, NULL);

   /* Cloned uploader (used by u_threaded_context) inherits 64 KiB initial size. */
   struct pipe_context *tc_pctx =
      screen->context_create(screen, NULL, PIPE_CONTEXT_PREFER_THREADED);
   CHECK(tc_pctx != NULL);
   struct pipe_resource *tc_buf = NULL;
   u_upload_alloc_ref(tc_pctx->stream_uploader, 0, 256, 16, &off, &tc_buf,
                      &ptr);
   CHECK(tc_buf != NULL && ptr != NULL);
   CHECK(tc_buf->width0 == AGX_STREAM_UPLOAD_INITIAL_SIZE_B);
   pipe_resource_reference(&tc_buf, NULL);
   tc_pctx->destroy(tc_pctx);

   pipe_resource_reference(&rt, NULL);
   pctx->destroy(pctx);
}

struct ts_race_arg {
   struct agx_context *ctx;
   bool ok;
   struct agx_bo *seen;
};

static void *
ts_race_worker(void *arg_)
{
   struct ts_race_arg *arg = arg_;
   arg->ok = agx_ensure_timestamps(arg->ctx);
   arg->seen = __atomic_load_n(&arg->ctx->timestamps, __ATOMIC_ACQUIRE);
   return NULL;
}

static void
test_lazy_bg_eot_and_timestamps(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);

   /* 1. Fresh default context allocates neither bg_eot pool BO nor timestamps. */
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx != NULL);
   struct agx_context *ctx = agx_context(pctx);
   CHECK(ctx->bg_eot.pool.transient_bo == NULL);
   CHECK(ctx->bg_eot.pool.bos.size == 0);
   CHECK(ctx->timestamps == NULL);
   CHECK(!ctx->uses_timestamp_queries);

   /* Non-timer query leaves ctx->timestamps unallocated. */
   struct pipe_query *oq =
      pctx->create_query(pctx, PIPE_QUERY_OCCLUSION_COUNTER, 0);
   CHECK(oq != NULL);
   CHECK(ctx->timestamps == NULL);
   pctx->destroy_query(pctx, oq);

   /* First timer query lazily allocates and binds ctx->timestamps. */
   if (screen->caps.query_timestamp) {
      struct pipe_query *tq = pctx->create_query(pctx, PIPE_QUERY_TIMESTAMP, 0);
      CHECK(tq != NULL);
      CHECK(ctx->timestamps != NULL);
      CHECK(ctx->uses_timestamp_queries);
      struct agx_bo *first_ts = ctx->timestamps;

      if (screen->caps.query_time_elapsed) {
         struct pipe_query *eq =
            pctx->create_query(pctx, PIPE_QUERY_TIME_ELAPSED, 0);
         CHECK(eq != NULL);
         CHECK(ctx->timestamps == first_ts);
         pctx->destroy_query(pctx, eq);
      }
      pctx->destroy_query(pctx, tq);
   }
   pctx->destroy(pctx);

   /* 2. Concurrent agx_ensure_timestamps() across app/driver threads publishes
    * one shared BO cleanly. */
   if (screen->caps.query_timestamp || screen->caps.query_time_elapsed) {
      struct pipe_context *race_pctx = screen->context_create(screen, NULL, 0);
      CHECK(race_pctx != NULL);
      struct agx_context *race_ctx = agx_context(race_pctx);
      CHECK(race_ctx->timestamps == NULL);

      struct ts_race_arg a = {.ctx = race_ctx};
      struct ts_race_arg b = {.ctx = race_ctx};
      pthread_t t1, t2;
      CHECK(pthread_create(&t1, NULL, ts_race_worker, &a) == 0);
      CHECK(pthread_create(&t2, NULL, ts_race_worker, &b) == 0);
      CHECK(pthread_join(t1, NULL) == 0);
      CHECK(pthread_join(t2, NULL) == 0);
      CHECK(a.ok && b.ok);
      CHECK(a.seen != NULL && a.seen == b.seen && a.seen == race_ctx->timestamps);

      race_pctx->destroy(race_pctx);
   }

   /* 3. AGX_DBG_STATS still eagerly allocates ctx->timestamps at create time. */
   if (screen->caps.query_timestamp || screen->caps.query_time_elapsed) {
      const unsigned saved_debug = dev->debug;
      dev->debug |= AGX_DBG_STATS;
      struct pipe_context *stats_pctx = screen->context_create(screen, NULL, 0);
      dev->debug = saved_debug;
      CHECK(stats_pctx != NULL);
      CHECK(agx_context(stats_pctx)->timestamps != NULL);
      stats_pctx->destroy(stats_pctx);
   }
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, cache;
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   struct pipe_screen_config config = {.options = &cache,
                                       .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);

   struct agx_device *dev = agx_device(screen);
   dev->ops.submit = submit_ok;

   test_lazy_stage_uniforms(screen);
   test_progressive_upload_and_idle_trim(screen);
   test_lazy_bg_eot_and_timestamps(screen);

   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
   fprintf(stderr, "gallium context mem: ok\n");
   return 0;
}
