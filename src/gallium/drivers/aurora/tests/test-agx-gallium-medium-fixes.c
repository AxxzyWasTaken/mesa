/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Gallium drm-shim tests for M22 (Gallium half), M26, M27, and M28:
 * - M22: agx_resource_get_handle() holds screen->destroy_lock across
 *   bo->writer syncobj export so agx_destroy_context() cannot destroy/recycle
 *   the writer syncobj mid-export.
 * - M26: POLY_GS_SHAPE_DYNAMIC_INDEXED ib_extent subtracts the offset of
 *   batch->geom_index inside index_rsrc.bo rather than subtracting 0.
 * - M27: agx_draw_without_restart() releases indirect_synthesized.buffer on
 *   normal and OOM exit paths instead of leaking const_uploader slabs.
 * - M28: agx_transfer_map() checks calloc() failure on twiddled textures,
 *   clearing *out_transfer, dropping the resource ref, and freeing transfer.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#undef NDEBUG

#include <assert.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <xf86drm.h>

#include "c11/threads.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "drm-uapi/asahi_drm.h"
#include "drm-uapi/dma-buf.h"
#include "drm-uapi/drm_fourcc.h"
#include "frontend/winsys_handle.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/u_inlines.h"
#include "util/u_upload_mgr.h"
#include "util/xmlconfig.h"
#include "agx_pack.h"
#include "agx_state.h"

/* after agx_state.h, as in the other gallium tests */
#include "agx_public.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
         abort();                                                              \
      }                                                                        \
   } while (0)

/*
 * External libc/libdrm interposition (no intra-TU --wrap).
 */
static size_t fail_calloc_bytes;
static unsigned fail_calloc_hits;

__attribute__((visibility("default"))) void *
calloc(size_t nmemb, size_t size)
{
   size_t total;
   if (__builtin_mul_overflow(nmemb, size, &total)) {
      errno = ENOMEM;
      return NULL;
   }
   if (fail_calloc_bytes && total == fail_calloc_bytes) {
      fail_calloc_hits++;
      errno = ENOMEM;
      return NULL;
   }
   void *p = malloc(total ?: 1);
   if (p && total)
      memset(p, 0, total);
   return p;
}

struct wrlock_probe_ctx {
   struct agx_screen *screen;
   int32_t started;
   int32_t acquired;
};

static struct {
   bool active;
   struct agx_screen *screen;
   unsigned export_calls;
   bool saw_destroy_lock_blocked;
   bool probe_active;
   struct wrlock_probe_ctx probe;
   thrd_t probe_thr;
   int prime_backing_fd;
   unsigned gem_create_fail_after;
   bool gem_create_limit_active;
} hooks;

static int
wrlock_probe_fn(void *arg)
{
   struct wrlock_probe_ctx *p = arg;
   p_atomic_set(&p->started, 1);
   u_rwlock_wrlock(&p->screen->destroy_lock);
   p_atomic_set(&p->acquired, 1);
   u_rwlock_wrunlock(&p->screen->destroy_lock);
   return 0;
}

__attribute__((visibility("default"))) int
drmPrimeHandleToFD(int fd, uint32_t handle, uint32_t flags, int *prime_fd)
{
   if (hooks.active && hooks.prime_backing_fd >= 0) {
      int dup_fd = fcntl(hooks.prime_backing_fd, F_DUPFD_CLOEXEC, 0);
      if (dup_fd < 0)
         return -1;
      *prime_fd = dup_fd;
      return 0;
   }
   int (*next)(int, uint32_t, uint32_t, int *) =
      dlsym(RTLD_NEXT, "drmPrimeHandleToFD");
   return next(fd, handle, flags, prime_fd);
}

__attribute__((visibility("default"))) int
drmSyncobjExportSyncFile(int fd, uint32_t handle, int *sync_file_fd)
{
   if (hooks.active) {
      hooks.export_calls++;
      CHECK(handle != 0);

      /* Spawn a thread requesting wrlock(&screen->destroy_lock). Because
       * agx_resource_get_handle() must hold rdlock(&screen->destroy_lock)
       * across agx_bo_make_shared(), the writer must stay blocked until we
       * return and resource_get_handle() releases destroy_lock. */
      hooks.probe = (struct wrlock_probe_ctx){.screen = hooks.screen};
      CHECK(thrd_create(&hooks.probe_thr, wrlock_probe_fn, &hooks.probe) ==
            thrd_success);
      hooks.probe_active = true;
      while (!p_atomic_read(&hooks.probe.started))
         thrd_yield();
      os_time_sleep(5000);
      hooks.saw_destroy_lock_blocked = !p_atomic_read(&hooks.probe.acquired);
      int sfd = open("/dev/null", O_RDONLY | O_CLOEXEC);
      CHECK(sfd >= 0);
      *sync_file_fd = sfd;
      return 0;
   }

   int (*next)(int, uint32_t, int *) =
      dlsym(RTLD_NEXT, "drmSyncobjExportSyncFile");
   return next(fd, handle, sync_file_fd);
}

__attribute__((visibility("default"))) int
drmIoctl(int fd, unsigned long request, void *arg)
{
   if (hooks.active && request == DMA_BUF_IOCTL_IMPORT_SYNC_FILE)
      return 0;

   if (hooks.gem_create_limit_active && request == DRM_IOCTL_ASAHI_GEM_CREATE) {
      if (hooks.gem_create_fail_after == 0) {
         errno = ENOMEM;
         return -1;
      }
      hooks.gem_create_fail_after--;
   }

   int ret;
   do {
      ret = ioctl(fd, request, arg);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
   return ret;
}

static void
store_output(nir_builder *b, gl_varying_slot slot, nir_def *value)
{
   nir_variable *var = nir_create_variable_with_location(
      b->shader, nir_var_shader_out, slot, glsl_vec4_type());
   nir_store_var(b, var, value, 0xf);
}

static struct pipe_shader_state
finish_shader(nir_builder *b)
{
   nir_shader_gather_info(b->shader, b->impl);
   return (struct pipe_shader_state){
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b->shader,
   };
}

static void *
create_vs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "vs");
   nir_def *x = nir_u2f32(&b, nir_load_vertex_id(&b));
   store_output(&b, VARYING_SLOT_POS,
                nir_vec4(&b, x, x, nir_imm_float(&b, 0), nir_imm_float(&b, 1)));
   store_output(&b, VARYING_SLOT_VAR0, nir_replicate(&b, x, 4));
   struct pipe_shader_state state = finish_shader(&b);
   return pctx->create_vs_state(pctx, &state);
}

/* Conditional emit yields POLY_GS_SHAPE_DYNAMIC_INDEXED. */
static void *
create_dynamic_indexed_gs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY,
                                                  &agx_nir_options, "gs");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   nir_variable *in =
      nir_variable_create(b.shader, nir_var_shader_in,
                          glsl_array_type(glsl_vec4_type(), 3, 0), "in");
   in->data.location = VARYING_SLOT_VAR0;
   nir_variable *pos = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_POS, glsl_vec4_type());
   nir_variable *var = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_VAR0, glsl_vec4_type());

   nir_def *first = nir_load_array_var_imm(&b, in, 0);
   nir_push_if(&b, nir_flt_imm(&b, nir_channel(&b, first, 0), 100.0));
   for (unsigned v = 0; v < 3; ++v) {
      nir_def *value = nir_load_array_var_imm(&b, in, v);
      nir_store_var(&b, pos, value, 0xf);
      nir_store_var(&b, var, value, 0xf);
      nir_emit_vertex(&b, .stream_id = 0);
   }
   nir_end_primitive(&b, .stream_id = 0);
   nir_pop_if(&b, NULL);
   struct pipe_shader_state state = finish_shader(&b);
   return pctx->create_gs_state(pctx, &state);
}

static void *
create_fs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "fs");
   nir_variable *in = nir_create_variable_with_location(
      b.shader, nir_var_shader_in, VARYING_SLOT_VAR0, glsl_vec4_type());
   nir_variable *out = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, FRAG_RESULT_DATA0, glsl_vec4_type());
   nir_store_var(&b, out, nir_load_var(&b, in), 0xf);
   struct pipe_shader_state state = finish_shader(&b);
   return pctx->create_fs_state(pctx, &state);
}

/* -------------------------------------------------------------------------
 * M22 (Gallium half): agx_resource_get_handle() holds screen->destroy_lock
 * ------------------------------------------------------------------------- */
static void
test_m22_get_handle_destroy_lock(struct pipe_screen *pscreen)
{
   struct agx_screen *screen = agx_screen(pscreen);
   FILE *backing = tmpfile();
   CHECK(backing != NULL);
   CHECK(ftruncate(fileno(backing), AIL_PAGESIZE) == 0);

   hooks.screen = screen;
   hooks.prime_backing_fd = fileno(backing);
   hooks.active = true;

   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_SHARED | PIPE_BIND_RENDER_TARGET,
   };

   /* Test both WINSYS_HANDLE_TYPE_KMS and WINSYS_HANDLE_TYPE_FD. */
   const unsigned types[2] = {WINSYS_HANDLE_TYPE_KMS, WINSYS_HANDLE_TYPE_FD};
   for (unsigned i = 0; i < 2; ++i) {
      struct pipe_resource *prsrc = pscreen->resource_create(pscreen, &templ);
      CHECK(prsrc != NULL);
      struct agx_resource *rsrc = agx_resource(prsrc);
      CHECK((rsrc->bo->flags & AGX_BO_SHAREABLE) &&
            !agx_bo_is_shared(rsrc->bo));

      /* Simulate another context having written this BO. */
      p_atomic_set(&rsrc->bo->writer, agx_bo_writer(17, 123));

      hooks.export_calls = 0;
      hooks.saw_destroy_lock_blocked = false;
      hooks.probe_active = false;
      struct winsys_handle wh = {.type = types[i]};
      CHECK(pscreen->resource_get_handle(pscreen, NULL, prsrc, &wh, 0));
      CHECK(hooks.export_calls == 1);
      CHECK(hooks.saw_destroy_lock_blocked);
      CHECK(hooks.probe_active);
      thrd_join(hooks.probe_thr, NULL);
      hooks.probe_active = false;
      CHECK(p_atomic_read(&hooks.probe.acquired) == 1);
      CHECK(agx_bo_is_shared(rsrc->bo) && rsrc->bo->prime_fd >= 0);

      /* Verify destroy_lock was released cleanly after get_handle returned. */
      u_rwlock_wrlock(&screen->destroy_lock);
      u_rwlock_wrunlock(&screen->destroy_lock);

      if (types[i] == WINSYS_HANDLE_TYPE_FD)
         close((int)wh.handle);
      p_atomic_set(&rsrc->bo->writer, 0);
      pipe_resource_reference(&prsrc, NULL);
   }

   hooks.active = false;
   hooks.prime_backing_fd = -1;
   fclose(backing);
}

/* -------------------------------------------------------------------------
 * M26: POLY_GS_SHAPE_DYNAMIC_INDEXED ib_extent subtracts BO offset
 * ------------------------------------------------------------------------- */
struct index_list_info {
   bool found;
   uint64_t ib_addr;
   uint32_t ib_size_B;
};

static void
find_index_list_in_agx2_vdm(const uint8_t *begin, const uint8_t *end,
                            uint64_t want_ib, struct index_list_info *out)
{
   memset(out, 0, sizeof(*out));
   const uint8_t *p = begin;
   while (p < end) {
      enum agx_vdm_block_type type = p[3] >> 5;
      switch (type) {
      case AGX_VDM_BLOCK_TYPE_BARRIER:
         p += AGX_VDM_BARRIER_LENGTH;
         break;
      case AGX_VDM_BLOCK_TYPE_PPP_STATE_UPDATE:
         p += AGX_PPP_STATE_LENGTH;
         break;
      case AGX_VDM_BLOCK_TYPE_VDM_STATE_UPDATE: {
         agx_unpack(NULL, p, VDM_STATE, hdr);
         size_t len = AGX_VDM_STATE_LENGTH;
         if (hdr.restart_index_present)
            len += AGX_VDM_STATE_RESTART_INDEX_LENGTH;
         if (hdr.vertex_shader_word_0_present)
            len += AGX_VDM_STATE_VERTEX_SHADER_WORD_0_LENGTH;
         if (hdr.vertex_shader_word_1_present)
            len += AGX_VDM_STATE_VERTEX_SHADER_WORD_1_LENGTH;
         if (hdr.vertex_outputs_present)
            len += AGX_VDM_STATE_VERTEX_OUTPUTS_LENGTH;
         if (hdr.tessellation_present)
            len += AGX_VDM_STATE_TESSELLATION_LENGTH;
         if (hdr.vertex_unknown_present)
            len += AGX_VDM_STATE_VERTEX_UNKNOWN_LENGTH;
         if (hdr.tessellation_scale_present)
            len += AGX_VDM_STATE_TESSELLATION_SCALE_LENGTH;
         p += hdr.tessellation_scale_present ? len : ALIGN_POT(len, 8);
         break;
      }
      case AGX_VDM_BLOCK_TYPE_INDEX_LIST: {
         agx_unpack(NULL, p, INDEX_LIST, hdr);
         size_t off = AGX_INDEX_LIST_LENGTH;
         uint64_t ib = 0;
         uint32_t sz_B = 0;
         if (hdr.index_buffer_present) {
            agx_unpack(NULL, p + off, INDEX_LIST_BUFFER_LO, lo);
            ib = ((uint64_t)hdr.index_buffer_hi << 32) | lo.buffer_lo;
            off += AGX_INDEX_LIST_BUFFER_LO_LENGTH;
         }
         if (hdr.index_count_present)
            off += AGX_INDEX_LIST_COUNT_LENGTH;
         if (hdr.instance_count_present)
            off += AGX_INDEX_LIST_INSTANCES_LENGTH;
         if (hdr.start_present)
            off += AGX_INDEX_LIST_START_LENGTH;
         if (hdr.indirect_buffer_present)
            off += AGX_INDEX_LIST_INDIRECT_BUFFER_LENGTH;
         if (hdr.index_buffer_size_present) {
            agx_unpack(NULL, p + off, INDEX_LIST_BUFFER_SIZE, sz);
            sz_B = sz.size;
            off += AGX_INDEX_LIST_BUFFER_SIZE_LENGTH;
         }
         if (hdr.index_buffer_present && hdr.index_buffer_size_present &&
             ib == want_ib) {
            out->found = true;
            out->ib_addr = ib;
            out->ib_size_B = sz_B;
            return;
         }
         p += off;
         break;
      }
      default:
         fprintf(stderr, "unexpected VDM block type %u\n", type);
         abort();
      }
   }
}

static void
setup_gs_pipeline(struct pipe_context *pctx, struct pipe_resource *rt,
                  void **cso_out, void **shaders_out)
{
   const struct pipe_rasterizer_state rast = {
      .depth_clip_near = true,
      .depth_clip_far = true,
      .point_size = 1,
      .line_width = 1,
   };
   const struct pipe_blend_state blend = {.max_rt = 0, .rt[0].colormask = 0xf};
   const struct pipe_depth_stencil_alpha_state depth = {0};
   const struct pipe_viewport_state vp = {
      .scale = {32, 32, 0.5},
      .translate = {32, 32, 0.5},
   };
   const struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = rt, .format = rt->format},
   };

   cso_out[0] = pctx->create_rasterizer_state(pctx, &rast);
   cso_out[1] = pctx->create_blend_state(pctx, &blend);
   cso_out[2] = pctx->create_depth_stencil_alpha_state(pctx, &depth);
   cso_out[3] = pctx->create_vertex_elements_state(pctx, 0, NULL);
   shaders_out[0] = create_vs(pctx);
   shaders_out[1] = create_dynamic_indexed_gs(pctx);
   shaders_out[2] = create_fs(pctx);
   CHECK(cso_out[0] && cso_out[1] && cso_out[2] && cso_out[3]);
   CHECK(shaders_out[0] && shaders_out[1] && shaders_out[2]);

   pctx->bind_rasterizer_state(pctx, cso_out[0]);
   pctx->bind_blend_state(pctx, cso_out[1]);
   pctx->bind_depth_stencil_alpha_state(pctx, cso_out[2]);
   pctx->bind_vertex_elements_state(pctx, cso_out[3]);
   pctx->set_framebuffer_state(pctx, &fb);
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_sample_mask(pctx, ~0u);
   pctx->bind_vs_state(pctx, shaders_out[0]);
   pctx->bind_gs_state(pctx, shaders_out[1]);
   pctx->bind_fs_state(pctx, shaders_out[2]);

   util_queue_finish(&agx_screen(pctx->screen)->shader_compiler_queue);
}

static void
teardown_gs_pipeline(struct pipe_context *pctx, void **cso, void **shaders)
{
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_gs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_vs_state(pctx, shaders[0]);
   pctx->delete_gs_state(pctx, shaders[1]);
   pctx->delete_fs_state(pctx, shaders[2]);
   pctx->delete_rasterizer_state(pctx, cso[0]);
   pctx->delete_blend_state(pctx, cso[1]);
   pctx->delete_depth_stencil_alpha_state(pctx, cso[2]);
   pctx->delete_vertex_elements_state(pctx, cso[3]);
}

static void
test_m26_dynamic_indexed_gs_ib_extent(struct pipe_screen *pscreen,
                                      struct pipe_resource *rt)
{
   struct pipe_context *pctx = pscreen->context_create(pscreen, NULL, 0);
   CHECK(pctx != NULL);
   struct agx_context *ctx = agx_context(pctx);

   void *cso[4], *shaders[3];
   setup_gs_pipeline(pctx, rt, cso, shaders);

   /* Pre-advance batch->pool so geom_index sits at a strictly positive offset
    * inside geom_index_bo. */
   struct agx_batch *batch = agx_get_batch(ctx);
   CHECK(batch != NULL);
   (void)agx_pool_alloc_aligned(&batch->pool, 4096, 64);

   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias draw = {.count = 6};
   pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);

   batch = ctx->batch;
   CHECK(batch != NULL && ctx->gs != NULL);
   CHECK(ctx->gs->gs.shape == POLY_GS_SHAPE_DYNAMIC_INDEXED);
   CHECK(batch->geom_index_bo != NULL && batch->geom_index_bo->va != NULL);

   const uint64_t bo_base = batch->geom_index_bo->va->addr;
   const size_t bo_size = batch->geom_index_bo->size;
   const uint64_t offset = batch->geom_index - bo_base;
   CHECK(offset >= 4096 && offset < bo_size);

   struct index_list_info il;
   find_index_list_in_agx2_vdm(batch->vdm.bo->_map, batch->vdm.current,
                               batch->geom_index, &il);
   CHECK(il.found);
   const uint64_t expected_extent = ALIGN_POT(bo_size - offset, 4);
   CHECK(il.ib_size_B == expected_extent);
   CHECK(il.ib_size_B < bo_size);
   CHECK(il.ib_addr + il.ib_size_B <= bo_base + bo_size);

   pctx->flush(pctx, NULL, 0);
   teardown_gs_pipeline(pctx, cso, shaders);
   pctx->destroy(pctx);
}

/* -------------------------------------------------------------------------
 * M27: agx_draw_without_restart() releases indirect_synthesized.buffer
 * ------------------------------------------------------------------------- */
static void
test_m27_draw_without_restart_no_leak(struct pipe_screen *pscreen,
                                      struct pipe_resource *rt)
{
   struct pipe_context *pctx = pscreen->context_create(pscreen, NULL, 0);
   CHECK(pctx != NULL);

   void *cso[4], *shaders[3];
   setup_gs_pipeline(pctx, rt, cso, shaders);

   const uint32_t index_data[6] = {0, 1, 2, ~0u, 3, 4};
   struct pipe_resource *indices = pipe_buffer_create(
      pscreen, PIPE_BIND_INDEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(index_data));
   CHECK(indices != NULL);
   memcpy(agx_bo_map(agx_resource(indices)->bo), index_data, sizeof(index_data));

   /* Prime const_uploader with a slab and capture its pipe_resource pointer. */
   struct pipe_resource *slab = NULL;
   unsigned off = 0;
   uint32_t dummy = 0;
   u_upload_data_ref(pctx->const_uploader, 0, sizeof(dummy), 4, &dummy, &off,
                     &slab);
   CHECK(slab != NULL);
   const int base_refs = slab->reference.count;
   /* const_uploader holds a ref on upload->buffer and on its active persistent
    * transfer, plus our probe ref. */
   CHECK(base_refs >= 2);

   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLE_STRIP,
      .index_size = 4,
      .index.resource = indices,
      .primitive_restart = true,
      .restart_index = ~0u,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias direct = {.count = 6};

   /* 1. Normal path: 16 direct indexed draws with primitive restart + GS. */
   for (unsigned i = 0; i < 16; ++i)
      pctx->draw_vbo(pctx, &info, 0, NULL, &direct, 1);

   pctx->flush(pctx, NULL, 0);
   CHECK(slab->reference.count == base_refs);

   /* 2. OOM path in agx_draw_without_restart(): fail subsequent GEM_CREATE so
    * agx_batch_alloc_failed(batch) triggers after u_upload_data_ref() succeeds. */
   agx_bo_cache_evict_all(agx_device(pscreen));
   hooks.gem_create_fail_after = 0;
   hooks.gem_create_limit_active = true;
   pctx->draw_vbo(pctx, &info, 0, NULL, &direct, 1);
   hooks.gem_create_limit_active = false;

   pctx->flush(pctx, NULL, 0);
   CHECK(slab->reference.count == base_refs);

   pipe_resource_reference(&slab, NULL);
   pipe_resource_reference(&indices, NULL);
   teardown_gs_pipeline(pctx, cso, shaders);
   pctx->destroy(pctx);
}

/* -------------------------------------------------------------------------
 * M28: agx_transfer_map() handles calloc() failure on twiddled textures
 * ------------------------------------------------------------------------- */
static void
test_m28_transfer_map_twiddled_calloc_fail(struct pipe_screen *pscreen)
{
   struct pipe_context *pctx = pscreen->context_create(pscreen, NULL, 0);
   CHECK(pctx != NULL);

   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_SAMPLER_VIEW,
   };
   const uint64_t mod = DRM_FORMAT_MOD_APPLE_GPU_TILED;
   struct pipe_resource *prsrc =
      pscreen->resource_create_with_modifiers(pscreen, &templ, &mod, 1);
   CHECK(prsrc != NULL);
   struct agx_resource *rsrc = agx_resource(prsrc);
   CHECK(ail_is_level_twiddled_uncompressed(&rsrc->layout, 0));

   /* Mark level 0 valid so PIPE_MAP_READ enters the ail_detile() loop if the
    * NULL check were missing. */
   agx_resource_set_valid(rsrc, 0);

   struct pipe_box box;
   u_box_2d(0, 0, 64, 64, &box);

   const int refs_before = prsrc->reference.count;
   const size_t staging_bytes = 64u * 64u * 4u;

   const unsigned usages[] = {
      PIPE_MAP_READ,
      PIPE_MAP_WRITE,
      PIPE_MAP_WRITE | TC_TRANSFER_MAP_THREADED_UNSYNC,
      PIPE_MAP_WRITE | PIPE_MAP_THREAD_SAFE,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(usages); ++i) {
      struct pipe_transfer *xfer = (struct pipe_transfer *)(uintptr_t)0xdead;
      fail_calloc_hits = 0;
      fail_calloc_bytes = staging_bytes;
      void *ptr = pctx->texture_map(pctx, prsrc, 0, usages[i], &box, &xfer);
      fail_calloc_bytes = 0;

      CHECK(fail_calloc_hits == 1);
      CHECK(ptr == NULL);
      CHECK(xfer == NULL);
      CHECK(prsrc->reference.count == refs_before);
   }

   /* Normal map/unmap still works once calloc succeeds again. */
   struct pipe_transfer *xfer = NULL;
   uint32_t *w = pctx->texture_map(pctx, prsrc, 0, PIPE_MAP_WRITE, &box, &xfer);
   CHECK(w != NULL && xfer != NULL);
   w[0] = 0x11223344u;
   pctx->texture_unmap(pctx, xfer);

   xfer = NULL;
   uint32_t *r = pctx->texture_map(pctx, prsrc, 0, PIPE_MAP_READ, &box, &xfer);
   CHECK(r != NULL && xfer != NULL && r[0] == 0x11223344u);
   pctx->texture_unmap(pctx, xfer);
   CHECK(prsrc->reference.count == refs_before);

   pipe_resource_reference(&prsrc, NULL);
   pctx->destroy(pctx);
}

int
main(void)
{
   setvbuf(stdout, NULL, _IOLBF, 0);
   glsl_type_singleton_init_or_ref();

   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, options;
   driParseOptionInfo(&info, descriptions, ARRAY_SIZE(descriptions));
   const struct pipe_screen_config config = {
      .options = &options,
      .options_info = &info,
   };
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen != NULL);

   const struct pipe_resource rt_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *rt = screen->resource_create(screen, &rt_templ);
   CHECK(rt != NULL);

   test_m22_get_handle_destroy_lock(screen);
   test_m26_dynamic_indexed_gs_ib_extent(screen, rt);
   test_m27_draw_without_restart_no_leak(screen, rt);
   test_m28_transfer_map_twiddled_calloc_fail(screen);

   pipe_resource_reference(&rt, NULL);
   screen->destroy(screen);
   glsl_type_singleton_decref();

   printf("asahi-gallium-medium-fixes: ok\n");
   return 0;
}
