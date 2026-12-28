/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Verify OpenCL/compute throughput fixes across AGX2, native AGX3, M5, and G18G:
 *  - consecutive compute dispatches bracketed by rusticl-style memory_barrier()
 *    and set_global_binding() stay in one compute batch (upgrading the trailing
 *    weak CDM barrier in place on native AGX3 without emitting adjacent barriers)
 *  - unbinding global buffers shrinks global_buffers.size back to 0
 *  - switching to graphics or graphics/indirect barriers flushes kept compute
 *    batches
 *  - compute shader containers are cached on cs->agx3_compute_bo on AGX3/M5/G18G
 *  - M5 and native AGX3 compile and launch compute constant programs (preambles)
 *  - PIPE_BIND_GLOBAL buffers allocate AGX_BO_WRITEBACK, max_grid_size[0] is
 *    UINT32_MAX / 1024, and resource_from_user_memory gates alignment cleanly
 *  - M5 launches GPU buffer copy/fill precomp kernels instead of CPU fallbacks
 *  - >11k back-to-back buffer copies/clears roll over CDM batches cleanly
 *    without overflowing or rejecting batches
 *  - GL_TIME_ELAPSED / GL_TIMESTAMP queries split compute batches across
 *    memory_barrier() instead of collapsing adjacent passes onto one batch
 */
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/genxml/agx3_cmdstream.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/hash_table.h"
#include "util/box.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);            \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

/* OpenCL-style kernel after rusticl_lower_inputs: reads base pointer + scalar
 * constant from UBO 0 (kernel inputs) and writes sin(gid) + c to global memory.
 */
static nir_shader *
build_opencl_global_cs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "opencl_global_cs");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ubos = 1;

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *base_ptr =
      nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                   .align_mul = 8, .range = 16);
   nir_def *bias =
      nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 8),
                   .align_mul = 4, .range = 16);
   nir_def *val = nir_fadd(&b, nir_fsin(&b, nir_u2f32(&b, gid)), bias);
   nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_ishl_imm(&b, gid, 2)));
   nir_store_global(&b, val, addr, .align_mul = 4);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static struct agx_compiled_shader *
single_variant(void *cso)
{
   struct agx_uncompiled_shader *so = cso;
   CHECK(so->variants && _mesa_hash_table_num_entries(so->variants) == 1);
   struct hash_entry *entry = _mesa_hash_table_next_entry(so->variants, NULL);
   CHECK(entry);
   struct agx_compiled_shader *cs = entry->data;
   CHECK(cs && !cs->failed);
   return cs;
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
   struct pipe_screen_config config = {.options = &cache, .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);

   struct agx_device *dev = agx_device(screen);

   /* 1. Compute caps and userptr contract. */
   CHECK(screen->compute_caps.max_grid_size[0] == UINT32_MAX / 1024);
   CHECK(screen->compute_caps.max_grid_size[1] == 65535);
   CHECK(screen->compute_caps.max_grid_size[2] == 65535);
   CHECK(screen->resource_from_user_memory != NULL);
   CHECK(screen->caps.resource_from_user_memory_compute_only ==
         agx_has_userptr(dev));

   struct pipe_resource global_templ = {
      .target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = 65536,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_GLOBAL,
   };

   /* Unaligned host pointers and sizes must fail cleanly so rusticl falls back. */
   uint8_t stack_buf[64] = {0};
   struct pipe_resource unaligned_templ = global_templ;
   unaligned_templ.width0 = 64;
   CHECK(screen->resource_from_user_memory(screen, &unaligned_templ,
                                           stack_buf) == NULL);

   /* 2. PIPE_BIND_GLOBAL allocates write-back cached memory and syncs on unmap
    * and explicit flush. */
   struct pipe_resource *buf_a = screen->resource_create(screen, &global_templ);
   struct pipe_resource *buf_b = screen->resource_create(screen, &global_templ);
   CHECK(buf_a && buf_b);
   CHECK((agx_resource(buf_a)->bo->flags & AGX_BO_WRITEBACK) != 0);
   CHECK((agx_resource(buf_b)->bo->flags & AGX_BO_WRITEBACK) != 0);

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   struct pipe_box box;
   u_box_1d(0, 256, &box);
   struct pipe_transfer *xfer = NULL;
   uint32_t *map = pctx->buffer_map(pctx, buf_a, 0, PIPE_MAP_WRITE, &box, &xfer);
   CHECK(map && xfer);
   map[0] = 0x12345678u;
   pctx->buffer_unmap(pctx, xfer);

   xfer = NULL;
   map = pctx->buffer_map(pctx, buf_a, 0,
                          PIPE_MAP_WRITE | PIPE_MAP_FLUSH_EXPLICIT, &box, &xfer);
   CHECK(map && xfer);
   map[1] = 0xdeadbeefu;
   struct pipe_box flush_box;
   u_box_1d(0, 64, &flush_box);
   pctx->transfer_flush_region(pctx, xfer, &flush_box);
   pctx->buffer_unmap(pctx, xfer);

   /* 3. Compile OpenCL-style compute shader and verify constant program +
    * consecutive batching across rusticl-style barriers. */
   struct pipe_compute_state cs_templ = {
      .ir_type = PIPE_SHADER_IR_NIR,
      .prog = build_opencl_global_cs(),
   };
   void *cso = pctx->create_compute_state(pctx, &cs_templ);
   CHECK(cso);
   pctx->bind_compute_state(pctx, cso);

   struct {
      uint64_t ptr;
      float bias;
      uint32_t pad;
   } kernel_args = {
      .ptr = 0,
      .bias = 1.0f,
   };
   struct pipe_constant_buffer cb = {
      .user_buffer = &kernel_args,
      .buffer_size = sizeof(kernel_args),
   };

   const struct pipe_grid_info grid = {
      .block = {32, 1, 1},
      .grid = {4, 1, 1},
   };
   const unsigned cl_barrier =
      PIPE_BARRIER_MAPPED_BUFFER | PIPE_BARRIER_SHADER_BUFFER |
      PIPE_BARRIER_UPDATE_BUFFER;

   struct agx_batch *batch0 = NULL;
   struct agx_bo *cached_container_bo = NULL;
   struct agx_compiled_shader *cs = NULL;

   for (unsigned iter = 0; iter < 4; ++iter) {
      kernel_args.ptr = 0;
      uint32_t *handle = (uint32_t *)&kernel_args.ptr;
      struct pipe_resource *res = buf_a;
      pctx->set_global_binding(pctx, 0, 1, &res, &handle);
      CHECK(ctx->global_buffers.size == sizeof(struct pipe_resource *));
      CHECK(kernel_args.ptr == agx_map_gpu(agx_resource(buf_a)));

      pctx->set_constant_buffer(pctx, MESA_SHADER_COMPUTE, 0, &cb);
      pctx->memory_barrier(pctx, cl_barrier);

      if (iter > 0) {
         CHECK(ctx->batch == batch0 && agx_batch_is_active(batch0));
         CHECK(batch0->cdm_kept_barrier);
      }

      pctx->launch_grid(pctx, &grid);

      if (iter == 0) {
         cs = single_variant(cso);
         batch0 = ctx->batch;
         CHECK(batch0 && agx_batch_is_active(batch0) &&
               agx_batch_is_compute(batch0));
         CHECK(!batch0->native_rejected);

         const bool expect_cprog =
            agx_chip_g17_m5(dev->chip) ||
            (agx_chip_native_agx3(dev->chip) &&
             agx_dev_native_compute_preamble(dev));
         if (expect_cprog)
            CHECK(cs->b.info.has_preamble);

         if (agx_chip_agx3_path(dev->chip)) {
            cached_container_bo = cs->agx3_compute_bo;
            CHECK(cached_container_bo != NULL);
            CHECK(cs->agx3_compute_va != 0);
         }
      } else {
         CHECK(ctx->batch == batch0 && agx_batch_is_active(batch0));
         CHECK(!batch0->native_rejected);
         if (agx_chip_agx3_path(dev->chip))
            CHECK(cs->agx3_compute_bo == cached_container_bo);
      }

      /* On native AGX3, verify in-place barrier upgrade to full memory-scoped
       * visibility flush with zero extra bytes. */
      if (agx_chip_native_agx3(dev->chip)) {
         uint8_t *end_before = batch0->cdm.current;
         CHECK(batch0->cdm_barrier_end == end_before);
         CHECK(batch0->cdm_strong_barrier_end == NULL);
         struct agx3_cdm_barrier_info bar;
         CHECK(agx3_cdm_barrier_unpack(dev->chip,
                                       end_before - AGX3_CDM_BARRIER_SIZE,
                                       AGX3_CDM_BARRIER_SIZE, &bar));
         CHECK(bar.flags == (agx_chip_native_g15(dev->chip) ? 0x5 : 0));

         pctx->memory_barrier(pctx, cl_barrier);
         CHECK(ctx->batch == batch0 && agx_batch_is_active(batch0));
         CHECK(batch0->cdm.current == end_before);
         CHECK(batch0->cdm_strong_barrier_end == end_before);
         CHECK(agx3_cdm_barrier_unpack(dev->chip,
                                       end_before - AGX3_CDM_BARRIER_SIZE,
                                       AGX3_CDM_BARRIER_SIZE, &bar));
         CHECK(bar.flags == 0x5);
         CHECK(bar.wide_visibility ==
               agx_chip_cdm_memory_scope_wide_vis(dev->chip));
         CHECK(bar.flush_memory ==
               (agx_chip_has_record(dev->chip,
                                    AGX_RECORD_CDM_BARRIER_FLUSH_MEMORY) &&
                agx3_cdm_barrier_flush_memory_flags(dev->chip, 0x5)));
      } else {
         pctx->memory_barrier(pctx, cl_barrier);
         CHECK(ctx->batch == batch0 && agx_batch_is_active(batch0));
      }

      /* Unbinding global buffers must shrink global_buffers.size back to 0. */
      pctx->set_global_binding(pctx, 0, 1, NULL, NULL);
      CHECK(ctx->global_buffers.size == 0);
   }

   if (agx_chip_hal300_path(dev->chip)) {
      CHECK(util_dynarray_num_elements(&batch0->cdm_dispatch,
                                       struct agx_cdm_dispatch) == 4);
   }

   /* 4. Switching to a graphics batch must flush a kept compute batch. */
   const uint64_t batch0_seq = batch0->seqnum;
   struct agx_batch *gfx = agx_get_batch(ctx);
   CHECK(gfx && !agx_batch_is_compute(gfx));
   CHECK(!agx_batch_is_active(batch0) ||
         (batch0 == gfx && batch0->seqnum != batch0_seq));

   /* 5. Graphics / indirect barriers must still flush an active compute batch. */
   kernel_args.ptr = 0;
   uint32_t *handle = (uint32_t *)&kernel_args.ptr;
   struct pipe_resource *res = buf_a;
   pctx->set_global_binding(pctx, 0, 1, &res, &handle);
   pctx->set_constant_buffer(pctx, MESA_SHADER_COMPUTE, 0, &cb);
   pctx->launch_grid(pctx, &grid);
   struct agx_batch *batch1 = ctx->batch;
   CHECK(batch1 && agx_batch_is_active(batch1) && agx_batch_is_compute(batch1));
   pctx->memory_barrier(pctx, PIPE_BARRIER_INDIRECT_BUFFER);
   CHECK(!agx_batch_is_active(batch1));
   pctx->set_global_binding(pctx, 0, 1, NULL, NULL);
   CHECK(ctx->global_buffers.size == 0);

   /* 6. M5 GPU buffer copy and clear_buffer must dispatch precompiled compute
    * kernels rather than falling back to CPU stalls. */
   if (agx_chip_g17_m5(dev->chip)) {
      CHECK(agx_precomp_launchable(ctx, LIBAGX_COPY_UINT4));
      CHECK(agx_precomp_launchable(ctx, LIBAGX_COPY_UCHAR));
      CHECK(agx_precomp_launchable(ctx, LIBAGX_FILL_UINT4));
      CHECK(agx_precomp_launchable(ctx, LIBAGX_FILL));

      agx_flush_all(ctx, "before m5 buffer ops");
      struct pipe_box copy_box;
      u_box_1d(0, 4096, &copy_box);
      pctx->resource_copy_region(pctx, buf_b, 0, 0, 0, 0, buf_a, 0, &copy_box);
      CHECK(ctx->batch && agx_batch_is_active(ctx->batch) &&
            agx_batch_is_compute(ctx->batch));
      CHECK(!ctx->batch->native_rejected);
      const unsigned after_copy = util_dynarray_num_elements(
         &ctx->batch->cdm_dispatch, struct agx_cdm_dispatch);
      CHECK(after_copy >= 1);

      uint32_t clear_val = 0x5a5a5a5au;
      pctx->clear_buffer(pctx, buf_b, 0, 4096, &clear_val, sizeof(clear_val));
      CHECK(ctx->batch && agx_batch_is_active(ctx->batch) &&
            !ctx->batch->native_rejected);
      CHECK(util_dynarray_num_elements(&ctx->batch->cdm_dispatch,
                                       struct agx_cdm_dispatch) > after_copy);
   }

   /* 7. Many consecutive buffer copies or clears (as in a 128x128x128
    * clEnqueueCopyBufferRect) must flush and roll over to a fresh CDM batch
    * instead of overflowing the 512 KiB CDM encoder and rejecting the batch. */
   {
      agx_flush_all(ctx, "before cdm copy rollover");
      struct pipe_box unaligned_box;
      /* dst_offset = 1, src_offset = 1, size = 33 exercises all 3 launches
       * (head uchar + bulk uint4 + tail uchar) per copy -> 18,000 launches. */
      u_box_1d(1, 33, &unaligned_box);
      uint64_t last_seq = UINT64_MAX;
      unsigned copy_flushes = 0;

      for (unsigned i = 0; i < 6000; ++i) {
         pctx->resource_copy_region(pctx, buf_b, 0, 1, 0, 0, buf_a, 0,
                                    &unaligned_box);
         CHECK(ctx->batch && agx_batch_is_active(ctx->batch) &&
               agx_batch_is_compute(ctx->batch));
         CHECK(!ctx->batch->native_rejected);
         if (last_seq != UINT64_MAX && ctx->batch->seqnum != last_seq)
            copy_flushes++;
         last_seq = ctx->batch->seqnum;
      }
      CHECK(copy_flushes >= 1);

      /* A full compute dispatch immediately following the copy burst must also
       * have sufficient CDM headroom without rejecting the batch. */
      kernel_args.ptr = 0;
      uint32_t *h = (uint32_t *)&kernel_args.ptr;
      struct pipe_resource *r = buf_a;
      pctx->set_global_binding(pctx, 0, 1, &r, &h);
      pctx->set_constant_buffer(pctx, MESA_SHADER_COMPUTE, 0, &cb);
      pctx->launch_grid(pctx, &grid);
      CHECK(!ctx->batch || !ctx->batch->native_rejected);
      pctx->set_global_binding(pctx, 0, 1, NULL, NULL);

      agx_flush_all(ctx, "before cdm clear rollover");
      uint32_t clear_val = 0x13579bdfu;
      last_seq = UINT64_MAX;
      unsigned clear_flushes = 0;

      for (unsigned i = 0; i < 16384; ++i) {
         if (i & 1) {
            pctx->clear_buffer(pctx, buf_b, 4, 12, &clear_val,
                               sizeof(clear_val));
         } else {
            pctx->clear_buffer(pctx, buf_b, 0, 64, &clear_val,
                               sizeof(clear_val));
         }
         CHECK(ctx->batch && agx_batch_is_active(ctx->batch) &&
               agx_batch_is_compute(ctx->batch));
         CHECK(!ctx->batch->native_rejected);
         if (last_seq != UINT64_MAX && ctx->batch->seqnum != last_seq)
            clear_flushes++;
         last_seq = ctx->batch->seqnum;
      }
      CHECK(clear_flushes >= 1);
   }

   /* 8. GL timer queries around compute passes must not collapse adjacent
    * dispatches across memory_barrier() onto the same compute batch. */
   if (!agx_chip_hal300_path(dev->chip))
      CHECK(screen->caps.query_time_elapsed && screen->caps.query_timestamp);
   if (screen->caps.query_time_elapsed && screen->caps.query_timestamp) {
      struct pipe_query *q1 =
         pctx->create_query(pctx, PIPE_QUERY_TIME_ELAPSED, 0);
      struct pipe_query *q2 =
         pctx->create_query(pctx, PIPE_QUERY_TIME_ELAPSED, 0);
      struct pipe_query *t1 =
         pctx->create_query(pctx, PIPE_QUERY_TIMESTAMP, 0);
      struct pipe_query *t2 =
         pctx->create_query(pctx, PIPE_QUERY_TIMESTAMP, 0);
      CHECK(q1 && q2 && t1 && t2);

      kernel_args.ptr = 0;
      uint32_t *h = (uint32_t *)&kernel_args.ptr;
      struct pipe_resource *r = buf_a;
      pctx->set_global_binding(pctx, 0, 1, &r, &h);
      pctx->set_constant_buffer(pctx, MESA_SHADER_COMPUTE, 0, &cb);

      /* 8a. TIME_ELAPSED q1 around dispatch A -> barrier -> q2 around B. */
      agx_flush_all(ctx, "before timer query 8a");
      CHECK(pctx->begin_query(pctx, q1));
      pctx->launch_grid(pctx, &grid);
      struct agx_batch *ba = ctx->batch;
      CHECK(ba && agx_batch_is_active(ba) && ba->timestamps.size > 0);
      const uint64_t seq_a = ba->seqnum;
      CHECK(pctx->end_query(pctx, q1));

      pctx->memory_barrier(pctx, PIPE_BARRIER_SHADER_BUFFER);
      CHECK(!agx_batch_is_active(ba) || ba->seqnum != seq_a);

      CHECK(pctx->begin_query(pctx, q2));
      pctx->launch_grid(pctx, &grid);
      CHECK(ctx->batch && agx_batch_is_active(ctx->batch));
      CHECK(ctx->batch->seqnum != seq_a);
      CHECK(pctx->end_query(pctx, q2));

      /* 8b. Unqueried dispatch A -> kept barrier -> TIME_ELAPSED q2 around B. */
      agx_flush_all(ctx, "before timer query 8b");
      pctx->launch_grid(pctx, &grid);
      ba = ctx->batch;
      CHECK(ba && agx_batch_is_active(ba) && ba->timestamps.size == 0);
      const uint64_t seq_b0 = ba->seqnum;
      pctx->memory_barrier(pctx, PIPE_BARRIER_SHADER_BUFFER);
      CHECK(ctx->batch == ba && agx_batch_is_active(ba) &&
            ba->cdm_kept_barrier);

      CHECK(pctx->begin_query(pctx, q2));
      CHECK(!agx_batch_is_active(ba) || ba->seqnum != seq_b0);
      pctx->launch_grid(pctx, &grid);
      CHECK(ctx->batch && ctx->batch->seqnum != seq_b0);
      CHECK(pctx->end_query(pctx, q2));

      /* 8c. dispatch A -> TIMESTAMP t1 -> barrier -> dispatch B -> t2. */
      agx_flush_all(ctx, "before timer query 8c");
      pctx->launch_grid(pctx, &grid);
      ba = ctx->batch;
      CHECK(ba && agx_batch_is_active(ba));
      const uint64_t seq_c0 = ba->seqnum;
      CHECK(pctx->end_query(pctx, t1));
      CHECK(ba->timestamps.size > 0);

      pctx->memory_barrier(pctx, PIPE_BARRIER_SHADER_BUFFER);
      CHECK(!agx_batch_is_active(ba) || ba->seqnum != seq_c0);

      pctx->launch_grid(pctx, &grid);
      CHECK(ctx->batch && ctx->batch->seqnum != seq_c0);
      CHECK(pctx->end_query(pctx, t2));

      /* 8d. dispatch A -> kept barrier -> TIMESTAMP t1 -> dispatch B -> t2. */
      agx_flush_all(ctx, "before timer query 8d");
      pctx->launch_grid(pctx, &grid);
      ba = ctx->batch;
      CHECK(ba && agx_batch_is_active(ba) && ba->timestamps.size == 0);
      const uint64_t seq_d0 = ba->seqnum;
      pctx->memory_barrier(pctx, PIPE_BARRIER_SHADER_BUFFER);
      CHECK(ctx->batch == ba && agx_batch_is_active(ba) &&
            ba->cdm_kept_barrier);

      CHECK(pctx->end_query(pctx, t1));
      CHECK(!agx_batch_is_active(ba) || ba->seqnum != seq_d0);

      pctx->launch_grid(pctx, &grid);
      CHECK(ctx->batch && ctx->batch->seqnum != seq_d0);
      CHECK(pctx->end_query(pctx, t2));

      pctx->set_global_binding(pctx, 0, 1, NULL, NULL);
      agx_flush_all(ctx, "after timer query checks");
      pctx->destroy_query(pctx, q1);
      pctx->destroy_query(pctx, q2);
      pctx->destroy_query(pctx, t1);
      pctx->destroy_query(pctx, t2);
   }

   agx_flush_all(ctx, "cleanup");
   pctx->bind_compute_state(pctx, NULL);
   pctx->delete_compute_state(pctx, cso);
   pipe_resource_reference(&buf_a, NULL);
   pipe_resource_reference(&buf_b, NULL);
   pctx->destroy(pctx);
   screen->destroy(screen);
   close(fd);

   printf("PASS opencl compute (%s)\n", agx_chip_name(dev->chip));
   return 0;
}
