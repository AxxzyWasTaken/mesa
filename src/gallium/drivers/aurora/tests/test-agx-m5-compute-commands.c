/* Copyright 2027 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* How the compute dispatches of a batch become commands on M5: many in one,
 * up to a limit on their number and work and with one that loops at most, each
 * behind the barrier of the one before it unless both are driver kernels that
 * may overlap. And how their loader programs are kept: a few per shader, which
 * are patched to what a dispatch would get on its own. */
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
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"
#include "libagx_shaders.h"

static const char *context = "";

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, context,       \
                 #expr);                                                       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static struct {
   uint32_t size, submit;
   uint16_t cdm_barrier;
   bool start, end;
} commands[256];
static unsigned num_commands, num_submits;

static int (*real_submit)(struct agx_device *, struct drm_asahi_submit *,
                          struct agx_submit_virt *);

static int
capture_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
               struct agx_submit_virt *virt)
{
   const uint8_t *data = (const uint8_t *)(uintptr_t)submit->cmdbuf;
   struct drm_asahi_cmd_header h;

   for (size_t i = 0; i + sizeof(h) <= submit->cmdbuf_size;
        i += sizeof(h) + h.size) {
      memcpy(&h, data + i, sizeof(h));
      if (h.cmd_type != DRM_ASAHI_CMD_COMPUTE)
         continue;

      struct drm_asahi_cmd_compute c = {0};
      memcpy(&c, data + i + sizeof(h), MIN2(h.size, sizeof(c)));
      CHECK(num_commands < ARRAY_SIZE(commands));
      commands[num_commands].size =
         c.cdm_ctrl_stream_end - c.cdm_ctrl_stream_base;
      commands[num_commands].submit = num_submits;
      commands[num_commands].cdm_barrier = h.cdm_barrier;
      commands[num_commands].start = c.ts.start.handle != 0;
      commands[num_commands++].end = c.ts.end.handle != 0;
   }
   num_submits++;
   return real_submit(dev, submit, virt);
}

static void *
create_cs(struct pipe_context *pctx, bool loop)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, loop ? "loop" : "plain");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ssbos = 1;

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *id = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *offset = nir_ishl_imm(&b, nir_iand_imm(&b, id, 1023), 2);

   if (loop) {
      nir_loop *l = nir_push_loop(&b);
      nir_def *value = nir_load_ssbo(&b, 1, 32, zero, offset, .align_mul = 4);
      nir_store_ssbo(&b, nir_iadd_imm(&b, value, 1), zero, offset,
                     .align_mul = 4);
      nir_break_if(&b, nir_ieq_imm(&b, value, 100));
      nir_pop_loop(&b, l);
   } else {
      nir_store_ssbo(&b, id, zero, offset, .align_mul = 4);
   }
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   const struct pipe_compute_state state = {
      .ir_type = PIPE_SHADER_IR_NIR,
      .prog = b.shader,
   };
   void *cso = pctx->create_compute_state(pctx, &state);
   CHECK(cso);
   return cso;
}

static void
dispatch(struct pipe_context *pctx, void *cso, unsigned count, unsigned groups)
{
   const struct pipe_grid_info grid = {
      .block = {32, 1, 1},
      .grid = {groups, 1, 1},
   };
   pctx->bind_compute_state(pctx, cso);
   for (unsigned i = 0; i < count; ++i)
      pctx->launch_grid(pctx, &grid);
}

/* A driver kernel, which may overlap those beside it */
static void
launch_kernel(struct agx_context *ctx, struct pipe_resource *buf,
              unsigned threads, enum agx_barrier barrier)
{
   struct agx_batch *batch = agx_get_compute_batch(ctx);
   CHECK(batch);
   agx_batch_init_state(batch);
   agx_batch_writes_range(batch, agx_resource(buf), 0, 4096);

   const uint64_t va = agx_map_gpu(agx_resource(buf));
   libagx_increment_ia(batch, agx_1d(threads), barrier, va, va + 4, va + 8,
                       va + 12, va + 16, va + 64, MESA_PRIM_TRIANGLES, 0);
}

/* Submits the open batch. Returns the number of its commands. Two that overlap
 * wait for the same commands, others for all before them. */
static unsigned
submit(struct pipe_context *pctx, bool overlap)
{
   struct agx_batch *batch = agx_context(pctx)->batch;
   CHECK(batch && !batch->native_rejected);

   num_commands = num_submits = 0;
   pctx->flush(pctx, NULL, 0);
   CHECK(!agx_context(pctx)->any_faults);

   for (unsigned i = 1, n = 0; i < num_commands; ++i) {
      n = commands[i].submit == commands[i - 1].submit ? n + 1 : 0;
      CHECK(!n || commands[i].cdm_barrier ==
                     (overlap ? commands[i - 1].cdm_barrier : n));
   }
   return num_commands;
}

/* Compares the loader programs of the batches with new ones from here on. The
 * driver only logs a difference. */
static FILE *
begin_verify(struct agx_device *dev, int *saved_stderr)
{
   FILE *log = tmpfile();
   CHECK(log);
   fflush(stderr);
   *saved_stderr = dup(STDERR_FILENO);
   CHECK(*saved_stderr >= 0 && dup2(fileno(log), STDERR_FILENO) >= 0);
   dev->debug |= AGX_DBG_VERIFY;
   return log;
}

/* Returns whether all were the same. */
static bool
end_verify(struct agx_device *dev, FILE *log, int saved_stderr)
{
   dev->debug &= ~AGX_DBG_VERIFY;
   fflush(stderr);
   CHECK(dup2(saved_stderr, STDERR_FILENO) >= 0);
   close(saved_stderr);

   char line[512];
   bool same = true;
   rewind(log);
   while (fgets(line, sizeof(line), log)) {
      fputs(line, stderr);
      same &= !strstr(line, "template mismatch");
   }
   fclose(log);
   return same;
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
   CHECK(agx_m5_render_resources(dev));
   const unsigned max_commands = dev->params.max_commands_per_submission;
   CHECK(max_commands >= 2 && max_commands < 100);
   real_submit = dev->ops.submit;
   dev->ops.submit = capture_submit;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct pipe_resource *buf = pipe_buffer_create(
      screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT, 4096);
   CHECK(buf);
   const struct pipe_shader_buffer sb = {.buffer = buf, .buffer_size = 4096};
   pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, &sb, 1);
   void *plain = create_cs(pctx, false), *loop = create_cs(pctx, true);

   context = "one dispatch";
   dispatch(pctx, plain, 1, 1);
   CHECK(submit(pctx, false) == 1);
   const uint32_t end = AGX3_CDM_STREAM_TERMINATE_SIZE;
   CHECK(commands[0].size > end + AGX3_CDM_BARRIER_SIZE);
   const uint32_t launch = commands[0].size - end;

   context = "many dispatches";
   dispatch(pctx, plain, 100, 1);
   CHECK(submit(pctx, false) == 1);
   CHECK(commands[0].size == 100 * launch + end);

   context = "a barrier of the application";
   dispatch(pctx, plain, 1, 1);
   pctx->memory_barrier(pctx, PIPE_BARRIER_SHADER_BUFFER);
   dispatch(pctx, plain, 1, 1);
   CHECK(submit(pctx, false) == 1);
   CHECK(commands[0].size == 2 * launch + end);

   context = "more dispatches than a command takes, and a timer";
   struct pipe_query *query =
      pctx->create_query(pctx, PIPE_QUERY_TIME_ELAPSED, 0);
   CHECK(query && pctx->begin_query(pctx, query));
   dispatch(pctx, plain, 300, 1);
   CHECK(pctx->end_query(pctx, query));
   CHECK(submit(pctx, false) == 2);
   CHECK(commands[0].size == 256 * launch + end);
   CHECK(commands[1].size == 44 * launch + end);
   CHECK(commands[0].start && !commands[0].end);
   CHECK(!commands[1].start && commands[1].end);
   pctx->destroy_query(pctx, query);

   context = "a lot of work";
   dispatch(pctx, plain, 1, 1);
   dispatch(pctx, plain, 2, 1 << 23);
   dispatch(pctx, plain, 3, 1);
   CHECK(submit(pctx, false) == 4);
   CHECK(commands[0].size == launch + end);
   CHECK(commands[3].size == 3 * launch + end);

   /* A program with a loop can run for any time. */
   context = "programs with a loop";
   dispatch(pctx, plain, 2, 1);
   dispatch(pctx, loop, 2, 1);
   dispatch(pctx, plain, 3, 1);
   CHECK(submit(pctx, false) == 2);
   CHECK(commands[1].size > commands[0].size);

   context = "more commands than a submission takes";
   dispatch(pctx, loop, 100, 1);
   CHECK(submit(pctx, false) == 100);
   CHECK(num_submits == DIV_ROUND_UP(100, max_commands));

   context = "driver kernels";
   struct agx_context *ctx = agx_context(pctx);
   static const enum agx_barrier barriers[][3] = {
      {AGX_BARRIER_ALL, AGX_BARRIER_ALL, AGX_BARRIER_ALL},
      {AGX_BARRIER_OVERLAP, AGX_BARRIER_OVERLAP,
       AGX_BARRIER_OVERLAP | AGX_BARRIER_ALL},
      /* The first two are a group that ends before the third. */
      {AGX_BARRIER_OVERLAP, AGX_BARRIER_OVERLAP | AGX_BARRIER_ALL,
       AGX_BARRIER_OVERLAP},
   };
   uint32_t ordered = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(barriers); ++i) {
      for (unsigned k = 0; k < 3; ++k)
         launch_kernel(ctx, buf, 1, barriers[i][k]);
      CHECK(submit(pctx, false) == 1);
      if (i == 0)
         ordered = commands[0].size;
      CHECK(commands[0].size == ordered - (i == 1   ? 2
                                           : i == 2 ? 1
                                                    : 0) *
                                             AGX3_CDM_BARRIER_SIZE);
   }

   /* Two of them are more work than a command takes. */
   const unsigned many =
      (1u << 31) /
         agx_get_precompiled(&ctx->bg_eot, LIBAGX_INCREMENT_IA)->info.main_size +
      1;

   context = "large driver kernels that overlap";
   launch_kernel(ctx, buf, many, AGX_BARRIER_OVERLAP);
   launch_kernel(ctx, buf, many, AGX_BARRIER_OVERLAP | AGX_BARRIER_ALL);
   CHECK(submit(pctx, true) == 2);

   /* The third waits for both, so the command it shares with the second has to
    * wait for the first. */
   context = "large driver kernels that overlap, and one that does not";
   launch_kernel(ctx, buf, many, AGX_BARRIER_OVERLAP);
   launch_kernel(ctx, buf, many, AGX_BARRIER_OVERLAP | AGX_BARRIER_ALL);
   launch_kernel(ctx, buf, 1, AGX_BARRIER_ALL);
   CHECK(submit(pctx, false) == 2);

   /* A dispatch that fails leaves the commands before it alone, however often
    * that happens. */
   context = "no space in the stream";
   dispatch(pctx, plain, 2, 1);
   struct agx_batch *batch = ctx->batch;
   const struct agx_cdm_dispatch *last =
      util_dynarray_top_ptr(&batch->cdm_dispatch, struct agx_cdm_dispatch);
   const struct agx_cdm_dispatch last_before = *last;
   uint8_t *const current = batch->cdm.current, *const stop = batch->cdm.end;
   const uint64_t work = batch->m5_command.work;
   const uint64_t va = agx_map_gpu(agx_resource(buf));

   batch->cdm.end = current + AGX3_CDM_LAUNCH_SIZE;
   for (unsigned i = 0; i < 20; ++i) {
      libagx_increment_ia(batch, agx_1d(1),
                          i & 1 ? AGX_BARRIER_ALL : AGX_BARRIER_OVERLAP, va,
                          va + 4, va + 8, va + 12, va + 16, va + 64,
                          MESA_PRIM_TRIANGLES, 0);
      CHECK(batch->native_rejected);
      batch->native_rejected = false;
      CHECK(last == util_dynarray_top_ptr(&batch->cdm_dispatch,
                                          struct agx_cdm_dispatch));
      CHECK(last->start == last_before.start && last->end == last_before.end);
      CHECK(batch->cdm.current == current && batch->m5_command.work == work);
      CHECK(batch->m5_command.dispatches == 2);
   }
   batch->cdm.end = stop;
   dispatch(pctx, plain, 1, 1);
   CHECK(ctx->batch == batch && submit(pctx, false) == 1);
   CHECK(commands[0].size == 3 * launch + end);

   context = "loader programs";
   void *fresh = create_cs(pctx, false);
   int saved_stderr;
   FILE *log = begin_verify(dev, &saved_stderr);

   /* The uniforms of each are somewhere else. */
   dispatch(pctx, fresh, 200, 1);
   CHECK(submit(pctx, false) == 1);
   CHECK(commands[0].size == 200 * launch + end);
   const struct agx_compiled_shader *cs =
      ((struct agx_uncompiled_shader *)fresh)->cached_cs[0];
   CHECK(cs);
   CHECK(cs->g17p_compute_templates_generated >= 1 &&
         cs->g17p_compute_templates_generated <= 3);

   /* More threadgroup memory is another program. There are more of them than
    * are kept. */
   const unsigned sizes = 12, generated = cs->g17p_compute_templates_generated;
   for (unsigned i = 0; i < 2 * sizes; ++i) {
      const struct pipe_grid_info grid = {
         .block = {32, 1, 1},
         .grid = {1, 1, 1},
         .variable_shared_mem = 512 * (1 + i % sizes),
      };
      pctx->launch_grid(pctx, &grid);
   }
   CHECK(submit(pctx, false) == 1);
   CHECK(cs->g17p_compute_templates_generated >= generated + sizes);

   const unsigned kernels = ctx->g17p_precomp_templates_generated;
   CHECK(kernels >= 1 && kernels <= 3);
   for (unsigned i = 0; i < 50; ++i)
      launch_kernel(ctx, buf, 1, AGX_BARRIER_ALL);
   CHECK(submit(pctx, false) == 1);
   CHECK(ctx->g17p_precomp_templates_generated <= 3);

   CHECK(end_verify(dev, log, saved_stderr));

   pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, NULL, 0);
   pctx->bind_compute_state(pctx, NULL);
   pctx->delete_compute_state(pctx, fresh);
   pctx->delete_compute_state(pctx, plain);
   pctx->delete_compute_state(pctx, loop);
   pipe_resource_reference(&buf, NULL);
   pctx->destroy(pctx);
   screen->destroy(screen);
   close(fd);

   printf("PASS m5 compute commands\n");
   return 0;
}
