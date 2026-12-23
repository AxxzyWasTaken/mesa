/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * M5 runs the object program of a mesh draw more than once per task workgroup
 * (measured: twice). A task shader that writes memory must still write once
 * (mesa#3742).
 *
 * The driver compiles each task shader here. This file replaces the GPU: it
 * keeps the NIR the driver hands to the backend and runs it on memory whose GPU
 * address is its CPU address, a task kernel once per workgroup if there is one,
 * then the object program twice. Every write must have happened once, and both
 * object runs must launch the children and hand on the payload of the API
 * shader. A task shader that writes no memory must stay the object program.
 *
 * test-hk-m5-task-writes-draw.c records whole draws.
 */

#include "gallium/include/pipe/p_defines.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_instance.h"
#include "hk_nir_eval_test.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "libagx_dgc.h"
#include "aurora/compiler/agx_compile.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "vk_alloc.h"
#include "vk_pipeline.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
         abort();                                                              \
      }                                                                        \
   } while (0)

/* Every chip whose task stage is a native object program. */
static const enum agx_chip chips[] = {
   AGX_CHIP_G17G,
   AGX_CHIP_G17S,
   AGX_CHIP_G17C,
   AGX_CHIP_G17D,
};

/* How often the GPU runs an object workgroup. */
#define OBJECT_RUNS 2

#define TASKS 12
static const uint32_t grid[3] = {3, 2, 2};

/* The grid a task shader leaves in the draw's indirect buffer, and the entries
 * of a task record that indexing with it reaches. */
static const uint32_t changed_grid[3] = {64, 1, 1};
#define ENTRIES (2 + 64 * (1 + 1 * 1) + 1)

#define MAX_THREADS 64
#define MAX_WORDS   1500

/* The memory of the task shaders. */
static struct {
   uint32_t counter;
   uint32_t input;
   uint32_t hits[TASKS * MAX_THREADS];
   /* The draw's indirect arguments. */
   uint32_t grid[3];
} mem;

enum write {
   READ_ONLY,
   STORE,
   ATOMIC,
   ATOMIC_SWAP,
   ATOMIC64,
};

struct test_case {
   const char *name;
   enum write write;
   unsigned size[3];
   /* Payload words that the lanes write, besides one for the workgroup. */
   unsigned words;
   /* That one is counted with payload atomics, else in shared memory. */
   bool payload_atomic;
   /* Every invocation also writes changed_grid over the draw's grid. */
   bool changes_grid;
};

static const struct test_case cases[] = {
   /* The workgroup sizes measured in mesa#3742. */
   {"atomic, 1 thread", ATOMIC, {1, 1, 1}, 32},
   {"atomic, 3 threads", ATOMIC, {3, 1, 1}, 32},
   {"atomic, 16 threads", ATOMIC, {16, 1, 1}, 32},
   {"atomic, 31 threads", ATOMIC, {31, 1, 1}, 32},
   {"atomic, 32 threads", ATOMIC, {32, 1, 1}, 32},
   {"atomic, 4x4x4 threads", ATOMIC, {4, 4, 4}, 64},
   {"atomic, 6000 B payload", ATOMIC, {32, 1, 1}, 1500},
   {"atomic, payload atomic", ATOMIC, {32, 1, 1}, 32, true},
   {"compare and swap", ATOMIC_SWAP, {16, 1, 1}, 32},
   {"64-bit atomic", ATOMIC64, {16, 1, 1}, 32},
   {"store", STORE, {32, 1, 1}, 32},
   {"store, 1 thread, to its grid", STORE, {1, 1, 1}, 32, .changes_grid = true},
   {"store, to its grid", STORE, {32, 1, 1}, 32, .changes_grid = true},
   /* Shared memory, barriers and the payload are the workgroup's own. */
   {"read-only, 1 thread", READ_ONLY, {1, 1, 1}, 32},
   {"read-only, 32 threads", READ_ONLY, {32, 1, 1}, 32},
   {"read-only, 6000 B payload", READ_ONLY, {32, 1, 1}, 1500},
   {"read-only, payload atomic", READ_ONLY, {32, 1, 1}, 32, true},
};

static unsigned
case_threads(const struct test_case *c)
{
   return c->size[0] * c->size[1] * c->size[2];
}

/* What lane puts in the payload word. */
static uint32_t
payload_word(uint32_t task, unsigned word, unsigned threads)
{
   return word < threads ? 1000 * task + word + mem.input : 0;
}

struct fake_code_bo {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *data;
};

static struct fake_code_bo fake_code_storage[512];
static unsigned fake_code_next;

static struct agx_bo *
alloc_fake_bo(struct agx_device *dev, size_t size)
{
   CHECK(fake_code_next < ARRAY_SIZE(fake_code_storage));
   const size_t alloc_size = size ? ALIGN_POT(size, 4096) : 4096;
   struct fake_code_bo *slot = &fake_code_storage[fake_code_next++];
   memset(slot, 0, sizeof(*slot));
   slot->data = calloc(1, alloc_size);
   CHECK(slot->data);
   slot->va.addr =
      dev->shader_base + 0x100000 + (uint64_t)fake_code_next * 0x100000;
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo._map = slot->data;
   p_atomic_set(&slot->bo.refcnt, 1);
   return &slot->bo;
}

static void
free_fake_bos(void)
{
   for (unsigned i = 0; i < fake_code_next; ++i)
      free(fake_code_storage[i].data);
   fake_code_next = 0;
}

VkResult __wrap___vk_errorf(const void *object, VkResult error,
                            const char *file, int line, const char *format,
                            ...);
struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);
void __real_agx_preprocess_nir_m5_chip(nir_shader *nir, enum agx_chip chip);
void __wrap_agx_preprocess_nir_m5_chip(nir_shader *nir, enum agx_chip chip);
void __real_agx_preprocess_nir_post_lower(nir_shader *nir, enum agx_chip chip);
void __wrap_agx_preprocess_nir_post_lower(nir_shader *nir, enum agx_chip chip);

/* The fixture has no instance to log to. */
VkResult
__wrap___vk_errorf(const void *object, VkResult error, const char *file,
                   int line, const char *format, ...)
{
   fprintf(stderr, "driver error %d at %s:%d: %s\n", error, file, line,
           format ? format : "");
   return error;
}

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint64_t *offset_out)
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
}

/* The programs of the task shader being compiled. */
static bool compiling;
static nir_shader *object, *kernel;

/* The driver lowers each program completely, then preprocesses it once. */
static void
keep_program(const nir_shader *nir)
{
   nir_shader **keep = nir->info.stage == MESA_SHADER_TASK      ? &object
                       : nir->info.stage == MESA_SHADER_COMPUTE ? &kernel
                                                                : NULL;
   if (compiling && keep) {
      CHECK(!*keep);
      *keep = nir_shader_clone(NULL, nir);
   }
}

void
__wrap_agx_preprocess_nir_m5_chip(nir_shader *nir, enum agx_chip chip)
{
   keep_program(nir);
   __real_agx_preprocess_nir_m5_chip(nir, chip);
}

void
__wrap_agx_preprocess_nir_post_lower(nir_shader *nir, enum agx_chip chip)
{
   keep_program(nir);
   __real_agx_preprocess_nir_post_lower(nir, chip);
}

static nir_shader *
build_task(const struct test_case *c)
{
   const unsigned threads = case_threads(c);
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_TASK, &agx_nir_options, "%s", c->name);
   b.shader->info.internal = false;
   for (unsigned i = 0; i < 3; ++i)
      b.shader->info.workgroup_size[i] = c->size[i];

   const struct glsl_type *word = glsl_uint_type();
   const struct glsl_struct_field fields[] = {
      {.type = word, .name = "total", .location = -1},
      {.type = glsl_array_type(word, c->words, 0), .name = "words",
       .location = -1},
   };
   nir_variable *payload = nir_variable_create(
      b.shader, nir_var_mem_task_payload,
      glsl_struct_type(fields, ARRAY_SIZE(fields), "Payload", false), "payload");
   nir_variable *shared = nir_variable_create(
      b.shader, nir_var_mem_shared, glsl_array_type(word, threads, 0), "lanes");
   nir_deref_instr *payload_var = nir_build_deref_var(&b, payload);
   nir_def *total = &nir_build_deref_struct(&b, payload_var, 0)->def;
   nir_deref_instr *words = nir_build_deref_struct(&b, payload_var, 1);

   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_def *wg = nir_load_workgroup_id(&b);
   /* gl_NumWorkGroups would follow a change of the grid. */
   nir_def *groups = c->changes_grid
                        ? nir_imm_ivec3(&b, grid[0], grid[1], grid[2])
                        : nir_load_num_workgroups(&b);
   nir_def *task = nir_iadd(&b, nir_channel(&b, wg, 0),
      nir_imul(&b, nir_channel(&b, groups, 0),
               nir_iadd(&b, nir_channel(&b, wg, 1),
                        nir_imul(&b, nir_channel(&b, groups, 1),
                                 nir_channel(&b, wg, 2)))));
   nir_def *index = nir_iadd(&b, nir_imul_imm(&b, task, threads), lane);
   nir_def *input = nir_load_global(&b, 1, 32,
      nir_imm_int64(&b, (uintptr_t)&mem.input), .align_mul = 4);

   nir_def *counter = nir_imm_int64(&b, (uintptr_t)&mem.counter);
   nir_def *hit = nir_iadd(&b, nir_imm_int64(&b, (uintptr_t)mem.hits),
                           nir_u2u64(&b, nir_imul_imm(&b, index, 4)));
   switch (c->write) {
   case READ_ONLY:
      break;
   case STORE:
      /* The invocation's own word: a second run would read the first's. */
      nir_store_global(&b,
         nir_iadd_imm(&b, nir_load_global(&b, 1, 32, hit, .align_mul = 4,
                                          .access = ACCESS_COHERENT), 1),
         hit, .align_mul = 4, .write_mask = 1, .access = ACCESS_COHERENT);
      break;
   case ATOMIC:
      nir_global_atomic(&b, 32, counter, nir_imm_int(&b, 1),
                        .atomic_op = nir_atomic_op_iadd);
      nir_global_atomic(&b, 32, hit, nir_imm_int(&b, 1),
                        .atomic_op = nir_atomic_op_iadd);
      break;
   case ATOMIC_SWAP: {
      /* 0 -> 1 -> 3: only a second run finds the first's value. */
      nir_def *old = nir_global_atomic_swap(&b, 32, hit, nir_imm_int(&b, 0),
                                            nir_imm_int(&b, 1),
                                            .atomic_op = nir_atomic_op_cmpxchg);
      nir_push_if(&b, nir_ieq_imm(&b, old, 1));
      nir_global_atomic_swap(&b, 32, hit, nir_imm_int(&b, 1),
                             nir_imm_int(&b, 3),
                             .atomic_op = nir_atomic_op_cmpxchg);
      nir_pop_if(&b, NULL);
      break;
   }
   case ATOMIC64:
      /* Only compiled: the lock it becomes is the hardware's. */
      nir_global_atomic(&b, 64, nir_imm_int64(&b, (uintptr_t)mem.hits),
                        nir_imm_int64(&b, 1), .atomic_op = nir_atomic_op_iadd);
      break;
   }
   if (c->changes_grid) {
      nir_store_global(&b,
         nir_imm_ivec3(&b, changed_grid[0], changed_grid[1], changed_grid[2]),
         nir_imm_int64(&b, (uintptr_t)mem.grid), .align_mul = 4,
         .write_mask = 0x7);
   }

   nir_push_if(&b, nir_ult_imm(&b, lane, c->words));
   nir_store_deref(&b, nir_build_deref_array(&b, words, lane),
                   nir_iadd(&b, input,
                            nir_iadd(&b, lane, nir_imul_imm(&b, task, 1000))),
                   1);
   nir_pop_if(&b, NULL);
   if (c->payload_atomic) {
      nir_deref_atomic(&b, 32, total, nir_imm_int(&b, 1),
                       .atomic_op = nir_atomic_op_iadd);
   } else {
      nir_deref_instr *lanes = nir_build_deref_var(&b, shared);
      nir_store_deref(&b, nir_build_deref_array(&b, lanes, lane),
                      nir_iadd_imm(&b, lane, 1), 1);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      /* The last lane's word, which the first has to wait for. */
      nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
      nir_store_deref(&b, nir_src_as_deref(nir_src_for_ssa(total)),
                      nir_load_deref(&b, nir_build_deref_array_imm(
                                            &b, lanes, threads - 1)),
                      1);
      nir_pop_if(&b, NULL);
   }
   nir_launch_mesh_workgroups_with_payload_deref(
      &b,
      nir_vec3(&b, nir_iadd_imm(&b, task, 2), nir_imm_int(&b, 1),
               nir_imm_int(&b, 3)),
      &payload_var->def);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   nir_validate_shader(b.shader, "task shader");
   return b.shader;
}

/* The GPU. */
static struct {
   struct hk_root_descriptor_table root;
   const nir_shader *nir;
   uint64_t payload;
   uint32_t children[3];
   uint8_t shared[32768];
   uint32_t stats[2];
} sim;

static unsigned
sim_lane(const struct hk_eval_env *env)
{
   const uint16_t *size = sim.nir->info.workgroup_size;
   return env->lid[0] + size[0] * (env->lid[1] + size[1] * env->lid[2]);
}

static void *
sim_shared(struct hk_eval_env *env, nir_intrinsic_instr *intr, nir_def *offset,
           unsigned size_B)
{
   const uint64_t at =
      hk_eval_read_ssa(env, offset, 0) + nir_intrinsic_base(intr);
   CHECK(at + size_B <= sim.nir->info.shared_size &&
         sim.nir->info.shared_size <= sizeof(sim.shared));
   return sim.shared + at;
}

static bool
sim_intrinsic(struct hk_eval_env *env, nir_intrinsic_instr *intr)
{
   uint64_t *def = nir_intrinsic_infos[intr->intrinsic].has_dest
                      ? env->ssa[intr->def.index]
                      : NULL;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_root_agx:
      def[0] = (uintptr_t)&sim.root;
      return true;
   case nir_intrinsic_load_local_invocation_index:
      def[0] = sim_lane(env);
      return true;
   case nir_intrinsic_load_mesh_payload_address_agx:
      CHECK(sim.payload);
      def[0] = (uint32_t)sim.payload;
      def[1] = sim.payload >> 32;
      return true;
   case nir_intrinsic_store_object_childcount_agx:
      CHECK(sim_lane(env) < 3);
      sim.children[sim_lane(env)] = hk_eval_read_ssa(env, intr->src[0].ssa, 0);
      return true;
   case nir_intrinsic_object_payload_exit_barrier_agx:
      return true;
   case nir_intrinsic_load_stat_query_address_poly:
      CHECK(nir_intrinsic_base(intr) == PIPE_STAT_QUERY_TS_INVOCATIONS);
      def[0] = (uintptr_t)sim.stats;
      return true;

   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_shared: {
      const unsigned size = intr->def.bit_size / 8;
      const unsigned total = size * intr->def.num_components;
      const uint64_t addr =
         intr->intrinsic == nir_intrinsic_load_shared
            ? (uintptr_t)sim_shared(env, intr, intr->src[0].ssa, total)
            : hk_eval_read_ssa(env, intr->src[0].ssa, 0);
      CHECK(addr);
      for (unsigned c = 0; c < intr->def.num_components; ++c) {
         def[c] = 0;
         memcpy(&def[c], (const uint8_t *)(uintptr_t)addr + c * size, size);
      }
      return true;
   }
   case nir_intrinsic_store_global:
   case nir_intrinsic_store_shared: {
      const nir_def *value = intr->src[0].ssa;
      const unsigned size = value->bit_size / 8;
      const uint64_t addr =
         intr->intrinsic == nir_intrinsic_store_shared
            ? (uintptr_t)sim_shared(env, intr, intr->src[1].ssa,
                                    size * value->num_components)
            : hk_eval_read_ssa(env, intr->src[1].ssa, 0);
      CHECK(addr);
      u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
         const uint64_t word = hk_eval_read_ssa(env, intr->src[0].ssa, c);
         memcpy((uint8_t *)(uintptr_t)addr + c * size, &word, size);
      }
      return true;
   }
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_shared_atomic: {
      CHECK(intr->def.bit_size == 32);
      uint32_t *word =
         intr->intrinsic == nir_intrinsic_shared_atomic
            ? sim_shared(env, intr, intr->src[0].ssa, 4)
            : (void *)(uintptr_t)hk_eval_read_ssa(env, intr->src[0].ssa, 0);
      const uint32_t data = hk_eval_read_ssa(env, intr->src[1].ssa, 0);
      CHECK(word);
      def[0] = *word;
      switch (nir_intrinsic_atomic_op(intr)) {
      case nir_atomic_op_iadd:
         *word += data;
         return true;
      case nir_atomic_op_umax:
         *word = MAX2(*word, data);
         return true;
      default:
         return false;
      }
   }
   case nir_intrinsic_global_atomic_swap: {
      CHECK(intr->def.bit_size == 32);
      uint32_t *word =
         (void *)(uintptr_t)hk_eval_read_ssa(env, intr->src[0].ssa, 0);
      CHECK(word);
      def[0] = *word;
      if (*word == (uint32_t)hk_eval_read_ssa(env, intr->src[1].ssa, 0))
         *word = hk_eval_read_ssa(env, intr->src[2].ssa, 0);
      return true;
   }
   default:
      return false;
   }
}

/* Lower what the evaluator does not know. */
static void
sim_prepare(nir_shader *s)
{
   NIR_PASS(_, s, nir_lower_vars_to_ssa);
   NIR_PASS(_, s, nir_lower_pack);
   NIR_PASS(_, s, nir_opt_copy_prop);
   NIR_PASS(_, s, nir_opt_constant_folding);
   NIR_PASS(_, s, nir_opt_dce);
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_index_ssa_defs(impl);
   nir_index_blocks(impl);
}

static void
sim_workgroup(const nir_shader *s, uint32_t x, uint32_t y, uint32_t z)
{
   nir_function_impl *impl = nir_shader_get_entrypoint((nir_shader *)s);
   const uint16_t *size = s->info.workgroup_size;
   const unsigned threads = size[0] * size[1] * size[2];
   CHECK(threads && threads <= MAX_THREADS);

   sim.nir = s;
   memset(sim.shared, 0, sizeof(sim.shared));
   struct hk_wg_thread *thread = calloc(threads, sizeof(*thread));
   CHECK(thread);
   for (unsigned t = 0; t < threads; ++t) {
      const uint32_t lid[3] = {t % size[0], t / size[0] % size[1],
                               t / (size[0] * size[1])};
      thread[t] = (struct hk_wg_thread){
         .env = {
            .wg_id = {x, y, z},
            .lid = {lid[0], lid[1], lid[2]},
            .gid = {x * size[0] + lid[0], y * size[1] + lid[1],
                    z * size[2] + lid[2]},
            .ssa = calloc(impl->ssa_alloc + 1, sizeof(uint64_t[4])),
            .num_ssa = impl->ssa_alloc + 1,
            .intrinsic = sim_intrinsic,
         },
         .sg_id = t / 32,
         .sg_lane = t % 32,
         .state = HK_WG_RUN,
      };
      CHECK(thread[t].env.ssa);
      thread[t].stack[0] = (struct hk_wg_frame){
         .list = &impl->body,
         .node = exec_node_data(nir_cf_node,
                                exec_list_get_head_const(&impl->body), node),
      };
   }

   for (unsigned done = 0; done < threads;) {
      done = 0;
      for (unsigned t = 0; t < threads; ++t) {
         if (thread[t].state == HK_WG_BARRIER)
            thread[t].state = HK_WG_RUN;
         if (thread[t].state == HK_WG_RUN)
            hk_wg_step_thread(&thread[t], NULL, NULL, 0);
         CHECK(thread[t].state == HK_WG_BARRIER ||
               thread[t].state == HK_WG_DONE);
         done += thread[t].state == HK_WG_DONE;
      }
   }
   for (unsigned t = 0; t < threads; ++t)
      free(thread[t].env.ssa);
   free(thread);
}

#define for_each_task(task, x, y, z)                                           \
   for (uint32_t task = 0, x = 0, y = 0, z = 0; task < TASKS;                  \
        ++task, x = task % grid[0], y = task / grid[0] % grid[1],              \
                 z = task / (grid[0] * grid[1]))

static bool
fail(const struct test_case *c, const char *what, uint32_t got, uint32_t want)
{
   printf("  %s: %s: %u, not %u\n", c->name, what, got, want);
   return false;
}

/* Run the draw. sw_stride_B: bytes of an entry of the task kernel's record. */
static bool
check_draw(const struct test_case *c, uint32_t sw_stride_B)
{
   const unsigned threads = case_threads(c);
   const unsigned invocations = TASKS * threads;
   bool ok = true;

   memset(&mem, 0, sizeof(mem));
   mem.input = 7;
   memcpy(mem.grid, grid, sizeof(grid));
   memset(&sim, 0, sizeof(sim));
   sim.root.mesh_grid_addr = (uintptr_t)mem.grid;

   struct libagx_task_record rec = {
      .task_count = TASKS,
      .stride_B = sw_stride_B,
      .dispatch = {grid[0], grid[1], grid[2]},
   };
   uint8_t *entries = NULL;
   if (kernel) {
      /* Only the first TASKS are the draw's. */
      entries = calloc(ENTRIES, sw_stride_B);
      CHECK(entries);
      rec.entries = (uintptr_t)entries;
      sim.root.mesh_task_flag = (uintptr_t)&rec;
      /* The report is 64 bits wide, and carries. */
      sim.root.draw.pipeline_stats_flags =
         VK_QUERY_PIPELINE_STATISTIC_TASK_SHADER_INVOCATIONS_BIT_EXT;
      sim.stats[0] = UINT32_MAX - threads;
      sim_prepare(kernel);
      for_each_task(task, x, y, z)
         sim_workgroup(kernel, x, y, z);
      const uint64_t counted =
         (sim.stats[0] | (uint64_t)sim.stats[1] << 32) - (UINT32_MAX - threads);
      if (counted != invocations)
         ok = fail(c, "task invocations counted", counted, invocations);
      if (memcmp(mem.grid, c->changes_grid ? changed_grid : grid, sizeof(grid)))
         ok = fail(c, "grid after the kernel", mem.grid[0],
                   c->changes_grid ? changed_grid[0] : grid[0]);
      /* Every workgroup recorded its children in its own entry. */
      for (unsigned i = 0; i < ENTRIES; ++i) {
         uint32_t children;
         memcpy(&children, entries + i * sw_stride_B, sizeof(children));
         if (children != (i < TASKS ? i + 2 : 0)) {
            ok = fail(c, i < TASKS ? "children in an entry"
                                   : "children past the entries",
                      children, i < TASKS ? i + 2 : 0);
            break;
         }
      }
   }

   /* The grid, then the payload: total, then the words. */
   const unsigned slot_words = 4 + 1 + MAX_WORDS + 3;
   uint32_t *slot = calloc(slot_words, sizeof(*slot));
   CHECK(slot);
   sim.payload = (uintptr_t)slot;
   sim_prepare(object);
   for (unsigned run = 0; run < OBJECT_RUNS; ++run) {
      for_each_task(task, x, y, z) {
         memset(slot, 0, slot_words * sizeof(*slot));
         memset(sim.children, 0xff, sizeof(sim.children));
         sim_workgroup(object, x, y, z);

         const uint32_t want[3] = {task + 2, 1, 3};
         for (unsigned i = 0; i < 3; ++i) {
            if (sim.children[i] != want[i])
               ok = fail(c, "children launched", sim.children[i], want[i]);
            if (slot[i] != want[i])
               ok = fail(c, "grid for the mesh shader", slot[i], want[i]);
         }
         if (slot[4] != threads)
            ok = fail(c, "payload total", slot[4], threads);
         for (unsigned w = 0; w < c->words; ++w) {
            const uint32_t word = payload_word(task, w, threads);
            if (slot[5 + w] != word) {
               ok = fail(c, "payload word", slot[5 + w], word);
               break;
            }
         }
      }
   }

   if (c->write == ATOMIC && mem.counter != invocations)
      ok = fail(c, "atomic additions", mem.counter, invocations);
   for (unsigned i = 0; c->write != READ_ONLY && i < invocations; ++i) {
      if (mem.hits[i] != 1) {
         ok = fail(c, "writes of one invocation", mem.hits[i], 1);
         break;
      }
   }

   /* A disabled draw still runs one object workgroup, on a record without
    * tasks or entries. */
   if (kernel) {
      rec.task_count = 0;
      rec.entries = 0;
      memset(rec.dispatch, 0, sizeof(rec.dispatch));
      memset(sim.children, 0xff, sizeof(sim.children));
      sim_workgroup(object, 0, 0, 0);
      if (sim.children[0] || sim.children[1] || sim.children[2])
         ok = fail(c, "children of a disabled draw", sim.children[0], 0);
   }
   free(slot);
   free(entries);
   return ok;
}

struct fake_device {
   struct hk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device dev;
};

static struct fake_device *
fake_device_create(enum agx_chip chip)
{
   struct fake_device *f = calloc(1, sizeof(*f));
   CHECK(f);
   f->pdev.vk.instance = &f->instance.vk;
   f->pdev.vk.properties.maxComputeWorkGroupInvocations = 1024;
   f->pdev.dev.chip = chip;
   f->pdev.dev.params.num_clusters_total = 1;
   f->pdev.dev.params.num_cores_per_cluster = 10;
   f->pdev.dev.params.features = DRM_ASAHI_FEATURE_RENDER_RESOURCES |
                                 DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2 |
                                 DRM_ASAHI_FEATURE_COMPUTE_RESOURCES |
                                 DRM_ASAHI_FEATURE_TASK_MESH_STORAGE;
   f->pdev.dev.shader_base = UINT64_C(0x1000000000);
   f->dev.vk.base.device = &f->dev.vk;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.vk.enabled_features.meshShader = true;
   f->dev.vk.enabled_features.taskShader = true;
   f->dev.vk.enabled_features.bufferDeviceAddress = true;
   f->dev.vk.enabled_features.shaderInt64 = true;
   f->dev.vk.enabled_features.shaderBufferInt64Atomics = true;
   f->dev.dev = f->pdev.dev;
   return f;
}

/* As for a pipeline: the runtime preprocesses the NIR, then the driver compiles
 * it. Without the pipeline's state, any task shader also gets a kernel, for
 * conservative rasterization. */
static struct hk_api_shader *
compile_task(struct fake_device *f, nir_shader *nir)
{
   hk_device_shader_ops.preprocess_nir(&f->pdev.vk, nir,
                                       &vk_robustness_disabled);
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_TASK,
      .next_stage_mask = VK_SHADER_STAGE_MESH_BIT_EXT,
      .nir = nir,
      .robustness = &vk_robustness_disabled,
   };
   const struct vk_features features = f->dev.vk.enabled_features;
   const struct vk_rasterization_state rs = {
      .conservative_mode = VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT,
   };
   const struct vk_multiview_state mv = {0};
   const struct vk_graphics_pipeline_state state = {
      .shader_stages = VK_SHADER_STAGE_TASK_BIT_EXT |
                       VK_SHADER_STAGE_MESH_BIT_EXT |
                       VK_SHADER_STAGE_FRAGMENT_BIT,
      .rs = &rs,
      .mv = &mv,
   };
   struct vk_shader *shader = NULL;
   compiling = true;
   const VkResult result = hk_device_shader_ops.compile(
      &f->dev.vk, 1, &info, &state, &features, &f->dev.vk.alloc, &shader);
   compiling = false;
   CHECK(result == VK_SUCCESS && shader);
   return container_of(shader, struct hk_api_shader, vk);
}

static bool
check_case(struct fake_device *f, const struct test_case *c)
{
   object = kernel = NULL;
   struct hk_api_shader *task = compile_task(f, build_task(c));
   const struct hk_shader *main = &task->variants[HK_TASK_VARIANT_MAIN];
   const struct hk_shader *sw = &task->variants[HK_TASK_VARIANT_SW];
   CHECK(object && main->compiled && main->b.info.stage == MESA_SHADER_TASK);
   CHECK(!kernel == !sw->compiled);

   bool ok = true;
   if (c->write != ATOMIC64)
      ok = check_draw(c, sw->info.mesh.payload_size_B);

   /* A shader that writes is a task kernel, and its object writes nothing but
    * the payload. Any other is the object, without a kernel to run first. */
   const bool writes = c->write != READ_ONLY;
   if (sw->compiled != writes)
      ok = fail(c, "task kernel", sw->compiled, writes);
   if (sw->compiled && (sw->b.info.stage != MESA_SHADER_COMPUTE ||
                        !sw->info.writes_external_memory))
      ok = fail(c, "task kernel is one that writes", 0, 1);
   if (main->info.writes_external_memory)
      ok = fail(c, "object program writes memory", 1, 0);
   if (task->any_variant_writes_external_memory != writes)
      ok = fail(c, "task shader writes memory",
                task->any_variant_writes_external_memory, writes);

   ralloc_free(object);
   ralloc_free(kernel);
   hk_api_shader_destroy(&f->dev.vk, &task->vk, &f->dev.vk.alloc);
   return ok;
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   unsigned failed = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      CHECK(agx_chip_g17_m5(chips[i]));
      struct fake_device *f = fake_device_create(chips[i]);
      CHECK(hk_init_internal_shaders(&f->dev.prolog_epilog) == VK_SUCCESS);
      for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
         const bool ok = check_case(f, &cases[c]);
         printf("%s chip %u, %s\n", ok ? "ok  " : "FAIL", i, cases[c].name);
         failed += !ok;
      }
      hk_destroy_internal_shaders(&f->dev, &f->dev.prolog_epilog, true);
      free_fake_bos();
      free(f);
   }
   glsl_type_singleton_decref();
   printf("%s: test-hk-m5-task-writes\n", failed ? "FAIL" : "PASS");
   return failed ? 1 : 0;
}
