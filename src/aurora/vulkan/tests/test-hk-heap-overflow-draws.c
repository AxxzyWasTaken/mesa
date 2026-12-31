/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A draw that needs more of the geometry heap than there is must not lose the
 * device: abort() in a kernel does that for good. The draw is left out, or cut
 * to what needs less memory, the other draws keep their memory, and the heap
 * reset tells the driver, which then uses larger slots if they may help.
 *
 * This runs the NIR of the kernels on memory whose GPU address is its CPU
 * address, with a heap of 4 KiB.
 */

#include <stdalign.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/libagx/query.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "poly/geometry.h"
#include "poly/tessellator.h"

#include "hk_nir_eval_test.h"
#include "hk_test_heap_overflow.h"

#define LANES       32
#define HEAP_B      4096
#define HEAP_UNITS  (HEAP_B / POLY_HEAP_UNIT_B)
#define INDICES_B   32
#define MAX_DEFS    65536
#define UNWRITTEN   0xffffffffu

/* agx_index_size */
enum { INDEX_U8, INDEX_U16, INDEX_U32 };

static struct {
   struct poly_heap heap;
   struct poly_tess_params tess;
   struct poly_vertex_params vertex;
   struct libagx_imm_write reset;
   uint32_t status;
   uint32_t printf_buffer[2]; /* size, aborted */
   uint32_t command[5];
   uint32_t grids[18];
   uint32_t draw[5];
   uint64_t tcs_patches; /* pipeline statistic */
   uint64_t total;
   uint64_t resolved[5];
   uint32_t adj_out[64];
   alignas(16) uint8_t ro_sink[16];
   alignas(16) uint8_t indices[INDICES_B];
   alignas(16) uint8_t memory[HEAP_B];
} gpu;

/* Units of the heap that another draw takes just before the next reservation */
static uint32_t rival;
/* Optional OOB guard for adjacency index-buffer loads: any load touching
 * [adj_oob_lo, adj_oob_hi) fails immediately. */
static uint64_t adj_oob_lo, adj_oob_hi;

static uint8_t scratch[4096];
static uint64_t broadcast[MAX_DEFS];
static unsigned failures;

#define EXPECT(cond)                                                           \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, __func__,      \
                 #cond);                                                       \
         failures++;                                                           \
      }                                                                        \
   } while (0)

static void *
memory_ptr(bool is_scratch, uint64_t addr, size_t size)
{
   const uint64_t base = is_scratch ? 0 : (uintptr_t)&gpu;
   const size_t total = is_scratch ? sizeof(scratch) : sizeof(gpu);
   HK_EVAL_CHECK(addr >= base && addr - base <= total - size);
   if (!is_scratch && adj_oob_lo < adj_oob_hi) {
      HK_EVAL_CHECK(addr + size <= adj_oob_lo || addr >= adj_oob_hi);
   }
   return (is_scratch ? scratch : (uint8_t *)&gpu) + (addr - base);
}

static bool
eval_intrinsic(struct hk_eval_env *env, nir_intrinsic_instr *intr)
{
   uint64_t *def = nir_intrinsic_infos[intr->intrinsic].has_dest
                      ? env->ssa[intr->def.index]
                      : NULL;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_subgroup_invocation:
      def[0] = env->gid[0];
      return true;

   /* The lanes run one after the other, from lane 0. */
   case nir_intrinsic_read_invocation:
      HK_EVAL_CHECK(hk_eval_read_ssa(env, intr->src[1].ssa, 0) == 0);
      FALLTHROUGH;
   case nir_intrinsic_read_first_invocation:
      HK_EVAL_CHECK(intr->def.index < MAX_DEFS &&
                    intr->def.num_components == 1);
      if (env->gid[0] == 0) {
         broadcast[intr->def.index] =
            hk_eval_read_ssa(env, intr->src[0].ssa, 0);
      }
      def[0] = broadcast[intr->def.index];
      return true;

   case nir_intrinsic_load_printf_buffer_address:
      def[0] = (uintptr_t)gpu.printf_buffer;
      return true;

   case nir_intrinsic_load_ro_sink_address_poly:
      def[0] = (uintptr_t)gpu.ro_sink;
      return true;

   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_scratch: {
      const unsigned size = intr->def.bit_size / 8;
      const uint8_t *src =
         memory_ptr(intr->intrinsic == nir_intrinsic_load_scratch,
                    hk_eval_read_ssa(env, intr->src[0].ssa, 0),
                    size * intr->def.num_components);
      for (unsigned c = 0; c < intr->def.num_components; ++c) {
         def[c] = 0;
         memcpy(&def[c], src + c * size, size);
      }
      return true;
   }

   case nir_intrinsic_store_global:
   case nir_intrinsic_store_scratch: {
      nir_def *value = intr->src[0].ssa;
      const unsigned size = value->bit_size / 8;
      uint8_t *dst =
         memory_ptr(intr->intrinsic == nir_intrinsic_store_scratch,
                    hk_eval_read_ssa(env, intr->src[1].ssa, 0),
                    size * value->num_components);
      u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
         const uint64_t word = hk_eval_read_ssa(env, value, c);
         memcpy(dst + c * size, &word, size);
      }
      return true;
   }

   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap: {
      HK_EVAL_CHECK(intr->def.bit_size == 32);
      uint32_t *dst =
         memory_ptr(false, hk_eval_read_ssa(env, intr->src[0].ssa, 0), 4);
      const uint32_t old = *dst;
      const uint32_t data = hk_eval_read_ssa(env, intr->src[1].ssa, 0);
      switch (nir_intrinsic_atomic_op(intr)) {
      case nir_atomic_op_iadd:
         *dst = old + data;
         break;
      case nir_atomic_op_umax:
         *dst = MAX2(old, data);
         break;
      case nir_atomic_op_ior:
         *dst = old | data;
         break;
      case nir_atomic_op_cmpxchg:
         if (rival) {
            HK_EVAL_CHECK((uint8_t *)dst ==
                          (uint8_t *)&gpu.heap +
                             offsetof(struct poly_heap, bottom));
            *dst += rival;
            rival = 0;
            def[0] = *dst;
            return true;
         }
         if (old == data)
            *dst = hk_eval_read_ssa(env, intr->src[2].ssa, 0);
         break;
      default:
         HK_EVAL_CHECK(!"unsupported atomic");
      }
      def[0] = old;
      return true;
   }

   case nir_intrinsic_barrier:
      return true;

   default:
      return false;
   }
}

static const nir_shader_compiler_options options = {0};

static nir_builder
begin(const char *name)
{
   return nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "%s",
                                         name);
}

static nir_def *
address(nir_builder *b, const void *ptr)
{
   return nir_imm_int64(b, (uintptr_t)ptr);
}

/* Run the shader for each lane. All lanes must resolve the same draw. */
static void
run(nir_builder *b, unsigned lanes)
{
   nir_shader *s = b->shader;
   bool progress;
   NIR_PASS(_, s, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, s, nir_lower_global_vars_to_local);
   NIR_PASS(_, s, nir_split_array_vars, nir_var_function_temp);
   NIR_PASS(_, s, nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp, UINT32_MAX);
   do {
      progress = false;
      NIR_PASS(progress, s, nir_lower_vars_to_ssa);
      NIR_PASS(progress, s, nir_opt_copy_prop);
      NIR_PASS(progress, s, nir_opt_algebraic);
      NIR_PASS(progress, s, nir_opt_constant_folding);
      NIR_PASS(progress, s, nir_opt_cse);
      NIR_PASS(progress, s, nir_opt_dead_cf);
      NIR_PASS(progress, s, nir_opt_dce);
   } while (progress);

   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_index_ssa_defs(impl);
   struct hk_eval_env env = {
      .ssa = calloc(impl->ssa_alloc + 1, sizeof(uint64_t[4])),
      .num_ssa = impl->ssa_alloc + 1,
      .intrinsic = eval_intrinsic,
   };
   HK_EVAL_CHECK(env.ssa);

   uint64_t first[ARRAY_SIZE(gpu.resolved)];
   for (unsigned lane = 0; lane < lanes; ++lane) {
      nir_block *prev = NULL;
      env.gid[0] = lane;
      hk_eval_cf_list(&env, &impl->body, &prev);
      if (lane == 0)
         memcpy(first, gpu.resolved, sizeof(first));
      else
         HK_EVAL_CHECK(!memcmp(first, gpu.resolved, sizeof(first)));
   }

   free(env.ssa);
   ralloc_free(s);
}

/* A heap of which `used` units are taken */
static void
init(unsigned used)
{
   memset(&gpu, 0, sizeof(gpu));
   memset(gpu.memory, 0xff, sizeof(gpu.memory));
   memset(gpu.draw, 0xff, sizeof(gpu.draw));
   memset(gpu.grids, 0xff, sizeof(gpu.grids));
   for (unsigned i = 0; i < INDICES_B; ++i)
      gpu.indices[i] = 0x80 + i;

   gpu.heap = (struct poly_heap){
      .base = (uintptr_t)gpu.memory,
      .bottom = used,
      .size = HEAP_B,
   };
}

static bool
aborted(void)
{
   return gpu.printf_buffer[1] != 0;
}

/* What the driver is told at the end of a pass */
enum report {
   NOTHING,
   SIZE, /* a draw needs too much for any heap */
   ROOM, /* a larger heap may help */
};

static enum report
reset_heap(void)
{
   gpu.status = 0;
   gpu.reset = (struct libagx_imm_write){
      .address = (uintptr_t)&gpu.heap,
      .value = (uint32_t)((uintptr_t)&gpu.status - (uintptr_t)&gpu.heap),
      .kind = LIBAGX_IMM_WRITE_HEAP_RESET,
   };
   nir_builder b = begin("heap reset");
   hk_test_imm_write(&b, address(&b, &gpu.reset));
   run(&b, 1);

   HK_EVAL_CHECK(gpu.heap.bottom == 0 && gpu.heap.large_demand == 0);
   HK_EVAL_CHECK(gpu.heap.base == (uintptr_t)gpu.memory);
   const enum report report = gpu.status == 0                         ? NOTHING
                              : gpu.status == LIBAGX_HEAP_REPORT_SIZE ? SIZE
                                                                      : ROOM;
   if (report == ROOM)
      EXPECT(gpu.status == MAX2(gpu.heap.size >> 20, 2));

   /* The next pass starts with no report of this one. */
   gpu.status = 0;
   nir_builder again = begin("heap reset");
   hk_test_imm_write(&again, address(&again, &gpu.reset));
   run(&again, 1);
   EXPECT(gpu.status == 0);
   return report;
}

static void
resolve(uint32_t count, uint32_t first, bool points, unsigned index_size)
{
   gpu.command[0] = count;
   gpu.command[1] = 1;
   gpu.command[2] = first;
   nir_builder b = begin("robust index");
   hk_test_robust_index(&b, address(&b, &gpu.heap), address(&b, gpu.command),
                        address(&b, gpu.indices), nir_imm_int64(&b, INDICES_B),
                        nir_imm_int(&b, points), nir_imm_int(&b, index_size),
                        nir_load_subgroup_invocation(&b),
                        address(&b, gpu.resolved));
   run(&b, LANES);
}

/* The draw reads a copy: the buffer's indices, then zeros. */
static void
expect_copy(unsigned unit, uint32_t count, uint32_t first, unsigned index_size)
{
   const unsigned size_B = count << index_size;
   const unsigned in_B = INDICES_B - (first << index_size);
   const uint8_t *copy = gpu.memory + unit * POLY_HEAP_UNIT_B;
   EXPECT(gpu.resolved[0] == count && gpu.resolved[1] == 1);
   EXPECT(gpu.resolved[2] == (uintptr_t)copy);
   EXPECT(gpu.resolved[3] == size_B && gpu.resolved[4] == 0);
   EXPECT(gpu.heap.bottom == unit + DIV_ROUND_UP(size_B, POLY_HEAP_UNIT_B));
   unsigned wrong = 0;
   for (unsigned i = 0; i < size_B; ++i) {
      wrong += copy[i] !=
               (i < in_B ? gpu.indices[(first << index_size) + i] : 0);
   }
   EXPECT(wrong == 0);
   EXPECT(!aborted());
}

/* The draw reads the buffer itself, as far as it goes. */
static void
expect_cut(uint32_t first, unsigned index_size)
{
   EXPECT(gpu.resolved[0] == (INDICES_B >> index_size) - first);
   EXPECT(gpu.resolved[1] == 1);
   EXPECT(gpu.resolved[2] == (uintptr_t)gpu.indices);
   EXPECT(gpu.resolved[3] == INDICES_B && gpu.resolved[4] == first);
   EXPECT(!aborted());
}

static void
test_indices_that_fit(void)
{
   for (unsigned index_size = INDEX_U8; index_size <= INDEX_U32; ++index_size) {
      const uint32_t count = (INDICES_B >> index_size) + 100;
      for (uint32_t first = 0; first <= 3; first += 3) {
         init(7);
         resolve(count, first, true, index_size);
         expect_copy(7, count, first, index_size);
         EXPECT(reset_heap() == NOTHING);

         /* Another draw takes its memory at the same time. */
         init(7);
         rival = 5;
         resolve(count, first, true, index_size);
         EXPECT(rival == 0);
         expect_copy(7 + 5, count, first, index_size);
         EXPECT(reset_heap() == NOTHING);
      }
   }

   /* A copy that takes the whole heap */
   init(0);
   resolve(HEAP_B / 4, 0, true, INDEX_U32);
   expect_copy(0, HEAP_B / 4, 0, INDEX_U32);
   EXPECT(reset_heap() == NOTHING);

   /* Triangles need 32 zeros at most. */
   init(0);
   resolve(UINT32_MAX, 0, false, INDEX_U32);
   expect_copy(0, INDICES_B / 4 + 32, 0, INDEX_U32);
   EXPECT(reset_heap() == NOTHING);
}

/* Points with room for a few zeros only: 32 of them. */
static void
test_indices_with_little_room(void)
{
   for (unsigned index_size = INDEX_U8; index_size <= INDEX_U32; ++index_size) {
      const uint32_t limit = (128u << 20) >> index_size;
      for (uint32_t first = 0; first <= 3; first += 3) {
         const uint32_t some = (INDICES_B >> index_size) - first + 32;

         /* Others use the heap: a larger one helps the next time. */
         init(HEAP_UNITS - 16);
         resolve(INDICES_B + 500, first, true, index_size);
         expect_copy(HEAP_UNITS - 16, some, first, index_size);
         EXPECT(reset_heap() == ROOM);

         /* Another draw is faster. */
         init(0);
         rival = HEAP_UNITS - 16;
         resolve(INDICES_B + 500, first, true, index_size);
         EXPECT(rival == 0);
         expect_copy(HEAP_UNITS - 16, some, first, index_size);
         EXPECT(reset_heap() == ROOM);

         /* The largest copy a workgroup may write */
         init(0);
         resolve(limit, first, true, index_size);
         expect_copy(0, some, first, index_size);
         EXPECT(reset_heap() == ROOM);

         /* Larger, and the same in a heap that has grown */
         const uint32_t counts[] = {limit + 1, 0x10000000, UINT32_MAX};
         for (unsigned i = 0; i < 2 * ARRAY_SIZE(counts); ++i) {
            init(0);
            if (i >= ARRAY_SIZE(counts))
               gpu.heap.size = 2048u << 20;
            resolve(counts[i % ARRAY_SIZE(counts)], first, true, index_size);
            expect_copy(0, some, first, index_size);

            /* The next draw of the pass still gets its memory. */
            const unsigned used = gpu.heap.bottom;
            resolve(100, first, true, index_size);
            expect_copy(used, 100, first, index_size);
            EXPECT(reset_heap() == SIZE);
         }
      }
   }
}

static void
test_indices_without_room(void)
{
   for (unsigned index_size = INDEX_U8; index_size <= INDEX_U32; ++index_size) {
      for (uint32_t first = 0; first <= 3; first += 3) {
         const uint32_t counts[] = {INDICES_B + 500, UINT32_MAX};
         for (unsigned i = 0; i < ARRAY_SIZE(counts); ++i) {
            for (unsigned points = 0; points < 2; ++points) {
               init(HEAP_UNITS - 1);
               resolve(counts[i], first, points, index_size);
               expect_cut(first, index_size);
               EXPECT(gpu.heap.bottom == HEAP_UNITS - 1);
               EXPECT(reset_heap() == ROOM);
            }
         }
      }
   }
}

/* Patches of 3 vertices with one output, and 6 words from the TCS: 16 bytes per
 * vertex and 32 per patch */
static void
setup_tess(uint32_t vertices, uint32_t instances, bool no_abort)
{
   gpu.tess = (struct poly_tess_params){
      .heap = (uintptr_t)&gpu.heap,
      .out_draws = (uintptr_t)gpu.draw,
      .input_patch_size = 3,
      .output_patch_size = 3,
      .tcs_stride_el = 6,
      .no_abort_on_overflow = no_abort,
   };
   gpu.command[0] = vertices;
   gpu.command[1] = instances;
   nir_builder b = begin("tessellation setup");
   libagx_tess_setup_indirect(
      &b, address(&b, &gpu.tess), address(&b, gpu.grids),
      address(&b, &gpu.vertex), address(&b, gpu.command), nir_imm_int64(&b, 0),
      nir_imm_int(&b, 0), nir_imm_int(&b, 0), nir_imm_int64(&b, 1),
      address(&b, &gpu.tcs_patches));
   run(&b, 1);
}

/* No stage of the draw runs: vertex, tessellation control, tessellator. */
static void
expect_no_patches(void)
{
   EXPECT(gpu.tess.nr_patches == 0 && gpu.draw[0] == 0);
   EXPECT(gpu.grids[0] == 0 && gpu.grids[6] == 0 && gpu.grids[12] == 0);
   EXPECT(gpu.tcs_patches == 0);
}

static void
test_tess_setup(void)
{
   init(3);
   setup_tess(30, 2, true);
   EXPECT(gpu.tess.nr_patches == 20 && gpu.vertex.verts_per_instance == 30);
   EXPECT(gpu.tess.tcs_buffer ==
          (uintptr_t)(gpu.memory + 3 * POLY_HEAP_UNIT_B));
   EXPECT(gpu.grids[0] == 30 && gpu.grids[1] == 2);
   EXPECT(gpu.grids[6] == 30 && gpu.grids[12] == 20);
   EXPECT(gpu.tcs_patches == 20);
   EXPECT(gpu.draw[0] == UNWRITTEN);
   EXPECT(gpu.heap.bottom == 3 + (30 * 2 * 16 + 20 * 32) / POLY_HEAP_UNIT_B);
   EXPECT(!aborted() && reset_heap() == NOTHING);

   /* Others use the heap. */
   init(HEAP_UNITS - 1);
   setup_tess(30, 2, true);
   expect_no_patches();
   EXPECT(!aborted() && reset_heap() == ROOM);

   /* The draw alone is too large. The others keep their memory. */
   const uint32_t draws[][2] = {{3000, 1}, {3, 1000}, {UINT32_MAX, UINT32_MAX}};
   for (unsigned i = 0; i < ARRAY_SIZE(draws); ++i) {
      init(3);
      setup_tess(draws[i][0], draws[i][1], true);
      expect_no_patches();
      EXPECT(gpu.heap.bottom == 3 && !aborted());
      setup_tess(3, 1, true);
      EXPECT(gpu.tess.nr_patches == 1 && gpu.tcs_patches == 1);
      EXPECT(!aborted() && reset_heap() == ROOM);
   }

   /* A driver that does not read the report still gets the abort. */
   init(3);
   setup_tess(3000, 1, false);
   expect_no_patches();
   EXPECT(aborted());
}

static void
write_tess_draw(uint64_t indices, bool no_abort)
{
   gpu.tess = (struct poly_tess_params){
      .heap = (uintptr_t)&gpu.heap,
      .out_draws = (uintptr_t)gpu.draw,
      .nr_patches = 5,
      .no_abort_on_overflow = no_abort,
   };
   gpu.total = indices;
   nir_builder b = begin("tessellated draw");
   hk_test_tess_write_draw(&b, address(&b, &gpu.tess), address(&b, &gpu.total));
   run(&b, 1);
}

static void
test_tess_indices(void)
{
   init(3);
   write_tess_draw(300, true);
   EXPECT(gpu.total == 300 && gpu.tess.nr_patches == 5);
   EXPECT(gpu.draw[0] == 300 && gpu.draw[1] == 1);
   EXPECT(gpu.draw[2] == 3 * POLY_HEAP_UNIT_B / 4);
   EXPECT(gpu.heap.bottom == 3 + 300 * 4 / POLY_HEAP_UNIT_B);
   EXPECT(!aborted() && reset_heap() == NOTHING);

   /* Others use the heap. */
   init(HEAP_UNITS - 1);
   write_tess_draw(300, true);
   EXPECT(gpu.total == 0 && gpu.tess.nr_patches == 0 && gpu.draw[0] == 0);
   EXPECT(!aborted() && reset_heap() == ROOM);

   /* The draw alone is too large. The others keep their memory. */
   const uint64_t totals[] = {HEAP_B / 4 + 1, UINT32_MAX, UINT64_C(1) << 40};
   for (unsigned i = 0; i < ARRAY_SIZE(totals); ++i) {
      init(3);
      write_tess_draw(totals[i], true);
      EXPECT(gpu.total == 0 && gpu.tess.nr_patches == 0 && gpu.draw[0] == 0);
      EXPECT(gpu.heap.bottom == 3 && !aborted());
      write_tess_draw(300, true);
      EXPECT(gpu.draw[0] == 300);
      EXPECT(!aborted() && reset_heap() == ROOM);
   }

   /* A driver that does not read the report still gets the abort. */
   init(3);
   write_tess_draw(HEAP_B, false);
   EXPECT(gpu.draw[0] == 0 && aborted());
}

/* libagx_write_adj_indices_indirect() must subtract `first` from
 * `index_buffer_range_el` (via poly_index_buffer / poly_index_buffer_range_el)
 * so out-of-bounds indices read 0 instead of reading past the index buffer. */
static void
test_adj_indices_indirect_first_bounds(void)
{
   static const unsigned tri_adj_src[6] = {0, 2, 4, 6, 8, 10};
   const uint32_t vtx_off = 100u;

   for (unsigned index_size_B = 1; index_size_B <= 4; index_size_B <<= 1) {
      const uint32_t range_el = 8u; /* 8..32 B, strictly within INDICES_B */
      const uint32_t range_B = range_el * index_size_B;
      const uint32_t firsts[] = {0u, 4u, 7u, 8u, 20u};

      for (unsigned fi = 0; fi < ARRAY_SIZE(firsts); ++fi) {
         const uint32_t first = firsts[fi];
         init(0);
         memset(gpu.adj_out, 0xff, sizeof(gpu.adj_out));

         /* Fill the in-bounds region with distinct values and poison any
          * trailing bytes in gpu.indices. */
         for (uint32_t k = 0; k < range_el; ++k) {
            const uint32_t val = 10u + k;
            memcpy(gpu.indices + k * index_size_B, &val, index_size_B);
         }
         if (range_B < INDICES_B)
            memset(gpu.indices + range_B, 0xee, INDICES_B - range_B);

         /* Guard everything past the declared index_buffer_range_el. */
         adj_oob_lo = (uintptr_t)(gpu.indices + range_B);
         adj_oob_hi = (uintptr_t)(gpu.indices + INDICES_B);

         nir_builder b = begin("adj indices indirect bounds");
         hk_test_adj_indices_indirect_emit(
            &b, address(&b, gpu.adj_out), nir_imm_int(&b, 6),
            nir_imm_int(&b, first), nir_imm_int(&b, vtx_off),
            address(&b, gpu.indices), nir_imm_int(&b, range_el),
            nir_imm_int(&b, index_size_B),
            nir_imm_int(&b, MESA_PRIM_TRIANGLES_ADJACENCY),
            nir_imm_int(&b, 1), nir_load_subgroup_invocation(&b));
         run(&b, 6);

         adj_oob_lo = adj_oob_hi = 0;

         for (unsigned i = 0; i < 6; ++i) {
            const uint32_t src = tri_adj_src[i];
            const bool in_bounds = first < range_el && src < range_el - first;
            const uint32_t expected =
               vtx_off + (in_bounds ? (10u + first + src) : 0u);
            EXPECT(gpu.adj_out[i] == expected);
         }
      }
   }

   /* Non-indexed path (index_size_B == 0) still emits first + src. */
   init(0);
   memset(gpu.adj_out, 0xff, sizeof(gpu.adj_out));
   nir_builder b = begin("adj indices indirect non-indexed");
   hk_test_adj_indices_indirect_emit(
      &b, address(&b, gpu.adj_out), nir_imm_int(&b, 6), nir_imm_int(&b, 5),
      nir_imm_int(&b, 999), nir_imm_int64(&b, 0), nir_imm_int(&b, 0),
      nir_imm_int(&b, 0), nir_imm_int(&b, MESA_PRIM_TRIANGLES_ADJACENCY),
      nir_imm_int(&b, 1), nir_load_subgroup_invocation(&b));
   run(&b, 6);
   for (unsigned i = 0; i < 6; ++i)
      EXPECT(gpu.adj_out[i] == 5u + tri_adj_src[i]);

   /* Byte offset `first * index_size_B` at or beyond 4 GiB must not wrap in
    * 32-bit arithmetic inside poly_index_buffer(). */
   static const struct {
      uint32_t index_size_B;
      uint32_t first;
      uint32_t range_el;
   } high_cases[] = {
      {4u, 0x40000000u, 0x40000008u}, /* 4 GiB byte offset (u32) */
      {2u, 0x80000000u, 0x80000008u}, /* 4 GiB byte offset (u16) */
      {4u, 0x80000001u, 0x80000009u}, /* >8 GiB byte offset (u32) */
      {1u, 0xfffffff0u, 0xfffffff8u}, /* near UINT32_MAX control (u8) */
      {4u, 0x40000008u, 0x40000008u}, /* OOB at >4 GiB -> ro_sink */
   };

   for (unsigned ci = 0; ci < ARRAY_SIZE(high_cases); ++ci) {
      const uint32_t index_size_B = high_cases[ci].index_size_B;
      const uint32_t first = high_cases[ci].first;
      const uint32_t range_el = high_cases[ci].range_el;
      const uint32_t avail_el = first < range_el ? (range_el - first) : 0u;
      const uint32_t avail_B = avail_el * index_size_B;
      const uint64_t base_addr =
         (uint64_t)(uintptr_t)gpu.indices - (uint64_t)first * index_size_B;

      init(0);
      memset(gpu.adj_out, 0xff, sizeof(gpu.adj_out));

      for (uint32_t k = 0; k < avail_el; ++k) {
         const uint32_t val = 20u + k;
         memcpy(gpu.indices + k * index_size_B, &val, index_size_B);
      }
      if (avail_B < INDICES_B)
         memset(gpu.indices + avail_B, 0xee, INDICES_B - avail_B);

      adj_oob_lo = (uintptr_t)(gpu.indices + avail_B);
      adj_oob_hi = (uintptr_t)(gpu.indices + INDICES_B);

      nir_builder hb = begin("adj indices indirect >4GiB offset");
      hk_test_adj_indices_indirect_emit(
         &hb, address(&hb, gpu.adj_out), nir_imm_int(&hb, 6),
         nir_imm_int(&hb, first), nir_imm_int(&hb, vtx_off),
         nir_imm_int64(&hb, base_addr), nir_imm_int(&hb, range_el),
         nir_imm_int(&hb, index_size_B),
         nir_imm_int(&hb, MESA_PRIM_TRIANGLES_ADJACENCY), nir_imm_int(&hb, 1),
         nir_load_subgroup_invocation(&hb));
      run(&hb, 6);

      adj_oob_lo = adj_oob_hi = 0;

      for (unsigned i = 0; i < 6; ++i) {
         const uint32_t src = tri_adj_src[i];
         const bool in_bounds = src < avail_el;
         const uint32_t expected = vtx_off + (in_bounds ? (20u + src) : 0u);
         EXPECT(gpu.adj_out[i] == expected);
      }
   }
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_indices_that_fit();
   test_indices_with_little_room();
   test_indices_without_room();
   test_tess_setup();
   test_tess_indices();
   test_adj_indices_indirect_first_bounds();
   glsl_type_singleton_decref();

   if (failures) {
      printf("FAIL hk_heap_overflow_draws: %u checks\n", failures);
      return 1;
   }
   puts("PASS hk_heap_overflow_draws");
   return 0;
}
