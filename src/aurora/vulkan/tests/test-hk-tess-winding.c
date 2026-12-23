/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The tessellator writes triangles with the requested winding (issue #3741).
 *
 * The hardware reads its index buffer directly and a geometry stage reads it
 * with poly_load_tes_index(). Both must see the same three vertices in the same
 * order, or the last provoking vertex depends on whether there is a geometry
 * stage. This runs the NIR of the tessellator on memory whose GPU address is
 * its CPU address.
 */

#include <stdalign.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "poly/cl/libpoly.h"
#include "poly/geometry.h"
#include "poly/tessellator.h"

#include "hk_nir_eval_test.h"
#include "hk_test_tessellator.h"

#define PATCHES      2
#define FACTORS      6
#define MAX_POINTS   2048
#define MAX_INDICES  8192
#define SCRATCH_SIZE 4096
#define UNWRITTEN    0xffffffffu

static struct {
   struct poly_tess_params params;
   struct poly_heap heap;
   uint32_t draw[5];
   uint32_t counts[PATCHES];
   uint32_t coord_allocs[PATCHES];
   float factors[PATCHES][FACTORS];
   uint32_t loaded;
   uint32_t indices[MAX_INDICES + 1];
   alignas(16) struct poly_tess_point points[MAX_POINTS];
} gpu;

static uint8_t scratch[SCRATCH_SIZE];

static void *
gpu_ptr(uint64_t addr, size_t size)
{
   const uint64_t base = (uintptr_t)&gpu;
   HK_EVAL_CHECK(addr >= base && addr - base <= sizeof(gpu) - size);
   return (void *)(uintptr_t)addr;
}

static void *
scratch_ptr(uint64_t offset, size_t size)
{
   HK_EVAL_CHECK(offset <= sizeof(scratch) - size);
   return scratch + offset;
}

static bool
eval_intrinsic(struct hk_eval_env *env, nir_intrinsic_instr *intr)
{
   uint64_t *def = nir_intrinsic_infos[intr->intrinsic].has_dest
                      ? env->ssa[intr->def.index]
                      : NULL;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_tess_param_buffer_poly:
      def[0] = (uintptr_t)&gpu.params;
      return true;

   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_scratch: {
      const unsigned size = intr->def.bit_size / 8;
      const unsigned total = size * intr->def.num_components;
      const uint64_t addr = hk_eval_read_ssa(env, intr->src[0].ssa, 0);
      const uint8_t *src = intr->intrinsic == nir_intrinsic_load_scratch
                              ? scratch_ptr(addr, total)
                              : gpu_ptr(addr, total);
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
      const unsigned total = size * value->num_components;
      const uint64_t addr = hk_eval_read_ssa(env, intr->src[1].ssa, 0);
      uint8_t *dst = intr->intrinsic == nir_intrinsic_store_scratch
                        ? scratch_ptr(addr, total)
                        : gpu_ptr(addr, total);
      u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
         const uint64_t word = hk_eval_read_ssa(env, value, c);
         memcpy(dst + c * size, &word, size);
      }
      return true;
   }

   case nir_intrinsic_global_atomic: {
      HK_EVAL_CHECK(nir_intrinsic_atomic_op(intr) == nir_atomic_op_iadd);
      HK_EVAL_CHECK(intr->def.bit_size == 32);
      uint32_t *dst = gpu_ptr(hk_eval_read_ssa(env, intr->src[0].ssa, 0), 4);
      def[0] = *dst;
      *dst += (uint32_t)hk_eval_read_ssa(env, intr->src[1].ssa, 0);
      return true;
   }

   /* One invocation runs at a time. */
   case nir_intrinsic_barrier:
      return true;

   default:
      return false;
   }
}

static void
run(nir_shader *s, unsigned x, unsigned y)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   struct hk_eval_env env = {
      .ssa = calloc(impl->ssa_alloc + 1, sizeof(uint64_t[4])),
      .num_ssa = impl->ssa_alloc + 1,
      .gid = {x, y, 0},
      .intrinsic = eval_intrinsic,
   };
   HK_EVAL_CHECK(env.ssa);
   nir_block *prev = NULL;
   hk_eval_cf_list(&env, &impl->body, &prev);
   free(env.ssa);
}

static void
optimize(nir_shader *s)
{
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
   nir_index_ssa_defs(nir_shader_get_entrypoint(s));
}

static const nir_shader_compiler_options options = {0};

/* Invocation (patch, mode) */
static nir_shader *
build_tessellator(bool quads)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "tessellator");
   nir_def *id = nir_load_global_invocation_id(&b, 32);
   nir_def *p = nir_load_tess_param_buffer_poly(&b);

   if (quads)
      hk_test_tess_quad(&b, p, nir_channel(&b, id, 0), nir_channel(&b, id, 1));
   else
      hk_test_tess_tri(&b, p, nir_channel(&b, id, 0), nir_channel(&b, id, 1));

   optimize(b.shader);
   return b.shader;
}

/* What the evaluation shader does in front of a geometry stage. Invocation
 * (index, 0) */
static nir_shader *
build_load_index(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "evaluation shader index");
   nir_def *id = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *index =
      poly_load_tes_index(&b, nir_load_tess_param_buffer_poly(&b), id);
   nir_store_global(&b, index, nir_imm_int64(&b, (uintptr_t)&gpu.loaded),
                    .write_mask = 1);
   optimize(b.shader);
   return b.shader;
}

/* Tessellate both patches and return the number of indices. */
static unsigned
tessellate(nir_shader *tessellator, enum poly_tess_partitioning partitioning,
           const float factors[FACTORS], bool ccw)
{
   memset(&gpu, 0, sizeof(gpu));
   memset(gpu.indices, 0xff, sizeof(gpu.indices));

   /* The outer factors of the second patch are in reverse. */
   for (unsigned i = 0; i < FACTORS; ++i) {
      gpu.factors[0][i] = factors[i];
      gpu.factors[1][i] = factors[i < 4 ? 3 - i : i];
   }

   gpu.heap = (struct poly_heap){
      .base = (uintptr_t)gpu.points,
      .size = sizeof(gpu.points),
   };
   gpu.params = (struct poly_tess_params){
      .heap = (uintptr_t)&gpu.heap,
      .patch_coord_buffer = (uintptr_t)gpu.points,
      .coord_allocs = (uintptr_t)gpu.coord_allocs,
      .out_draws = (uintptr_t)gpu.draw,
      .tcs_buffer = (uintptr_t)gpu.factors,
      .counts = (uintptr_t)gpu.counts,
      .index_buffer = (uintptr_t)gpu.indices,
      .tcs_stride_el = FACTORS,
      .patches_per_instance = PATCHES,
      .nr_patches = PATCHES,
      .partitioning = partitioning,
      .ccw = ccw,
   };

   for (unsigned patch = 0; patch < PATCHES; ++patch)
      run(tessellator, patch, POLY_TESS_MODE_COUNT);

   /* Inclusive prefix sum, as libagx_prefix_sum_tess() */
   for (unsigned patch = 1; patch < PATCHES; ++patch)
      gpu.counts[patch] += gpu.counts[patch - 1];

   const unsigned count = gpu.counts[PATCHES - 1];
   HK_EVAL_CHECK(count && count % 3 == 0 && count <= MAX_INDICES);

   for (unsigned patch = 0; patch < PATCHES; ++patch)
      run(tessellator, patch, POLY_TESS_MODE_WITH_COUNTS);

   for (unsigned i = 0; i < count; ++i)
      HK_EVAL_CHECK(gpu.indices[i] != UNWRITTEN);
   HK_EVAL_CHECK(gpu.indices[count] == UNWRITTEN);
   return count;
}

static struct poly_tess_point
point(uint32_t index)
{
   const unsigned patch = index / POLY_TES_PATCH_ID_STRIDE;
   HK_EVAL_CHECK(patch < PATCHES);
   const unsigned el =
      gpu.coord_allocs[patch] + index % POLY_TES_PATCH_ID_STRIDE;
   HK_EVAL_CHECK(el < MAX_POINTS);
   return gpu.points[el];
}

/* Every triangle turns the same way in the (u, v) domain. u to the right and v
 * down, a positive area is clockwise. */
static void
check_winding(unsigned count, bool ccw)
{
   for (unsigned i = 0; i < count; i += 3) {
      const struct poly_tess_point a = point(gpu.indices[i + 0]);
      const struct poly_tess_point b = point(gpu.indices[i + 1]);
      const struct poly_tess_point c = point(gpu.indices[i + 2]);
      const int64_t area = ((int64_t)b.u - a.u) * ((int64_t)c.v - a.v) -
                           ((int64_t)c.u - a.u) * ((int64_t)b.v - a.v);
      HK_EVAL_CHECK(ccw ? area < 0 : area > 0);
   }
}

static void
check_geometry_stage(nir_shader *load_index, unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      run(load_index, i, 0);
      HK_EVAL_CHECK(gpu.loaded == gpu.indices[i]);
   }
}

int
main(void)
{
   static const float cases[][FACTORS] = {
      {1, 1, 1, 1, 1, 1},
      {2, 2, 2, 2, 2, 2},
      {3, 3, 3, 3, 3, 3},
      {4, 4, 4, 4, 5, 3},
      {1, 2, 3, 4, 3, 7},
      {5, 3, 1, 6, 8, 4},
      {7, 2, 5, 4, 4, 9},
      {2.5f, 3.5f, 6.25f, 1.5f, 3.75f, 8.5f},
      {13, 9, 16, 11, 15, 14},
   };
   static uint32_t clockwise[MAX_INDICES];

   glsl_type_singleton_init_or_ref();
   nir_shader *load_index = build_load_index();
   unsigned triangles = 0;

   for (unsigned quads = 0; quads < 2; ++quads) {
      nir_shader *tessellator = build_tessellator(quads);

      for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
         for (unsigned p = POLY_TESS_PARTITIONING_FRACTIONAL_ODD;
              p <= POLY_TESS_PARTITIONING_INTEGER; ++p) {
            const unsigned count = tessellate(tessellator, p, cases[c], false);
            check_winding(count, false);
            check_geometry_stage(load_index, count);
            memcpy(clockwise, gpu.indices, count * sizeof(uint32_t));

            HK_EVAL_CHECK(tessellate(tessellator, p, cases[c], true) == count);
            check_winding(count, true);
            check_geometry_stage(load_index, count);

            /* The winding does not change the first vertex. */
            for (unsigned i = 0; i < count; i += 3) {
               HK_EVAL_CHECK(gpu.indices[i + 0] == clockwise[i + 0]);
               HK_EVAL_CHECK(gpu.indices[i + 1] == clockwise[i + 2]);
               HK_EVAL_CHECK(gpu.indices[i + 2] == clockwise[i + 1]);
            }
            triangles += count / 3;
         }
      }
      ralloc_free(tessellator);
   }

   ralloc_free(load_index);
   glsl_type_singleton_decref();
   printf("PASS hk_tess_winding: %u triangles\n", triangles);
   return 0;
}
