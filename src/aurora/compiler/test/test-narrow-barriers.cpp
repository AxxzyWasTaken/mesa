/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <cstring>
#include <gtest/gtest.h>
#include "agx3_pack.h"
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

static nir_builder
compute_shader(const char *name, unsigned wx, unsigned wy = 1, unsigned wz = 1)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.workgroup_size[0] = wx;
   b.shader->info.workgroup_size[1] = wy;
   b.shader->info.workgroup_size[2] = wz;
   return b;
}

static nir_intrinsic_instr *
emit_barrier(nir_builder *b, nir_variable_mode modes, mesa_scope exec,
             mesa_scope mem)
{
   nir_intrinsic_instr *barrier = nir_barrier(b);
   nir_intrinsic_set_execution_scope(barrier, exec);
   nir_intrinsic_set_memory_scope(barrier, mem);
   nir_intrinsic_set_memory_semantics(barrier, mem == SCOPE_NONE
      ? (nir_memory_semantics)0 : NIR_MEMORY_ACQ_REL);
   nir_intrinsic_set_memory_modes(barrier, modes);
   return barrier;
}

static void
collect_barrier_exec_scopes(nir_shader *s, mesa_scope *out, unsigned n)
{
   unsigned i = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_barrier &&
                i < n)
               out[i++] =
                  nir_intrinsic_execution_scope(nir_instr_as_intrinsic(instr));
         }
      }
   }
   ASSERT_EQ(i, n);
}

TEST(NarrowBarriers, SingleSubgroupWorkgroupAndPreservesGlobal)
{
   for (unsigned width : {32u, 8u, 64u}) {
      nir_builder b = compute_shader("single-subgroup", width);
      nir_intrinsic_instr *shared =
         emit_barrier(&b, nir_var_mem_shared, SCOPE_WORKGROUP, SCOPE_WORKGROUP);
      nir_intrinsic_instr *exec =
         emit_barrier(&b, (nir_variable_mode)0, SCOPE_WORKGROUP, SCOPE_NONE);
      nir_intrinsic_instr *mem_only_shared =
         emit_barrier(&b, nir_var_mem_shared, SCOPE_NONE, SCOPE_WORKGROUP);
      nir_intrinsic_instr *device = emit_barrier(
         &b, (nir_variable_mode)(nir_var_mem_shared | nir_var_mem_global),
         SCOPE_WORKGROUP, SCOPE_WORKGROUP);

      const bool narrows = width <= 32;
      EXPECT_EQ(agx_nir_narrow_single_subgroup_barriers(b.shader), narrows);
      nir_validate_shader(b.shader, "single-subgroup");

      const mesa_scope expect = narrows ? SCOPE_SUBGROUP : SCOPE_WORKGROUP;
      EXPECT_EQ(nir_intrinsic_execution_scope(shared), expect);
      EXPECT_EQ(nir_intrinsic_memory_scope(shared), expect);
      EXPECT_EQ(nir_intrinsic_execution_scope(exec), expect);
      EXPECT_EQ(nir_intrinsic_memory_scope(exec), SCOPE_NONE);
      EXPECT_EQ(nir_intrinsic_execution_scope(mem_only_shared), SCOPE_NONE);
      EXPECT_EQ(nir_intrinsic_memory_scope(mem_only_shared), expect);
      EXPECT_EQ(nir_intrinsic_execution_scope(device), SCOPE_WORKGROUP);
      EXPECT_EQ(nir_intrinsic_memory_scope(device), SCOPE_WORKGROUP);
      ralloc_free(b.shader);
   }

   /* Variable workgroup sizes must not be narrowed. */
   nir_builder var = compute_shader("variable-wg", 16);
   var.shader->info.workgroup_size_variable = true;
   nir_intrinsic_instr *bar =
      emit_barrier(&var, nir_var_mem_shared, SCOPE_WORKGROUP, SCOPE_WORKGROUP);
   EXPECT_FALSE(agx_nir_narrow_single_subgroup_barriers(var.shader));
   EXPECT_EQ(nir_intrinsic_execution_scope(bar), SCOPE_WORKGROUP);
   EXPECT_EQ(nir_intrinsic_memory_scope(bar), SCOPE_WORKGROUP);
   ralloc_free(var.shader);
}

static nir_def *
load_shared_word(nir_builder *b, nir_def *addr)
{
   nir_def *value = nir_load_shared(b, 1, 32, addr);
   nir_intrinsic_set_align(nir_def_as_intrinsic(value), 4, 0);
   return value;
}

static void
store_shared_word(nir_builder *b, nir_def *value, nir_def *addr)
{
   nir_intrinsic_set_align(nir_store_shared(b, value, addr), 4, 0);
}

static void
store_global_word(nir_builder *b, nir_def *value, nir_def *addr)
{
   nir_intrinsic_set_align(nir_store_global(b, value, addr), 4, 0);
}

static nir_shader *
build_reduction_shader(unsigned first_off)
{
   nir_builder b = compute_shader("reduction", 64);
   b.shader->info.shared_size = 256;
   nir_def *t = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *addr = nir_u2u16(&b, nir_ishl_imm(&b, t, 2));
   store_shared_word(&b, t, addr);
   emit_barrier(&b, nir_var_mem_shared, SCOPE_WORKGROUP, SCOPE_WORKGROUP);
   for (unsigned off : {first_off, 16u}) {
      nir_push_if(&b, nir_ult_imm(&b, t, off));
      nir_def *other = load_shared_word(&b, nir_u2u16(&b, nir_ishl_imm(&b, nir_iadd_imm(&b, t, off), 2)));
      nir_def *mine = load_shared_word(&b, addr);
      store_shared_word(&b, nir_iadd(&b, mine, other), addr);
      nir_pop_if(&b, NULL);
      emit_barrier(&b, nir_var_mem_shared, SCOPE_WORKGROUP, SCOPE_WORKGROUP);
   }
   nir_push_if(&b, nir_ieq_imm(&b, t, 0));
   nir_def *sum =
      load_shared_word(&b, nir_imm_intN_t(&b, 0, 16));
   store_global_word(&b, sum, nir_imm_int64(&b, 0));
   nir_pop_if(&b, NULL);
   return b.shader;
}

TEST(NarrowBarriers, Subgroup0ReductionTail)
{
   nir_shader *s = build_reduction_shader(32);
   EXPECT_TRUE(agx_nir_narrow_subgroup0_barriers(s));
   nir_validate_shader(s, "reduction-32");
   mesa_scope scopes[3];
   collect_barrier_exec_scopes(s, scopes, 3);
   EXPECT_EQ(scopes[0], SCOPE_WORKGROUP);
   EXPECT_EQ(scopes[1], SCOPE_SUBGROUP);
   EXPECT_EQ(scopes[2], SCOPE_SUBGROUP);
   ralloc_free(s);

   /* With first_off == 48, lanes 32..47 access shared memory in gap 1, so the
    * second barrier must stay SCOPE_WORKGROUP while the final barrier (between
    * t < 16 and t == 0) narrows safely. */
   s = build_reduction_shader(48);
   EXPECT_TRUE(agx_nir_narrow_subgroup0_barriers(s));
   nir_validate_shader(s, "reduction-48");
   collect_barrier_exec_scopes(s, scopes, 3);
   EXPECT_EQ(scopes[0], SCOPE_WORKGROUP);
   EXPECT_EQ(scopes[1], SCOPE_WORKGROUP);
   EXPECT_EQ(scopes[2], SCOPE_SUBGROUP);
   ralloc_free(s);
}

TEST(NarrowBarriers, Subgroup0MergedPhasePreservesCrossSubgroupHazard)
{
   /* Gap 0: all 64 lanes write shared memory.
    * Barrier 0: followed by empty gap 1 (no shared ops) -> narrows & merges
    *            gap 0's `outside = true` into the active phase.
    * Barrier 1: followed by gap 2 where all 64 lanes read shared memory ->
    *            MUST stay SCOPE_WORKGROUP because merged phase has outside! */
   nir_builder b = compute_shader("merged-phase-hazard", 64);
   b.shader->info.shared_size = 256;
   nir_def *t = nir_load_local_invocation_index(&b);
   nir_def *addr = nir_u2u16(&b, nir_ishl_imm(&b, t, 2));
   store_shared_word(&b, t, addr);
   emit_barrier(&b, nir_var_mem_shared, SCOPE_WORKGROUP, SCOPE_WORKGROUP);
   /* Empty gap 1 */
   emit_barrier(&b, nir_var_mem_shared, SCOPE_WORKGROUP, SCOPE_WORKGROUP);
   nir_def *other = load_shared_word(&b, nir_u2u16(&b, nir_ishl_imm(&b, nir_isub(&b, nir_imm_int(&b, 63), t), 2)));
   store_global_word(&b, other, nir_imm_int64(&b, 0));

   EXPECT_TRUE(agx_nir_narrow_subgroup0_barriers(b.shader));
   nir_validate_shader(b.shader, "merged-phase-hazard");
   mesa_scope scopes[2];
   collect_barrier_exec_scopes(b.shader, scopes, 2);
   EXPECT_EQ(scopes[0], SCOPE_SUBGROUP);
   EXPECT_EQ(scopes[1], SCOPE_WORKGROUP);
   ralloc_free(b.shader);
}

TEST(NarrowBarriers, Subgroup0OtherMemoryOrdered)
{
   /* 0: mutable load_global -> MUST keep SCOPE_WORKGROUP
    * 1: aliased NonWritable|CanReorder load_global (no RESTRICT) -> MUST keep
    *    SCOPE_WORKGROUP because lane 63 may write aliased memory after barrier
    * 2: restrict NonWritable|CanReorder|Restrict load_global -> narrows
    * 3: load_global_constant (no RESTRICT needed) -> narrows
    * 4: load_ubo (no RESTRICT needed) -> narrows */
   for (unsigned mode = 0; mode < 5; ++mode) {
      SCOPED_TRACE(mode);
      nir_builder b = compute_shader("other-mem-order", 64);
      b.shader->info.shared_size = 4;
      nir_def *t = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *flag = NULL;
      if (mode == 3) {
         flag = nir_load_global_constant(&b, 1, 32, nir_imm_int64(&b, 0),
                                         .align_mul = 4);
      } else if (mode == 4) {
         flag = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                             .align_mul = 4, .range = 4);
      } else {
         flag = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0));
         nir_intrinsic_set_align(nir_def_as_intrinsic(flag), 4, 0);
         if (mode == 1) {
            nir_intrinsic_set_access(
               nir_def_as_intrinsic(flag),
               (gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                     ACCESS_CAN_REORDER));
         } else if (mode == 2) {
            nir_intrinsic_set_access(
               nir_def_as_intrinsic(flag),
               (gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                     ACCESS_CAN_REORDER | ACCESS_RESTRICT));
         }
      }
      emit_barrier(&b, nir_var_mem_shared, SCOPE_WORKGROUP, SCOPE_WORKGROUP);
      nir_push_if(&b, nir_ieq_imm(&b, t, 63));
      store_global_word(&b, nir_imm_int(&b, 1), nir_imm_int64(&b, 0));
      nir_pop_if(&b, NULL);
      store_global_word(&b, flag, nir_imm_int64(&b, 4));

      agx_nir_narrow_subgroup0_barriers(b.shader);
      nir_validate_shader(b.shader, "other-mem-order");
      mesa_scope scope;
      collect_barrier_exec_scopes(b.shader, &scope, 1);
      EXPECT_EQ(scope, mode >= 2 ? SCOPE_SUBGROUP : SCOPE_WORKGROUP);
      ralloc_free(b.shader);
   }
}

TEST(NarrowBarriers, Subgroup0RefusesUnsafeShapes)
{
   /* 0: memory-only global fence next to shared barrier
    * 1: memory-only shared fence next to shared barrier
    * 2: subgroup barrier next to workgroup barrier
    * 3: barrier inside a loop
    * 4: barrier inside a divergent if
    * 5: 2D workgroup using local_invocation_id.x (not 1D local index!) */
   for (unsigned shape = 0; shape < 6; ++shape) {
      nir_builder b = compute_shader("refusals", shape == 5 ? 32 : 64,
                                     shape == 5 ? 2 : 1);
      b.shader->info.shared_size = 256;
      nir_def *t = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *addr = nir_u2u16(&b, nir_ishl_imm(&b, t, 2));

      if (shape == 0) {
         store_shared_word(&b, t, addr);
         emit_barrier(&b, nir_var_mem_ssbo, SCOPE_NONE, SCOPE_DEVICE);
         emit_barrier(&b, nir_var_mem_shared, SCOPE_WORKGROUP, SCOPE_WORKGROUP);
      } else if (shape == 1) {
         store_shared_word(&b, t, addr);
         emit_barrier(&b, nir_var_mem_shared, SCOPE_NONE, SCOPE_WORKGROUP);
         emit_barrier(&b, nir_var_mem_shared, SCOPE_WORKGROUP, SCOPE_WORKGROUP);
      } else if (shape == 2) {
         store_shared_word(&b, t, addr);
         emit_barrier(&b, nir_var_mem_shared, SCOPE_SUBGROUP, SCOPE_SUBGROUP);
         emit_barrier(&b, nir_var_mem_shared, SCOPE_WORKGROUP, SCOPE_WORKGROUP);
      } else if (shape == 3) {
         nir_loop *loop = nir_push_loop(&b);
         nir_push_if(&b, nir_ieq_imm(&b, t, 0));
         store_shared_word(&b, t, addr);
         nir_pop_if(&b, NULL);
         emit_barrier(&b, nir_var_mem_shared, SCOPE_WORKGROUP, SCOPE_WORKGROUP);
         nir_jump(&b, nir_jump_break);
         nir_pop_loop(&b, loop);
      } else if (shape == 4) {
         nir_push_if(&b, nir_ult_imm(&b, t, 32));
         store_shared_word(&b, t, addr);
         emit_barrier(&b, nir_var_mem_shared, SCOPE_WORKGROUP, SCOPE_WORKGROUP);
         nir_pop_if(&b, NULL);
      } else {
         /* 32x2 workgroup: local_invocation_id.x < 32 holds for BOTH
          * subgroup 0 (y=0) and subgroup 1 (y=1), so must NOT narrow! */
         nir_push_if(&b, nir_ult_imm(&b, t, 32));
         store_shared_word(&b, t, addr);
         nir_pop_if(&b, NULL);
         emit_barrier(&b, nir_var_mem_shared, SCOPE_WORKGROUP, SCOPE_WORKGROUP);
         nir_push_if(&b, nir_ult_imm(&b, t, 32));
         nir_def *v = load_shared_word(&b, addr);
         store_global_word(&b, v, nir_imm_int64(&b, 0));
         nir_pop_if(&b, NULL);
      }

      EXPECT_FALSE(agx_nir_narrow_subgroup0_barriers(b.shader))
         << "shape=" << shape;
      nir_validate_shader(b.shader, "refusals");
      ralloc_free(b.shader);
   }
}

TEST(NarrowBarriers, Subgroup0Linearized2DAnd3DLocalId)
{
   /* 2D 16x16x1 reduction using imadshl_agx(lid.x, 1, lid.y, 4) (lowered form
    * of gl_LocalInvocationIndex / HLSL SV_GroupIndex). Barriers after tid < 32
    * and tid < 16 must narrow while the initial full-workgroup barrier stays
    * SCOPE_WORKGROUP. */
   for (unsigned mode = 0; mode < 6; ++mode) {
      const bool is_3d = mode == 2;
      nir_builder b = is_3d ? compute_shader("linear-3d", 8, 8, 4)
                            : compute_shader("linear-2d", 16, 16, 1);
      b.shader->info.shared_size = 1024;
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *lx = nir_channel(&b, lid, 0);
      nir_def *ly = nir_channel(&b, lid, 1);
      nir_def *lz = nir_channel(&b, lid, 2);
      nir_def *t = NULL;
      if (mode == 0) {
         t = nir_imadshl_agx(&b, lx, nir_imm_int(&b, 1), ly, nir_imm_int(&b, 4));
      } else if (mode == 1) {
         t = nir_ior(&b, lx, nir_ishl_imm(&b, ly, 4));
      } else if (mode == 2) {
         nir_def *yz = nir_imadshl_agx(&b, ly, nir_imm_int(&b, 1), lz,
                                       nir_imm_int(&b, 3));
         t = nir_imadshl_agx(&b, lx, nir_imm_int(&b, 1), yz, nir_imm_int(&b, 3));
      } else if (mode == 3) {
         /* Wrong stride (4 instead of 16): even tid < 16 reaches y=3 (subgroup 1)! */
         t = nir_imadshl_agx(&b, lx, nir_imm_int(&b, 1), ly, nir_imm_int(&b, 2));
      } else if (mode == 4) {
         /* Transposed (ly + lx * 16): tid < 32 covers x=0..1 across all y=0..15! */
         t = nir_imadshl_agx(&b, ly, nir_imm_int(&b, 1), lx, nir_imm_int(&b, 4));
      } else {
         /* Half stride (8 instead of 16): t < 32 reaches y=2..3 (subgroup 1,
          * must stay SCOPE_WORKGROUP), while t < 16 forces y<=1 so true linear
          * tid <= 31 (provably subgroup 0, narrows to SCOPE_SUBGROUP). */
         t = nir_imadshl_agx(&b, lx, nir_imm_int(&b, 1), ly, nir_imm_int(&b, 3));
      }
      nir_def *addr = nir_u2u16(&b, nir_ishl_imm(&b, t, 2));
      store_shared_word(&b, t, addr);
      emit_barrier(&b, nir_var_mem_shared, SCOPE_WORKGROUP, SCOPE_WORKGROUP);
      for (unsigned off : {32u, 16u}) {
         nir_push_if(&b, nir_ult_imm(&b, t, off));
         nir_def *other = load_shared_word(
            &b, nir_u2u16(&b, nir_ishl_imm(&b, nir_iadd_imm(&b, t, off), 2)));
         nir_def *mine = load_shared_word(&b, addr);
         store_shared_word(&b, nir_iadd(&b, mine, other), addr);
         nir_pop_if(&b, NULL);
         emit_barrier(&b, nir_var_mem_shared, SCOPE_WORKGROUP, SCOPE_WORKGROUP);
      }
      nir_push_if(&b, nir_ieq_imm(&b, t, 0));
      nir_def *sum = load_shared_word(&b, nir_imm_intN_t(&b, 0, 16));
      store_global_word(&b, sum, nir_imm_int64(&b, 0));
      nir_pop_if(&b, NULL);

      const bool expect_narrow_32 = mode < 3;
      const bool expect_narrow_16 = mode < 3 || mode == 5;
      EXPECT_EQ(agx_nir_narrow_subgroup0_barriers(b.shader), expect_narrow_16)
         << "mode=" << mode;
      nir_validate_shader(b.shader, "linear-local-id");
      mesa_scope scopes[3];
      collect_barrier_exec_scopes(b.shader, scopes, 3);
      EXPECT_EQ(scopes[0], SCOPE_WORKGROUP) << "mode=" << mode;
      EXPECT_EQ(scopes[1], expect_narrow_32 ? SCOPE_SUBGROUP : SCOPE_WORKGROUP)
         << "mode=" << mode;
      EXPECT_EQ(scopes[2], expect_narrow_16 ? SCOPE_SUBGROUP : SCOPE_WORKGROUP)
         << "mode=" << mode;
      ralloc_free(b.shader);
   }
}

TEST(NarrowBarriers, Subgroup0VectorComparisonKeepsScope)
{
   /* Only a recognized scalar comparison against the local index may narrow
    * the barrier after its if. A binary comparison with vector inputs that
    * yields one Boolean (here true whenever t != 32) must keep its scope. */
   for (bool vector_cmp : {false, true}) {
      nir_builder b = compute_shader("vector-cmp", 64);
      b.shader->info.shared_size = 256;
      nir_def *t = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *addr = nir_u2u16(&b, nir_ishl_imm(&b, t, 2));
      store_shared_word(&b, t, addr);
      emit_barrier(&b, nir_var_mem_shared, SCOPE_WORKGROUP, SCOPE_WORKGROUP);

      nir_def *cond = vector_cmp
         ? nir_bany_inequal2(&b, nir_vec2(&b, t, t), nir_imm_ivec2(&b, 32, 32))
         : nir_ult_imm(&b, t, 32);
      nir_push_if(&b, cond);
      /* Word 32: written before the first barrier, and lane 32 fails both
       * guards, so it stays stable through this phase. */
      nir_def *other = load_shared_word(&b, nir_imm_intN_t(&b, 128, 16));
      nir_def *mine = load_shared_word(&b, addr);
      store_shared_word(&b, nir_iadd(&b, mine, other), addr);
      nir_pop_if(&b, NULL);
      emit_barrier(&b, nir_var_mem_shared, SCOPE_WORKGROUP, SCOPE_WORKGROUP);

      nir_push_if(&b, nir_ieq_imm(&b, t, 0));
      nir_def *sum = load_shared_word(&b, nir_imm_intN_t(&b, 0, 16));
      store_global_word(&b, sum, nir_imm_int64(&b, 0));
      nir_pop_if(&b, NULL);

      agx_nir_narrow_subgroup0_barriers(b.shader);
      nir_validate_shader(b.shader, "vector-cmp");
      mesa_scope scopes[2];
      ASSERT_NO_FATAL_FAILURE(collect_barrier_exec_scopes(b.shader, scopes, 2));
      EXPECT_EQ(scopes[0], SCOPE_WORKGROUP) << "vector_cmp=" << vector_cmp;
      EXPECT_EQ(scopes[1], vector_cmp ? SCOPE_WORKGROUP : SCOPE_SUBGROUP)
         << "vector_cmp=" << vector_cmp;
      ralloc_free(b.shader);
   }
}

TEST(NarrowBarriers, Wave7FastOutsSkipUnneededMetadata)
{
   nir_builder b = compute_shader("wave7-fastout", 64);
   b.shader->info.internal = false;
   b.shader->info.shared_size = 256;
   nir_def *t = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *addr = nir_u2u16(&b, nir_ishl_imm(&b, t, 2));
   store_shared_word(&b, t, addr);

   b.impl->valid_metadata = nir_metadata_none;
   EXPECT_FALSE(agx_nir_narrow_subgroup0_barriers(b.shader));
   EXPECT_EQ(b.impl->valid_metadata & nir_metadata_divergence, 0u);

   b.impl->valid_metadata = nir_metadata_none;
   EXPECT_FALSE(agx_nir_opt_shared_index_sort(b.shader));
   EXPECT_EQ(b.impl->valid_metadata &
                (nir_metadata_dominance | nir_metadata_block_index),
             0u);

   b.impl->valid_metadata = nir_metadata_none;
   EXPECT_FALSE(agx_nir_lower_address(b.shader, true, true, true));
   EXPECT_EQ(b.impl->valid_metadata & nir_metadata_dominance, 0u);

   b.impl->valid_metadata = nir_metadata_none;
   EXPECT_FALSE(agx_nir_fold_agx_byte_offsets(b.shader, true, true));
   EXPECT_EQ(b.impl->valid_metadata & nir_metadata_dominance, 0u);

   b.impl->valid_metadata = nir_metadata_none;
   EXPECT_FALSE(agx_nir_lower_subgroups(b.shader));
   EXPECT_EQ(b.impl->valid_metadata & nir_metadata_dominance, 0u);

   nir_validate_shader(b.shader, "wave7-fastout");
   ralloc_free(b.shader);
}

static nir_def *
emit_tex_fetch(nir_builder *b, nir_def *coord, nir_texop op)
{
   const bool is_txl = op == nir_texop_txl;
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, is_txl ? 4 : 3);
   tex->op = op;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(
      nir_tex_src_lod, is_txl ? nir_imm_float(b, 0.0f) : nir_imm_int(b, 0));
   tex->src[2] =
      nir_tex_src_for_ssa(nir_tex_src_texture_handle, nir_imm_int(b, 0));
   if (is_txl) {
      tex->src[3] =
         nir_tex_src_for_ssa(nir_tex_src_sampler_handle, nir_imm_int(b, 0));
   }
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

TEST(NarrowBarriers, Subgroup0TexReadsPreserveCrossSubgroupOrder)
{
   /* 1. WAR: 64-thread compute nir_tex (txf / txl) -> barrier -> imageStore
    *    must keep SCOPE_WORKGROUP so subgroup 1 cannot overwrite the image
    *    before subgroup 0's texture fetch completes. */
   for (nir_texop op : {nir_texop_txf, nir_texop_txl}) {
      nir_builder b = compute_shader("tex-war-image-store", 64);
      b.shader->info.shared_size = 4;
      nir_def *t = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *coord2 =
         op == nir_texop_txl ? nir_vec2(&b, nir_u2f32(&b, t), nir_imm_float(&b, 0.0f))
                             : nir_vec2(&b, t, nir_imm_int(&b, 0));
      nir_def *val = emit_tex_fetch(&b, coord2, op);
      emit_barrier(&b, nir_var_mem_shared, SCOPE_WORKGROUP, SCOPE_WORKGROUP);
      nir_bindless_image_store(
         &b, nir_imm_int(&b, 0),
         nir_vec4(&b, t, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                  nir_imm_int(&b, 0)),
         nir_imm_int(&b, 0), val, nir_imm_int(&b, 0),
         .image_dim = GLSL_SAMPLER_DIM_2D, .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
         .src_type = nir_type_float32);

      EXPECT_FALSE(agx_nir_narrow_subgroup0_barriers(b.shader))
         << "WAR op=" << op;
      nir_validate_shader(b.shader, "tex-war-image-store");
      mesa_scope scope;
      ASSERT_NO_FATAL_FAILURE(collect_barrier_exec_scopes(b.shader, &scope, 1));
      EXPECT_EQ(scope, SCOPE_WORKGROUP) << "WAR op=" << op;
      ralloc_free(b.shader);
   }

   /* 2. RAW: 64-thread compute store_ssbo -> barrier -> nir_tex (txf / txl)
    *    must keep SCOPE_WORKGROUP so subgroup 0's texture fetch does not run
    *    ahead of subgroup 1's storage write. */
   for (nir_texop op : {nir_texop_txf, nir_texop_txl}) {
      nir_builder b = compute_shader("ssbo-raw-tex", 64);
      b.shader->info.shared_size = 4;
      nir_def *t = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_store_ssbo(&b, t, nir_imm_int(&b, 0), nir_ishl_imm(&b, t, 2),
                     .write_mask = 1, .align_mul = 4);
      emit_barrier(&b, nir_var_mem_shared, SCOPE_WORKGROUP, SCOPE_WORKGROUP);
      nir_def *coord2 =
         op == nir_texop_txl ? nir_vec2(&b, nir_u2f32(&b, t), nir_imm_float(&b, 0.0f))
                             : nir_vec2(&b, t, nir_imm_int(&b, 0));
      nir_def *val = emit_tex_fetch(&b, coord2, op);
      nir_push_if(&b, nir_ieq_imm(&b, t, 0));
      store_shared_word(&b, nir_channel(&b, val, 0), nir_imm_intN_t(&b, 0, 16));
      nir_pop_if(&b, NULL);

      EXPECT_FALSE(agx_nir_narrow_subgroup0_barriers(b.shader))
         << "RAW op=" << op;
      nir_validate_shader(b.shader, "ssbo-raw-tex");
      mesa_scope scope;
      ASSERT_NO_FATAL_FAILURE(collect_barrier_exec_scopes(b.shader, &scope, 1));
      EXPECT_EQ(scope, SCOPE_WORKGROUP) << "RAW op=" << op;
      ralloc_free(b.shader);
   }

   /* 3. Read-only positive control: nir_tex before and after a subgroup-0-only
    *    shared barrier with no non-shared writes in either gap still narrows. */
   {
      nir_builder b = compute_shader("tex-ro-narrows", 64);
      b.shader->info.shared_size = 128;
      nir_def *t = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *v0 =
         emit_tex_fetch(&b, nir_vec2(&b, t, nir_imm_int(&b, 0)), nir_texop_txf);
      nir_push_if(&b, nir_ult_imm(&b, t, 32));
      store_shared_word(&b, nir_channel(&b, v0, 0),
                        nir_u2u16(&b, nir_ishl_imm(&b, t, 2)));
      nir_pop_if(&b, NULL);
      emit_barrier(&b, nir_var_mem_shared, SCOPE_WORKGROUP, SCOPE_WORKGROUP);
      nir_def *v1 =
         emit_tex_fetch(&b, nir_vec2(&b, t, nir_imm_int(&b, 1)), nir_texop_txf);
      nir_push_if(&b, nir_ieq_imm(&b, t, 0));
      nir_def *s0 = load_shared_word(&b, nir_imm_intN_t(&b, 0, 16));
      store_shared_word(&b, nir_iadd(&b, s0, nir_channel(&b, v1, 0)),
                        nir_imm_intN_t(&b, 0, 16));
      nir_pop_if(&b, NULL);

      EXPECT_TRUE(agx_nir_narrow_subgroup0_barriers(b.shader));
      nir_validate_shader(b.shader, "tex-ro-narrows");
      mesa_scope scope;
      ASSERT_NO_FATAL_FAILURE(collect_barrier_exec_scopes(b.shader, &scope, 1));
      EXPECT_EQ(scope, SCOPE_SUBGROUP);
      ralloc_free(b.shader);
   }
}

static nir_def *
load_global_word(nir_builder *b, nir_def *addr,
                 gl_access_qualifier access = (gl_access_qualifier)0)
{
   nir_def *v = nir_load_global(b, 1, 32, addr);
   nir_intrinsic_instr *intr = nir_def_as_intrinsic(v);
   nir_intrinsic_set_align(intr, 4, 0);
   nir_intrinsic_set_access(intr, access);
   return v;
}

static nir_intrinsic_instr *
emit_all_mem_barrier(nir_builder *b, mesa_scope exec = SCOPE_WORKGROUP,
                     mesa_scope mem = SCOPE_DEVICE,
                     nir_memory_semantics sem = NIR_MEMORY_ACQ_REL)
{
   const nir_variable_mode all = (nir_variable_mode)(
      nir_var_mem_shared | nir_var_mem_ssbo | nir_var_mem_global |
      nir_var_image);
   nir_intrinsic_instr *bar = nir_barrier(b);
   nir_intrinsic_set_execution_scope(bar, exec);
   nir_intrinsic_set_memory_scope(bar, mem);
   nir_intrinsic_set_memory_semantics(bar, mem == SCOPE_NONE
                                              ? (nir_memory_semantics)0
                                              : sem);
   nir_intrinsic_set_memory_modes(bar, all);
   return bar;
}

static int
count_agx3_barrier(const agx_shader_part &part, enum agx_isa_encoding encoding,
                   enum agx3_barrier_scope scope)
{
   struct agx3_encoded_scoped_barrier bar;
   if (!agx3_pack_scoped_barrier(encoding, scope, &bar) || !bar.length)
      return -1;
   const uint8_t *code = static_cast<const uint8_t *>(part.binary);
   int n = 0;
   for (unsigned i = part.info.main_offset;
        i + bar.length <= part.info.main_offset + part.info.main_size; ++i) {
      if (bar.length >= 6)
         n += agx3_scoped_barrier_matches_any_wait(encoding, &bar, code + i);
      else
         n += !memcmp(code + i, bar.bytes, bar.length);
   }
   return n;
}

/* AllMemoryBarrierWithGroupSync() inside a read-only-input shared-memory loop
 * and reduction tail prunes dead image/global/SSBO modes and unlocks both
 * subgroup-0 reduction-tail narrowing and single-subgroup elimination. */
TEST(NarrowBarriers, PruneAllMemoryBarrierInSharedLoopAndReduction)
{
   const gl_access_qualifier ro =
      (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_RESTRICT);

   /* 1. 64-thread tiled loop with RO global loads + shared reduction + final
    *    store_global after the loop: every AllMemoryBarrierWithGroupSync()
    *    inside the loop must collapse to shared-only at SCOPE_WORKGROUP. */
   {
      nir_builder b = compute_shader("all-barrier-tiled-loop", 64);
      b.shader->info.shared_size = 256;
      nir_def *t = nir_load_local_invocation_index(&b);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *saddr = nir_u2u16(&b, nir_ishl_imm(&b, t, 2));

      nir_loop *loop = nir_push_loop(&b);
      nir_def *gaddr =
         nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, t, 2)));
      nir_def *val = load_global_word(&b, gaddr, ro);
      store_shared_word(&b, val, saddr);
      nir_intrinsic_instr *b0 = emit_all_mem_barrier(&b);
      nir_def *peer = load_shared_word(
         &b, nir_u2u16(&b, nir_ishl_imm(&b, nir_ixor(&b, t, nir_imm_int(&b, 32)), 2)));
      store_shared_word(&b, nir_iadd(&b, val, peer), saddr);
      nir_intrinsic_instr *b1 = emit_all_mem_barrier(&b);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, loop);

      nir_def *out = load_shared_word(&b, saddr);
      store_global_word(&b, out,
                        nir_iadd_imm(&b, nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, t, 2))), 4096));

      EXPECT_TRUE(agx_nir_narrow_subgroup0_barriers(b.shader));
      nir_validate_shader(b.shader, "all-barrier-tiled-loop");
      for (nir_intrinsic_instr *bar : {b0, b1}) {
         EXPECT_EQ(nir_intrinsic_memory_modes(bar), nir_var_mem_shared);
         EXPECT_EQ(nir_intrinsic_memory_scope(bar), SCOPE_WORKGROUP);
         EXPECT_EQ(nir_intrinsic_execution_scope(bar), SCOPE_WORKGROUP);
      }
      ralloc_free(b.shader);
   }

   /* 2. 64-thread straight-line reduction using AllMemoryBarrierWithGroupSync():
    *    mode pruning turns the barriers into plain shared barriers so the
    *    subgroup-0 pass narrows the tid < 32 and tid < 16 tail barriers all
    *    the way to SCOPE_SUBGROUP. */
   {
      nir_builder b = compute_shader("all-barrier-reduction-64", 64);
      b.shader->info.shared_size = 256;
      nir_def *t = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *addr = nir_u2u16(&b, nir_ishl_imm(&b, t, 2));
      nir_def *v =
         load_global_word(&b, nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, t, 2))), ro);
      store_shared_word(&b, v, addr);
      nir_intrinsic_instr *b0 = emit_all_mem_barrier(&b);
      nir_intrinsic_instr *tail[2] = {};
      unsigned idx = 0;
      for (unsigned off : {32u, 16u}) {
         nir_push_if(&b, nir_ult_imm(&b, t, off));
         nir_def *other = load_shared_word(
            &b, nir_u2u16(&b, nir_ishl_imm(&b, nir_iadd_imm(&b, t, off), 2)));
         nir_def *mine = load_shared_word(&b, addr);
         store_shared_word(&b, nir_iadd(&b, mine, other), addr);
         nir_pop_if(&b, NULL);
         tail[idx++] = emit_all_mem_barrier(&b);
      }
      nir_push_if(&b, nir_ieq_imm(&b, t, 0));
      store_global_word(&b, load_shared_word(&b, nir_imm_intN_t(&b, 0, 16)),
                        nir_iadd_imm(&b, base, 4096));
      nir_pop_if(&b, NULL);

      EXPECT_TRUE(agx_nir_narrow_subgroup0_barriers(b.shader));
      nir_validate_shader(b.shader, "all-barrier-reduction-64");
      EXPECT_EQ(nir_intrinsic_memory_modes(b0), nir_var_mem_shared);
      EXPECT_EQ(nir_intrinsic_execution_scope(b0), SCOPE_WORKGROUP);
      EXPECT_EQ(nir_intrinsic_memory_scope(b0), SCOPE_WORKGROUP);
      for (nir_intrinsic_instr *bar : tail) {
         EXPECT_EQ(nir_intrinsic_memory_modes(bar), nir_var_mem_shared);
         EXPECT_EQ(nir_intrinsic_execution_scope(bar), SCOPE_SUBGROUP);
         EXPECT_EQ(nir_intrinsic_memory_scope(bar), SCOPE_SUBGROUP);
      }
      ralloc_free(b.shader);
   }

   /* 3. Single-subgroup (32 threads) using AllMemoryBarrierWithGroupSync():
    *    mode pruning drops image/global/SSBO and single-subgroup narrowing
    *    collapses the barrier to SCOPE_SUBGROUP. */
   {
      nir_builder b = compute_shader("all-barrier-single-sg", 32);
      b.shader->info.shared_size = 128;
      nir_def *t = nir_load_local_invocation_index(&b);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *saddr = nir_u2u16(&b, nir_ishl_imm(&b, t, 2));
      nir_def *v =
         load_global_word(&b, nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, t, 2))), ro);
      store_shared_word(&b, v, saddr);
      nir_intrinsic_instr *bar = emit_all_mem_barrier(&b);
      nir_def *peer = load_shared_word(
         &b, nir_u2u16(&b, nir_ishl_imm(&b, nir_ixor(&b, t, nir_imm_int(&b, 1)), 2)));
      store_global_word(&b, peer,
                        nir_iadd_imm(&b, nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, t, 2))), 4096));

      EXPECT_TRUE(agx_nir_narrow_single_subgroup_barriers(b.shader));
      nir_validate_shader(b.shader, "all-barrier-single-sg");
      EXPECT_EQ(nir_intrinsic_memory_modes(bar), nir_var_mem_shared);
      EXPECT_EQ(nir_intrinsic_execution_scope(bar), SCOPE_SUBGROUP);
      EXPECT_EQ(nir_intrinsic_memory_scope(bar), SCOPE_SUBGROUP);
      ralloc_free(b.shader);
   }
}

TEST(NarrowBarriers, PruneUnusedImageAndSharedModesWholeShader)
{
   /* 1. SSBO-only compute shader (no images, no shared memory):
    *    AllMemoryBarrierWithGroupSync() drops both nir_var_image and
    *    nir_var_mem_shared while preserving device ordering. */
   {
      nir_builder b = compute_shader("ssbo-only-all-barrier", 64);
      nir_def *t = nir_load_local_invocation_index(&b);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, t, 2)));
      store_global_word(&b, t, addr);
      nir_intrinsic_instr *bar = emit_all_mem_barrier(&b);
      nir_def *v = load_global_word(&b, nir_iadd_imm(&b, addr, 4));
      store_global_word(&b, v, nir_iadd_imm(&b, addr, 4096));

      EXPECT_TRUE(agx_nir_narrow_subgroup0_barriers(b.shader));
      nir_validate_shader(b.shader, "ssbo-only-all-barrier");
      EXPECT_EQ(nir_intrinsic_memory_modes(bar) &
                   (nir_var_image | nir_var_mem_shared),
                0u);
      EXPECT_NE(nir_intrinsic_memory_modes(bar) &
                   (nir_var_mem_global | nir_var_mem_ssbo),
                0u);
      EXPECT_EQ(nir_intrinsic_memory_scope(bar), SCOPE_DEVICE);
      EXPECT_EQ(nir_intrinsic_execution_scope(bar), SCOPE_WORKGROUP);
      ralloc_free(b.shader);
   }

   /* 2. Lowered imageAtomic (global_atomic) + nir_var_image-only barrier with
    *    no remaining texture/image ops: demote nir_var_image to
    *    nir_var_mem_global so device ordering stays intact without emitting a
    *    texture-cache barrier. */
   {
      nir_builder b = compute_shader("lowered-image-atomic", 64);
      nir_def *t = nir_load_local_invocation_index(&b);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *atom = nir_global_atomic(&b, 32, base, nir_imm_int(&b, 1));
      nir_intrinsic_set_atomic_op(nir_def_as_intrinsic(atom),
                                  nir_atomic_op_iadd);
      nir_intrinsic_instr *bar =
         emit_barrier(&b, nir_var_image, SCOPE_WORKGROUP, SCOPE_DEVICE);
      nir_def *v = load_global_word(&b, base);
      store_global_word(&b, nir_iadd(&b, v, t), nir_iadd_imm(&b, base, 64));

      EXPECT_TRUE(agx_nir_narrow_subgroup0_barriers(b.shader));
      nir_validate_shader(b.shader, "lowered-image-atomic");
      EXPECT_EQ(nir_intrinsic_memory_modes(bar), nir_var_mem_global);
      EXPECT_EQ(nir_intrinsic_memory_scope(bar), SCOPE_DEVICE);
      EXPECT_EQ(nir_intrinsic_execution_scope(bar), SCOPE_WORKGROUP);
      ralloc_free(b.shader);
   }

   /* 3. Dead memoryBarrierShared() in a shader with zero shared memory is
    *    removed cleanly. */
   {
      nir_builder b = compute_shader("dead-shared-fence", 64);
      nir_def *t = nir_load_local_invocation_index(&b);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      emit_barrier(&b, nir_var_mem_shared, SCOPE_NONE, SCOPE_WORKGROUP);
      store_global_word(&b, t, base);

      EXPECT_TRUE(agx_nir_narrow_subgroup0_barriers(b.shader));
      nir_validate_shader(b.shader, "dead-shared-fence");
      unsigned barriers = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_barrier)
               barriers++;
         }
      }
      EXPECT_EQ(barriers, 0u);
      ralloc_free(b.shader);
   }

   /* 4. Variable workgroup size still prunes dead modes while preserving
    *    SCOPE_WORKGROUP execution rendezvous. */
   {
      const gl_access_qualifier ro =
         (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_RESTRICT);
      nir_builder b = compute_shader("variable-wg-prune", 16);
      b.shader->info.workgroup_size_variable = true;
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *v = load_global_word(&b, base, ro);
      nir_intrinsic_instr *bar = emit_all_mem_barrier(&b);
      store_global_word(&b, v, nir_iadd_imm(&b, base, 64));

      EXPECT_TRUE(agx_nir_narrow_subgroup0_barriers(b.shader));
      nir_validate_shader(b.shader, "variable-wg-prune");
      EXPECT_EQ(nir_intrinsic_memory_modes(bar), 0u);
      EXPECT_EQ(nir_intrinsic_memory_scope(bar), SCOPE_NONE);
      EXPECT_EQ(nir_intrinsic_memory_semantics(bar), 0u);
      EXPECT_EQ(nir_intrinsic_execution_scope(bar), SCOPE_WORKGROUP);
      ralloc_free(b.shader);
   }
}

TEST(NarrowBarriers, PruneBarrierModesRespectsCFGReachabilityAndRedundancy)
{
   /* 1. Two sequential AllMemoryBarrierWithGroupSync() after store_global:
    *    B0 keeps device scope, while B1 (only shared traffic between B0 and
    *    B1) is covered by B0 and drops device/image modes down to shared. */
   {
      nir_builder b = compute_shader("seq-redundant-dev", 64);
      b.shader->info.shared_size = 256;
      nir_def *t = nir_load_local_invocation_index(&b);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *saddr = nir_u2u16(&b, nir_ishl_imm(&b, t, 2));
      store_global_word(&b, t, base);
      nir_intrinsic_instr *b0 = emit_all_mem_barrier(&b);
      store_shared_word(&b, t, saddr);
      nir_intrinsic_instr *b1 = emit_all_mem_barrier(&b);
      nir_def *v = load_global_word(&b, base);
      nir_def *s = load_shared_word(&b, saddr);
      store_global_word(&b, nir_iadd(&b, v, s), nir_iadd_imm(&b, base, 64));

      EXPECT_TRUE(agx_nir_narrow_subgroup0_barriers(b.shader));
      nir_validate_shader(b.shader, "seq-redundant-dev");
      EXPECT_EQ(nir_intrinsic_memory_modes(b0) & nir_var_image, 0u);
      EXPECT_NE(nir_intrinsic_memory_modes(b0) &
                   (nir_var_mem_global | nir_var_mem_ssbo),
                0u);
      EXPECT_EQ(nir_intrinsic_memory_scope(b0), SCOPE_DEVICE);
      EXPECT_EQ(nir_intrinsic_memory_modes(b1), nir_var_mem_shared);
      EXPECT_EQ(nir_intrinsic_memory_scope(b1), SCOPE_WORKGROUP);
      ralloc_free(b.shader);
   }

   /* 2. Conditional B0 in one arm of an if does NOT cover B1 after the merge
    *    because the else path bypasses B0. */
   {
      nir_builder b = compute_shader("diamond-no-cover", 64);
      b.shader->info.shared_size = 256;
      nir_def *t = nir_load_local_invocation_index(&b);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *cond = nir_ine_imm(&b, agx_test_load_preamble(&b, 1, 32, 4), 0);
      store_global_word(&b, t, base);
      nir_push_if(&b, cond);
      nir_intrinsic_instr *b0 = emit_all_mem_barrier(&b);
      nir_pop_if(&b, NULL);
      nir_intrinsic_instr *b1 = emit_all_mem_barrier(&b);
      nir_def *v = load_global_word(&b, base);
      store_global_word(&b, v, nir_iadd_imm(&b, base, 64));

      EXPECT_TRUE(agx_nir_narrow_subgroup0_barriers(b.shader));
      nir_validate_shader(b.shader, "diamond-no-cover");
      EXPECT_NE(nir_intrinsic_memory_modes(b0) &
                   (nir_var_mem_global | nir_var_mem_ssbo),
                0u);
      EXPECT_NE(nir_intrinsic_memory_modes(b1) &
                   (nir_var_mem_global | nir_var_mem_ssbo),
                0u);
      EXPECT_EQ(nir_intrinsic_memory_scope(b1), SCOPE_DEVICE);
      ralloc_free(b.shader);
   }

   /* 3. Release-only B0 does NOT cover acquire-only B1. */
   {
      nir_builder b = compute_shader("rel-does-not-cover-acq", 64);
      nir_def *t = nir_load_local_invocation_index(&b);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      store_global_word(&b, t, base);
      nir_intrinsic_instr *b0 =
         emit_all_mem_barrier(&b, SCOPE_WORKGROUP, SCOPE_DEVICE,
                              NIR_MEMORY_RELEASE);
      nir_intrinsic_instr *b1 =
         emit_all_mem_barrier(&b, SCOPE_WORKGROUP, SCOPE_DEVICE,
                              NIR_MEMORY_ACQUIRE);
      nir_def *v = load_global_word(&b, base);
      store_global_word(&b, v, nir_iadd_imm(&b, base, 64));

      EXPECT_TRUE(agx_nir_narrow_subgroup0_barriers(b.shader));
      nir_validate_shader(b.shader, "rel-does-not-cover-acq");
      EXPECT_NE(nir_intrinsic_memory_modes(b0) &
                   (nir_var_mem_global | nir_var_mem_ssbo),
                0u);
      EXPECT_NE(nir_intrinsic_memory_modes(b1) &
                   (nir_var_mem_global | nir_var_mem_ssbo),
                0u);
      EXPECT_EQ(nir_intrinsic_memory_scope(b1), SCOPE_DEVICE);
      ralloc_free(b.shader);
   }

   /* 4. A global-only B0 does NOT cover a subsequent image barrier B1 ahead of
    *    a texture fetch (device flush does not invalidate texture cache). */
   {
      nir_builder b = compute_shader("dev-does-not-cover-tex", 64);
      nir_def *t = nir_load_local_invocation_index(&b);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      store_global_word(&b, t, base);
      nir_intrinsic_instr *b0 =
         emit_barrier(&b, nir_var_mem_global, SCOPE_WORKGROUP, SCOPE_WORKGROUP);
      nir_intrinsic_instr *b1 =
         emit_barrier(&b, nir_var_image, SCOPE_WORKGROUP, SCOPE_WORKGROUP);
      nir_def *tex = emit_tex_fetch(&b, nir_vec2(&b, t, nir_imm_int(&b, 0)),
                                    nir_texop_txf);
      store_global_word(&b, nir_channel(&b, tex, 0),
                        nir_iadd_imm(&b, base, 64));

      EXPECT_FALSE(agx_nir_narrow_subgroup0_barriers(b.shader));
      nir_validate_shader(b.shader, "dev-does-not-cover-tex");
      EXPECT_EQ(nir_intrinsic_memory_modes(b0), nir_var_mem_global);
      EXPECT_EQ(nir_intrinsic_memory_modes(b1), nir_var_image);
      ralloc_free(b.shader);
   }
}

TEST(NarrowBarriers, PruneBarrierModesPreservesRealHazards)
{
   /* 1. Loop backedge carries store_global after the barrier back around to
    *    before the barrier -> MUST keep device modes at SCOPE_DEVICE. */
   {
      nir_builder b = compute_shader("loop-backedge-store", 64);
      b.shader->info.shared_size = 256;
      nir_def *t = nir_load_local_invocation_index(&b);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *cond = nir_ine_imm(&b, agx_test_load_preamble(&b, 1, 32, 4), 0);

      nir_loop *loop = nir_push_loop(&b);
      nir_intrinsic_instr *bar = emit_all_mem_barrier(&b);
      store_global_word(&b, t, base);
      nir_break_if(&b, cond);
      nir_pop_loop(&b, loop);

      EXPECT_TRUE(agx_nir_narrow_subgroup0_barriers(b.shader));
      nir_validate_shader(b.shader, "loop-backedge-store");
      EXPECT_EQ(nir_intrinsic_memory_modes(bar) & nir_var_image, 0u);
      EXPECT_NE(nir_intrinsic_memory_modes(bar) &
                   (nir_var_mem_global | nir_var_mem_ssbo),
                0u);
      EXPECT_EQ(nir_intrinsic_memory_scope(bar), SCOPE_DEVICE);
      ralloc_free(b.shader);
   }

   /* 2. Cross-workgroup acquire: mutable load before B(DEVICE) + mutable load
    *    after B -> MUST keep global/SSBO at SCOPE_DEVICE. */
   {
      nir_builder b = compute_shader("cross-wg-acquire", 64);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *flag = load_global_word(&b, base, ACCESS_COHERENT);
      nir_intrinsic_instr *bar = emit_all_mem_barrier(&b);
      nir_def *payload = load_global_word(&b, nir_iadd_imm(&b, base, 4));
      store_global_word(&b, nir_iadd(&b, flag, payload),
                        nir_iadd_imm(&b, base, 64));

      EXPECT_TRUE(agx_nir_narrow_subgroup0_barriers(b.shader));
      nir_validate_shader(b.shader, "cross-wg-acquire");
      EXPECT_EQ(nir_intrinsic_memory_modes(bar) & nir_var_image, 0u);
      EXPECT_NE(nir_intrinsic_memory_modes(bar) &
                   (nir_var_mem_global | nir_var_mem_ssbo),
                0u);
      EXPECT_EQ(nir_intrinsic_memory_scope(bar), SCOPE_DEVICE);
      ralloc_free(b.shader);
   }

   /* 3. Pure intra-workgroup WAR (tex_read -> AllMemoryBarrierWithGroupSync()
    *    -> plain non-coherent imageStore or store_global, zero writes before
    *    B): drops nir_var_image (no texture cache invalidation needed) and
    *    clamps SCOPE_DEVICE -> SCOPE_WORKGROUP (no DEVICE_FENCE flush), while
    *    keeping nir_var_mem_global at SCOPE_WORKGROUP so pending tex loads
    *    drain at the rendezvous. Read-only texture + shared-only barriers
    *    still collapse to shared-only at SCOPE_WORKGROUP. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      SCOPED_TRACE(mode);
      nir_builder b = compute_shader("tex-war-clamps-wg", 64);
      b.shader->info.shared_size = 256;
      nir_def *t = nir_load_local_invocation_index(&b);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *saddr = nir_u2u16(&b, nir_ishl_imm(&b, t, 2));
      nir_def *val = emit_tex_fetch(&b, nir_vec2(&b, t, nir_imm_int(&b, 0)),
                                    nir_texop_txf);
      if (mode != 0)
         store_shared_word(&b, nir_channel(&b, val, 0), saddr);
      nir_intrinsic_instr *bar = emit_all_mem_barrier(&b);
      if (mode == 0) {
         nir_intrinsic_instr *st = nir_bindless_image_store(
            &b, nir_imm_int(&b, 0),
            nir_vec4(&b, t, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0)),
            nir_imm_int(&b, 0), val, nir_imm_int(&b, 0));
         nir_intrinsic_set_image_dim(st, GLSL_SAMPLER_DIM_2D);
         nir_intrinsic_set_format(st, PIPE_FORMAT_R32G32B32A32_FLOAT);
         nir_intrinsic_set_src_type(st, nir_type_float32);
      } else if (mode == 1) {
         nir_def *s = load_shared_word(
            &b, nir_u2u16(&b, nir_ishl_imm(
                                 &b, nir_ixor(&b, t, nir_imm_int(&b, 1)), 2)));
         store_global_word(&b, s, base);
      } else {
         nir_def *s = load_shared_word(
            &b, nir_u2u16(&b, nir_ishl_imm(
                                 &b, nir_ixor(&b, t, nir_imm_int(&b, 1)), 2)));
         store_shared_word(&b, s, saddr);
      }

      EXPECT_TRUE(agx_nir_narrow_subgroup0_barriers(b.shader));
      nir_validate_shader(b.shader, "tex-war-clamps-wg");
      EXPECT_EQ(nir_intrinsic_memory_modes(bar) & nir_var_image, 0u);
      EXPECT_EQ(nir_intrinsic_execution_scope(bar), SCOPE_WORKGROUP);
      EXPECT_EQ(nir_intrinsic_memory_scope(bar), SCOPE_WORKGROUP);
      if (mode == 2) {
         EXPECT_EQ(nir_intrinsic_memory_modes(bar), nir_var_mem_shared);
      } else {
         EXPECT_NE(nir_intrinsic_memory_modes(bar) &
                      (nir_var_mem_global | nir_var_mem_ssbo),
                   0u);
      }
      ralloc_free(b.shader);
   }

   /* 3b. Cross-workgroup WAR after tex_read: when after_ops contains a
    *     cross-WG-synchronizing write or release (coherent/volatile store,
    *     global/SSBO atomic, or memory-only release fence), SCOPE_DEVICE
    *     MUST be preserved while nir_var_image is still dropped. */
   for (unsigned mode = 0; mode < 6; ++mode) {
      SCOPED_TRACE(mode);
      nir_builder b = compute_shader("tex-war-cross-wg-keeps-device", 64);
      b.shader->info.shared_size = 256;
      nir_def *t = nir_load_local_invocation_index(&b);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *val = emit_tex_fetch(&b, nir_vec2(&b, t, nir_imm_int(&b, 0)),
                                    nir_texop_txf);
      nir_intrinsic_instr *bar = emit_all_mem_barrier(&b);
      if (mode == 0) {
         nir_intrinsic_instr *st = nir_bindless_image_store(
            &b, nir_imm_int(&b, 0),
            nir_vec4(&b, t, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0)),
            nir_imm_int(&b, 0), val, nir_imm_int(&b, 0));
         nir_intrinsic_set_image_dim(st, GLSL_SAMPLER_DIM_2D);
         nir_intrinsic_set_format(st, PIPE_FORMAT_R32G32B32A32_FLOAT);
         nir_intrinsic_set_src_type(st, nir_type_float32);
         nir_intrinsic_set_access(st, ACCESS_COHERENT);
      } else if (mode == 1 || mode == 2) {
         nir_intrinsic_instr *st =
            nir_store_global(&b, nir_channel(&b, val, 0), base);
         nir_intrinsic_set_align(st, 4, 0);
         nir_intrinsic_set_access(
            st, mode == 1 ? ACCESS_COHERENT : ACCESS_VOLATILE);
      } else if (mode == 3) {
         nir_global_atomic(&b, 32, base, nir_imm_int(&b, 1),
                           .atomic_op = nir_atomic_op_iadd);
      } else if (mode == 4) {
         nir_ssbo_atomic(&b, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                         nir_imm_int(&b, 1), .atomic_op = nir_atomic_op_iadd);
      } else {
         store_global_word(&b, nir_channel(&b, val, 0), base);
         nir_intrinsic_instr *rel = emit_barrier(
            &b, nir_var_mem_global, SCOPE_NONE, SCOPE_DEVICE);
         nir_intrinsic_set_memory_semantics(rel, NIR_MEMORY_RELEASE);
      }

      EXPECT_TRUE(agx_nir_narrow_subgroup0_barriers(b.shader));
      nir_validate_shader(b.shader, "tex-war-cross-wg-keeps-device");
      EXPECT_EQ(nir_intrinsic_memory_modes(bar) & nir_var_image, 0u);
      EXPECT_NE(nir_intrinsic_memory_modes(bar) &
                   (nir_var_mem_global | nir_var_mem_ssbo),
                0u);
      EXPECT_EQ(nir_intrinsic_memory_scope(bar), SCOPE_DEVICE);
      EXPECT_EQ(nir_intrinsic_execution_scope(bar), SCOPE_WORKGROUP);
      ralloc_free(b.shader);
   }

   /* 4. Image RAW (imageStore -> B -> tex_read) MUST keep nir_var_image. */
   {
      nir_builder b = compute_shader("image-raw-keeps-tex", 64);
      nir_def *t = nir_load_local_invocation_index(&b);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_intrinsic_instr *st = nir_bindless_image_store(
         &b, nir_imm_int(&b, 0),
         nir_vec4(&b, t, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                  nir_imm_int(&b, 0)),
         nir_imm_int(&b, 0), nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 1.0f),
         nir_imm_int(&b, 0));
      nir_intrinsic_set_image_dim(st, GLSL_SAMPLER_DIM_2D);
      nir_intrinsic_set_format(st, PIPE_FORMAT_R32G32B32A32_FLOAT);
      nir_intrinsic_set_src_type(st, nir_type_float32);
      nir_intrinsic_instr *bar = emit_all_mem_barrier(&b);
      nir_def *v = emit_tex_fetch(&b, nir_vec2(&b, t, nir_imm_int(&b, 0)),
                                  nir_texop_txf);
      store_global_word(&b, nir_channel(&b, v, 0), base);

      EXPECT_TRUE(agx_nir_narrow_subgroup0_barriers(b.shader));
      nir_validate_shader(b.shader, "image-raw-keeps-tex");
      EXPECT_NE(nir_intrinsic_memory_modes(bar) & nir_var_image, 0u);
      EXPECT_EQ(nir_intrinsic_memory_modes(bar) & nir_var_mem_shared, 0u);
      EXPECT_EQ(nir_intrinsic_memory_scope(bar), SCOPE_DEVICE);
      ralloc_free(b.shader);
   }

   /* 5. Cross-workgroup image acquire (mutable load -> B(DEVICE) -> tex_read)
    *    MUST keep nir_var_image. */
   {
      nir_builder b = compute_shader("cross-wg-image-acquire", 64);
      nir_def *t = nir_load_local_invocation_index(&b);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *flag = load_global_word(&b, base, ACCESS_COHERENT);
      nir_intrinsic_instr *bar = emit_all_mem_barrier(&b);
      nir_def *v = emit_tex_fetch(&b, nir_vec2(&b, t, nir_imm_int(&b, 0)),
                                  nir_texop_txf);
      store_global_word(&b, nir_iadd(&b, flag, nir_channel(&b, v, 0)),
                        nir_iadd_imm(&b, base, 64));

      EXPECT_TRUE(agx_nir_narrow_subgroup0_barriers(b.shader));
      nir_validate_shader(b.shader, "cross-wg-image-acquire");
      EXPECT_NE(nir_intrinsic_memory_modes(bar) & nir_var_image, 0u);
      EXPECT_EQ(nir_intrinsic_memory_scope(bar), SCOPE_DEVICE);
      ralloc_free(b.shader);
   }

   /* 6. Split arrive/wait control barriers are left untouched. */
   {
      nir_builder b = compute_shader("split-control-barrier", 64);
      nir_def *t = nir_load_local_invocation_index(&b);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_intrinsic_instr *arrive = emit_all_mem_barrier(
         &b, SCOPE_WORKGROUP, SCOPE_DEVICE,
         (nir_memory_semantics)(NIR_MEMORY_CONTROL_ARRIVE |
                                NIR_MEMORY_RELEASE));
      nir_intrinsic_instr *wait = emit_all_mem_barrier(
         &b, SCOPE_WORKGROUP, SCOPE_DEVICE,
         (nir_memory_semantics)(NIR_MEMORY_CONTROL_WAIT | NIR_MEMORY_ACQUIRE));
      store_global_word(&b, t, base);

      EXPECT_FALSE(agx_nir_narrow_subgroup0_barriers(b.shader));
      nir_validate_shader(b.shader, "split-control-barrier");
      EXPECT_NE(nir_intrinsic_memory_modes(arrive) & nir_var_image, 0u);
      EXPECT_NE(nir_intrinsic_memory_modes(wait) & nir_var_image, 0u);
      ralloc_free(b.shader);
   }

   /* 7. Aliased readonly load (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER
    *    without ACCESS_RESTRICT) -> barrier(DEVICE) -> store MUST preserve
    *    device modes at SCOPE_DEVICE so aliased writeonly bindings cannot race
    *    with the read. */
   {
      nir_builder b = compute_shader("aliased-readonly-war-keeps-dev", 64);
      nir_def *t = nir_load_local_invocation_index(&b);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      const gl_access_qualifier aliased_ro =
         (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      nir_def *v = load_global_word(
         &b, nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, t, 2))),
         aliased_ro);
      nir_intrinsic_instr *bar = emit_all_mem_barrier(&b);
      store_global_word(
         &b, nir_iadd_imm(&b, v, 1),
         nir_iadd(&b, base,
                  nir_u2u64(&b, nir_ishl_imm(&b, nir_ixor(&b, t, nir_imm_int(&b, 1)), 2))));

      EXPECT_TRUE(agx_nir_narrow_subgroup0_barriers(b.shader));
      nir_validate_shader(b.shader, "aliased-readonly-war-keeps-dev");
      EXPECT_EQ(nir_intrinsic_memory_modes(bar) & nir_var_image, 0u);
      EXPECT_NE(nir_intrinsic_memory_modes(bar) &
                   (nir_var_mem_global | nir_var_mem_ssbo),
                0u);
      EXPECT_EQ(nir_intrinsic_memory_scope(bar), SCOPE_DEVICE);
      ralloc_free(b.shader);
   }

   /* 8. Cross-workgroup acquire-before-store / WAR-before-release
    *    (mut_read_before && write_after, zero write_before, zero
    *    mut_read_after) MUST preserve SCOPE_DEVICE rather than clamping to
    *    SCOPE_WORKGROUP. */
   {
      nir_builder b = compute_shader("cross-wg-mut-read-before-store", 64);
      nir_def *t = nir_load_local_invocation_index(&b);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *flag = load_global_word(&b, base, ACCESS_COHERENT);
      nir_intrinsic_instr *bar = emit_all_mem_barrier(&b);
      store_global_word(
         &b, nir_iadd(&b, flag, t),
         nir_iadd_imm(&b, nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, t, 2))), 64));

      EXPECT_TRUE(agx_nir_narrow_subgroup0_barriers(b.shader));
      nir_validate_shader(b.shader, "cross-wg-mut-read-before-store");
      EXPECT_EQ(nir_intrinsic_memory_modes(bar) & nir_var_image, 0u);
      EXPECT_NE(nir_intrinsic_memory_modes(bar) &
                   (nir_var_mem_global | nir_var_mem_ssbo),
                0u);
      EXPECT_EQ(nir_intrinsic_memory_scope(bar), SCOPE_DEVICE);
      ralloc_free(b.shader);
   }

   /* 9. Cross-workgroup acquire before a texture/texel-buffer read when the
    *    barrier carries only buffer/global modes (no nir_var_image, e.g.
    *    memoryBarrierBuffer(); barrier(); before texelFetch(samplerBuffer))
    *    MUST keep global/SSBO at SCOPE_DEVICE / SCOPE_QUEUE_FAMILY on both
    *    64-thread and 32-thread single-subgroup workgroups (never dropping
    *    memory modes or collapsing to SCOPE_SUBGROUP). */
   for (unsigned width : {64u, 32u}) {
      for (mesa_scope scope : {SCOPE_DEVICE, SCOPE_QUEUE_FAMILY}) {
         nir_builder b =
            compute_shader("cross-wg-buffer-acquire-before-tex", width);
         b.shader->info.shared_size = width * 4;
         nir_def *t = nir_load_local_invocation_index(&b);
         nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
         nir_def *flag = load_global_word(&b, base, ACCESS_COHERENT);
         nir_intrinsic_instr *bar = emit_barrier(
            &b, (nir_variable_mode)(nir_var_mem_global | nir_var_mem_ssbo),
            SCOPE_WORKGROUP, scope);
         nir_def *v = emit_tex_fetch(&b, nir_vec2(&b, t, nir_imm_int(&b, 0)),
                                     nir_texop_txf);
         store_shared_word(&b, nir_iadd(&b, flag, nir_channel(&b, v, 0)),
                           nir_u2u16(&b, nir_ishl_imm(&b, t, 2)));

         if (width <= 32)
            EXPECT_FALSE(agx_nir_narrow_single_subgroup_barriers(b.shader))
               << "width=" << width << " scope=" << scope;
         else
            EXPECT_FALSE(agx_nir_narrow_subgroup0_barriers(b.shader))
               << "width=" << width << " scope=" << scope;
         nir_validate_shader(b.shader, "cross-wg-buffer-acquire-before-tex");
         EXPECT_NE(nir_intrinsic_memory_modes(bar) &
                      (nir_var_mem_global | nir_var_mem_ssbo),
                   0u)
            << "width=" << width << " scope=" << scope;
         EXPECT_EQ(nir_intrinsic_memory_scope(bar), scope)
            << "width=" << width << " scope=" << scope;
         EXPECT_EQ(nir_intrinsic_execution_scope(bar), SCOPE_WORKGROUP)
            << "width=" << width << " scope=" << scope;
         ralloc_free(b.shader);
      }
   }

   /* 10. Contrasting negative controls for (9):
    *     (a) Immutable read-only load (NON_WRITEABLE | CAN_REORDER | RESTRICT)
    *         before barrier(DEVICE, global|ssbo) -> tex_read still prunes the
    *         device barrier completely (tested with both shared_size > 0 and
    *         shared_size == 0).
    *     (b) Intra-workgroup barrier(WORKGROUP, global|ssbo) between coherent
    *         load and tex_read (no writes in this workgroup) still prunes the
    *         device barrier completely. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      const bool intra_wg = mode == 2;
      const bool has_shared = mode != 1;
      nir_builder b = compute_shader("acquire-before-tex-contrasting", 64);
      b.shader->info.shared_size = has_shared ? 256 : 0;
      nir_def *t = nir_load_local_invocation_index(&b);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      const gl_access_qualifier acc =
         intra_wg
            ? ACCESS_COHERENT
            : (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                                    ACCESS_RESTRICT);
      nir_def *flag = load_global_word(&b, base, acc);
      nir_intrinsic_instr *bar = emit_barrier(
         &b, (nir_variable_mode)(nir_var_mem_global | nir_var_mem_ssbo),
         SCOPE_WORKGROUP, intra_wg ? SCOPE_WORKGROUP : SCOPE_DEVICE);
      nir_def *v = emit_tex_fetch(&b, nir_vec2(&b, t, nir_imm_int(&b, 0)),
                                  nir_texop_txf);
      if (has_shared) {
         store_shared_word(&b, nir_iadd(&b, flag, nir_channel(&b, v, 0)),
                           nir_u2u16(&b, nir_ishl_imm(&b, t, 2)));
      }

      EXPECT_TRUE(agx_nir_narrow_subgroup0_barriers(b.shader))
         << "mode=" << mode;
      nir_validate_shader(b.shader, "acquire-before-tex-contrasting");
      EXPECT_EQ(nir_intrinsic_memory_modes(bar), 0u) << "mode=" << mode;
      EXPECT_EQ(nir_intrinsic_memory_scope(bar), SCOPE_NONE)
         << "mode=" << mode;
      EXPECT_EQ(nir_intrinsic_execution_scope(bar), SCOPE_WORKGROUP)
         << "mode=" << mode;
      ralloc_free(b.shader);
   }
}

/* End-to-end compile check across AGX2, AGX3B, AGX3C, and AGX3D for
 * cross-workgroup buffer acquire ahead of texelFetch (regression + contrasting
 * immutable-load control). */
TEST(NarrowBarriers, CrossWgBufferAcquireBeforeTexEndToEndAllChipFamilies)
{
   const struct {
      enum agx_chip chip;
      enum agx_isa_encoding encoding;
      bool emit_agx3d;
   } targets[] = {
      {AGX_CHIP_G13G, AGX_ISA_ENCODING_AGX2, false},
      {AGX_CHIP_G16G, AGX_ISA_ENCODING_AGX3B, false},
      {AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B, false},
      {AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C, false},
      {AGX_CHIP_G18G, AGX_ISA_ENCODING_AGX3C, true},
   };
   const gl_access_qualifier ro =
      (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                            ACCESS_RESTRICT);

   for (bool coherent_acquire : {true, false}) {
      for (unsigned width : {64u, 32u}) {
         for (const auto &t : targets) {
            SCOPED_TRACE(::testing::Message()
                         << "coherent=" << coherent_acquire
                         << " width=" << width << " chip=" << t.chip);
            nir_builder b =
               compute_shader("e2e-cross-wg-buf-acq-tex", width);
            b.shader->info.internal = false;
            b.shader->info.shared_size = width * 4;
            nir_def *i = nir_load_local_invocation_index(&b);
            nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
            nir_def *flag = load_global_word(
               &b, base, coherent_acquire ? ACCESS_COHERENT : ro);
            emit_barrier(
               &b, (nir_variable_mode)(nir_var_mem_global | nir_var_mem_ssbo),
               SCOPE_WORKGROUP, SCOPE_DEVICE);
            nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
            tex->op = nir_texop_txf;
            tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
            tex->dest_type = nir_type_float32;
            tex->coord_components = 2;
            tex->texture_index = 0;
            tex->src[0] = nir_tex_src_for_ssa(
               nir_tex_src_backend1,
               t.encoding == AGX_ISA_ENCODING_AGX2
                  ? nir_vec2(&b, nir_u2u16(&b, i), nir_imm_intN_t(&b, 0, 16))
                  : nir_vec2(&b, i, nir_imm_int(&b, 0)));
            tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
            nir_def_init(&tex->instr, &tex->def, 4, 32);
            nir_builder_instr_insert(&b, &tex->instr);
            nir_def *sum = nir_iadd(
               &b, nir_iadd(&b, nir_channel(&b, &tex->def, 0),
                            nir_channel(&b, &tex->def, 1)),
               nir_iadd(&b, nir_channel(&b, &tex->def, 2),
                        nir_channel(&b, &tex->def, 3)));
            store_shared_word(&b, nir_iadd(&b, flag, sum),
                              nir_ishl_imm(&b, i, 2));

            if (t.encoding == AGX_ISA_ENCODING_AGX2)
               agx_preprocess_nir(b.shader);
            else if (t.emit_agx3d)
               agx_preprocess_nir_m5_chip(b.shader, t.chip);
            else
               agx_preprocess_nir_native(b.shader, t.chip);

            agx_shader_key key = {};
            agx_device_key_set_target(&key.dev, t.chip);
            key.reserved_preamble = 8;
            key.no_preamble = true;

            agx_shader_part part = {};
            ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
               << agx3_last_pack_refusal();
            ASSERT_NE(part.binary, nullptr);

            if (t.encoding == AGX_ISA_ENCODING_AGX2) {
               /* device_barrier_1: 0xF5 | (3 << 10) | (1 << 8) | (9 << 12) = 0xf5, 0x9d */
               const uint8_t *code = static_cast<const uint8_t *>(part.binary);
               unsigned dev_bars = 0;
               for (unsigned off = part.info.main_offset;
                    off + 1 < part.info.main_offset + part.info.main_size;
                    off += 2)
                  dev_bars += code[off] == 0xf5 && code[off + 1] == 0x9d;
               EXPECT_EQ(dev_bars, coherent_acquire ? 1u : 0u);
            } else {
               const int expect_dev = coherent_acquire ? 1 : 0;
               EXPECT_EQ(count_agx3_barrier(part, t.encoding,
                                            AGX3_BARRIER_SCOPE_DEVICE),
                         expect_dev);
               EXPECT_EQ(count_agx3_barrier(part, t.encoding,
                                            AGX3_BARRIER_SCOPE_DEVICE_FENCE),
                         expect_dev);
            }

            free(part.binary);
            ralloc_free(b.shader);
         }
      }
   }
}

/* End-to-end compile check across all four Apple GPU families (AGX2, AGX3B,
 * AGX3C, AGX3D): AllMemoryBarrierWithGroupSync() in a shared-memory compute
 * shader with read-only inputs emits ZERO DEVICE/DEVICE_FENCE/TEXTURE barriers
 * on AGX3 and ZERO flush_memory_to_texture ops on AGX2 (and collapses to zero
 * barriers on a 32-thread single-subgroup workgroup). */
TEST(NarrowBarriers, PruneAllMemoryBarrierEndToEndAllChipFamilies)
{
   const struct {
      enum agx_chip chip;
      enum agx_isa_encoding encoding;
      bool emit_agx3d;
   } targets[] = {
      {AGX_CHIP_G13G, AGX_ISA_ENCODING_AGX2, false},
      {AGX_CHIP_G16G, AGX_ISA_ENCODING_AGX3B, false},
      {AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B, false},
      {AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C, false},
      {AGX_CHIP_G18G, AGX_ISA_ENCODING_AGX3C, true},
   };
   const gl_access_qualifier ro =
      (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_RESTRICT);

   for (unsigned width : {64u, 32u}) {
      for (const auto &t : targets) {
         SCOPED_TRACE(::testing::Message()
                      << "width=" << width << " chip=" << t.chip);
         nir_builder b = compute_shader("e2e-prune-all-barrier", width);
         b.shader->info.internal = false;
         b.shader->info.shared_size = width * 4;
         nir_def *i = nir_load_local_invocation_index(&b);
         nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
         nir_def *saddr = nir_ishl_imm(&b, i, 2);
         nir_def *in = load_global_word(
            &b, nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, i, 2))), ro);
         store_shared_word(&b, in, saddr);
         emit_all_mem_barrier(&b);
         nir_def *peer = load_shared_word(
            &b, nir_ishl_imm(&b, nir_ixor(&b, i, nir_imm_int(&b, width / 2)), 2));
         store_global_word(
            &b, peer,
            nir_iadd_imm(&b, nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, i, 2))), 4096));

         if (t.encoding == AGX_ISA_ENCODING_AGX2)
            agx_preprocess_nir(b.shader);
         else if (t.emit_agx3d)
            agx_preprocess_nir_m5_chip(b.shader, t.chip);
         else
            agx_preprocess_nir_native(b.shader, t.chip);

         agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, t.chip);
         key.reserved_preamble = 8;
         key.no_preamble = true;

         agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
         ASSERT_NE(part.binary, nullptr);

         if (t.encoding == AGX_ISA_ENCODING_AGX2) {
            const uint8_t *code = static_cast<const uint8_t *>(part.binary);
            unsigned flushes = 0;
            for (unsigned off = part.info.main_offset;
                 off + 1 < part.info.main_offset + part.info.main_size;
                 off += 2)
               flushes += code[off] == 0xf5 && code[off + 1] == 0x40;
            EXPECT_EQ(flushes, 0u);
         } else {
            EXPECT_EQ(count_agx3_barrier(part, t.encoding,
                                         AGX3_BARRIER_SCOPE_DEVICE),
                      0);
            EXPECT_EQ(count_agx3_barrier(part, t.encoding,
                                         AGX3_BARRIER_SCOPE_DEVICE_FENCE),
                      0);
            EXPECT_EQ(count_agx3_barrier(part, t.encoding,
                                         AGX3_BARRIER_SCOPE_TEXTURE),
                      0);
            EXPECT_EQ(count_agx3_barrier(part, t.encoding,
                                         AGX3_BARRIER_SCOPE_THREADGROUP),
                      width == 64u ? 1 : 0);
            EXPECT_EQ(count_agx3_barrier(part, t.encoding,
                                         AGX3_BARRIER_SCOPE_EXECUTION),
                      0);
         }

         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(NarrowBarriers, Subgroup0BroadPredicatesAndQuadDerivatives)
{
   /* Test subgroup_id, shifted/divided/masked tid, 2D/3D axis bounds (single,
    * compound &&, nested if, bitwise-OR zero), and DERIVATIVE_GROUP_QUADS
    * soundness. Each shader has:
    *   store_shared (unguarded) -> barrier[0] (stays WG)
    *   if (pred) { shared read+write } -> barrier[1] (narrows iff pred => sg0)
    *   if (subgroup_id == 0) { shared read -> global store }
    */
   enum pred_kind {
      SG_EQ_0,
      SG_LT_1,
      SG_NE_0_ELSE,
      SG_EQ_1_NEG,
      TID_SHR5_EQ_0,
      TID_SHR4_LT_2,
      TID_SHR6_EQ_0_NEG,
      TID_UDIV32_EQ_0,
      TID_AND_NOT31_EQ_0,
      TID_AND_32_WG64,
      TID_AND_32_WG128_NEG,
      AXIS_2D_Y_EQ_0,
      AXIS_2D_Y_LT_2,
      AXIS_2D_Y_LT_3_NEG,
      AXIS_2D_OR_XY_EQ_0,
      AXIS_3D_COMPOUND_AND,
      AXIS_3D_NESTED_IF,
      AXIS_3D_Y_LT_5_NEG,
      QUAD_DERIV_TID_NEG,
      QUAD_DERIV_SG0_POS,
   };
   const struct {
      enum pred_kind kind;
      uint16_t wg[3];
      bool quad_deriv;
      bool expect_narrow;
   } cases[] = {
      {SG_EQ_0, {256, 1, 1}, false, true},
      {SG_LT_1, {256, 1, 1}, false, true},
      {SG_NE_0_ELSE, {256, 1, 1}, false, true},
      {SG_EQ_1_NEG, {256, 1, 1}, false, false},
      {TID_SHR5_EQ_0, {256, 1, 1}, false, true},
      {TID_SHR4_LT_2, {256, 1, 1}, false, true},
      {TID_SHR6_EQ_0_NEG, {256, 1, 1}, false, false},
      {TID_UDIV32_EQ_0, {256, 1, 1}, false, true},
      {TID_AND_NOT31_EQ_0, {256, 1, 1}, false, true},
      {TID_AND_32_WG64, {64, 1, 1}, false, true},
      {TID_AND_32_WG128_NEG, {128, 1, 1}, false, false},
      {AXIS_2D_Y_EQ_0, {32, 8, 1}, false, true},
      {AXIS_2D_Y_LT_2, {16, 16, 1}, false, true},
      {AXIS_2D_Y_LT_3_NEG, {16, 16, 1}, false, false},
      {AXIS_2D_OR_XY_EQ_0, {16, 16, 1}, false, true},
      {AXIS_3D_COMPOUND_AND, {8, 8, 4}, false, true},
      {AXIS_3D_NESTED_IF, {8, 8, 4}, false, true},
      {AXIS_3D_Y_LT_5_NEG, {8, 8, 4}, false, false},
      {QUAD_DERIV_TID_NEG, {16, 16, 1}, true, false},
      {QUAD_DERIV_SG0_POS, {16, 16, 1}, true, true},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(c.kind);
      nir_builder b = compute_shader("sg0-pred", c.wg[0], c.wg[1], c.wg[2]);
      b.shader->info.shared_size = 1024;
      if (c.quad_deriv)
         b.shader->info.derivative_group = DERIVATIVE_GROUP_QUADS;

      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *lx = nir_channel(&b, lid, 0);
      nir_def *ly = nir_channel(&b, lid, 1);
      nir_def *lz = nir_channel(&b, lid, 2);
      nir_def *sg = nir_load_subgroup_id(&b);
      nir_def *addr = nir_u2u16(&b, nir_ishl_imm(&b, tid, 2));

      store_shared_word(&b, tid, addr);
      emit_barrier(&b, nir_var_mem_shared, SCOPE_WORKGROUP, SCOPE_WORKGROUP);

      if (c.kind == SG_NE_0_ELSE) {
         nir_push_if(&b, nir_ine_imm(&b, sg, 0));
         nir_push_else(&b, NULL);
         nir_def *v = load_shared_word(&b, addr);
         store_shared_word(&b, nir_iadd_imm(&b, v, 1), addr);
         nir_pop_if(&b, NULL);
      } else if (c.kind == AXIS_3D_NESTED_IF) {
         nir_push_if(&b, nir_ieq_imm(&b, lz, 0));
         nir_push_if(&b, nir_ult_imm(&b, ly, 4));
         nir_def *v = load_shared_word(&b, addr);
         store_shared_word(&b, nir_iadd_imm(&b, v, 1), addr);
         nir_pop_if(&b, NULL);
         nir_pop_if(&b, NULL);
      } else {
         nir_def *cond = NULL;
         switch (c.kind) {
         case SG_EQ_0:
         case QUAD_DERIV_SG0_POS:
            cond = nir_ieq_imm(&b, sg, 0);
            break;
         case SG_LT_1:
            cond = nir_ult_imm(&b, sg, 1);
            break;
         case SG_EQ_1_NEG:
            cond = nir_ieq_imm(&b, sg, 1);
            break;
         case TID_SHR5_EQ_0:
            cond = nir_ieq_imm(&b, nir_ushr_imm(&b, tid, 5), 0);
            break;
         case TID_SHR4_LT_2:
            cond = nir_ult_imm(&b, nir_ushr_imm(&b, tid, 4), 2);
            break;
         case TID_SHR6_EQ_0_NEG:
            cond = nir_ieq_imm(&b, nir_ushr_imm(&b, tid, 6), 0);
            break;
         case TID_UDIV32_EQ_0:
            cond = nir_ieq_imm(&b, nir_udiv(&b, tid, nir_imm_int(&b, 32)), 0);
            break;
         case TID_AND_NOT31_EQ_0:
            cond = nir_ieq_imm(&b, nir_iand_imm(&b, tid, ~31u), 0);
            break;
         case TID_AND_32_WG64:
         case TID_AND_32_WG128_NEG:
            cond = nir_ieq_imm(&b, nir_iand_imm(&b, tid, 32u), 0);
            break;
         case AXIS_2D_Y_EQ_0:
            cond = nir_ieq_imm(&b, ly, 0);
            break;
         case AXIS_2D_Y_LT_2:
            cond = nir_ult_imm(&b, ly, 2);
            break;
         case AXIS_2D_Y_LT_3_NEG:
            cond = nir_ult_imm(&b, ly, 3);
            break;
         case AXIS_2D_OR_XY_EQ_0:
            cond = nir_ieq_imm(&b, nir_ior(&b, lx, ly), 0);
            break;
         case AXIS_3D_COMPOUND_AND:
            cond = nir_iand(&b, nir_ieq_imm(&b, lz, 0), nir_ult_imm(&b, ly, 4));
            break;
         case AXIS_3D_Y_LT_5_NEG:
            cond = nir_iand(&b, nir_ieq_imm(&b, lz, 0), nir_ult_imm(&b, ly, 5));
            break;
         case QUAD_DERIV_TID_NEG:
            cond = nir_ult_imm(&b, tid, 32);
            break;
         default:
            UNREACHABLE("handled above");
         }
         nir_push_if(&b, cond);
         nir_def *v = load_shared_word(&b, addr);
         store_shared_word(&b, nir_iadd_imm(&b, v, 1), addr);
         nir_pop_if(&b, NULL);
      }

      emit_barrier(&b, nir_var_mem_shared, SCOPE_WORKGROUP, SCOPE_WORKGROUP);

      nir_push_if(&b, nir_ieq_imm(&b, sg, 0));
      nir_def *res = load_shared_word(&b, nir_imm_intN_t(&b, 0, 16));
      store_global_word(&b, res, nir_imm_int64(&b, 0));
      nir_pop_if(&b, NULL);

      EXPECT_EQ(agx_nir_narrow_subgroup0_barriers(b.shader), c.expect_narrow)
         << "kind=" << c.kind;
      nir_validate_shader(b.shader, "sg0-pred");
      mesa_scope scopes[2];
      ASSERT_NO_FATAL_FAILURE(collect_barrier_exec_scopes(b.shader, scopes, 2));
      EXPECT_EQ(scopes[0], SCOPE_WORKGROUP) << "kind=" << c.kind;
      EXPECT_EQ(scopes[1], c.expect_narrow ? SCOPE_SUBGROUP : SCOPE_WORKGROUP)
         << "kind=" << c.kind;
      ralloc_free(b.shader);
   }
}
