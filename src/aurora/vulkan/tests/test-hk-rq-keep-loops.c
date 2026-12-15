/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify that hk_preprocess_nir_internal() keeps loops containing whole ray
 * queries rolled (nir_loop_control_dont_unroll) while leaving loops that index
 * a ray-query array with a non-constant index eligible for unrolling so the
 * array splits into fixed contexts.
 */
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "aurora/compiler/agx_compile.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);          \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct loop_stats {
   unsigned total_loops;
   unsigned dont_unroll_loops;
};

static void
collect_loop_stats(struct exec_list *cf_list, struct loop_stats *stats)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         collect_loop_stats(&nif->then_list, stats);
         collect_loop_stats(&nif->else_list, stats);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         stats->total_loops++;
         if (loop->control == nir_loop_control_dont_unroll)
            stats->dont_unroll_loops++;
         collect_loop_stats(&loop->body, stats);
      }
   }
}

static struct loop_stats
shader_loop_stats(const nir_shader *nir)
{
   struct loop_stats stats = {0};
   nir_foreach_function_impl(impl, nir)
      collect_loop_stats(&impl->body, &stats);
   return stats;
}

static unsigned
count_rq_init(const nir_shader *nir, bool *all_const_indexed)
{
   unsigned n = 0;
   bool const_only = true;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_rq_initialize)
               continue;
            n++;
            nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
            for (; deref && deref->deref_type != nir_deref_type_var;
                 deref = nir_deref_instr_parent(deref)) {
               if (deref->deref_type == nir_deref_type_array &&
                   !nir_src_is_const(deref->arr.index))
                  const_only = false;
            }
         }
      }
   }
   if (all_const_indexed)
      *all_const_indexed = const_only;
   return n;
}

static void
emit_rq_step(nir_builder *b, nir_def *rq, nir_def *as, nir_variable *acc)
{
   nir_rq_initialize(b, rq, as, nir_imm_int(b, 0), nir_imm_int(b, 0xff),
                     nir_imm_vec3(b, 0, 0, -1), nir_imm_float(b, 0),
                     nir_imm_vec3(b, 0, 0, 1), nir_imm_float(b, 10));
   nir_def *proceed = nir_b2i32(b, nir_rq_proceed(b, 1, rq));
   nir_def *hit = nir_rq_load(b, 1, 32, rq,
                              .ray_query_value =
                                 nir_ray_query_value_intersection_type,
                              .committed = true);
   nir_rq_terminate(b, rq);
   nir_store_var(b, acc,
                 nir_iadd(b, nir_load_var(b, acc), nir_iadd(b, proceed, hit)),
                 0x1);
}

static void
check_scalar_rq_loop_kept(struct hk_physical_device *pdev,
                          mesa_shader_stage stage)
{
   nir_builder b = nir_builder_init_simple_shader(stage, &agx_nir_options,
                                                  "scalar_rq_loop");
   nir_variable *rq =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "rq");
   rq->data.ray_query = true;
   nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *acc =
      nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_def *as = nir_load_global_constant(&b, 1, 64,
                                          nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 0x1);
   nir_store_var(&b, acc, nir_imm_int(&b, 0), 0x1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iv);
      nir_push_if(&b, nir_uge_imm(&b, i, 8));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      emit_rq_step(&b, &nir_build_deref_var(&b, rq)->def, as, acc);
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 0x1);
   }
   nir_pop_loop(&b, loop);

   nir_store_global(&b, nir_load_var(&b, acc),
                    nir_imm_int64(&b, 0x2000000000ull), .write_mask = 0x1,
                    .align_mul = 4);
   nir_validate_shader(b.shader, "before scalar_rq_loop");

   hk_preprocess_nir_internal(&pdev->vk, b.shader);
   nir_validate_shader(b.shader, "after scalar_rq_loop");

   struct loop_stats stats = shader_loop_stats(b.shader);
   CHECK(stats.total_loops == 1);
   CHECK(stats.dont_unroll_loops == 1);
   CHECK(count_rq_init(b.shader, NULL) == 1);

   ralloc_free(b.shader);
}

static void
check_indexed_rq_array_unrolled(struct hk_physical_device *pdev)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "indexed_rq_array");
   const struct glsl_type *arr_type =
      glsl_array_type(glsl_uint64_t_type(), 4, 8);
   nir_variable *rqs = nir_local_variable_create(b.impl, arr_type, "rqs");
   rqs->data.ray_query = true;
   nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *acc =
      nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_def *as = nir_load_global_constant(&b, 1, 64,
                                          nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 0x1);
   nir_store_var(&b, acc, nir_imm_int(&b, 0), 0x1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iv);
      nir_push_if(&b, nir_uge_imm(&b, i, 4));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_deref_instr *elem =
         nir_build_deref_array(&b, nir_build_deref_var(&b, rqs), i);
      emit_rq_step(&b, &elem->def, as, acc);
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 0x1);
   }
   nir_pop_loop(&b, loop);

   nir_store_global(&b, nir_load_var(&b, acc),
                    nir_imm_int64(&b, 0x2000000000ull), .write_mask = 0x1,
                    .align_mul = 4);
   nir_validate_shader(b.shader, "before indexed_rq_array");

   hk_preprocess_nir_internal(&pdev->vk, b.shader);
   nir_validate_shader(b.shader, "after indexed_rq_array");

   struct loop_stats stats = shader_loop_stats(b.shader);
   bool all_const = false;
   CHECK(stats.total_loops == 0);
   CHECK(count_rq_init(b.shader, &all_const) == 4);
   CHECK(all_const);

   ralloc_free(b.shader);
}

static void
check_const_indexed_rq_array_kept(struct hk_physical_device *pdev)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_TESS_EVAL, &agx_nir_options, "const_indexed_rq_array");
   const struct glsl_type *arr_type =
      glsl_array_type(glsl_uint64_t_type(), 2, 8);
   nir_variable *rqs = nir_local_variable_create(b.impl, arr_type, "rqs");
   rqs->data.ray_query = true;
   nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *acc =
      nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_def *as = nir_load_global_constant(&b, 1, 64,
                                          nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 0x1);
   nir_store_var(&b, acc, nir_imm_int(&b, 0), 0x1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iv);
      nir_push_if(&b, nir_uge_imm(&b, i, 8));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_deref_instr *elem =
         nir_build_deref_array_imm(&b, nir_build_deref_var(&b, rqs), 0);
      emit_rq_step(&b, &elem->def, as, acc);
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 0x1);
   }
   nir_pop_loop(&b, loop);

   nir_store_global(&b, nir_load_var(&b, acc),
                    nir_imm_int64(&b, 0x2000000000ull), .write_mask = 0x1,
                    .align_mul = 4);
   nir_validate_shader(b.shader, "before const_indexed_rq_array");

   hk_preprocess_nir_internal(&pdev->vk, b.shader);
   nir_validate_shader(b.shader, "after const_indexed_rq_array");

   struct loop_stats stats = shader_loop_stats(b.shader);
   CHECK(stats.total_loops == 1);
   CHECK(stats.dont_unroll_loops == 1);
   CHECK(count_rq_init(b.shader, NULL) == 1);

   ralloc_free(b.shader);
}

static void
check_nested_outer_kept_after_inner_unroll(struct hk_physical_device *pdev)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "nested_rq_array");
   const struct glsl_type *arr_type =
      glsl_array_type(glsl_uint64_t_type(), 4, 8);
   nir_variable *rqs = nir_local_variable_create(b.impl, arr_type, "rqs");
   rqs->data.ray_query = true;
   nir_variable *jv = nir_local_variable_create(b.impl, glsl_uint_type(), "j");
   nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *acc =
      nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_def *as = nir_load_global_constant(&b, 1, 64,
                                          nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_store_var(&b, jv, nir_imm_int(&b, 0), 0x1);
   nir_store_var(&b, acc, nir_imm_int(&b, 0), 0x1);

   nir_loop *outer = nir_push_loop(&b);
   {
      nir_def *j = nir_load_var(&b, jv);
      nir_push_if(&b, nir_uge_imm(&b, j, 8));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_store_var(&b, iv, nir_imm_int(&b, 0), 0x1);
      nir_loop *inner = nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, iv);
         nir_push_if(&b, nir_uge_imm(&b, i, 4));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_deref_instr *elem =
            nir_build_deref_array(&b, nir_build_deref_var(&b, rqs), i);
         emit_rq_step(&b, &elem->def, as, acc);
         nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 0x1);
      }
      nir_pop_loop(&b, inner);

      nir_store_var(&b, jv, nir_iadd_imm(&b, j, 1), 0x1);
   }
   nir_pop_loop(&b, outer);

   nir_store_global(&b, nir_load_var(&b, acc),
                    nir_imm_int64(&b, 0x2000000000ull), .write_mask = 0x1,
                    .align_mul = 4);
   nir_validate_shader(b.shader, "before nested_rq_array");

   hk_preprocess_nir_internal(&pdev->vk, b.shader);
   nir_validate_shader(b.shader, "after nested_rq_array");

   struct loop_stats stats = shader_loop_stats(b.shader);
   bool all_const = false;
   CHECK(stats.total_loops == 1);
   CHECK(stats.dont_unroll_loops == 1);
   CHECK(count_rq_init(b.shader, &all_const) == 4);
   CHECK(all_const);

   ralloc_free(b.shader);
}

static void
check_non_rq_loop_unrolled(struct hk_physical_device *pdev)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "plain_loop");
   nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *acc =
      nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_def *id = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 0x1);
   nir_store_var(&b, acc, id, 0x1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iv);
      nir_push_if(&b, nir_uge_imm(&b, i, 4));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_store_var(&b, acc, nir_iadd(&b, nir_load_var(&b, acc), i), 0x1);
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 0x1);
   }
   nir_pop_loop(&b, loop);

   nir_store_global(&b, nir_load_var(&b, acc),
                    nir_imm_int64(&b, 0x2000000000ull), .write_mask = 0x1,
                    .align_mul = 4);
   nir_validate_shader(b.shader, "before plain_loop");

   hk_preprocess_nir_internal(&pdev->vk, b.shader);
   nir_validate_shader(b.shader, "after plain_loop");

   struct loop_stats stats = shader_loop_stats(b.shader);
   CHECK(stats.total_loops == 0);

   ralloc_free(b.shader);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   const enum agx_chip chips[] = {
      AGX_CHIP_G17S,
      AGX_CHIP_G16G,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); i++) {
      struct hk_physical_device pdev = {
         .dev.chip = chips[i],
      };
      check_scalar_rq_loop_kept(&pdev, MESA_SHADER_TESS_EVAL);
      check_scalar_rq_loop_kept(&pdev, MESA_SHADER_COMPUTE);
      check_indexed_rq_array_unrolled(&pdev);
      check_const_indexed_rq_array_kept(&pdev);
      check_nested_outer_kept_after_inner_unroll(&pdev);
      check_non_rq_loop_unrolled(&pdev);
   }

   glsl_type_singleton_decref();
   printf("PASS\n");
   return 0;
}
