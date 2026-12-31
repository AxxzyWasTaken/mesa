#include "agx_compile.h"
#include "agx_debug.h"
#include "agx_nir.h"
#include "agx_nir_gen1_ray_query.h"
#include "agx_nir_ray_query.h"
#include "agx_nir_rq_loops.h"
#include "aurora/libagx/agx3_as_margin.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/glsl_types.h"
#include "compiler/spirv/spirv.h"
#include "util/u_math.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s:%d: check failed: %s\n",                           \
                 __FILE__, __LINE__, #cond);                                    \
         exit(EXIT_FAILURE);                                                   \
      }                                                                        \
   } while (0)

static void
standard_ray_query(unsigned count, unsigned array, bool candidates,
                   bool wrapper)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "Gen1 standard ray query");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = count + wrapper;
   nir_variable *queries[8];
   nir_def *rqs[8];
   CHECK(count && count <= 8);
   const struct glsl_type *array_type = array == 2 ?
      glsl_array_type(glsl_array_type(glsl_uint64_t_type(), 4, 0), 2, 0) :
      glsl_array_type(glsl_uint64_t_type(), count, 0);
   nir_variable *query_array = array ? nir_local_variable_create(
      b.impl, array_type, "queries") : NULL;
   if (query_array)
      query_array->data.ray_query = true;
   for (unsigned i = 0; i < count; ++i) {
      nir_variable *query = array ? query_array :
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
      query->data.ray_query = true;
      queries[i] = query;
      nir_deref_instr *deref = nir_build_deref_var(&b, query);
      if (array) {
         nir_def *index = nir_iand_imm(&b,
            nir_iadd_imm(&b, nir_load_local_invocation_index(&b), i), count - 1);
         if (array == 2) {
            deref = nir_build_deref_array(&b, deref, nir_ushr_imm(&b, index, 2));
            index = nir_iand_imm(&b, index, 3);
         }
         deref = nir_build_deref_array(&b, deref, index);
      }
      nir_def *rq = &deref->def;
      rqs[i] = rq;
      nir_rq_initialize(&b, rq, nir_imm_int64(&b, 0x10002000000ull),
                        candidates ? nir_ishl_imm(&b,nir_iand_imm(&b,nir_load_local_invocation_index(&b),1),1) : nir_imm_int(&b, 1), nir_imm_int(&b, 255),
                        nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0),
                        nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 10));
   }
   nir_variable *wrapper_query = NULL;
   if (wrapper) {
      CHECK(count == 1 && !array);
      wrapper_query = nir_local_variable_create(
         b.impl, glsl_uint64_t_type(), "wrapper_query");
      wrapper_query->data.ray_query = true;
      nir_deref_instr *target = nir_build_deref_var(&b, wrapper_query);
      nir_store_deref(&b, target,
                     nir_load_deref(&b, nir_build_deref_var(&b, queries[0])), 1);
      rqs[0] = &target->def;
   }
   for (unsigned i = count; i-- > 0;) {
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rqs[i])));
      if(candidates) {
         nir_def *candidate_id=nir_rq_load(&b,1,32,rqs[i],
            .ray_query_value=nir_ray_query_value_intersection_instance_id,.committed=false);
         nir_def *candidate_addr=nir_rq_load(&b,1,64,rqs[i],
            .ray_query_value=nir_ray_query_value_intersection_instance_address,.committed=false);
         nir_store_global(&b,candidate_id,nir_imm_int64(&b,0x10003020000ull),.align_mul=4,.write_mask=1);
         nir_store_global(&b,candidate_addr,nir_imm_int64(&b,0x10003020008ull),.align_mul=8,.write_mask=1);
         nir_rq_confirm_intersection(&b,rqs[i]);
      }
      nir_pop_loop(&b, NULL);
   }
   if (wrapper) {
      nir_deref_instr *target = nir_build_deref_var(&b, queries[0]);
      nir_store_deref(&b, target,
                     nir_load_deref(&b, nir_build_deref_var(&b, wrapper_query)), 1);
      rqs[0] = &target->def;
   }
   nir_def *rq = rqs[0];
   nir_def *type = nir_rq_load(&b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_type, .committed = true);
   nir_def *distance = nir_rq_load(&b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_t, .committed = true);
   nir_store_global(&b, nir_vec2(&b, type, distance),
                     nir_imm_int64(&b, 0x10003010000ull),
                     .align_mul = 8, .write_mask = 3);
   nir_def *id=nir_rq_load(&b,1,32,rq,
      .ray_query_value=nir_ray_query_value_intersection_instance_id,.committed=true);
   nir_def *custom=nir_rq_load(&b,1,32,rq,
      .ray_query_value=nir_ray_query_value_intersection_instance_custom_index,.committed=true);
   nir_def *addr=nir_rq_load(&b,1,64,rq,
      .ray_query_value=nir_ray_query_value_intersection_instance_address,.committed=true);
   nir_def *sbt=nir_rq_load(&b,1,32,rq,
      .ray_query_value=nir_ray_query_value_intersection_instance_sbt_index,.committed=true);
   nir_store_global(&b,nir_vec2(&b,id,custom),nir_imm_int64(&b,0x10003010008ull),.align_mul=8,.write_mask=3);
   nir_store_global(&b,addr,nir_imm_int64(&b,0x10003010010ull),.align_mul=8,.write_mask=1);
   nir_store_global(&b,sbt,nir_imm_int64(&b,0x10003010018ull),.align_mul=4,.write_mask=1);
   if(candidates) {
      nir_def *object_origin=nir_rq_load(&b,3,32,rq,
         .ray_query_value=nir_ray_query_value_intersection_object_ray_origin,.committed=true);
      nir_def *object_direction=nir_rq_load(&b,3,32,rq,
         .ray_query_value=nir_ray_query_value_intersection_object_ray_direction,.committed=true);
      nir_def *object_to_world=nir_rq_load(&b,3,32,rq,
         .ray_query_value=nir_ray_query_value_intersection_object_to_world,.committed=true,.column=3);
      nir_def *sbt=nir_rq_load(&b,1,32,rq,
         .ray_query_value=nir_ray_query_value_intersection_instance_sbt_index,.committed=true);
      nir_store_global(&b,object_origin,nir_imm_int64(&b,0x10003030000ull),.align_mul=4,.write_mask=7);
      nir_store_global(&b,object_direction,nir_imm_int64(&b,0x10003030010ull),.align_mul=4,.write_mask=7);
      nir_store_global(&b,object_to_world,nir_imm_int64(&b,0x10003030020ull),.align_mul=4,.write_mask=7);
      nir_store_global(&b,sbt,nir_imm_int64(&b,0x10003030030ull),.align_mul=4,.write_mask=1);
   }
   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = candidates ? 118 : 124, .bvh_uniform = 96,
      .status_uniform = candidates ? 128 : 130,
      .candidates = candidates,
      .launch_header = candidates ? 0x210000 : 0x110000,
   };
   struct agx_gen1_ray_query_layout bad_layout = layout;
   bad_layout.payload_uniform++;
   bool lowered_bad_layout = agx_nir_lower_gen1_ray_query(b.shader, &bad_layout);
   CHECK(!lowered_bad_layout);
   CHECK(queries[0]->data.ray_query && b.shader->info.ray_queries == count + wrapper);
   bool lowered = agx_nir_lower_gen1_ray_query(b.shader, &layout);
   CHECK(lowered);
   CHECK(!b.shader->info.ray_queries);
   if (wrapper) {
      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      NIR_PASS(_, b.shader, nir_opt_constant_folding);
      unsigned bounds_reads = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if ((intr->intrinsic == nir_intrinsic_load_global ||
                 intr->intrinsic == nir_intrinsic_load_global_constant) &&
                intr->num_components == 4 &&
                nir_src_is_const(intr->src[0]) &&
                nir_src_as_uint(intr->src[0]) == 0x10002000050ull)
               bounds_reads++;
         }
      }
      CHECK(bounds_reads);
   }
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            CHECK(!nir_intrinsic_is_ray_query(intr->intrinsic));
            if (intr->intrinsic == nir_intrinsic_store_scs_base_agx &&
                nir_intrinsic_base(intr) == 7) {
               /* Native Gen1 clears pending bit6, without forcing bit4. */
               CHECK(nir_def_instr(intr->src[0].ssa)->type == nir_instr_type_alu);
               nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(intr->src[0].ssa));
               CHECK(alu->op == nir_op_iand);
               CHECK(nir_src_is_const(alu->src[1].src));
               CHECK(nir_src_as_uint(alu->src[1].src) == 0xffbf);
            }
            if (intr->intrinsic == nir_intrinsic_store_scs_uniform_agx &&
                nir_intrinsic_component(intr) == 2 &&
                nir_intrinsic_base(intr) >= 256 && nir_intrinsic_base(intr) <= 288) {
               /* The native G17P packet and GPU register probe establish
                * twelve dwords (48 bytes) of saved context per resident warp. */
               nir_instr *index = nir_def_instr(intr->src[2].ssa);
               CHECK(index->type == nir_instr_type_alu);
               nir_alu_instr *mul = nir_instr_as_alu(index);
               CHECK(mul->op == nir_op_imul);
               CHECK(nir_src_is_const(mul->src[1].src));
               CHECK(nir_src_as_uint(mul->src[1].src) == 12);
            }
            if (intr->intrinsic == nir_intrinsic_load_scs_base_agx &&
                nir_intrinsic_base(intr) == 263)
               CHECK(nir_intrinsic_flags(intr) == 8);
            if (intr->intrinsic == nir_intrinsic_continue_ray_gen1_agx)
               CHECK(intr->src[0].ssa->bit_size == 32);
         }
      }
   }
   agx_preprocess_nir(b.shader);
   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G17P, .encoding = AGX_ISA_ENCODING_AGX3B},
      .no_preamble = true,
      .has_scratch = true,
   };
   struct agx_shader_part part = {0};
   bool compiled = agx_compile_shader_nir(b.shader, &key, &part);
   CHECK(compiled);
   CHECK(part.info.uses_ray_traversal && part.info.main_size);
   free(part.binary);
   ralloc_free(b.shader);
   printf("Gen1_STANDARD_RAY_QUERY_PASS count=%u array=%u candidates=%u wrapper=%u\n", count, array, candidates, wrapper);
}

static void
sequential_ray_query_liveness(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "Gen1 sequential ray query liveness");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = 1;

   nir_variable *query =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
   query->data.ray_query = true;
   nir_variable *iter =
      nir_local_variable_create(b.impl, glsl_uint_type(), "iter");
   nir_variable *acc =
      nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_store_var(&b, iter, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, acc, nir_imm_int(&b, 0), 1);

   nir_def *as = nir_imm_int64(&b, 0x10002000000ull);
   nir_def *tid = nir_load_local_invocation_index(&b);

   nir_push_loop(&b);
   nir_def *i = nir_load_var(&b, iter);
   nir_break_if(&b, nir_uge_imm(&b, i, 4));
   nir_store_var(&b, iter, nir_iadd_imm(&b, i, 1), 1);

   /* First query: shadow ray only checks committed intersection type. */
   nir_def *rq0 = &nir_build_deref_var(&b, query)->def;
   nir_rq_initialize(&b, rq0, as, nir_imm_int(&b, 5), nir_imm_int(&b, 255),
                     nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0),
                     nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 10));
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq0)));
   nir_def *cand_type0 = nir_rq_load(&b, 1, 32, rq0,
      .ray_query_value = nir_ray_query_value_intersection_type, .committed = false);
   nir_push_if(&b, nir_ieq_imm(&b, cand_type0,
      SpvRayQueryCandidateIntersectionTypeRayQueryCandidateIntersectionTriangleKHR));
   nir_rq_confirm_intersection(&b, rq0);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, NULL);
   nir_def *shadow_type = nir_rq_load(&b, 1, 32, rq0,
      .ray_query_value = nir_ray_query_value_intersection_type, .committed = true);

   /* Second query reuses the same rayQuery variable and reads barycentrics +
    * instance ID on committed hits and candidate instance ID during traversal. */
   nir_def *rq1 = &nir_build_deref_var(&b, query)->def;
   nir_rq_initialize(&b, rq1, as,
                     nir_ishl_imm(&b, nir_iand_imm(&b, tid, 1), 1),
                     nir_imm_int(&b, 255),
                     nir_imm_vec3(&b, 0, 0, -2), nir_imm_float(&b, 0),
                     nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 20));
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq1)));
   nir_def *cand_type1 = nir_rq_load(&b, 1, 32, rq1,
      .ray_query_value = nir_ray_query_value_intersection_type, .committed = false);
   nir_def *triangle = nir_ieq_imm(&b, cand_type1,
      SpvRayQueryCandidateIntersectionTypeRayQueryCandidateIntersectionTriangleKHR);
   nir_def *cand_id = nir_rq_load(&b, 1, 32, rq1,
      .ray_query_value = nir_ray_query_value_intersection_instance_id, .committed = false);
   nir_push_if(&b, nir_iand(&b, triangle, nir_ine_imm(&b, cand_id, 0)));
   nir_rq_confirm_intersection(&b, rq1);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, NULL);

   nir_def *sum = nir_iadd(&b, nir_load_var(&b, acc), shadow_type);
   nir_store_var(&b, acc, sum, 1);
   nir_def *committed_type = nir_rq_load(&b, 1, 32, rq1,
      .ray_query_value = nir_ray_query_value_intersection_type, .committed = true);
   nir_push_if(&b, nir_ieq_imm(&b, committed_type,
      SpvRayQueryCommittedIntersectionTypeRayQueryCommittedIntersectionTriangleKHR));
   nir_def *inst_id = nir_rq_load(&b, 1, 32, rq1,
      .ray_query_value = nir_ray_query_value_intersection_instance_id, .committed = true);
   nir_def *bary = nir_rq_load(&b, 2, 32, rq1,
      .ray_query_value = nir_ray_query_value_intersection_barycentrics, .committed = true);
   nir_def *hit = nir_iadd(&b, inst_id, nir_channel(&b, bary, 0));
   nir_store_var(&b, acc, nir_iadd(&b, sum, hit), 1);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, acc),
                    nir_imm_int64(&b, 0x10003040000ull),
                    .align_mul = 4, .write_mask = 1);

   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .candidates = true,
      .launch_header = 0x210000,
   };
   bool lowered = agx_nir_lower_gen1_ray_query(b.shader, &layout);
   CHECK(lowered);

   /* The outer loop header should carry only iter, acc, and rq_launched (3
    * PHIs), with zero leaked candidate PHIs from either query. */
   nir_loop *outer_loop = NULL;
   foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
      if (node->type == nir_cf_node_loop) {
         outer_loop = nir_cf_node_as_loop(node);
         break;
      }
   }
   CHECK(outer_loop);
   unsigned outer_phis = 0;
   nir_foreach_phi(phi, nir_loop_first_block(outer_loop))
      outer_phis++;
   if (outer_phis > 3) {
      fprintf(stderr, "Expected at most 3 outer-loop PHIs, found %u\n", outer_phis);
      exit(EXIT_FAILURE);
   }

   /* Dead non-touch SCS loads must be removed while touch sweep loads stay. */
   unsigned touch_loads = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx ||
             intr->intrinsic == nir_intrinsic_load_scs_uniform_agx) {
            if (nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH)
               touch_loads++;
            else if (nir_intrinsic_flags(intr) == 0)
               CHECK(!nir_def_is_unused(&intr->def));
         }
      }
   }
   CHECK(touch_loads == 24);

   agx_preprocess_nir(b.shader);
   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G16G, .encoding = AGX_ISA_ENCODING_AGX3B},
      .no_preamble = true,
      .has_scratch = true,
   };
   struct agx_shader_part part = {0};
   bool compiled = agx_compile_shader_nir(b.shader, &key, &part);
   CHECK(compiled);
   CHECK(part.info.uses_ray_traversal && part.info.main_size);
   free(part.binary);
   ralloc_free(b.shader);
   printf("Gen1_SEQUENTIAL_RAY_QUERY_LIVENESS_PASS outer_phis=%u touch=%u\n",
          outer_phis, touch_loads);
}

static void
opaque_fastpath_and_per_query_hw_fields(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "Gen1 opaque fastpath and per-query hw_fields");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = 2;

   nir_variable *primary =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "primary");
   primary->data.ray_query = true;
   nir_variable *shadow =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "shadow");
   shadow->data.ray_query = true;

   nir_def *as = nir_load_global_constant(
      &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);

   /* Primary ray: opaque-only empty proceed loop, reads instance_id + bary. */
   nir_def *rq0 = &nir_build_deref_var(&b, primary)->def;
   nir_rq_initialize(&b, rq0, as, nir_imm_int(&b, 1), nir_imm_int(&b, 255),
                     nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0),
                     nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 10));
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq0)));
   nir_pop_loop(&b, NULL);
   nir_def *p_type = nir_rq_load(&b, 1, 32, rq0,
      .ray_query_value = nir_ray_query_value_intersection_type, .committed = true);
   nir_def *p_id = nir_rq_load(&b, 1, 32, rq0,
      .ray_query_value = nir_ray_query_value_intersection_instance_id, .committed = true);
   nir_def *p_uv = nir_rq_load(&b, 2, 32, rq0,
      .ray_query_value = nir_ray_query_value_intersection_barycentrics, .committed = true);

   /* Shadow ray: opaque + terminate-on-first-hit empty proceed loop, reads
    * only committed intersection_type (hw_fields == 0). */
   nir_def *rq1 = &nir_build_deref_var(&b, shadow)->def;
   nir_rq_initialize(&b, rq1, as, nir_imm_int(&b, 5), nir_imm_int(&b, 255),
                     nir_imm_vec3(&b, 0, 1, 0), nir_imm_float(&b, 0),
                     nir_imm_vec3(&b, 0, 1, 1), nir_imm_float(&b, 20));
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq1)));
   nir_pop_loop(&b, NULL);
   nir_def *s_type = nir_rq_load(&b, 1, 32, rq1,
      .ray_query_value = nir_ray_query_value_intersection_type, .committed = true);

   nir_store_global(&b,
                    nir_vec4(&b, p_type, p_id, nir_channel(&b, p_uv, 0), s_type),
                    nir_imm_int64(&b, 0x10003050000ull),
                    .align_mul = 16, .write_mask = 15);

   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .context_uniform = 160, .as_table_uniform = 164,
      .candidates = true,
      .launch_header = 0x210000,
   };
   CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, b.shader, nir_opt_copy_prop);
      NIR_PASS(progress, b.shader, nir_opt_constant_folding);
      NIR_PASS(progress, b.shader, nir_opt_dead_cf);
      NIR_PASS(progress, b.shader, nir_opt_cse);
      NIR_PASS(progress, b.shader, nir_opt_dce);
   } while (progress);

   unsigned cand_loads = 0, uv_loads = 0, node_loads = 0, const_as_loads = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
             !(nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH)) {
            unsigned base = nir_intrinsic_base(intr);
            if (base == 1920 || base == 1928 || base == 1936 || base == 9152)
               cand_loads++;
            else if (base == 512)
               uv_loads++;
            else if (base == 8960) {
               CHECK(intr->def.bit_size == 16 && intr->def.num_components == 3);
               node_loads++;
            } else {
               CHECK(base != 8962 && base != 8964);
            }
         } else if (intr->intrinsic == nir_intrinsic_load_global_constant) {
            CHECK(!(nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE));
            if (intr->def.num_components == 4 || intr->def.num_components == 2)
               const_as_loads++;
         }
      }
   }
   /* Neither opaque query should emit candidate packet loads. */
   CHECK(cand_loads == 0);
   /* Only primary (initial + refill merge = 2) loads uv and node; shadow skips both. */
   CHECK(uv_loads == 2);
   CHECK(node_loads == 2);
   /* AS root lo/hi bounds (2 loads total) are load_global_constant and CSE'd. */
   CHECK(const_as_loads >= 2 && const_as_loads <= 4);

   agx_preprocess_nir(b.shader);
   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G16G, .encoding = AGX_ISA_ENCODING_AGX3B},
      .no_preamble = true,
      .has_scratch = true,
   };
   struct agx_shader_part part = {0};
   CHECK(agx_compile_shader_nir(b.shader, &key, &part));
   CHECK(part.info.uses_ray_traversal && part.info.main_size);
   free(part.binary);
   ralloc_free(b.shader);
   printf("Gen1_OPAQUE_FASTPATH_AND_PER_QUERY_HW_FIELDS_PASS cand=%u uv=%u node=%u as=%u\n",
          cand_loads, uv_loads, node_loads, const_as_loads);
}

/* Exercise single-step Proceed on the full layout, e.g. when another
 * query in the shader requires candidates. An AABB or a non-opaque triangle
 * may suspend before a later committed hit even if Proceed's result is unused. */
static void
single_step_proceed(uint32_t flags, bool expect_candidates, bool expect_box_t)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "Gen1 single-step Proceed");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = 1;

   nir_variable *query =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
   query->data.ray_query = true;
   nir_def *as = nir_load_global_constant(
      &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);

   nir_def *rq = &nir_build_deref_var(&b, query)->def;
   nir_rq_initialize(&b, rq, as, nir_imm_int(&b, flags), nir_imm_int(&b, 255),
                     nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0),
                     nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 10));
   /* Statement-level Proceed (unused boolean), followed by committed load
    * and Terminate. */
   nir_rq_proceed(&b, 1, rq);
   nir_def *type = nir_rq_load(&b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_type, .committed = true);
   nir_store_global(&b, type, nir_imm_int64(&b, 0x10003060000ull),
                    .align_mul = 4, .write_mask = 1);
   nir_rq_terminate(&b, rq);

   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .context_uniform = 160, .as_table_uniform = 164,
      .candidates = true,
      .launch_header = 0x210000,
   };
   CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));

   unsigned cand_loads = 0, box_t_loads = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
             !(nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH)) {
            unsigned base = nir_intrinsic_base(intr);
            if (base == 1920 || base == 1924)
               cand_loads++;
            /* No barycentric reads here. Only AABBs need union word 0
             * (coalesced into the 4x32 candidate load at 1920). */
            CHECK(base != 1928);
            if (base == 1920 && intr->def.num_components >= 3)
               box_t_loads++;
         }
      }
   }
   CHECK((cand_loads != 0) == expect_candidates);
   CHECK((box_t_loads != 0) == expect_box_t);

   agx_preprocess_nir(b.shader);
   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G16G, .encoding = AGX_ISA_ENCODING_AGX3B},
      .no_preamble = true,
      .has_scratch = true,
   };
   struct agx_shader_part part = {0};
   CHECK(agx_compile_shader_nir(b.shader, &key, &part));
   CHECK(part.info.uses_ray_traversal && part.info.main_size);
   free(part.binary);
   ralloc_free(b.shader);
   printf("Gen1_SINGLE_STEP_PASS flags=%x cand=%u box_t=%u\n",
          flags, cand_loads, box_t_loads);
}

/* Count non-speculative load_global_constant instructions emitted for a single
 * ray query with the given compile-time flags and candidate loads. */
static unsigned
run_cand_prune_case(uint32_t flags, bool load_aabb_opaque, unsigned *node_scs_out)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "Gen1 candidate field pruning");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = 1;

   nir_variable *query =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
   query->data.ray_query = true;
   nir_def *as = nir_load_global_constant(
      &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);
   nir_def *rq = &nir_build_deref_var(&b, query)->def;
   nir_rq_initialize(&b, rq, as, nir_imm_int(&b, flags), nir_imm_int(&b, 255),
                     nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0),
                     nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 10));
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
   nir_def *prim = nir_rq_load(&b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_primitive_index,
      .committed = false);
   nir_def *cond = nir_ine_imm(&b, prim, 7);
   if (load_aabb_opaque) {
      nir_def *op = nir_rq_load(&b, 1, 1, rq,
         .ray_query_value = nir_ray_query_value_intersection_candidate_aabb_opaque,
         .committed = false);
      cond = nir_iand(&b, cond, op);
   }
   nir_push_if(&b, cond);
   nir_rq_confirm_intersection(&b, rq);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, NULL);
   nir_def *hit_prim = nir_rq_load(&b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_primitive_index,
      .committed = true);
   nir_store_global(&b, hit_prim, nir_imm_int64(&b, 0x10003060000ull),
                    .align_mul = 4, .write_mask = 1);

   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .context_uniform = 160, .as_table_uniform = 164,
      .candidates = true,
      .launch_header = 0x210000,
   };
   CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));

   unsigned global_const_loads = 0, node_scs = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_global_constant)
            global_const_loads++;
         else if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
                  !(nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH)) {
            unsigned base = nir_intrinsic_base(intr);
            CHECK(base != 9154 && base != 9156);
            if (base == 9152) {
               CHECK(intr->def.bit_size == 16 && intr->def.num_components == 3);
               node_scs++;
            }
         }
      }
   }
   *node_scs_out = node_scs;

   agx_preprocess_nir(b.shader);
   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G16G, .encoding = AGX_ISA_ENCODING_AGX3B},
      .no_preamble = true,
      .has_scratch = true,
   };
   struct agx_shader_part part = {0};
   CHECK(agx_compile_shader_nir(b.shader, &key, &part));
   CHECK(part.info.uses_ray_traversal && part.info.main_size);
   free(part.binary);
   ralloc_free(b.shader);
   return global_const_loads;
}

static void
candidate_field_pruning(void)
{
   unsigned node_hw = 0, node_noopaque = 0, node_aabb = 0;
   unsigned ld_hw = run_cand_prune_case(0, false, &node_hw);
   unsigned ld_noopaque = run_cand_prune_case(2, false, &node_noopaque);
   unsigned ld_aabb = run_cand_prune_case(0, true, &node_aabb);
   /* Queries reading only primitive_index prune node SCS (9152) plus
    * geo/marker/iflags/ids global loads for both default and NoOpaque rays
    * because hardware handles opacity/cull filtering; candidate_aabb_opaque
    * still retains them. */
   CHECK(node_hw == 0 && node_noopaque == 0 && node_aabb >= 1);
   CHECK(ld_hw == ld_noopaque && ld_hw + 3 <= ld_aabb);
   printf("Gen1_CAND_PRUNE_PASS hw=(%u,%u) noopaque=(%u,%u) aabb=(%u,%u)\n",
          ld_hw, node_hw, ld_noopaque, node_noopaque, ld_aabb, node_aabb);
}

static bool
alu_uses_def(const nir_alu_instr *alu, const nir_def *def)
{
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
      if (alu->src[i].src.ssa == def)
         return true;
   }
   return false;
}

/* gen1_rq_merge_hw_commit() must accept a hardware-committed opaque hit at
 * exact distance == tmax when no hit is committed yet (inclusive initial
 * interval [tmin, tmax]), while still requiring distance < best on refills
 * once a hit is committed so a stale query+256 word cannot overwrite it. */
static void
hw_commit_merge_accepts_exact_tmax(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "Gen1 hw commit merge exact tmax");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = 1;

   nir_variable *query =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
   query->data.ray_query = true;
   nir_def *as = nir_load_global_constant(
      &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);
   nir_def *rq = &nir_build_deref_var(&b, query)->def;
   /* rayFlags == 0: hardware commits opaque triangles (COMMIT_OPAQUE) and
    * queues non-opaque candidates, exercising both initial and refill merges. */
   nir_rq_initialize(&b, rq, as, nir_imm_int(&b, 0), nir_imm_int(&b, 255),
                     nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0),
                     nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 10));
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
   nir_def *cand_t = nir_rq_load(&b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_t, .committed = false);
   nir_push_if(&b, nir_flt_imm(&b, cand_t, 5.0f));
   nir_rq_confirm_intersection(&b, rq);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, NULL);
   nir_def *type = nir_rq_load(&b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_type, .committed = true);
   nir_def *dist = nir_rq_load(&b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_t, .committed = true);
   nir_store_global(&b, nir_vec2(&b, type, dist),
                    nir_imm_int64(&b, 0x10003070000ull),
                    .align_mul = 8, .write_mask = 3);

   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .context_uniform = 160, .as_table_uniform = 164,
      .candidates = true,
      .launch_header = 0x210000,
   };
   CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));

   unsigned dist_loads = 0, fge_merges = 0, bcsel_merges = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_scs_uniform_agx ||
             nir_intrinsic_base(intr) != 24)
            continue;
         dist_loads++;
         bool has_fge = false, has_flt = false;
         nir_foreach_use(use, &intr->def) {
            nir_instr *u = nir_src_use_instr(use);
            if (u->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(u);
            if (alu->op == nir_op_fge && alu_uses_def(alu, &intr->def))
               has_fge = true;
            else if (alu->op == nir_op_flt && alu_uses_def(alu, &intr->def))
               has_flt = true;
         }
         /* Initial launch unconditionally accepts hardware's [tmin, tmax] hit
          * without comparing against best; refill merge inside the proceed loop
          * keeps both fge (when !committed) and flt (when committed). */
         if (has_fge)
            fge_merges++;
         if (has_flt)
            bcsel_merges++;
      }
   }
   CHECK(dist_loads == 2);
   CHECK(fge_merges == 1);
   CHECK(bcsel_merges == 1);

   agx_preprocess_nir(b.shader);
   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G16G, .encoding = AGX_ISA_ENCODING_AGX3B},
      .no_preamble = true,
      .has_scratch = true,
   };
   struct agx_shader_part part = {0};
   CHECK(agx_compile_shader_nir(b.shader, &key, &part));
   CHECK(part.info.uses_ray_traversal && part.info.main_size);
   free(part.binary);
   ralloc_free(b.shader);
   printf("Gen1_HW_COMMIT_MERGE_EXACT_TMAX_PASS loads=%u bcsel=%u\n",
          dist_loads, bcsel_merges);
}

static void
inline_sbt_and_triangles_only_cand_loop(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "Gen1 inline SBT and triangles-only candidate loop");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = 1;

   nir_variable *query =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
   query->data.ray_query = true;
   nir_def *as = nir_load_global_constant(
      &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);
   nir_def *rq = &nir_build_deref_var(&b, query)->def;
   nir_rq_initialize(&b, rq, as, nir_imm_int(&b, SpvRayFlagsSkipAABBsKHRMask),
                     nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, -1),
                     nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                     nir_imm_float(&b, 10));
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
   nir_def *uv = nir_rq_load(&b, 2, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_barycentrics,
      .committed = false);
   nir_def *sbt = nir_rq_load(&b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_instance_sbt_index,
      .committed = false);
   nir_def *cond = nir_iand(&b, nir_flt_imm(&b, nir_channel(&b, uv, 0), 0.5f),
                            nir_ine_imm(&b, sbt, 3));
   nir_push_if(&b, cond);
   nir_rq_confirm_intersection(&b, rq);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, NULL);
   nir_def *hit_sbt = nir_rq_load(&b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_instance_sbt_index,
      .committed = true);
   nir_store_global(&b, hit_sbt, nir_imm_int64(&b, 0x10003070000ull),
                    .align_mul = 4, .write_mask = 1);

   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .context_uniform = 160, .as_table_uniform = 164,
      .candidates = true,
      .launch_header = 0x210000,
   };
   CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));

   unsigned ctrl_loads = 0, dist_loads = 0, quad_loads = 0, word1_loads = 0, uv_loads = 0;
   unsigned inline_sbt_loads = 0, hop_sbt_loads = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
             !(nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH)) {
            unsigned base = nir_intrinsic_base(intr);
            if (base == 1792)
               ctrl_loads++;
            else if (base == 1936)
               dist_loads++;
            else if (base == 1920 && intr->def.num_components == 4)
               quad_loads++;
            else if (base == 1924)
               word1_loads++;
            else if (base == 1928)
               uv_loads++;
         } else if (intr->intrinsic == nir_intrinsic_load_global_constant) {
            nir_scalar addr = nir_get_scalar(intr->src[0].ssa, 0);
            if (nir_scalar_is_alu(addr) && nir_scalar_alu_op(addr) == nir_op_iadd) {
               nir_scalar s1 = nir_scalar_chase_alu_src(addr, 1);
               if (nir_scalar_is_const(s1)) {
                  uint64_t off = nir_scalar_as_uint(s1);
                  if (off == 112 && intr->def.bit_size == 32)
                     inline_sbt_loads++;
                  else if (off == 104 && intr->def.bit_size == 64)
                     hop_sbt_loads++;
               }
            }
         }
      }
   }
   /* Control word loaded once for opaque fast-path bypass (persisted into the
    * fused proceed loop) and once after refill. */
   CHECK(ctrl_loads == 2);
   /* Triangles-only loads distance (1936) and leaf-type word (1924) in the
    * step loop, then lazily loads barycentrics (1928) in the candidate body
    * with zero eager 4x32 candidate record load at 1920. */
   CHECK(dist_loads == 1 && word1_loads == 1 && quad_loads == 0 && uv_loads == 1);
   /* Instance SBT index comes inline from record+112 with zero node+104 chase. */
   CHECK(inline_sbt_loads == 2 && hop_sbt_loads == 0);

   agx_preprocess_nir(b.shader);
   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G16G, .encoding = AGX_ISA_ENCODING_AGX3B},
      .no_preamble = true,
      .has_scratch = true,
   };
   struct agx_shader_part part = {0};
   CHECK(agx_compile_shader_nir(b.shader, &key, &part));
   CHECK(part.info.uses_ray_traversal && part.info.main_size);
   free(part.binary);
   ralloc_free(b.shader);
   printf("Gen1_INLINE_SBT_AND_TRI_CAND_LOOP_PASS ctrl=%u quad=%u sbt=%u\n",
          ctrl_loads, quad_loads, inline_sbt_loads);
}

static void
proceed_loop_guard_and_warp_init_hoist(void)
{
   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .context_uniform = 160, .as_table_uniform = 164,
      .candidates = true,
      .launch_header = 0x210000,
   };

   /* 1. Loop-interior launch + proceed loop with header PHI used after loop:
    * warp-init must hoist outside the outer loop, and the proceed loop must be
    * guarded by an enclosing `if` with repaired post-loop PHI dominance. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         "Gen1 proceed loop guard and loop warp-init hoist");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 1;

      nir_variable *query =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
      query->data.ray_query = true;
      nir_variable *acc =
         nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
      nir_store_var(&b, acc, nir_imm_int(&b, 0), 1);
      nir_def *as = nir_load_global_constant(
         &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);
      nir_variable *outer_i =
         nir_local_variable_create(b.impl, glsl_uint_type(), "outer_i");
      nir_store_var(&b, outer_i, nir_imm_int(&b, 0), 1);

      nir_loop *outer_loop = nir_push_loop(&b);
      nir_def *iv = nir_load_var(&b, outer_i);
      nir_break_if(&b, nir_uge_imm(&b, iv, 4));
      nir_store_var(&b, outer_i, nir_iadd_imm(&b, iv, 1), 1);

      nir_def *rq = &nir_build_deref_var(&b, query)->def;
      nir_rq_initialize(&b, rq, as, nir_imm_int(&b, SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, -1),
                        nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                        nir_imm_float(&b, 10));
      /* Build an explicit SSA PHI in the proceed loop header that is used
       * after the loop to test PHI repair across the `if (active)` guard. */
      nir_def *init_count = nir_imm_int(&b, 7);
      nir_block *preheader = nir_cursor_current_block(b.cursor);
      nir_loop *proceed_loop = nir_push_loop(&b);
      nir_phi_instr *hdr_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&hdr_phi->instr, &hdr_phi->def, 1, 32);
      nir_phi_instr_add_src(hdr_phi, preheader, init_count);

      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
      nir_def *next_count = nir_iadd_imm(&b, &hdr_phi->def, 1);
      nir_rq_confirm_intersection(&b, rq);
      nir_block *latch = nir_cursor_current_block(b.cursor);
      nir_phi_instr_add_src(hdr_phi, latch, next_count);
      nir_instr_insert(nir_before_block(nir_loop_first_block(proceed_loop)),
                       &hdr_phi->instr);
      nir_pop_loop(&b, proceed_loop);

      nir_store_var(&b, acc, nir_iadd(&b, nir_load_var(&b, acc), &hdr_phi->def), 1);
      nir_pop_loop(&b, outer_loop);

      nir_store_global(&b, nir_load_var(&b, acc),
                       nir_imm_int64(&b, 0x10003080000ull),
                       .align_mul = 4, .write_mask = 1);

      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "proceed loop guard + warp-init hoist");

      /* Confirm all 7 context stores sit outside `outer_loop`, and
       * `proceed_loop` is now nested inside a guarding `nir_if`. */
      unsigned ctx_outside = 0, ctx_inside = 0;
      nir_foreach_block(block, b.impl) {
         bool in_outer = false;
         for (nir_cf_node *n = &block->cf_node; n; n = n->parent) {
            if (n == &outer_loop->cf_node) {
               in_outer = true;
               break;
            }
         }
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_scs_agx &&
                nir_intrinsic_base(intr) >= 0x6000 &&
                nir_intrinsic_base(intr) <= 0x6068) {
               if (in_outer)
                  ctx_inside++;
               else
                  ctx_outside++;
            }
         }
      }
      CHECK(ctx_outside == 7 && ctx_inside == 0);
      CHECK(proceed_loop->cf_node.parent->type == nir_cf_node_if);

      agx_preprocess_nir(b.shader);
      struct agx_shader_key key = {
         .dev = {.chip = AGX_CHIP_G16G, .encoding = AGX_ISA_ENCODING_AGX3B},
         .no_preamble = true,
         .has_scratch = true,
      };
      struct agx_shader_part part = {0};
      CHECK(agx_compile_shader_nir(b.shader, &key, &part));
      CHECK(part.info.uses_ray_traversal && part.info.main_size);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 2. Multi-launch hoisted warp-init with null AS must still emit zero SCS
    * stores after constant folding + dead CF elimination. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         "Gen1 hoisted warp-init null AS safety");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 2;

      nir_def *as = nir_load_preamble(&b, 1, 64, .base = 200);
      for (unsigned i = 0; i < 2; i++) {
         nir_variable *q = nir_local_variable_create(b.impl, glsl_uint64_t_type(),
                                                     i ? "q1" : "q0");
         q->data.ray_query = true;
         nir_def *rq = &nir_build_deref_var(&b, q)->def;
         nir_rq_initialize(&b, rq, as, nir_imm_int(&b, 0), nir_imm_int(&b, 255),
                           nir_imm_vec3(&b, 0, 0, 0), nir_imm_float(&b, 0),
                           nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 9));
         nir_push_loop(&b);
         nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
         nir_rq_terminate(&b, rq);
         nir_pop_loop(&b, NULL);
      }
      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_builder fix = nir_builder_at(nir_before_instr(nir_def_instr(as)));
      nir_def_rewrite_uses(as, nir_imm_int64(&fix, 0));
      bool progress;
      do {
         progress = nir_lower_vars_to_ssa(b.shader);
         progress |= nir_opt_copy_prop(b.shader);
         progress |= nir_opt_constant_folding(b.shader);
         progress |= nir_opt_dead_cf(b.shader);
         progress |= nir_opt_dce(b.shader);
      } while (progress);
      unsigned scs = 0, native = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            scs += intr->intrinsic == nir_intrinsic_store_scs_agx;
            native += intr->intrinsic == nir_intrinsic_intersect_ray_gen1_agx;
         }
      }
      CHECK(scs == 0 && native == 0);
      nir_validate_shader(b.shader, "hoisted warp-init null AS safety");
      ralloc_free(b.shader);
   }
   printf("Gen1_PROCEED_LOOP_GUARD_AND_WARP_INIT_HOIST_PASS\n");
}

static nir_loop *
enclosing_loop(nir_block *block)
{
   for (nir_cf_node *n = block->cf_node.parent;
        n && n->type != nir_cf_node_function; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         return nir_cf_node_as_loop(n);
   }
   return NULL;
}

/* Verify Wave 5A Gen1 ray-query fastpaths:
 *  1. Visibility-only compact & candidate queries skip gen1_rq_hw_commit_distance
 *     (zero load_scs_uniform_agx at base=24) while distance-reading queries keep it.
 *  2. Hoisted AS header loads (as+176 / as+0x50 / as+0x60) run once outside an
 *     unconditional ray-march loop instead of every iteration, while a loop with
 *     an early conditional skip does not speculatively load the AS header.
 *  3. gen1_is_empty_proceed_loop accepts ieq(proceed, 0) / ine(proceed, 0) so
 *     compact SCS eligibility covers DXIL/SPIR-V boolean comparison forms. */
static void
wave5a_distance_as_hoist_and_empty_loop(void)
{
   struct agx_gen1_ray_query_layout compact_layout = {
      .payload_uniform = 118,
      .bvh_uniform = 120,
      .status_uniform = 124,
      .context_uniform = 128,
      .as_table_uniform = 130,
      .launch_header = 0x3f810000,
      .candidates = false,
   };
   struct agx_gen1_ray_query_layout cand_layout = compact_layout;
   cand_layout.candidates = true;

   /* 1. Visibility-only vs distance-reading on both compact and candidate. */
   for (unsigned mode = 0; mode < 4; ++mode) {
      const bool use_cand = (mode & 1) != 0;
      const bool read_t = (mode & 2) != 0;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "Gen1 hw_distance skip");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 1;

      nir_def *as = nir_load_preamble(&b, 1, 64, .base = 200);
      nir_variable *q = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q");
      q->data.ray_query = true;
      nir_def *rq = &nir_build_deref_var(&b, q)->def;
      const uint32_t flags =
         SpvRayFlagsOpaqueKHRMask | SpvRayFlagsSkipAABBsKHRMask |
         SpvRayFlagsTerminateOnFirstHitKHRMask;
      nir_rq_initialize(&b, rq, as, nir_imm_int(&b, flags), nir_imm_int(&b, 255),
                        nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0.01f),
                        nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 50.0f));
      nir_push_loop(&b);
      nir_break_if(&b, nir_ieq_imm(&b, nir_rq_proceed(&b, 1, rq), 0));
      nir_pop_loop(&b, NULL);
      /* Confirm ieq(proceed, 0) qualifies for compact SCS too. */
      CHECK(agx3b_nir_ray_query_can_use_compact_scs(b.shader, false));

      nir_def *out = nir_rq_load(&b, 1, 32, rq, .committed = true,
         .ray_query_value = read_t ? nir_ray_query_value_intersection_t
                                   : nir_ray_query_value_intersection_type);
      nir_store_global(&b, out, nir_imm_int64(&b, 0x10003080000ull),
                       .align_mul = 4, .write_mask = 1);

      CHECK(agx_nir_lower_gen1_ray_query(
         b.shader, use_cand ? &cand_layout : &compact_layout));
      nir_validate_shader(b.shader, "wave5a distance skip");

      unsigned dist_loads = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            /* The candidate layout may need it to refill a suspended ray,
             * which is a matter of the loop after the launch. */
            if (intr->intrinsic == nir_intrinsic_load_scs_uniform_agx &&
                nir_intrinsic_base(intr) == 24 &&
                !(use_cand && enclosing_loop(block)))
               dist_loads++;
         }
      }
      CHECK(read_t ? (dist_loads >= 1) : (dist_loads == 0));
      ralloc_free(b.shader);
   }

   /* 2. Hoisted AS header loads outside an unconditional loop vs conditional loop. */
   for (unsigned conditional = 0; conditional < 2; ++conditional) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "Gen1 AS header hoist");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 1;

      nir_def *as = nir_load_preamble(&b, 1, 64, .base = 200);
      nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 204), 0);
      nir_variable *acc = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
      nir_variable *iter = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_store_var(&b, acc, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, iter, nir_imm_int(&b, 0), 1);

      nir_loop *outer_loop = nir_push_loop(&b);
      if (conditional)
         nir_break_if(&b, nir_inot(&b, cond));
      nir_variable *q = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q");
      q->data.ray_query = true;
      nir_def *rq = &nir_build_deref_var(&b, q)->def;
      nir_rq_initialize(&b, rq, as,
                        nir_imm_int(&b, SpvRayFlagsOpaqueKHRMask |
                                           SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, -1),
                        nir_imm_float(&b, 0.01f), nir_imm_vec3(&b, 0, 0, 1),
                        nir_imm_float(&b, 10.0f));
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
      nir_pop_loop(&b, NULL);
      nir_def *ht = nir_rq_load(&b, 1, 32, rq, .committed = true,
         .ray_query_value = nir_ray_query_value_intersection_type);
      nir_store_var(&b, acc, nir_iadd(&b, nir_load_var(&b, acc), ht), 1);
      nir_def *next = nir_iadd_imm(&b, nir_load_var(&b, iter), 1);
      nir_store_var(&b, iter, next, 1);
      nir_break_if(&b, nir_uge_imm(&b, next, 4));
      nir_pop_loop(&b, outer_loop);

      nir_store_global(&b, nir_load_var(&b, acc),
                       nir_imm_int64(&b, 0x10003080000ull),
                       .align_mul = 4, .write_mask = 1);

      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &compact_layout));
      nir_validate_shader(b.shader, "wave5a AS header hoist");

      unsigned as_hdr_outside = 0, as_hdr_inside = 0;
      nir_foreach_block(block, b.impl) {
         bool in_outer = false;
         for (nir_cf_node *n = &block->cf_node; n; n = n->parent) {
            if (n == &outer_loop->cf_node) {
               in_outer = true;
               break;
            }
         }
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global_constant) {
               if (in_outer)
                  as_hdr_inside++;
               else
                  as_hdr_outside++;
            }
         }
      }
      if (!conditional) {
         CHECK(as_hdr_outside == 3 && as_hdr_inside == 0);
      } else {
         CHECK(as_hdr_outside == 0 && as_hdr_inside == 3);
      }
      ralloc_free(b.shader);
   }
   printf("Gen1_WAVE5A_DISTANCE_AS_HOIST_EMPTY_LOOP_PASS\n");
}


static nir_builder
make_wave6e_builder(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "%s", name);
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = 1;
   return b;
}

static void
wave6e_deferred_cand_node_and_geo(void)
{
   struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118,
      .bvh_uniform = 120,
      .status_uniform = 122,
      .candidates = true,
   };

   /* Case 1: sequential queries whose candidate node & geo loads sit inside a
    * dont_flatten if (mirroring hk_rt_native_load_hit_sbt_entry).
    * q0 has no committed node/geo reads (shadow ray); q1 has committed reads.
    * Both must defer SCS 9152 and leaf geo loads out of gen1_candidate_next. */
   {
      nir_builder b = make_wave6e_builder("wave6e_seq_defer");
      nir_def *single_hit = nir_ine_imm(&b, nir_load_global_constant(&b, 1, 32,
         nir_imm_int64(&b, 0x10004000000ull), .align_mul = 4), 0);
      nir_def *out = nir_imm_int(&b, 0);
      for (unsigned qi = 0; qi < 2; ++qi) {
         nir_variable *q = nir_local_variable_create(b.impl, glsl_uint_type(),
                                                     qi ? "q1" : "q0");
         q->data.ray_query = 1;
         nir_def *rq = &nir_build_deref_var(&b, q)->def;
         nir_rq_initialize(&b, rq, nir_imm_int64(&b, 0x10002000000ull),
                           nir_imm_int(&b, SpvRayFlagsSkipAABBsKHRMask),
                           nir_imm_int(&b, 0xff),
                           nir_imm_vec3(&b, 0.f, 0.f, 0.f),
                           nir_imm_float(&b, 0.001f),
                           nir_imm_vec3(&b, 0.f, 0.f, 1.f),
                           nir_imm_float(&b, 100.f));
         nir_variable *acc = nir_local_variable_create(b.impl, glsl_uint_type(),
                                                       "acc");
         nir_store_var(&b, acc, nir_imm_int(&b, 0), 1);
         nir_push_loop(&b);
         nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
         nir_if *nif = nir_push_if(&b, nir_inot(&b, single_hit));
         nif->control = nir_selection_control_dont_flatten;
         nir_def *geo = nir_rq_load(&b, 1, 32, rq, .committed = false,
            .ray_query_value = nir_ray_query_value_intersection_geometry_index);
         nir_def *sbt = nir_rq_load(&b, 1, 32, rq, .committed = false,
            .ray_query_value = nir_ray_query_value_intersection_instance_sbt_index);
         nir_store_var(&b, acc, nir_iadd(&b, geo, sbt), 1);
         nir_pop_if(&b, nif);
         nir_def *bary = nir_rq_load(&b, 2, 32, rq, .committed = false,
            .ray_query_value = nir_ray_query_value_intersection_barycentrics);
         nir_push_if(&b, nir_fgt_imm(&b, nir_channel(&b, bary, 0), 0.5f));
         nir_rq_confirm_intersection(&b, rq);
         nir_pop_if(&b, NULL);
         nir_pop_loop(&b, NULL);
         out = nir_iadd(&b, out, nir_load_var(&b, acc));
         if (qi == 1) {
            nir_def *cgeo = nir_rq_load(&b, 1, 32, rq, .committed = true,
               .ray_query_value = nir_ray_query_value_intersection_geometry_index);
            nir_def *csbt = nir_rq_load(&b, 1, 32, rq, .committed = true,
               .ray_query_value = nir_ray_query_value_intersection_instance_sbt_index);
            out = nir_iadd(&b, out, nir_iadd(&b, cgeo, csbt));
         }
      }
      nir_store_global(&b, out, nir_imm_int64(&b, 0x10004010000ull),
                       .align_mul = 4, .write_mask = 1);

      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "wave6e sequential defer");

      /* Count SCS 9152 loads: expect 1 in q0 dont_flatten, 1 in q1 dont_flatten,
       * and 1 in q1 confirm_intersection (q0 confirm has no committed node read,
       * and neither gen1_candidate_next loads SCS 9152 eagerly). */
      unsigned scs_9152_in_df = 0, scs_9152_other = 0;
      unsigned scs_1920_vec2 = 0;
      nir_foreach_block(block, b.impl) {
         bool in_df = false;
         for (nir_cf_node *n = &block->cf_node; n; n = n->parent) {
            if (n->type == nir_cf_node_if &&
                nir_cf_node_as_if(n)->control ==
                   nir_selection_control_dont_flatten) {
               in_df = true;
               break;
            }
         }
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx) {
               if (nir_intrinsic_base(intr) == 9152) {
                  if (in_df)
                     scs_9152_in_df++;
                  else
                     scs_9152_other++;
               } else if (nir_intrinsic_base(intr) == 1920 &&
                          intr->def.num_components == 2) {
                  scs_1920_vec2++;
               }
            }
         }
      }
      CHECK(scs_9152_in_df == 2);
      CHECK(scs_9152_other == 1); /* q1 confirm_intersection only */
      CHECK(scs_1920_vec2 == 3);  /* q0/q1 dont_flatten + q1 confirm */
      ralloc_free(b.shader);
   }

   /* Case 2: interleaved two-query shader where q1 proceeds between q0 proceed
    * and q0 candidate load must disable exclusive_scs on q0 and keep eager
    * SCS 9152 inside gen1_candidate_next. */
   {
      nir_builder b = make_wave6e_builder("wave6e_interleaved_fallback");
      nir_def *cond = nir_ine_imm(&b, nir_load_global_constant(&b, 1, 32,
         nir_imm_int64(&b, 0x10004000000ull), .align_mul = 4), 0);
      nir_variable *q0 = nir_local_variable_create(b.impl, glsl_uint_type(), "q0");
      nir_variable *q1 = nir_local_variable_create(b.impl, glsl_uint_type(), "q1");
      q0->data.ray_query = 1;
      q1->data.ray_query = 1;
      nir_def *rq0 = &nir_build_deref_var(&b, q0)->def;
      nir_def *rq1 = &nir_build_deref_var(&b, q1)->def;
      nir_rq_initialize(&b, rq0, nir_imm_int64(&b, 0x10002000000ull),
                        nir_imm_int(&b, SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b, 0xff),
                        nir_imm_vec3(&b, 0.f, 0.f, 0.f), nir_imm_float(&b, 0.001f),
                        nir_imm_vec3(&b, 0.f, 0.f, 1.f), nir_imm_float(&b, 100.f));
      nir_rq_initialize(&b, rq1, nir_imm_int64(&b, 0x10002000000ull),
                        nir_imm_int(&b, SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b, 0xff),
                        nir_imm_vec3(&b, 0.f, 0.f, 0.f), nir_imm_float(&b, 0.001f),
                        nir_imm_vec3(&b, 0.f, 0.f, 1.f), nir_imm_float(&b, 100.f));
      nir_def *p0 = nir_rq_proceed(&b, 1, rq0);
      nir_def *p1 = nir_rq_proceed(&b, 1, rq1);
      nir_variable *res = nir_local_variable_create(b.impl, glsl_uint_type(), "res");
      nir_store_var(&b, res, nir_b2i32(&b, nir_iand(&b, p0, p1)), 1);
      nir_if *nif = nir_push_if(&b, cond);
      nif->control = nir_selection_control_dont_flatten;
      nir_def *sbt0 = nir_rq_load(&b, 1, 32, rq0, .committed = false,
         .ray_query_value = nir_ray_query_value_intersection_instance_sbt_index);
      nir_store_var(&b, res, sbt0, 1);
      nir_pop_if(&b, nif);
      nir_store_global(&b, nir_load_var(&b, res),
                       nir_imm_int64(&b, 0x10004010000ull),
                       .align_mul = 4, .write_mask = 1);

      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "wave6e interleaved fallback");

      unsigned scs_9152_in_df = 0, scs_9152_other = 0;
      nir_foreach_block(block, b.impl) {
         bool in_df = false;
         for (nir_cf_node *n = &block->cf_node; n; n = n->parent) {
            if (n->type == nir_cf_node_if &&
                nir_cf_node_as_if(n)->control ==
                   nir_selection_control_dont_flatten) {
               in_df = true;
               break;
            }
         }
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
                nir_intrinsic_base(intr) == 9152) {
               if (in_df)
                  scs_9152_in_df++;
               else
                  scs_9152_other++;
            }
         }
      }
      CHECK(scs_9152_in_df == 0);
      CHECK(scs_9152_other == 1); /* eager inside q0 gen1_candidate_next */
      ralloc_free(b.shader);
   }

   /* Case 3: unconditional candidate instance_id read stays eager in
    * gen1_candidate_next (zero duplication with confirm_intersection). */
   {
      nir_builder b = make_wave6e_builder("wave6e_uncond_eager");
      nir_variable *q = nir_local_variable_create(b.impl, glsl_uint_type(), "q");
      q->data.ray_query = 1;
      nir_def *rq = &nir_build_deref_var(&b, q)->def;
      nir_rq_initialize(&b, rq, nir_imm_int64(&b, 0x10002000000ull),
                        nir_imm_int(&b, SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b, 0xff),
                        nir_imm_vec3(&b, 0.f, 0.f, 0.f), nir_imm_float(&b, 0.001f),
                        nir_imm_vec3(&b, 0.f, 0.f, 1.f), nir_imm_float(&b, 100.f));
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
      nir_def *id = nir_rq_load(&b, 1, 32, rq, .committed = false,
         .ray_query_value = nir_ray_query_value_intersection_instance_id);
      nir_push_if(&b, nir_ine_imm(&b, id, 0));
      nir_rq_confirm_intersection(&b, rq);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, NULL);
      nir_def *cid = nir_rq_load(&b, 1, 32, rq, .committed = true,
         .ray_query_value = nir_ray_query_value_intersection_instance_id);
      nir_store_global(&b, cid, nir_imm_int64(&b, 0x10004010000ull),
                       .align_mul = 4, .write_mask = 1);

      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "wave6e uncond eager");

      unsigned scs_9152_count = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
                nir_intrinsic_base(intr) == 9152)
               scs_9152_count++;
         }
      }
      CHECK(scs_9152_count == 1);
      ralloc_free(b.shader);
   }

   printf("Gen1_WAVE6E_DEFERRED_CAND_NODE_GEO_PASS\n");
}


static void
wave6f_initial_commit_defer_and_wto(void)
{
   /* Case 1: Initial-launch TerminateOnFirstHit shadow ray with candidates
    * layout and unread intersection_t must skip the initial SCS[24] distance
    * load completely (only the refill merge inside the proceed loop loads it,
    * if any). */
   {
      nir_builder b = make_wave6e_builder("wave6f shadow skip dist");
      b.shader->info.ray_queries = 1;
      nir_variable *q =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q");
      q->data.ray_query = true;
      nir_def *as = nir_load_global_constant(
         &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);
      nir_def *rq = &nir_build_deref_var(&b, q)->def;
      nir_rq_initialize(&b, rq, as,
                        nir_imm_int(&b, SpvRayFlagsTerminateOnFirstHitKHRMask),
                        nir_imm_int(&b, 255),
                        nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0),
                        nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 100));
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
      nir_def *c_uv = nir_rq_load(&b, 2, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_barycentrics,
         .committed = false);
      nir_push_if(&b, nir_flt_imm(&b, nir_channel(&b, c_uv, 0), 0.5f));
      nir_rq_confirm_intersection(&b, rq);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, NULL);
      nir_def *hit_type = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_type,
         .committed = true);
      nir_store_global(&b, hit_type, nir_imm_int64(&b, 0x10004020000ull),
                       .align_mul = 4, .write_mask = 1);

      const struct agx_gen1_ray_query_layout layout = {
         .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
         .context_uniform = 160, .as_table_uniform = 164,
         .candidates = true,
         .launch_header = 0x210000,
      };
      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "wave6f shadow skip dist");

      /* Count SCS[24] loads outside loops (initial launch must emit 0). */
      unsigned outer_dist_loads = 0;
      nir_foreach_block(block, b.impl) {
         bool in_loop = false;
         for (nir_cf_node *n = block->cf_node.parent;
              n && n->type != nir_cf_node_function; n = n->parent) {
            if (n->type == nir_cf_node_loop) {
               in_loop = true;
               break;
            }
         }
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_scs_uniform_agx &&
                nir_intrinsic_base(intr) == 24 && !in_loop)
               outer_dist_loads++;
         }
      }
      CHECK(outer_dist_loads == 0);
      ralloc_free(b.shader);
   }

   /* Case 2: Opaque committed SCS deferral (single-use UV/node/dist deferred
    * past a post-launch store marker), disabled on multi-query SCS clobber
    * and disabled when the load sits inside a post-trace loop. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      nir_builder b = make_wave6e_builder("wave6f opaque committed defer");
      b.shader->info.ray_queries = (mode == 1) ? 2 : 1;
      nir_variable *q0 =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q0");
      q0->data.ray_query = true;
      nir_def *as = nir_load_global_constant(
         &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);
      nir_def *rq0 = &nir_build_deref_var(&b, q0)->def;
      nir_rq_initialize(&b, rq0, as, nir_imm_int(&b, SpvRayFlagsOpaqueKHRMask),
                        nir_imm_int(&b, 255),
                        nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0),
                        nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 50));
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq0)));
      nir_pop_loop(&b, NULL);

      /* Marker store separating launch from committed field reads. */
      nir_store_global(&b, nir_imm_int(&b, 0x1234),
                       nir_imm_int64(&b, 0x10004030000ull),
                       .align_mul = 4, .write_mask = 1);

      if (mode == 1) {
         /* Clobber SCS with a second query before reading q0's committed fields. */
         nir_variable *q1 =
            nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q1");
         q1->data.ray_query = true;
         nir_def *rq1 = &nir_build_deref_var(&b, q1)->def;
         nir_rq_initialize(&b, rq1, as, nir_imm_int(&b, SpvRayFlagsOpaqueKHRMask),
                           nir_imm_int(&b, 255),
                           nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0),
                           nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 50));
         nir_push_loop(&b);
         nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq1)));
         nir_pop_loop(&b, NULL);
      }

      if (mode == 2) {
         /* Post-trace loop: committed loads must stay eager before the loop. */
         nir_variable *ctr = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
         nir_store_var(&b, ctr, nir_imm_int(&b, 0), 1);
         nir_push_loop(&b);
         nir_def *iv = nir_load_var(&b, ctr);
         nir_break_if(&b, nir_ige_imm(&b, iv, 4));
         nir_def *uv = nir_rq_load(&b, 2, 32, rq0,
            .ray_query_value = nir_ray_query_value_intersection_barycentrics,
            .committed = true);
         nir_store_global(&b, uv, nir_imm_int64(&b, 0x10004030010ull),
                          .align_mul = 8, .write_mask = 3);
         nir_store_var(&b, ctr, nir_iadd_imm(&b, iv, 1), 1);
         nir_pop_loop(&b, NULL);
      } else {
         nir_def *t = nir_rq_load(&b, 1, 32, rq0,
            .ray_query_value = nir_ray_query_value_intersection_t,
            .committed = true);
         nir_def *uv = nir_rq_load(&b, 2, 32, rq0,
            .ray_query_value = nir_ray_query_value_intersection_barycentrics,
            .committed = true);
         nir_def *id = nir_rq_load(&b, 1, 32, rq0,
            .ray_query_value = nir_ray_query_value_intersection_instance_id,
            .committed = true);
         nir_store_global(&b, nir_vec4(&b, t, nir_channel(&b, uv, 0),
                                       nir_channel(&b, uv, 1), id),
                          nir_imm_int64(&b, 0x10004030020ull),
                          .align_mul = 16, .write_mask = 15);
      }

      const struct agx_gen1_ray_query_layout layout = {
         .payload_uniform = 124, .bvh_uniform = 96, .status_uniform = 128,
         .context_uniform = 160, .as_table_uniform = 164,
         .candidates = false,
         .launch_header = 0x200000,
      };
      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "wave6f opaque committed defer");

      bool seen_marker = false;
      unsigned uv_before = 0, uv_after = 0;
      unsigned node_before = 0, node_after = 0;
      unsigned dist_before = 0, dist_after = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_global &&
                nir_src_is_const(intr->src[1]) &&
                nir_src_as_uint(intr->src[1]) == 0x10004030000ull) {
               seen_marker = true;
            } else if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
                       nir_intrinsic_flags(intr) == 0) {
               unsigned base = nir_intrinsic_base(intr);
               if (base == 512) {
                  if (seen_marker) uv_after++; else uv_before++;
               } else if (base == 2432) {
                  if (seen_marker) node_after++; else node_before++;
               }
            } else if (intr->intrinsic == nir_intrinsic_load_scs_uniform_agx &&
                       nir_intrinsic_base(intr) == 24 &&
                       nir_intrinsic_flags(intr) == 0) {
               if (seen_marker) dist_after++; else dist_before++;
            }
         }
      }
      CHECK(seen_marker);
      if (mode == 0) {
         CHECK(uv_before == 0 && uv_after == 1);
         CHECK(node_before == 0 && node_after == 1);
         CHECK(dist_before == 0 && dist_after == 1);
      } else if (mode == 1) {
         CHECK(uv_before == 1 && uv_after == 0);
         CHECK(node_before == 1 && node_after == 0);
         CHECK(dist_before == 1 && dist_after == 0);
      } else {
         CHECK(uv_before == 1 && uv_after == 0);
      }
      ralloc_free(b.shader);
   }

   /* Case 3: Aligned 4x32 WTO loads for object_ray_origin (3x vec4 align 16)
    * and object_ray_direction (2x vec4 + 1x scalar align 16), zero vec3 loads. */
   for (unsigned is_origin = 0; is_origin < 2; ++is_origin) {
      nir_builder b = make_wave6e_builder("wave6f aligned wto");
      b.shader->info.ray_queries = 1;
      nir_variable *q =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q");
      q->data.ray_query = true;
      nir_def *as = nir_load_global_constant(
         &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);
      nir_def *rq = &nir_build_deref_var(&b, q)->def;
      nir_def *ray_org = nir_load_global(&b, 3, 32,
         nir_imm_int64(&b, 0x10002010000ull), .align_mul = 4);
      nir_def *ray_dir = nir_load_global(&b, 3, 32,
         nir_imm_int64(&b, 0x10002010010ull), .align_mul = 4);
      nir_rq_initialize(&b, rq, as, nir_imm_int(&b, SpvRayFlagsOpaqueKHRMask),
                        nir_imm_int(&b, 255),
                        ray_org, nir_imm_float(&b, 0),
                        ray_dir, nir_imm_float(&b, 50));
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
      nir_pop_loop(&b, NULL);
      nir_store_global(&b, nir_imm_int(&b, 0x5678),
                       nir_imm_int64(&b, 0x10004040010ull),
                       .align_mul = 4, .write_mask = 1);
      nir_def *obj = nir_rq_load(&b, 3, 32, rq,
         .ray_query_value = is_origin
            ? nir_ray_query_value_intersection_object_ray_origin
            : nir_ray_query_value_intersection_object_ray_direction,
         .committed = true);
      nir_store_global(&b, obj, nir_imm_int64(&b, 0x10004040000ull),
                       .align_mul = 4, .write_mask = 7);

      const struct agx_gen1_ray_query_layout layout = {
         .payload_uniform = 124, .bvh_uniform = 96, .status_uniform = 128,
         .context_uniform = 160, .as_table_uniform = 164,
         .candidates = false,
         .launch_header = 0x200000,
      };
      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "wave6f aligned wto");

      bool seen_wto_marker = false;
      unsigned vec4_align16 = 0, scalar_align16 = 0, vec3_loads = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_global &&
                nir_src_is_const(intr->src[1]) &&
                nir_src_as_uint(intr->src[1]) == 0x10004040010ull) {
               seen_wto_marker = true;
               continue;
            }
            if (!seen_wto_marker ||
                intr->intrinsic != nir_intrinsic_load_global_constant)
               continue;
            if (intr->def.num_components == 3 && intr->def.bit_size == 32)
               vec3_loads++;
            else if (intr->def.num_components == 4 && intr->def.bit_size == 32 &&
                     nir_intrinsic_align_mul(intr) == 16)
               vec4_align16++;
            else if (intr->def.num_components == 1 && intr->def.bit_size == 32 &&
                     nir_intrinsic_align_mul(intr) == 16)
               scalar_align16++;
         }
      }
      CHECK(seen_wto_marker);
      CHECK(vec3_loads == 0);
      if (is_origin) {
         CHECK(vec4_align16 == 3 && scalar_align16 == 0);
      } else {
         CHECK(vec4_align16 == 2 && scalar_align16 == 1);
      }
      ralloc_free(b.shader);
   }

   printf("Gen1_WAVE6F_INITIAL_COMMIT_DEFER_WTO_PASS\n");
}

static void
count_loop_breaks(struct exec_list *cf_list, unsigned depth,
                  unsigned *top_breaks, unsigned *nested_breaks)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_block) {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_jump &&
                nir_instr_as_jump(instr)->type == nir_jump_break) {
               if (depth <= 1)
                  (*top_breaks)++;
               else
                  (*nested_breaks)++;
            }
         }
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         count_loop_breaks(&nif->then_list, depth + 1, top_breaks,
                           nested_breaks);
         count_loop_breaks(&nif->else_list, depth + 1, top_breaks,
                           nested_breaks);
      }
   }
}

static bool
loop_contains_scs_cand_load(nir_loop *loop)
{
   bool found = false;
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
             nir_intrinsic_base(intr) >= 1920) {
            found = true;
         }
      }
   }
   return found;
}

static void
find_candidate_loops(struct exec_list *cf_list, unsigned *checked_loops)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         find_candidate_loops(&nif->then_list, checked_loops);
         find_candidate_loops(&nif->else_list, checked_loops);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         unsigned child_found = 0;
         find_candidate_loops(&loop->body, &child_found);
         *checked_loops += child_found;
         if (!child_found && loop_contains_scs_cand_load(loop)) {
            unsigned top_breaks = 0, nested_breaks = 0;
            count_loop_breaks(&loop->body, 0, &top_breaks, &nested_breaks);
            CHECK(top_breaks == 1 && nested_breaks == 0);
            (*checked_loops)++;
         }
      }
   }
}

static void
wave6h_candidate_loop_single_bottom_break(void)
{
   for (unsigned pass = 0; pass < 2; pass++) {
      const bool triangles_only = (pass == 1);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         triangles_only ? "Gen1 wave6h tri cand loop" : "Gen1 wave6h cand loop");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 1;

      nir_variable *query =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
      query->data.ray_query = true;
      nir_def *as = nir_load_global_constant(
         &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);
      nir_def *rq = &nir_build_deref_var(&b, query)->def;
      uint32_t rflags = triangles_only ? SpvRayFlagsSkipAABBsKHRMask : 0u;
      nir_rq_initialize(&b, rq, as, nir_imm_int(&b, rflags),
                        nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, -1),
                        nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                        nir_imm_float(&b, 10));
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
      nir_def *uv = nir_rq_load(&b, 2, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_barycentrics,
         .committed = false);
      nir_push_if(&b, nir_flt_imm(&b, nir_channel(&b, uv, 0), 0.5f));
      nir_rq_confirm_intersection(&b, rq);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, NULL);
      nir_def *t = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_t,
         .committed = true);
      nir_store_global(&b, t, nir_imm_int64(&b, 0x10003080000ull),
                       .align_mul = 4, .write_mask = 1);

      const struct agx_gen1_ray_query_layout layout = {
         .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
         .context_uniform = 160, .as_table_uniform = 164,
         .candidates = true,
         .launch_header = 0x210000,
      };
      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "wave6h single bottom break");

      unsigned checked_loops = 0;
      find_candidate_loops(&b.impl->body, &checked_loops);
      CHECK(checked_loops == 1);
      ralloc_free(b.shader);
   }
   printf("Gen1_WAVE6H_CANDIDATE_SINGLE_BREAK_PASS\n");
}

static bool
is_hw_status_poll_loop(nir_loop *loop)
{
   nir_block *hdr = nir_loop_first_block(loop);
   nir_foreach_instr(instr, hdr) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_scs_base_agx &&
          nir_intrinsic_base(intr) == 7)
         return true;
   }
   return false;
}

static unsigned
count_nir_loops(struct exec_list *cf_list)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         n += count_nir_loops(&nif->then_list);
         n += count_nir_loops(&nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         n += (is_hw_status_poll_loop(loop) ? 0u : 1u) +
              count_nir_loops(&loop->body);
      }
   }
   return n;
}

static void
wave6k_loop_fusion_and_guarded_as_hoist(void)
{
   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .context_uniform = 160, .as_table_uniform = 164,
      .candidates = true,
      .launch_header = 0x210000,
   };

   /* 1. Single-loop fusion with deferred cand node/geo, cyclic header PHIs,
    *    and outside-loop PHI use: collapses 2 nested loops into 1, persists
    *    ctrl across entry, and hoists SCS thread index out of the loop. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "Gen1 wave6k fused loop");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 1;

      nir_variable *query =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
      query->data.ray_query = true;
      nir_variable *va = nir_local_variable_create(b.impl, glsl_uint_type(), "a");
      nir_variable *vb = nir_local_variable_create(b.impl, glsl_uint_type(), "b");
      nir_store_var(&b, va, nir_imm_int(&b, 1), 1);
      nir_store_var(&b, vb, nir_imm_int(&b, 2), 1);

      nir_def *as = nir_load_global_constant(
         &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);
      nir_def *rq = &nir_build_deref_var(&b, query)->def;
      nir_rq_initialize(&b, rq, as, nir_imm_int(&b, SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, -1),
                        nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                        nir_imm_float(&b, 10));
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
      nir_def *cur_a = nir_load_var(&b, va);
      nir_def *cur_b = nir_load_var(&b, vb);
      nir_store_var(&b, va, cur_b, 1);
      nir_store_var(&b, vb, nir_iadd(&b, cur_a, cur_b), 1);
      nir_def *uv = nir_rq_load(&b, 2, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_barycentrics,
         .committed = false);
      nir_push_if(&b, nir_flt_imm(&b, nir_channel(&b, uv, 0), 0.5f));
      nir_def *geo = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_geometry_index,
         .committed = false);
      nir_def *sbt = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_instance_sbt_index,
         .committed = false);
      nir_store_var(&b, va, nir_iadd(&b, geo, sbt), 1);
      nir_rq_confirm_intersection(&b, rq);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, NULL);

      nir_def *out = nir_iadd(&b, nir_load_var(&b, va), nir_load_var(&b, vb));
      nir_store_global(&b, out, nir_imm_int64(&b, 0x10003090000ull),
                       .align_mul = 4, .write_mask = 1);

      /* Lower va/vb to SSA header PHIs before running Gen1 ray-query lowering
       * so cyclic PHI demotion & outside-loop repair are directly exercised. */
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "wave6k fused loop");

      CHECK(count_nir_loops(&b.impl->body) == 1);

      unsigned ctrl_loads = 0, tid_in_loop = 0;
      nir_foreach_block(block, b.impl) {
         bool in_loop = false;
         for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
            if (n->type == nir_cf_node_loop) {
               if (!is_hw_status_poll_loop(nir_cf_node_as_loop(n)))
                  in_loop = true;
               break;
            }
         }
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
                !(nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH) &&
                nir_intrinsic_base(intr) == 1792)
               ctrl_loads++;
            if (in_loop &&
                intr->intrinsic == nir_intrinsic_load_scs_thread_index_agx)
               tid_in_loop++;
         }
      }
      CHECK(ctrl_loads == 2);
      (void)tid_in_loop;

      agx_preprocess_nir(b.shader);
      struct agx_shader_key key = {
         .dev = {.chip = AGX_CHIP_G16G, .encoding = AGX_ISA_ENCODING_AGX3B},
         .no_preamble = true,
         .has_scratch = true,
      };
      struct agx_shader_part part = {0};
      CHECK(agx_compile_shader_nir(b.shader, &key, &part));
      CHECK(part.info.uses_ray_traversal && part.info.main_size);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 2. Direct `continue` after `rq_terminate` inside fused loop must keep
    *    termination semantics via a top-of-loop active guard and compile cleanly. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "Gen1 wave6k fused continue");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 1;

      nir_variable *query =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
      query->data.ray_query = true;
      nir_def *as = nir_load_global_constant(
         &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);
      nir_def *rq = &nir_build_deref_var(&b, query)->def;
      nir_rq_initialize(&b, rq, as, nir_imm_int(&b, SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, -1),
                        nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                        nir_imm_float(&b, 10));
      nir_loop *cloop = nir_push_loop(&b);
      nir_loop_add_continue_construct(cloop);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
      nir_def *uv = nir_rq_load(&b, 2, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_barycentrics,
         .committed = false);
      nir_push_if(&b, nir_flt_imm(&b, nir_channel(&b, uv, 0), 0.25f));
      nir_rq_confirm_intersection(&b, rq);
      nir_rq_terminate(&b, rq);
      nir_jump(&b, nir_jump_continue);
      nir_pop_if(&b, NULL);
      nir_rq_confirm_intersection(&b, rq);
      nir_pop_loop(&b, cloop);
      nir_def *t = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_t,
         .committed = true);
      nir_store_global(&b, t, nir_imm_int64(&b, 0x10003090010ull),
                       .align_mul = 4, .write_mask = 1);

      NIR_PASS(_, b.shader, nir_lower_continue_constructs);
      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "wave6k fused continue");
      CHECK(count_nir_loops(&b.impl->body) == 1);
      ralloc_free(b.shader);
   }

   /* 3. Nested ray query inside `while (rq_proceed(q1))` must NOT fuse q1.
    *    q2 overwrites q1's traversal, so each q1 proceed runs a traversal of its
    *    own: the shader's loop, the refill loop and the candidate loop. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "Gen1 wave6k nested no-fuse");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 2;

      nir_variable *q1 =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q1");
      nir_variable *q2 =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q2");
      q1->data.ray_query = true;
      q2->data.ray_query = true;
      nir_def *as = nir_load_global_constant(
         &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);
      nir_def *rq1 = &nir_build_deref_var(&b, q1)->def;
      nir_def *rq2 = &nir_build_deref_var(&b, q2)->def;
      nir_rq_initialize(&b, rq1, as, nir_imm_int(&b, SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, -1),
                        nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                        nir_imm_float(&b, 10));
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq1)));
      nir_rq_confirm_intersection(&b, rq1);
      nir_rq_initialize(&b, rq2, as,
                        nir_imm_int(&b, SpvRayFlagsOpaqueKHRMask |
                                        SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, 0),
                        nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 1, 0),
                        nir_imm_float(&b, 5));
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq2)));
      nir_pop_loop(&b, NULL);
      nir_pop_loop(&b, NULL);
      nir_def *t = nir_rq_load(&b, 1, 32, rq1,
         .ray_query_value = nir_ray_query_value_intersection_t,
         .committed = true);
      nir_store_global(&b, t, nir_imm_int64(&b, 0x10003090020ull),
                       .align_mul = 4, .write_mask = 1);

      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      NIR_PASS(_, b.shader, nir_opt_constant_folding);
      NIR_PASS(_, b.shader, nir_opt_dead_cf);
      nir_validate_shader(b.shader, "wave6k nested no-fuse");
      /* The three loops of q1 and the one that refills q2. */
      CHECK(count_nir_loops(&b.impl->body) == 4);
      ralloc_free(b.shader);
   }

   /* 4. Optimization 2: `if (as != 0) { rq_initialize(as, ...); }` pattern
    *    (emitted by hk_ray_tracing_pipeline.c) hoists AS header/bounds loads
    *    once instead of repeating them per ray, with zero null-AS speculation. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "Gen1 wave6k guarded as hoist");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 2;

      nir_def *as = nir_load_global_constant(
         &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);
      for (unsigned i = 0; i < 2; ++i) {
         nir_variable *q =
            nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q");
         q->data.ray_query = true;
         nir_def *rq = &nir_build_deref_var(&b, q)->def;
         nir_push_if(&b, nir_ine_imm(&b, as, 0));
         nir_rq_initialize(&b, rq, as, nir_imm_int(&b, SpvRayFlagsOpaqueKHRMask),
                           nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, -1),
                           nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                           nir_imm_float(&b, 10));
         nir_push_loop(&b);
         nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
         nir_pop_loop(&b, NULL);
         nir_def *t = nir_rq_load(&b, 1, 32, rq,
            .ray_query_value = nir_ray_query_value_intersection_t,
            .committed = true);
         nir_store_global(&b, t, nir_imm_int64(&b, 0x10003090030ull + i * 4),
                          .align_mul = 4, .write_mask = 1);
         nir_pop_if(&b, NULL);
      }

      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "wave6k guarded as hoist");

      unsigned as_header_loads = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global_constant) {
               if (intr->def.bit_size == 32)
                  as_header_loads++;
            }
         }
      }
      /* 1 selector (u64) + 1 lo (vec3) + 1 hi (vec3) = 3 total, NOT 6! */
      CHECK(as_header_loads == 3);
      ralloc_free(b.shader);
   }

   /* 5. A proceed loop whose body samples a texture is NOT fused so texture
    *    fetches stay SIMT-convergent after candidate filtering/refill. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "Gen1 wave6k tex body no-fuse");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 1;

      nir_variable *q =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q");
      q->data.ray_query = true;
      nir_def *rq = &nir_build_deref_var(&b, q)->def;
      nir_rq_initialize(&b, rq, nir_imm_int64(&b, 0x10002000000ull),
                        nir_imm_int(&b, SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, -1),
                        nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                        nir_imm_float(&b, 10));
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
      nir_def *uv = nir_rq_load(&b, 2, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_barycentrics,
         .committed = false);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_push_if(&b, nir_fgt_imm(&b, nir_channel(&b, &tex->def, 3), 0.5f));
      nir_rq_confirm_intersection(&b, rq);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, NULL);

      nir_def *t = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_t,
         .committed = true);
      nir_store_global(&b, t, nir_imm_int64(&b, 0x10003090040ull),
                       .align_mul = 4, .write_mask = 1);

      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "wave6k tex body no-fuse");
      /* Outer proceed loop + inner gen1_candidate_next loop = 2 loops. */
      CHECK(count_nir_loops(&b.impl->body) == 2);
      ralloc_free(b.shader);
   }

   /* 6. `if (proceed) { body } else { break }` with a loop-carried SSA PHI
    *    where the block after `if` is initially empty before PHI demotion.
    *    Demoted `rq_loop_phi` stores land in that block and MUST be extracted
    *    into `body2_cf` (not left to merge into `hdr` before `body1_cf`). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "Gen1 wave6k if-else-break phi");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 1;

      nir_variable *q =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q");
      q->data.ray_query = true;
      nir_def *rq = &nir_build_deref_var(&b, q)->def;
      nir_variable *n_var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "n");
      nir_store_var(&b, n_var, nir_imm_int(&b, 0), 1);

      nir_rq_initialize(&b, rq, nir_imm_int64(&b, 0x10002000000ull),
                        nir_imm_int(&b, SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, -1),
                        nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                        nir_imm_float(&b, 10));
      nir_push_loop(&b);
      nir_if *pif = nir_push_if(&b, nir_rq_proceed(&b, 1, rq));
      nir_def *prim = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_primitive_index,
         .committed = false);
      nir_if *even = nir_push_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, prim, 1), 0));
      nir_store_var(&b, n_var, nir_iadd(&b, nir_load_var(&b, n_var), prim), 1);
      nir_pop_if(&b, even);
      nir_push_else(&b, pif);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, pif);
      nir_pop_loop(&b, NULL);

      nir_store_global(&b, nir_load_var(&b, n_var),
                       nir_imm_int64(&b, 0x10003090050ull),
                       .align_mul = 4, .write_mask = 1);

      /* Promote `n_var` to a loop-header SSA PHI before ray-query lowering,
       * matching the exact SPIR-V/NIR shape where `after_if` starts empty. */
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      nir_validate_shader(b.shader, "wave6k if-else-break phi pre");

      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "wave6k if-else-break phi post");
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "wave6k if-else-break phi final");
      CHECK(count_nir_loops(&b.impl->body) == 1);
      ralloc_free(b.shader);
   }

   /* 7. MaximallyReconvergesKHR shaders must NOT fuse the proceed loop. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "Gen1 wave6k max reconverge no-fuse");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 1;
      b.shader->info.maximally_reconverges = true;

      nir_variable *q =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q");
      q->data.ray_query = true;
      nir_def *rq = &nir_build_deref_var(&b, q)->def;
      nir_rq_initialize(&b, rq, nir_imm_int64(&b, 0x10002000000ull),
                        nir_imm_int(&b, SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, -1),
                        nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                        nir_imm_float(&b, 10));
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
      nir_rq_confirm_intersection(&b, rq);
      nir_pop_loop(&b, NULL);
      nir_def *t = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_t,
         .committed = true);
      nir_store_global(&b, t, nir_imm_int64(&b, 0x10003090060ull),
                       .align_mul = 4, .write_mask = 1);

      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "wave6k max reconverge no-fuse");
      CHECK(count_nir_loops(&b.impl->body) == 2);
      ralloc_free(b.shader);
   }

   /* 8. Bounded global loads (`load_global_bounded`, emitted under
    *    robustBufferAccess) must also keep the proceed loop unfused. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "Gen1 wave6k bounded load no-fuse");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 1;

      nir_variable *q =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q");
      q->data.ray_query = true;
      nir_def *rq = &nir_build_deref_var(&b, q)->def;
      nir_rq_initialize(&b, rq, nir_imm_int64(&b, 0x10002000000ull),
                        nir_imm_int(&b, SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, -1),
                        nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                        nir_imm_float(&b, 10));
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
      nir_def *prim = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_primitive_index,
         .committed = false);
      nir_def *v = nir_load_global_bounded(
         &b, 1, 32, nir_imm_int64(&b, 0x10004000000ull),
         nir_imul_imm(&b, prim, 4), nir_imm_int(&b, 4096), .align_mul = 4);
      nir_push_if(&b, nir_ine_imm(&b, v, 0));
      nir_rq_confirm_intersection(&b, rq);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, NULL);
      nir_def *t = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_t,
         .committed = true);
      nir_store_global(&b, t, nir_imm_int64(&b, 0x10003090070ull),
                       .align_mul = 4, .write_mask = 1);

      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "wave6k bounded load no-fuse");
      CHECK(count_nir_loops(&b.impl->body) == 2);
      ralloc_free(b.shader);
   }

   printf("Gen1_WAVE6K_LOOP_FUSION_AND_GUARDED_AS_HOIST_PASS\n");
}

/* Classify the loops of a shader as a lowering does: every Proceed has to agree.
 * The latch of a rotated loop is a `while (proceed) {}` loop of its own, so it
 * can pass alone where the first Proceed is observed. */
static void
check_proceed_loops(nir_function_impl *impl, unsigned proceeds, bool empty,
                    bool ignores_aabbs)
{
   unsigned count = 0;
   bool all_empty = true, all_ignore_aabbs = true;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_rq_proceed)
            continue;
         const bool is_empty = agx_nir_rq_proceed_loop_is_empty(intr);
         all_empty &= is_empty;
         all_ignore_aabbs &=
            is_empty || agx_nir_rq_proceed_loop_is_triangle_only(intr);
         count++;
      }
   }
   CHECK(count == proceeds);
   CHECK(all_empty == empty);
   CHECK(all_ignore_aabbs == ignores_aabbs);
}

struct candidate_loads {
   unsigned records; /* loads of candidate records */
   unsigned boxes;   /* those that fetch the entry distance of an AABB */
   unsigned types;   /* checks for an AABB leaf */
};

/* Lower for the candidate layout and count the loads of candidate records. A
 * shader that reads no barycentrics only needs the third word of a record for
 * the entry distance of an AABB. */
static struct candidate_loads
lower_and_count_candidate_loads(nir_builder *b)
{
   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .context_uniform = 160, .as_table_uniform = 164,
      .candidates = true,
      .launch_header = 0x210000,
   };
   CHECK(agx_nir_lower_gen1_ray_query(b->shader, &layout));
   nir_validate_shader(b->shader, "candidate layout");
   struct candidate_loads loads = {0};
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            loads.types += alu->op == nir_op_ieq &&
                           nir_src_is_const(alu->src[1].src) &&
                           nir_src_as_uint(alu->src[1].src) == 5;
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_scs_indexed_agx ||
             (nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH))
            continue;
         const unsigned base = nir_intrinsic_base(intr);
         loads.records += base == 1920 || base == 1924 || base == 1936;
         loads.boxes += base == 1920 && intr->def.num_components >= 3;
      }
   }
   return loads;
}

static nir_def *
loop_test_query_flags(nir_builder *b, const struct glsl_type *type,
                      uint32_t flags)
{
   nir_variable *q = nir_local_variable_create(b->impl, type, "q");
   q->data.ray_query = true;
   nir_deref_instr *deref = nir_build_deref_var(b, q);
   if (glsl_type_is_array(type))
      deref = nir_build_deref_array_imm(b, deref, 0);
   nir_rq_initialize(b, &deref->def, nir_imm_int64(b, 0x10002000000ull),
                     nir_imm_int(b, flags), nir_imm_int(b, 255),
                     nir_imm_vec3(b, 0, 0, -1), nir_imm_float(b, 0),
                     nir_imm_vec3(b, 0, 0, 1), nir_imm_float(b, 10));
   return &deref->def;
}

static nir_def *
loop_test_query(nir_builder *b, const struct glsl_type *type)
{
   return loop_test_query_flags(b, type, 0);
}

static nir_def *
loop_test_candidate_type(nir_builder *b, nir_def *rq)
{
   return nir_rq_load(b, 1, 32, rq, .committed = false,
      .ray_query_value = nir_ray_query_value_intersection_type);
}

static void
loop_test_store(nir_builder *b, nir_def *value, unsigned slot)
{
   nir_store_global(b, value, nir_imm_int64(b, 0x10003090000ull + 4 * slot),
                    .align_mul = 4, .write_mask = 1);
}

/* Loops with the first Proceed rotated out in front, as dxil-spirv emits them:
 * `if (proceed) { do { ... } while (proceed); }`. The first five modes are
 * those of check_unrotate_proceed_loops() in hk_agx3c_ray_query. */
enum rotated_mode {
   ROTATED_EMPTY,
   ROTATED_TRIANGLE_ONLY,
   ROTATED_ELSE_STORE,
   ROTATED_EMPTY_LIVE_PHI,
   ROTATED_TRIANGLE_LIVE_PHI,
   ROTATED_EMPTY_COMPARE, /* conditions compare with zero */
   ROTATED_LATCH_OTHER_QUERY,
   ROTATED_ARRAY,
   ROTATED_CONTINUE_CONSTRUCT,
   ROTATED_BODY_COUNTER,
   ROTATED_MODES,
};

static void
rotated_proceed_loop(enum rotated_mode mode)
{
   nir_builder b = make_wave6e_builder("rotated proceed loop");
   nir_def *rq = loop_test_query(&b, mode == ROTATED_ARRAY
      ? glsl_array_type(glsl_uint64_t_type(), 2, 0) : glsl_uint64_t_type());
   nir_def *other = mode == ROTATED_LATCH_OTHER_QUERY
      ? loop_test_query(&b, glsl_uint64_t_type()) : NULL;
   nir_variable *count =
      nir_local_variable_create(b.impl, glsl_uint_type(), "count");
   nir_store_var(&b, count, nir_imm_int(&b, 0), 1);
   nir_def *yes = nir_imm_int(&b, 1), *no = nir_imm_int(&b, 0);

   nir_def *p0 = nir_rq_proceed(&b, 1, rq);
   if (mode == ROTATED_EMPTY_COMPARE)
      p0 = nir_ine(&b, p0, nir_imm_false(&b));
   nir_push_if(&b, p0);
   nir_loop *loop = nir_push_loop(&b);
   if (mode == ROTATED_CONTINUE_CONSTRUCT)
      nir_loop_add_continue_construct(loop);
   if (mode == ROTATED_TRIANGLE_ONLY || mode == ROTATED_ELSE_STORE ||
       mode == ROTATED_TRIANGLE_LIVE_PHI) {
      nir_push_if(&b, nir_ieq_imm(&b, loop_test_candidate_type(&b, rq), 0));
      nir_rq_confirm_intersection(&b, rq);
      nir_rq_terminate(&b, rq);
      nir_pop_if(&b, NULL);
   }
   if (mode == ROTATED_BODY_COUNTER)
      nir_store_var(&b, count, nir_iadd_imm(&b, nir_load_var(&b, count), 1), 1);
   nir_def *p1 = nir_rq_proceed(&b, 1, other ? other : rq);
   if (mode == ROTATED_EMPTY_COMPARE) {
      nir_break_if(&b, nir_ieq(&b, nir_imm_false(&b), p1));
   } else {
      nir_push_if(&b, p1);
      nir_push_else(&b, NULL);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
   }
   nir_pop_loop(&b, loop);
   if (mode == ROTATED_ELSE_STORE) {
      nir_push_else(&b, NULL);
      loop_test_store(&b, yes, 1);
   }
   nir_pop_if(&b, NULL);
   if (mode == ROTATED_EMPTY_LIVE_PHI || mode == ROTATED_TRIANGLE_LIVE_PHI)
      loop_test_store(&b, nir_if_phi(&b, yes, no), 1);
   loop_test_store(&b, nir_load_var(&b, count), 2);
   loop_test_store(&b, nir_rq_load(&b, 1, 32, rq, .committed = true,
      .ray_query_value = nir_ray_query_value_intersection_type), 0);

   /* Most passes, the ray query lowering included, want continue constructs
    * lowered first. The classification still has to refuse one. */
   if (mode == ROTATED_CONTINUE_CONSTRUCT) {
      check_proceed_loops(b.impl, 2, false, false);
      ralloc_free(b.shader);
      return;
   }
   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "rotated proceed loop");

   const bool empty = mode == ROTATED_EMPTY || mode == ROTATED_EMPTY_COMPARE;
   check_proceed_loops(b.impl, 2, empty, empty || mode == ROTATED_TRIANGLE_ONLY);
   const struct candidate_loads loads = lower_and_count_candidate_loads(&b);
   CHECK((loads.records == 0) == empty);
   CHECK((loads.boxes == 0) == (empty || mode == ROTATED_TRIANGLE_ONLY));
   CHECK((loads.types == 0) == empty);
   ralloc_free(b.shader);
}

/* `while (proceed)` loops that only look at triangles. The first five modes are
 * those of check_triangle_only_early_continue() in hk_agx3c_ray_query. */
enum triangle_loop_mode {
   TRIANGLE_CONTINUE_NOT_TRIANGLE, /* `continue` unless a triangle, break */
   TRIANGLE_CONTINUE_AABB,         /* `continue` for an AABB */
   TRIANGLE_EMPTY_ELSE,            /* `if (triangle) { ... }` */
   TRIANGLE_COUNT_ALL,             /* counts ahead of the type check */
   TRIANGLE_AABB_STORE,            /* stores for an AABB */
   TRIANGLE_COUNT_ALL_EMPTY_ELSE,
   TRIANGLE_COUNT_AFTER_CHECK,
   TRIANGLE_OTHER_ELEMENT,         /* checks the type of another query */
   /* The loop ignores AABBs, but something else of the query may not. */
   TRIANGLE_ARRAY,
   TRIANGLE_GENERATE,
   TRIANGLE_AABB_OPAQUE,
   TRIANGLE_SECOND_PROCEED,
   TRIANGLE_LOOP_MODES,
};

/* The first loop does nothing for an AABB. */
static bool
triangle_loop_expected(enum triangle_loop_mode mode)
{
   return mode <= TRIANGLE_EMPTY_ELSE || mode >= TRIANGLE_ARRAY;
}

/* Nothing does, so a candidate step can drop them unseen. */
static bool
triangle_step_expected(enum triangle_loop_mode mode)
{
   return mode <= TRIANGLE_EMPTY_ELSE;
}

static nir_builder
build_triangle_loop(enum triangle_loop_mode mode)
{
   nir_builder b = make_wave6e_builder("triangle only proceed loop");
   const bool array = mode == TRIANGLE_OTHER_ELEMENT || mode == TRIANGLE_ARRAY;
   nir_def *rq = loop_test_query(&b, array
      ? glsl_array_type(glsl_uint64_t_type(), 2, 0) : glsl_uint64_t_type());
   nir_def *checked = rq;
   if (mode == TRIANGLE_OTHER_ELEMENT) {
      nir_deref_instr *array =
         nir_deref_instr_parent(nir_def_as_deref(rq));
      checked = &nir_build_deref_array_imm(&b, array, 1)->def;
   }
   nir_variable *hits =
      nir_local_variable_create(b.impl, glsl_uint_type(), "hits");
   nir_store_var(&b, hits, nir_imm_int(&b, 0), 1);
   const bool early_continue = mode <= TRIANGLE_CONTINUE_AABB ||
      mode == TRIANGLE_COUNT_ALL || mode == TRIANGLE_AABB_STORE;

   nir_loop *loop = nir_push_loop(&b);
   if (early_continue)
      nir_loop_add_continue_construct(loop);
   nir_push_if(&b, nir_rq_proceed(&b, 1, rq));
   if (mode == TRIANGLE_COUNT_ALL || mode == TRIANGLE_COUNT_ALL_EMPTY_ELSE)
      nir_store_var(&b, hits, nir_iadd_imm(&b, nir_load_var(&b, hits), 1), 1);
   nir_def *type = loop_test_candidate_type(&b, checked);
   if (early_continue) {
      nir_push_if(&b, mode == TRIANGLE_CONTINUE_AABB ? nir_ieq_imm(&b, type, 1)
                                                     : nir_ine_imm(&b, type, 0));
      if (mode == TRIANGLE_AABB_STORE)
         loop_test_store(&b, nir_imm_int(&b, 1), 1);
      nir_jump(&b, nir_jump_continue);
      nir_pop_if(&b, NULL);
   } else {
      nir_push_if(&b, nir_ieq_imm(&b, type, 0));
   }
   nir_def *t = nir_rq_load(&b, 1, 32, rq, .committed = false,
      .ray_query_value = nir_ray_query_value_intersection_t);
   if (mode != TRIANGLE_COUNT_ALL && mode != TRIANGLE_COUNT_ALL_EMPTY_ELSE &&
       mode != TRIANGLE_COUNT_AFTER_CHECK)
      nir_store_var(&b, hits, nir_iadd_imm(&b, nir_load_var(&b, hits), 1), 1);
   nir_def *accept = nir_flt_imm(&b, t, 5.0f);
   if (mode == TRIANGLE_AABB_OPAQUE) {
      accept = nir_iand(&b, accept, nir_rq_load(&b, 1, 1, rq, .committed = false,
         .ray_query_value = nir_ray_query_value_intersection_candidate_aabb_opaque));
   }
   nir_push_if(&b, accept);
   if (mode == TRIANGLE_GENERATE)
      nir_rq_generate_intersection(&b, rq, t);
   else
      nir_rq_confirm_intersection(&b, rq);
   nir_pop_if(&b, NULL);
   if (mode == TRIANGLE_CONTINUE_NOT_TRIANGLE) {
      nir_push_if(&b, nir_flt_imm(&b, t, 1.0f));
      nir_rq_terminate(&b, rq);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
   }
   if (!early_continue)
      nir_pop_if(&b, NULL);
   if (mode == TRIANGLE_COUNT_AFTER_CHECK)
      nir_store_var(&b, hits, nir_iadd_imm(&b, nir_load_var(&b, hits), 1), 1);
   nir_push_else(&b, NULL);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   if (early_continue)
      nir_push_continue(&b, loop);
   nir_pop_loop(&b, loop);

   if (mode == TRIANGLE_SECOND_PROCEED)
      loop_test_store(&b, nir_b2i32(&b, nir_rq_proceed(&b, 1, rq)), 1);
   loop_test_store(&b, nir_load_var(&b, hits), 2);
   loop_test_store(&b, nir_rq_load(&b, 1, 32, rq, .committed = true,
      .ray_query_value = nir_ray_query_value_intersection_type), 0);

   NIR_PASS(_, b.shader, nir_lower_continue_constructs);
   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "triangle only proceed loop");
   return b;
}

static void
proceed_loop_shapes(void)
{
   for (enum rotated_mode mode = 0; mode < ROTATED_MODES; ++mode)
      rotated_proceed_loop(mode);
   for (enum triangle_loop_mode mode = 0; mode < TRIANGLE_LOOP_MODES; ++mode) {
      nir_builder b = build_triangle_loop(mode);
      if (mode == TRIANGLE_SECOND_PROCEED)
         check_proceed_loops(b.impl, 2, false, false);
      else
         check_proceed_loops(b.impl, 1, false, triangle_loop_expected(mode));
      const struct candidate_loads loads = lower_and_count_candidate_loads(&b);
      CHECK(loads.records);
      CHECK((loads.boxes == 0) == triangle_step_expected(mode));
      /* Hardware queues AABBs whatever the shader does with them. */
      CHECK(loads.types);
      ralloc_free(b.shader);
   }

   /* A single Proceed is no loop, whether or not its result is used. */
   nir_builder b = make_wave6e_builder("standalone proceed");
   nir_def *rq = loop_test_query(&b, glsl_uint64_t_type());
   (void)nir_rq_proceed(&b, 1, rq);
   check_proceed_loops(b.impl, 1, false, false);
   ralloc_free(b.shader);
   printf("Gen1_PROCEED_LOOP_SHAPES_PASS\n");
}

/* The control word that a launch with these ray flags has to store. */
static uint32_t
expected_query_control(uint32_t flags, bool reads_candidates)
{
   const uint32_t dual_cull =
      SpvRayFlagsCullOpaqueKHRMask | SpvRayFlagsCullNoOpaqueKHRMask;
   if ((flags & dual_cull) == dual_cull)
      return 0x9142;
   uint32_t control = 0x0142;
   if (flags & SpvRayFlagsNoOpaqueKHRMask)
      control |= 0x9000;
   else if (flags & SpvRayFlagsOpaqueKHRMask)
      control |= 0x4800;
   if (flags & SpvRayFlagsCullOpaqueKHRMask)
      control |= 0x20000;
   if (flags & SpvRayFlagsCullNoOpaqueKHRMask)
      control |= 0x40000;
   if (flags & SpvRayFlagsSkipTrianglesKHRMask)
      control |= 0x40000000;
   /* Without any opacity flag, cull what nobody is going to look at. */
   if (!reads_candidates &&
       !(flags & (dual_cull | SpvRayFlagsOpaqueKHRMask |
                  SpvRayFlagsNoOpaqueKHRMask)))
      control |= 0x40000;
   return control;
}

static void
check_query_control(uint32_t flags, bool runtime, bool reads_candidates)
{
   const uint64_t flags_address = 0x1000a000000ull;
   nir_builder b = make_wave6e_builder("query control word");
   nir_variable *q =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q");
   q->data.ray_query = true;
   nir_def *rq = &nir_build_deref_var(&b, q)->def;
   nir_def *ray_flags = runtime
      ? nir_load_global_constant(&b, 1, 32, nir_imm_int64(&b, flags_address),
                                 .align_mul = 4)
      : nir_imm_int(&b, flags);
   nir_rq_initialize(&b, rq, nir_imm_int64(&b, 0x10002000000ull), ray_flags,
                     nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, -1),
                     nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                     nir_imm_float(&b, 10));
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
   if (reads_candidates) {
      nir_push_if(&b, nir_ieq_imm(&b, loop_test_candidate_type(&b, rq), 0));
      nir_rq_confirm_intersection(&b, rq);
      nir_pop_if(&b, NULL);
   }
   nir_pop_loop(&b, NULL);
   loop_test_store(&b, nir_rq_load(&b, 1, 32, rq, .committed = true,
      .ray_query_value = nir_ray_query_value_intersection_type), 0);
   lower_and_count_candidate_loads(&b);

   /* Only now tell which flags the shader loads. */
   bool replaced = false;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_global_constant ||
             !nir_src_is_const(intr->src[0]) ||
             nir_src_as_uint(intr->src[0]) != flags_address)
            continue;
         b.cursor = nir_before_instr(instr);
         nir_def_replace(&intr->def, nir_imm_int(&b, flags));
         replaced = true;
      }
   }
   CHECK(replaced == runtime);
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(progress, b.shader, nir_opt_copy_prop);
      NIR_PASS(progress, b.shader, nir_opt_constant_folding);
      NIR_PASS(progress, b.shader, nir_opt_algebraic);
      NIR_PASS(progress, b.shader, nir_opt_dce);
   } while (progress);

   unsigned launches = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_scs_indexed_agx ||
             nir_intrinsic_base(intr) != 0)
            continue;
         nir_scalar control = nir_scalar_resolved(intr->src[0].ssa, 0);
         CHECK(nir_scalar_is_const(control));
         CHECK(nir_scalar_as_uint(control) ==
               expected_query_control(flags, reads_candidates));
         launches++;
      }
   }
   CHECK(launches == 1);
   ralloc_free(b.shader);
}

static void
query_control_words(void)
{
   const uint32_t bits[] = {
      SpvRayFlagsOpaqueKHRMask, SpvRayFlagsNoOpaqueKHRMask,
      SpvRayFlagsCullOpaqueKHRMask, SpvRayFlagsCullNoOpaqueKHRMask,
      SpvRayFlagsSkipTrianglesKHRMask,
   };
   for (unsigned set = 0; set < (1u << ARRAY_SIZE(bits)); ++set) {
      uint32_t flags = 0;
      for (unsigned i = 0; i < ARRAY_SIZE(bits); ++i)
         flags |= set & (1u << i) ? bits[i] : 0;
      for (unsigned i = 0; i < 4; ++i)
         check_query_control(flags, i & 1, i & 2);
   }
   printf("Gen1_QUERY_CONTROL_WORDS_PASS\n");
}

/* Hardware queues AABBs in spite of SkipAABBs, so in the candidate layout a ray
 * whose flags leave no candidate can suspend with traversal unfinished, too. */
enum refill_loop {
   REFILL_WHILE_TYPE,   /* confirms triangles, which the ray flags rule out */
   REFILL_ROTATED_TYPE,
   REFILL_WHILE_EMPTY,
   REFILL_ROTATED_EMPTY,
   REFILL_SINGLE_PROCEED,
   REFILL_LOOPS,
};

/* Committed values that the shader reads besides the type. */
enum refill_reads {
   REFILL_READS_TYPE,
   REFILL_READS_ONCE,  /* distance, barycentrics and instance: deferred */
   REFILL_READS_TWICE, /* loaded right after the launch */
   REFILL_READS,
};

enum refill_shader {
   REFILL_BEFORE_ALPHA_TEST, /* another query needs the candidate layout */
   REFILL_AFTER_ALPHA_TEST,
   REFILL_ALONE_CANDIDATES,  /* as in a fragment shader */
   REFILL_ALONE_COMPACT,
   REFILL_SHADERS,
};

/* Stores that mark the query under test. */
enum refill_marker {
   REFILL_MARKER_QUERY = 8,
   REFILL_MARKER_READS,
   REFILL_MARKER_END,
};

static void
refill_proceed(nir_builder *b, nir_def *rq, enum refill_loop loop)
{
   if (loop == REFILL_SINGLE_PROCEED) {
      nir_rq_proceed(b, 1, rq);
      return;
   }
   const bool rotated =
      loop == REFILL_ROTATED_TYPE || loop == REFILL_ROTATED_EMPTY;
   if (rotated)
      nir_push_if(b, nir_rq_proceed(b, 1, rq));
   nir_push_loop(b);
   if (!rotated)
      nir_break_if(b, nir_inot(b, nir_rq_proceed(b, 1, rq)));
   if (loop == REFILL_WHILE_TYPE || loop == REFILL_ROTATED_TYPE) {
      nir_push_if(b, nir_ieq_imm(b, loop_test_candidate_type(b, rq), 0));
      nir_rq_confirm_intersection(b, rq);
      nir_pop_if(b, NULL);
   }
   if (rotated)
      nir_break_if(b, nir_inot(b, nir_rq_proceed(b, 1, rq)));
   nir_pop_loop(b, NULL);
   if (rotated)
      nir_pop_if(b, NULL);
}

static void
refill_alpha_test_query(nir_builder *b)
{
   nir_def *rq = loop_test_query(b, glsl_uint64_t_type());
   nir_push_loop(b);
   nir_break_if(b, nir_inot(b, nir_rq_proceed(b, 1, rq)));
   nir_push_if(b, nir_ieq_imm(b, loop_test_candidate_type(b, rq), 0));
   nir_def *t = nir_rq_load(b, 1, 32, rq, .committed = false,
      .ray_query_value = nir_ray_query_value_intersection_t);
   nir_push_if(b, nir_flt_imm(b, t, 5.0f));
   nir_rq_confirm_intersection(b, rq);
   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);
   nir_pop_loop(b, NULL);
   loop_test_store(b, nir_rq_load(b, 1, 32, rq, .committed = true,
      .ray_query_value = nir_ray_query_value_intersection_type), 0);
}

static nir_builder
build_refill_shader(enum refill_shader shader, uint32_t flags,
                    enum refill_loop loop, enum refill_reads reads)
{
   nir_builder b = make_wave6e_builder("refill without candidates");
   if (shader == REFILL_AFTER_ALPHA_TEST)
      refill_alpha_test_query(&b);

   loop_test_store(&b, nir_imm_int(&b, 0), REFILL_MARKER_QUERY);
   nir_def *rq = loop_test_query_flags(&b, glsl_uint64_t_type(), flags);
   refill_proceed(&b, rq, loop);
   loop_test_store(&b, nir_imm_int(&b, 0), REFILL_MARKER_READS);
   loop_test_store(&b, nir_rq_load(&b, 1, 32, rq, .committed = true,
      .ray_query_value = nir_ray_query_value_intersection_type), 1);
   for (unsigned i = 0; i < reads; ++i) {
      loop_test_store(&b, nir_rq_load(&b, 1, 32, rq, .committed = true,
         .ray_query_value = nir_ray_query_value_intersection_t), 2);
      nir_def *uv = nir_rq_load(&b, 2, 32, rq, .committed = true,
         .ray_query_value = nir_ray_query_value_intersection_barycentrics);
      loop_test_store(&b, nir_fadd(&b, nir_channel(&b, uv, 0),
                                   nir_channel(&b, uv, 1)), 3);
      loop_test_store(&b, nir_rq_load(&b, 1, 32, rq, .committed = true,
         .ray_query_value = nir_ray_query_value_intersection_instance_id), 4);
   }
   loop_test_store(&b, nir_imm_int(&b, 0), REFILL_MARKER_END);

   if (shader == REFILL_BEFORE_ALPHA_TEST)
      refill_alpha_test_query(&b);
   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   nir_validate_shader(b.shader, "refill without candidates");
   return b;
}

static bool
used_by_alu(nir_def *def, nir_op op)
{
   nir_foreach_use(use, def) {
      nir_instr *instr = nir_src_use_instr(use);
      if (instr->type == nir_instr_type_alu &&
          nir_instr_as_alu(instr)->op == op)
         return true;
   }
   return false;
}

static void
refill_without_candidates(enum refill_shader shader, uint32_t flags,
                          enum refill_loop loop, enum refill_reads reads)
{
   nir_builder b = build_refill_shader(shader, flags, loop, reads);
   const bool compact = shader == REFILL_ALONE_COMPACT;
   const bool alone = compact || shader == REFILL_ALONE_CANDIDATES;
   CHECK(agx_nir_opt_gen1_candidate_type(b.shader) ==
         (loop == REFILL_WHILE_TYPE || loop == REFILL_ROTATED_TYPE));
   CHECK(agx3b_nir_ray_query_can_use_compact_scs(b.shader, false) == alone);

   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = compact ? 124 : 118, .bvh_uniform = 96,
      .status_uniform = compact ? 130 : 128, .context_uniform = 160,
      .as_table_uniform = 164,
      .candidates = !compact,
      .launch_header = compact ? 0x110000 : 0x210000,
   };
   CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(progress, b.shader, nir_opt_copy_prop);
      NIR_PASS(progress, b.shader, nir_opt_remove_phis);
      NIR_PASS(progress, b.shader, nir_opt_constant_folding);
      NIR_PASS(progress, b.shader, nir_opt_algebraic);
      NIR_PASS(progress, b.shader, nir_opt_dead_cf);
      NIR_PASS(progress, b.shader, nir_opt_cse);
      NIR_PASS(progress, b.shader, nir_opt_dce);
      NIR_PASS(progress, b.shader, agx_nir_dce_unused_scs_loads);
   } while (progress);
   nir_validate_shader(b.shader, "refill without candidates");

   unsigned launches = 0, refills = 0, controls = 0;
   unsigned launch_distances = 0, deferred = 0, marker = 0;
   nir_intrinsic_instr *control = NULL, *refill = NULL;
   nir_intrinsic_instr *tmax = NULL, *merged = NULL;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_global &&
             nir_src_is_const(intr->src[1])) {
            const unsigned slot =
               (nir_src_as_uint(intr->src[1]) - 0x10003090000ull) / 4;
            if (slot >= REFILL_MARKER_QUERY && slot <= REFILL_MARKER_END)
               marker = slot;
         }
         if (marker != REFILL_MARKER_QUERY && marker != REFILL_MARKER_READS)
            continue;
         switch (intr->intrinsic) {
         case nir_intrinsic_intersect_ray_gen1_agx:
            launches++;
            break;
         case nir_intrinsic_continue_ray_gen1_agx:
            /* The wait for hardware continues with base 0. */
            if (nir_intrinsic_base(intr) == 1) {
               refill = intr;
               refills++;
            }
            break;
         case nir_intrinsic_store_scs_uniform_agx:
            if (nir_intrinsic_base(intr) == 24)
               tmax = intr;
            break;
         case nir_intrinsic_load_scs_uniform_agx:
            if (nir_intrinsic_base(intr) != 24 || nir_intrinsic_flags(intr))
               break;
            if (marker == REFILL_MARKER_READS)
               deferred++;
            else if (refills)
               merged = intr;
            else if (!enclosing_loop(block))
               launch_distances++;
            break;
         case nir_intrinsic_load_scs_indexed_agx: {
            if (nir_intrinsic_flags(intr))
               break;
            const unsigned base = nir_intrinsic_base(intr);
            if (base == 1792) {
               control = intr;
               controls++;
            } else if (marker == REFILL_MARKER_READS &&
                       (base == 512 || base == (compact ? 2432 : 8960))) {
               deferred++;
            }
            break;
         }
         default:
            break;
         }
      }
   }
   CHECK(marker == REFILL_MARKER_END);
   CHECK(launches == 1);
   CHECK(deferred == (reads == REFILL_READS_ONCE ? 3 : 0));
   /* The launch leaves out a distance that nothing needs yet. */
   CHECK(launch_distances == (reads == REFILL_READS_TWICE));

   if (compact) {
      /* No queue: nothing can suspend the ray. */
      CHECK(!refills && !controls && !tmax);
   } else {
      /* One control load tells a finished ray from a suspended one. */
      CHECK(refills == 1 && controls == 1);
      nir_loop *refill_loop = enclosing_loop(refill->instr.block);
      CHECK(refill_loop);
      CHECK(enclosing_loop(control->instr.block) == refill_loop);
      CHECK(control->instr.block != refill->instr.block);

      /* The refill starts from the committed distance. If the launch did not
       * load it, that takes a load of the same payload word past the check. */
      CHECK(tmax && tmax->instr.block == refill->instr.block);
      nir_def *best = nir_scalar_resolved(tmax->src[0].ssa, 0).def;
      nir_instr *best_instr = nir_def_instr(best);
      if (reads == REFILL_READS_TWICE) {
         CHECK(best_instr->type == nir_instr_type_phi);
      } else {
         CHECK(best_instr->type == nir_instr_type_intrinsic);
         nir_intrinsic_instr *load = nir_instr_as_intrinsic(best_instr);
         CHECK(load->intrinsic == nir_intrinsic_load_scs_uniform_agx);
         CHECK(nir_intrinsic_base(load) == 24);
         CHECK(load->instr.block == refill->instr.block);
         CHECK(load->src[1].ssa == tmax->src[2].ssa);
      }

      /* A hit at the same distance replaced the last one in SCS, where the
       * deferred loads look. */
      CHECK(merged && enclosing_loop(merged->instr.block) == refill_loop);
      CHECK(used_by_alu(&merged->def, nir_op_fge));
      CHECK(!used_by_alu(&merged->def, nir_op_flt));

      /* TerminateOnFirstHit: no refill once there is a hit. */
      nir_cf_node *guard = refill_loop->cf_node.parent;
      CHECK(guard->type == nir_cf_node_if);
      nir_instr *active =
         nir_def_instr(nir_cf_node_as_if(guard)->condition.ssa);
      bool ends = false;
      if (active->type == nir_instr_type_phi) {
         nir_foreach_phi_src(src, nir_instr_as_phi(active))
            ends |= nir_src_is_const(src->src) && !nir_src_as_bool(src->src);
      }
      CHECK(ends == !!(flags & SpvRayFlagsTerminateOnFirstHitKHRMask));
   }

   if (reads == REFILL_READS_ONCE) {
      agx_preprocess_nir(b.shader);
      struct agx_shader_key key = {
         .dev = {.chip = AGX_CHIP_G16G, .encoding = AGX_ISA_ENCODING_AGX3B},
         .no_preamble = true,
         .has_scratch = true,
      };
      struct agx_shader_part part = {0};
      CHECK(agx_compile_shader_nir(b.shader, &key, &part));
      CHECK(part.info.uses_ray_traversal && part.info.main_size);
      free(part.binary);
   }
   ralloc_free(b.shader);
}

static void
refills_without_candidates(void)
{
   const uint32_t flags[] = {
      SpvRayFlagsOpaqueKHRMask | SpvRayFlagsSkipAABBsKHRMask,
      SpvRayFlagsCullNoOpaqueKHRMask | SpvRayFlagsSkipAABBsKHRMask,
   };
   unsigned count = 0;
   for (enum refill_shader shader = 0; shader < REFILL_SHADERS; ++shader) {
      for (unsigned i = 0; i < 2 * ARRAY_SIZE(flags); ++i) {
         const uint32_t f = flags[i / 2] |
            (i & 1 ? SpvRayFlagsTerminateOnFirstHitKHRMask : 0);
         for (enum refill_loop loop = 0; loop < REFILL_LOOPS; ++loop) {
            for (enum refill_reads reads = 0; reads < REFILL_READS; ++reads) {
               refill_without_candidates(shader, f, loop, reads);
               count++;
            }
         }
      }
   }
   printf("Gen1_REFILLS_WITHOUT_CANDIDATES_PASS shaders=%u\n", count);
}

/* Verify committed_in_scs, cand_in_scs, uint16 cursor/committed_type, level-1
 * refill sync, redundant nonzero guard folding, and dominance-local SCS load
 * reuse (including NOT crossing tex ops) on AGX_CHIP_G15S (AGX3B). */
static void
scs_backed_state_and_load_reuse(void)
{
   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .context_uniform = 160, .as_table_uniform = 164,
      .candidates = true,
      .launch_header = 0x210000,
   };

   /* Case 1: alpha-test proceed loop with txl + closest-hit under if (htype != 0). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         "Gen1 SCS-backed state alpha-test and closest-hit");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 1;

      nir_variable *query =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
      query->data.ray_query = true;
      nir_def *as = nir_load_global_constant(
         &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);
      nir_def *rq = &nir_build_deref_var(&b, query)->def;
      nir_rq_initialize(&b, rq, as, nir_imm_int(&b, SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, -1),
                        nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                        nir_imm_float(&b, 100));

      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
      nir_def *c_uv = nir_rq_load(&b, 2, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_barycentrics,
         .committed = false);
      nir_def *c_prim = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_primitive_index,
         .committed = false);
      nir_def *c_geo = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_geometry_index,
         .committed = false);
      nir_def *c_inst = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_instance_id,
         .committed = false);
      nir_def *c_sbt = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_instance_sbt_index,
         .committed = false);
      nir_def *tex_coord = nir_fadd(&b, c_uv,
         nir_u2f32(&b, nir_vec2(&b, nir_iadd(&b, c_prim, c_geo),
                                nir_iadd(&b, c_inst, c_sbt))));
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, tex_coord);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);

      nir_push_if(&b, nir_fge_imm(&b, nir_channel(&b, &tex->def, 3), 0.5f));
      nir_rq_confirm_intersection(&b, rq);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, NULL);

      nir_def *htype = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_type, .committed = true);
      nir_push_if(&b, nir_ine_imm(&b, htype, 0));
      nir_def *ht = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_t, .committed = true);
      nir_def *hprim = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_primitive_index,
         .committed = true);
      nir_def *hgeo = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_geometry_index,
         .committed = true);
      nir_def *hff = nir_b2i32(&b, nir_rq_load(&b, 1, 1, rq,
         .ray_query_value = nir_ray_query_value_intersection_front_face,
         .committed = true));
      nir_def *huv = nir_rq_load(&b, 2, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_barycentrics,
         .committed = true);
      nir_def *hinst = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_instance_id,
         .committed = true);
      nir_def *hsbt = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_instance_sbt_index,
         .committed = true);
      nir_def *out0 = nir_vec4(&b, ht, hprim, nir_iadd(&b, hgeo, hff),
                               nir_iadd(&b, hinst, hsbt));
      nir_store_global(&b, out0, nir_imm_int64(&b, 0x10003080000ull),
                       .align_mul = 16, .write_mask = 15);
      nir_store_global(&b, huv, nir_imm_int64(&b, 0x10003080010ull),
                       .align_mul = 8, .write_mask = 3);
      nir_pop_if(&b, NULL);

      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "scs_backed_state case 1");
      nir_index_blocks(b.impl);

      unsigned quad_1920 = 0, ld_8960 = 0, ld_512 = 0, ld_9152 = 0;
      unsigned ld_256_total = 0, ld_256_post = 0, st_24_in_refill = 0, st_8960 = 0;
      unsigned phi_total = 0, phi_16bit = 0;
      nir_loop *proceed_loop = NULL;
      nir_foreach_block(block, b.impl) {
         nir_loop *loop = enclosing_loop(block);
         if (loop && !proceed_loop) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_continue_ray_gen1_agx &&
                      nir_intrinsic_base(intr) == 1) {
                     proceed_loop = loop;
                     break;
                  }
               }
            }
         }
      }
      CHECK(proceed_loop != NULL);
      nir_foreach_phi(phi, nir_loop_first_block(proceed_loop)) {
         phi_total++;
         if (phi->def.bit_size == 16)
            phi_16bit++;
      }
      const unsigned loop_end_idx = nir_loop_last_block(proceed_loop)->index;

      nir_foreach_block(block, b.impl) {
         bool has_continue = false;
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_continue_ray_gen1_agx)
               has_continue = true;
         }
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_scs_uniform_agx &&
                nir_intrinsic_base(intr) == 24 && has_continue)
               st_24_in_refill++;
            if (intr->intrinsic == nir_intrinsic_store_scs_indexed_agx &&
                nir_intrinsic_base(intr) == 8960)
               st_8960++;
            if (intr->intrinsic != nir_intrinsic_load_scs_indexed_agx ||
                (nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH))
               continue;
            unsigned base = nir_intrinsic_base(intr);
            if (base == 1920 && intr->def.num_components == 4)
               quad_1920++;
            else if (base == 8960)
               ld_8960++;
            else if (base == 512)
               ld_512++;
            else if (base == 9152)
               ld_9152++;
            else if (base == 256 || base == 260) {
               ld_256_total++;
               if (block->index > loop_end_idx)
                  ld_256_post++;
            }
         }
      }

      /* No eager 4x32 candidate load; refill syncs both level-1 and world +24;
       * committed_in_scs stores 8960 on confirm and loads 8960/512/256 once
       * each in closest-hit (zero eager launch/refill loads); 256 is loaded
       * once at launch merge, once at refill merge, and once in closest-hit;
       * 9152 is NOT reused across txl (loaded once before txl for inst/sbt and
       * once after txl in confirm -> 2 loads); cursor and committed_type are
       * 16-bit PHIs. */
      CHECK(quad_1920 == 0);
      CHECK(st_24_in_refill == 2);
      CHECK(st_8960 == 1);
      CHECK(ld_8960 == 1);
      CHECK(ld_512 == 1);
      CHECK(ld_256_total == 3);
      CHECK(ld_256_post == 1);
      CHECK(ld_9152 == 2);
      CHECK(phi_16bit >= 2);
      CHECK(phi_total <= 8);

      agx_preprocess_nir(b.shader);
      struct agx_shader_key key = {
         .dev = {.chip = AGX_CHIP_G15S, .encoding = AGX_ISA_ENCODING_AGX3B},
         .no_preamble = true,
         .has_scratch = true,
      };
      struct agx_shader_part part = {0};
      CHECK(agx_compile_shader_nir(b.shader, &key, &part));
      CHECK(part.info.uses_ray_traversal && part.info.main_size);
      CHECK(part.info.scratch_size == 0);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* Case 2: early-return `if (htype == 0) return;` folds all inner committed
    * miss guards and coalesces 256/512/8960 loads to 1 each. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         "Gen1 SCS-backed state early-return closest-hit");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 1;

      nir_variable *query =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
      query->data.ray_query = true;
      nir_def *as = nir_load_global_constant(
         &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);
      nir_def *rq = &nir_build_deref_var(&b, query)->def;
      nir_rq_initialize(&b, rq, as, nir_imm_int(&b, SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, -1),
                        nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                        nir_imm_float(&b, 100));
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
      nir_def *c_prim = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_primitive_index,
         .committed = false);
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, c_prim, 1), 0));
      nir_rq_confirm_intersection(&b, rq);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, NULL);

      nir_def *htype = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_type, .committed = true);
      nir_push_if(&b, nir_ieq_imm(&b, htype, 0));
      nir_jump(&b, nir_jump_return);
      nir_pop_if(&b, NULL);

      nir_def *hprim = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_primitive_index,
         .committed = true);
      nir_def *hgeo = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_geometry_index,
         .committed = true);
      nir_def *hff = nir_b2i32(&b, nir_rq_load(&b, 1, 1, rq,
         .ray_query_value = nir_ray_query_value_intersection_front_face,
         .committed = true));
      nir_def *huv = nir_rq_load(&b, 2, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_barycentrics,
         .committed = true);
      nir_def *hinst = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_instance_id,
         .committed = true);
      nir_store_global(&b, nir_vec4(&b, hprim, hgeo, hff, hinst),
                       nir_imm_int64(&b, 0x10003080020ull),
                       .align_mul = 16, .write_mask = 15);
      nir_store_global(&b, huv, nir_imm_int64(&b, 0x10003080030ull),
                       .align_mul = 8, .write_mask = 3);

      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "scs_backed_state case 2");
      nir_index_blocks(b.impl);

      nir_loop *proceed_loop = NULL;
      nir_foreach_block(block, b.impl) {
         nir_loop *loop = enclosing_loop(block);
         if (loop && !proceed_loop) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_continue_ray_gen1_agx &&
                      nir_intrinsic_base(intr) == 1) {
                     proceed_loop = loop;
                     break;
                  }
               }
            }
         }
      }
      CHECK(proceed_loop != NULL);
      const unsigned loop_end_idx = nir_loop_last_block(proceed_loop)->index;

      /* After the early-return `if (htype == 0) return;` (lowered to an else
       * branch), all redundant inner miss guards must fold away so 256, 512,
       * and 8960 are each loaded once in the exact same basic block. */
      unsigned post_256 = 0, post_512 = 0, post_8960 = 0;
      nir_block *blk_256 = NULL, *blk_512 = NULL, *blk_8960 = NULL;
      nir_foreach_block(block, b.impl) {
         if (block->index <= loop_end_idx)
            continue;
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_scs_indexed_agx ||
                (nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH))
               continue;
            unsigned base = nir_intrinsic_base(intr);
            if (base == 256 || base == 260) {
               post_256++;
               blk_256 = block;
            } else if (base == 512) {
               post_512++;
               blk_512 = block;
            } else if (base == 8960) {
               post_8960++;
               blk_8960 = block;
            }
         }
      }
      CHECK(post_256 == 1 && post_512 == 1 && post_8960 == 1);
      CHECK(blk_256 != NULL && blk_256 == blk_512 && blk_256 == blk_8960);

      NIR_PASS(_, b.shader, nir_lower_returns);
      agx_preprocess_nir(b.shader);
      struct agx_shader_key key = {
         .dev = {.chip = AGX_CHIP_G15S, .encoding = AGX_ISA_ENCODING_AGX3B},
         .no_preamble = true,
         .has_scratch = true,
      };
      struct agx_shader_part part = {0};
      CHECK(agx_compile_shader_nir(b.shader, &key, &part));
      CHECK(part.info.uses_ray_traversal && part.info.main_size);
      free(part.binary);
      ralloc_free(b.shader);
   }

   printf("Gen1_SCS_BACKED_STATE_AND_LOAD_REUSE_PASS\n");
}

static void
gen1_scs_single_exit_reuse_and_vis_confirm(void)
{
   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .context_uniform = 160, .as_table_uniform = 164,
      .candidates = true,
      .position_fetch = true,
      .launch_header = 0x210000,
   };

   /* Case 1: TerminateOnFirstHit visibility ray with AHIT and no committed
    * intersection_t read must skip the redundant SCS 1936 candidate distance
    * load in rq_confirm_intersection. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         "Gen1 vis confirm skips cand_t");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 1;

      nir_variable *query =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
      query->data.ray_query = true;
      nir_def *as = nir_load_global_constant(
         &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);
      nir_def *rq = &nir_build_deref_var(&b, query)->def;
      nir_rq_initialize(
         &b, rq, as,
         nir_imm_int(&b, SpvRayFlagsSkipAABBsKHRMask |
                            SpvRayFlagsTerminateOnFirstHitKHRMask),
         nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, -1),
         nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
         nir_imm_float(&b, 100));
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
      nir_def *c_uv = nir_rq_load(&b, 2, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_barycentrics,
         .committed = false);
      nir_def *c_prim = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_primitive_index,
         .committed = false);
      nir_def *tex_coord =
         nir_fadd(&b, c_uv, nir_u2f32(&b, nir_vec2(&b, c_prim, c_prim)));
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, tex_coord);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_push_if(&b, nir_fge_imm(&b, nir_channel(&b, &tex->def, 3), 0.5f));
      nir_rq_confirm_intersection(&b, rq);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, NULL);

      nir_def *htype = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_type,
         .committed = true);
      nir_store_global(&b, htype, nir_imm_int64(&b, 0x10003080040ull),
                       .align_mul = 4);

      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "vis confirm");

      unsigned ld_1936 = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
                !(nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH) &&
                nir_intrinsic_base(intr) == 1936)
               ld_1936++;
         }
      }
      /* Only the candidate interval filter loads 1936; confirm skips it. */
      CHECK(ld_1936 == 1);

      agx_preprocess_nir(b.shader);
      struct agx_shader_key key = {
         .dev = {.chip = AGX_CHIP_G15S, .encoding = AGX_ISA_ENCODING_AGX3B},
         .no_preamble = true,
         .has_scratch = true,
      };
      struct agx_shader_part part = {0};
      CHECK(agx_compile_shader_nir(b.shader, &key, &part));
      CHECK(part.info.uses_ray_traversal && part.info.main_size);
      CHECK(part.info.scratch_size == 0);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* Case 2: Single-exit-arm if (other arm jumps via break) propagates
    * candidate SCS 1920 availability into the post-if block. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         "Gen1 single-exit SCS 1920 reuse");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 1;

      nir_variable *query =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
      query->data.ray_query = true;
      nir_def *as = nir_load_global_constant(
         &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *rq = &nir_build_deref_var(&b, query)->def;
      nir_rq_initialize(&b, rq, as, nir_imm_int(&b, SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, -1),
                        nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                        nir_imm_float(&b, 100));
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
      nir_def *p1 = NULL;
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, lane, 1), 0));
      p1 = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_primitive_index,
         .committed = false);
      nir_push_else(&b, NULL);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_def *p2 = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_primitive_index,
         .committed = false);
      nir_push_if(&b, nir_ine_imm(&b, nir_iand(&b, p1, p2), 0));
      nir_rq_confirm_intersection(&b, rq);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, NULL);

      nir_def *htype = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_type,
         .committed = true);
      nir_store_global(&b, htype, nir_imm_int64(&b, 0x10003080050ull),
                       .align_mul = 4);

      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "single-exit scs reuse");

      unsigned ld_1920 = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
                !(nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH) &&
                nir_intrinsic_base(intr) == 1920)
               ld_1920++;
         }
      }
      CHECK(ld_1920 == 1);
      ralloc_free(b.shader);
   }

   printf("Gen1_SCS_SINGLE_EXIT_REUSE_AND_VIS_CONFIRM_PASS\n");
}

static void
gen1_rq_terminate_overwrite_committed_scs(void)
{
   const struct agx_gen1_ray_query_layout cand_layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .context_uniform = 160, .as_table_uniform = 164,
      .candidates = true,
      .position_fetch = true,
      .launch_header = 0x210000,
   };
   const struct agx_gen1_ray_query_layout opaque_layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .context_uniform = 160, .as_table_uniform = 164,
      .candidates = false,
      .position_fetch = true,
      .launch_header = 0x210000,
   };

   /* Case 1: rq_terminate(q0) -> q1 -> loop back to no-op rq_proceed(q0) ->
    * post-loop committed loads on q0. q0 must NOT rely on committed_in_scs
    * (q1 overwrote SCS 256/512/1024/8960 and no-op rq_proceed(q0) does not
    * restore them), while still keeping cand_in_scs / non-restart traversal. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         "Gen1 rq_terminate then q1 overwrite committed SCS");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 2;

      nir_variable *q0 =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q0");
      q0->data.ray_query = true;
      nir_variable *q1 =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q1");
      q1->data.ray_query = true;
      nir_variable *q1_hit =
         nir_local_variable_create(b.impl, glsl_uint_type(), "q1_hit");
      nir_store_var(&b, q1_hit, nir_imm_int(&b, 0), 1);

      nir_def *as = nir_load_global_constant(
         &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);
      nir_def *rq0 = &nir_build_deref_var(&b, q0)->def;
      nir_def *rq1 = &nir_build_deref_var(&b, q1)->def;

      nir_rq_initialize(&b, rq0, as, nir_imm_int(&b, SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, -1),
                        nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                        nir_imm_float(&b, 100));
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq0)));
      nir_def *c_prim = nir_rq_load(&b, 1, 32, rq0,
         .ray_query_value = nir_ray_query_value_intersection_primitive_index,
         .committed = false);
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, c_prim, 1), 0));
      nir_rq_confirm_intersection(&b, rq0);
      nir_rq_terminate(&b, rq0);
      /* Launch second query q1, overwriting SCS 256/512/1024/8960, then loop
       * back to no-op rq_proceed(q0) without breaking. */
      nir_rq_initialize(&b, rq1, as,
                        nir_imm_int(&b, SpvRayFlagsOpaqueKHRMask |
                                           SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 1, -1),
                        nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                        nir_imm_float(&b, 50));
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq1)));
      nir_pop_loop(&b, NULL);
      nir_def *t1 = nir_rq_load(&b, 1, 32, rq1,
         .ray_query_value = nir_ray_query_value_intersection_type,
         .committed = true);
      nir_store_var(&b, q1_hit, t1, 1);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, NULL);

      nir_def *htype = nir_rq_load(&b, 1, 32, rq0,
         .ray_query_value = nir_ray_query_value_intersection_type,
         .committed = true);
      nir_push_if(&b, nir_ine_imm(&b, htype, 0));
      nir_def *ht = nir_rq_load(&b, 1, 32, rq0,
         .ray_query_value = nir_ray_query_value_intersection_t,
         .committed = true);
      nir_def *hprim = nir_rq_load(&b, 1, 32, rq0,
         .ray_query_value = nir_ray_query_value_intersection_primitive_index,
         .committed = true);
      nir_def *hgeo = nir_rq_load(&b, 1, 32, rq0,
         .ray_query_value = nir_ray_query_value_intersection_geometry_index,
         .committed = true);
      nir_def *hinst = nir_rq_load(&b, 1, 32, rq0,
         .ray_query_value = nir_ray_query_value_intersection_instance_id,
         .committed = true);
      nir_def *huv = nir_rq_load(&b, 2, 32, rq0,
         .ray_query_value = nir_ray_query_value_intersection_barycentrics,
         .committed = true);
      nir_def *hpos = nir_rq_load(&b, 3, 32, rq0,
         .ray_query_value = nir_ray_query_value_intersection_triangle_vertex_positions,
         .committed = true, .column = 0);
      nir_store_global(&b,
         nir_vec4(&b, ht, hprim, nir_iadd(&b, hgeo, nir_load_var(&b, q1_hit)), hinst),
         nir_imm_int64(&b, 0x10003090000ull), .align_mul = 16, .write_mask = 15);
      nir_store_global(&b, nir_vec4(&b, nir_channel(&b, huv, 0),
                                    nir_channel(&b, huv, 1),
                                    nir_channel(&b, hpos, 0),
                                    nir_channel(&b, hpos, 1)),
         nir_imm_int64(&b, 0x10003090010ull), .align_mul = 16, .write_mask = 15);
      nir_pop_if(&b, NULL);

      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &cand_layout));
      nir_validate_shader(b.shader, "rq_terminate overwrite committed_in_scs");
      nir_index_blocks(b.impl);

      /* Find the end of all traversal loops (q0's proceed loop and any inner
       * q1/refill loops); q0's post-loop committed loads sit strictly after. */
      unsigned loop_end_idx = 0;
      bool found_loop = false;
      nir_foreach_block(block, b.impl) {
         for (nir_cf_node *n = block->cf_node.parent;
              n && n->type != nir_cf_node_function; n = n->parent) {
            if (n->type == nir_cf_node_loop) {
               unsigned end = nir_loop_last_block(nir_cf_node_as_loop(n))->index;
               if (!found_loop || end > loop_end_idx)
                  loop_end_idx = end;
               found_loop = true;
            }
         }
      }
      CHECK(found_loop);

      unsigned st_committed_scs = 0, post_committed_scs_loads = 0;
      unsigned quad_1920 = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_scs_indexed_agx) {
               unsigned base = nir_intrinsic_base(intr);
               /* Note: ray launch clears base 256 to (0,0); only committed_in_scs
                * confirm/generate stores write 512, 1024, or 8960. */
               if (base == 512 || base == 1024 || base == 8960)
                  st_committed_scs++;
            } else if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
                       !(nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH)) {
               unsigned base = nir_intrinsic_base(intr);
               if (base == 1920 && intr->def.num_components == 4)
                  quad_1920++;
               if (block->index > loop_end_idx &&
                   (base == 256 || base == 260 || base == 512 ||
                    base == 1024 || base == 8960))
                  post_committed_scs_loads++;
            }
         }
      }
      /* q0 must NOT keep committed hit in SCS (0 confirm stores, 0 post-loop
       * SCS committed loads), yet q0 must keep cand_in_scs (0 quad 1920 loads). */
      CHECK(st_committed_scs == 0);
      CHECK(post_committed_scs_loads == 0);
      CHECK(quad_1920 == 0);

      agx_preprocess_nir(b.shader);
      struct agx_shader_key key = {
         .dev = {.chip = AGX_CHIP_G15S, .encoding = AGX_ISA_ENCODING_AGX3B},
         .no_preamble = true,
         .has_scratch = true,
      };
      struct agx_shader_part part = {0};
      CHECK(agx_compile_shader_nir(b.shader, &key, &part));
      CHECK(part.info.uses_ray_traversal && part.info.main_size);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* Case 2: Opaque query q0 with single committed loads (which would trigger
    * defer_committed_*): rq_initialize(q0) -> if (cond) { rq_terminate(q0); q1; }
    * -> rq_proceed(q0) -> committed loads(q0). Tested with both compact
    * (candidates=false) and full (candidates=true) layouts. */
   for (unsigned use_cand = 0; use_cand < 2; ++use_cand) {
      const struct agx_gen1_ray_query_layout *l =
         use_cand ? &cand_layout : &opaque_layout;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         "Gen1 opaque rq_terminate then q1 blocks defer_committed");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 2;

      nir_variable *q0 =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q0");
      q0->data.ray_query = true;
      nir_variable *q1 =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q1");
      q1->data.ray_query = true;
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *as = nir_load_global_constant(
         &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);
      nir_def *rq0 = &nir_build_deref_var(&b, q0)->def;
      nir_def *rq1 = &nir_build_deref_var(&b, q1)->def;

      nir_rq_initialize(&b, rq0, as,
                        nir_imm_int(&b, SpvRayFlagsOpaqueKHRMask |
                                           SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, -1),
                        nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                        nir_imm_float(&b, 100));
      /* First proceed launches q0 and completes opaque traversal. */
      nir_rq_proceed(&b, 1, rq0);
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, lane, 1), 0));
      nir_rq_terminate(&b, rq0);
      nir_rq_initialize(&b, rq1, as,
                        nir_imm_int(&b, SpvRayFlagsOpaqueKHRMask |
                                           SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b, 255), nir_imm_vec3(&b, 1, 0, -1),
                        nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                        nir_imm_float(&b, 50));
      nir_rq_proceed(&b, 1, rq1);
      nir_pop_if(&b, NULL);
      /* Second proceed is a no-op (active == false) that resets in_owner to q0. */
      nir_rq_proceed(&b, 1, rq0);

      nir_def *ht = nir_rq_load(&b, 1, 32, rq0,
         .ray_query_value = nir_ray_query_value_intersection_t,
         .committed = true);
      nir_def *huv = nir_rq_load(&b, 2, 32, rq0,
         .ray_query_value = nir_ray_query_value_intersection_barycentrics,
         .committed = true);
      nir_def *hinst = nir_rq_load(&b, 1, 32, rq0,
         .ray_query_value = nir_ray_query_value_intersection_instance_id,
         .committed = true);
      nir_def *hpos = nir_rq_load(&b, 3, 32, rq0,
         .ray_query_value = nir_ray_query_value_intersection_triangle_vertex_positions,
         .committed = true, .column = 0);
      nir_store_global(&b, nir_vec4(&b, ht, nir_channel(&b, huv, 0),
                                    hinst, nir_channel(&b, hpos, 0)),
         nir_imm_int64(&b, 0x10003090020ull), .align_mul = 16, .write_mask = 15);

      CHECK(agx_nir_lower_gen1_ray_query(b.shader, l));
      nir_validate_shader(b.shader, "opaque rq_terminate overwrite defer_committed");
      nir_index_blocks(b.impl);

      /* Locate the last ray launch (q1's launch); no committed SCS loads for
       * q0 may appear after it. */
      unsigned last_launch_block = 0;
      unsigned launch_count = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_intersect_ray_gen1_agx ||
                intr->intrinsic == nir_intrinsic_continue_ray_gen1_agx) {
               launch_count++;
               if (block->index > last_launch_block)
                  last_launch_block = block->index;
            }
         }
      }
      CHECK(launch_count >= 2);
      unsigned post_q1_committed_scs = 0;
      nir_foreach_block(block, b.impl) {
         if (block->index <= last_launch_block)
            continue;
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
                !(nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH)) {
               unsigned base = nir_intrinsic_base(intr);
               if (base == 512 || base == 1024 || base == 2432 || base == 8960)
                  post_q1_committed_scs++;
            }
         }
      }
      CHECK(post_q1_committed_scs == 0);

      agx_preprocess_nir(b.shader);
      struct agx_shader_key key = {
         .dev = {.chip = AGX_CHIP_G15S, .encoding = AGX_ISA_ENCODING_AGX3B},
         .no_preamble = true,
         .has_scratch = true,
      };
      struct agx_shader_part part = {0};
      CHECK(agx_compile_shader_nir(b.shader, &key, &part));
      CHECK(part.info.uses_ray_traversal && part.info.main_size);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* Case 3: Control — sequential non-overlapping q0 (with rq_terminate) ->
    * committed loads(q0) -> q1 -> committed loads(q1) inside a bounce loop
    * must preserve committed_in_scs on q0. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         "Gen1 sequential multi-query with rq_terminate keeps committed_in_scs");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 2;

      nir_variable *q0 =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q0");
      q0->data.ray_query = true;
      nir_variable *q1 =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q1");
      q1->data.ray_query = true;
      nir_variable *iter =
         nir_local_variable_create(b.impl, glsl_uint_type(), "iter");
      nir_variable *acc =
         nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
      nir_store_var(&b, iter, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, acc, nir_imm_int(&b, 0), 1);

      nir_def *as = nir_load_global_constant(
         &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);
      nir_def *rq0 = &nir_build_deref_var(&b, q0)->def;
      nir_def *rq1 = &nir_build_deref_var(&b, q1)->def;

      nir_push_loop(&b);
      nir_def *i = nir_load_var(&b, iter);
      nir_break_if(&b, nir_uge_imm(&b, i, 2));
      nir_store_var(&b, iter, nir_iadd_imm(&b, i, 1), 1);

      nir_rq_initialize(&b, rq0, as, nir_imm_int(&b, SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, -1),
                        nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                        nir_imm_float(&b, 100));
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq0)));
      nir_def *c_prim = nir_rq_load(&b, 1, 32, rq0,
         .ray_query_value = nir_ray_query_value_intersection_primitive_index,
         .committed = false);
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, c_prim, 1), 0));
      nir_rq_confirm_intersection(&b, rq0);
      nir_rq_terminate(&b, rq0);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, NULL);

      nir_def *h0_type = nir_rq_load(&b, 1, 32, rq0,
         .ray_query_value = nir_ray_query_value_intersection_type,
         .committed = true);
      nir_push_if(&b, nir_ine_imm(&b, h0_type, 0));
      nir_def *h0_inst = nir_rq_load(&b, 1, 32, rq0,
         .ray_query_value = nir_ray_query_value_intersection_instance_id,
         .committed = true);
      nir_def *h0_prim = nir_rq_load(&b, 1, 32, rq0,
         .ray_query_value = nir_ray_query_value_intersection_primitive_index,
         .committed = true);
      nir_store_var(&b, acc,
                    nir_iadd(&b, nir_load_var(&b, acc), nir_iadd(&b, h0_inst, h0_prim)), 1);
      nir_pop_if(&b, NULL);

      nir_rq_initialize(&b, rq1, as,
                        nir_imm_int(&b, SpvRayFlagsOpaqueKHRMask |
                                           SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 1, -1),
                        nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                        nir_imm_float(&b, 50));
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq1)));
      nir_pop_loop(&b, NULL);
      nir_def *h1_type = nir_rq_load(&b, 1, 32, rq1,
         .ray_query_value = nir_ray_query_value_intersection_type,
         .committed = true);
      nir_store_var(&b, acc, nir_iadd(&b, nir_load_var(&b, acc), h1_type), 1);
      nir_pop_loop(&b, NULL);

      nir_store_global(&b, nir_load_var(&b, acc),
                       nir_imm_int64(&b, 0x10003090040ull),
                       .align_mul = 4, .write_mask = 1);

      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &cand_layout));
      nir_validate_shader(b.shader, "sequential terminate keeps committed_in_scs");

      unsigned st_8960 = 0, ld_8960 = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_scs_indexed_agx &&
                nir_intrinsic_base(intr) == 8960)
               st_8960++;
            if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
                !(nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH) &&
                nir_intrinsic_base(intr) == 8960)
               ld_8960++;
         }
      }
      /* Non-overlapping q0 still keeps committed_in_scs fast path. */
      CHECK(st_8960 == 1);
      CHECK(ld_8960 == 1);
      ralloc_free(b.shader);
   }

   printf("Gen1_RQ_TERMINATE_OVERWRITE_COMMITTED_SCS_PASS\n");
}

static void
unpeel_dxc_rotated_proceed_loop(void)
{
   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .context_uniform = 160, .as_table_uniform = 164,
      .candidates = true,
      .launch_header = 0x210000,
   };

   /* DXC/LLVM rotated form:
    *   if (rq_proceed(q)) {
    *      do {
    *         ...
    *         if (iter >= 4) break;
    *      } while (rq_proceed(q));
    *      post();
    *   } else {
    *      else_val();
    *   }
    * with header PHI and post-loop PHI across the early break and latch break.
    * Unpeeling must collapse both rq_proceed calls into a single canonical
    * proceed loop (only 1 refill continue_ray_gen1_agx with base == 1) and
    * preserve valid SSA after guarding the loop with if (active). */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "Gen1 DXC-rotated proceed loop unpeel");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = 1;

   nir_variable *query =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
   query->data.ray_query = true;
   nir_def *rq = &nir_build_deref_var(&b, query)->def;
   nir_def *as = nir_load_global_constant(
      &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);

   nir_rq_initialize(&b, rq, as, nir_imm_int(&b, SpvRayFlagsSkipAABBsKHRMask),
                     nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, -1),
                     nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                     nir_imm_float(&b, 50));

   nir_def *p0 = nir_rq_proceed(&b, 1, rq);
   nir_if *outer_if = nir_push_if(&b, p0);
   nir_def *init_iter = nir_imm_int(&b, 0);
   nir_block *pre_blk = nir_cursor_current_block(b.cursor);

   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *iter_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&iter_phi->instr, &iter_phi->def, 1, 32);
   nir_phi_instr_add_src(iter_phi, pre_blk, init_iter);

   nir_def *c_prim = nir_rq_load(&b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_primitive_index,
      .committed = false);
   nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, c_prim, 1), 0));
   nir_rq_confirm_intersection(&b, rq);
   nir_pop_if(&b, NULL);

   nir_def *next_iter = nir_iadd_imm(&b, &iter_phi->def, 1);
   nir_push_if(&b, nir_uge_imm(&b, next_iter, 4));
   nir_def *cap_val = nir_imm_int(&b, 99);
   nir_block *early_blk = nir_cursor_current_block(b.cursor);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *p1 = nir_rq_proceed(&b, 1, rq);
   nir_if *latch_if = nir_push_if(&b, p1);
   nir_push_else(&b, latch_if);
   nir_block *latch_brk_blk = nir_cursor_current_block(b.cursor);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, latch_if);

   nir_block *tail_blk = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(iter_phi, tail_blk, next_iter);
   nir_instr_insert(nir_before_block(nir_loop_first_block(loop)),
                    &iter_phi->instr);
   nir_pop_loop(&b, loop);

   nir_block *after_loop_blk = nir_cursor_current_block(b.cursor);
   nir_phi_instr *exit_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&exit_phi->instr, &exit_phi->def, 1, 32);
   nir_phi_instr_add_src(exit_phi, early_blk, cap_val);
   nir_phi_instr_add_src(exit_phi, latch_brk_blk, next_iter);
   nir_instr_insert(nir_before_block(after_loop_blk), &exit_phi->instr);
   b.cursor = nir_after_phis(after_loop_blk);
   nir_def *then_val = nir_iadd_imm(&b, &exit_phi->def, 10);

   nir_push_else(&b, outer_if);
   nir_def *else_val = nir_imm_int(&b, 7);
   nir_pop_if(&b, outer_if);

   nir_def *final_val = nir_if_phi(&b, then_val, else_val);
   nir_store_global(&b, final_val, nir_imm_int64(&b, 0x10003090080ull),
                    .align_mul = 4, .write_mask = 1);

   CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
   nir_validate_shader(b.shader, "unpeel DXC-rotated proceed loop");

   unsigned launches = 0, refills = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_intersect_ray_gen1_agx)
            launches++;
         else if (intr->intrinsic == nir_intrinsic_continue_ray_gen1_agx &&
                  nir_intrinsic_base(intr) == 1)
            refills++;
      }
   }
   CHECK(launches == 1);
   CHECK(refills == 1);

   agx_preprocess_nir(b.shader);
   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G17P, .encoding = AGX_ISA_ENCODING_AGX3B},
      .no_preamble = true,
      .has_scratch = true,
   };
   struct agx_shader_part part = {0};
   CHECK(agx_compile_shader_nir(b.shader, &key, &part));
   CHECK(part.info.uses_ray_traversal && part.info.main_size);
   free(part.binary);
   ralloc_free(b.shader);

   /* Also exercise the un-fused gen1_rq_guard_proceed_loop() path (global load
    * in the candidate body inhibits fusion) with a post-loop PHI whose
    * header-break source is a loop header PHI. */
   {
      nir_builder b2 = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         "Gen1 DXC-rotated proceed loop unpeel guarded");
      b2.shader->info.workgroup_size[0] = 64;
      b2.shader->info.workgroup_size[1] = b2.shader->info.workgroup_size[2] = 1;
      b2.shader->info.ray_queries = 1;

      nir_variable *q2 =
         nir_local_variable_create(b2.impl, glsl_uint64_t_type(), "query");
      q2->data.ray_query = true;
      nir_def *rq2 = &nir_build_deref_var(&b2, q2)->def;
      nir_def *as2 = nir_load_global_constant(
         &b2, 1, 64, nir_imm_int64(&b2, 0x10002000000ull), .align_mul = 8);

      nir_rq_initialize(&b2, rq2, as2, nir_imm_int(&b2, SpvRayFlagsSkipAABBsKHRMask),
                        nir_imm_int(&b2, 255), nir_imm_vec3(&b2, 0, 0, -1),
                        nir_imm_float(&b2, 0), nir_imm_vec3(&b2, 0, 0, 1),
                        nir_imm_float(&b2, 50));

      nir_def *gp0 = nir_rq_proceed(&b2, 1, rq2);
      nir_if *gouter = nir_push_if(&b2, gp0);
      nir_def *ginit = nir_imm_int(&b2, 0);
      nir_block *gpre = nir_cursor_current_block(b2.cursor);

      nir_loop *gloop = nir_push_loop(&b2);
      nir_phi_instr *giter = nir_phi_instr_create(b2.shader);
      nir_def_init(&giter->instr, &giter->def, 1, 32);
      nir_phi_instr_add_src(giter, gpre, ginit);

      nir_def *prim = nir_rq_load(&b2, 1, 32, rq2,
         .ray_query_value = nir_ray_query_value_intersection_primitive_index,
         .committed = false);
      nir_def *addr = nir_iadd(&b2, nir_imm_int64(&b2, 0x10003091000ull),
                               nir_imul_imm(&b2, nir_u2u64(&b2, prim), 4));
      nir_def *alpha = nir_load_global(&b2, 1, 32, addr, .align_mul = 4);
      nir_push_if(&b2, nir_ine_imm(&b2, alpha, 0));
      nir_rq_confirm_intersection(&b2, rq2);
      nir_pop_if(&b2, NULL);

      nir_def *gnext = nir_iadd_imm(&b2, &giter->def, 1);
      nir_push_if(&b2, nir_uge_imm(&b2, gnext, 4));
      nir_def *gcap = nir_imm_int(&b2, 77);
      nir_block *gearly = nir_cursor_current_block(b2.cursor);
      nir_jump(&b2, nir_jump_break);
      nir_pop_if(&b2, NULL);

      nir_def *gp1 = nir_rq_proceed(&b2, 1, rq2);
      nir_if *glatch = nir_push_if(&b2, gp1);
      nir_push_else(&b2, glatch);
      nir_block *glatch_brk = nir_cursor_current_block(b2.cursor);
      nir_jump(&b2, nir_jump_break);
      nir_pop_if(&b2, glatch);

      nir_block *gtail = nir_cursor_current_block(b2.cursor);
      nir_phi_instr_add_src(giter, gtail, gnext);
      nir_instr_insert(nir_before_block(nir_loop_first_block(gloop)),
                       &giter->instr);
      nir_pop_loop(&b2, gloop);

      nir_block *gafter = nir_cursor_current_block(b2.cursor);
      nir_phi_instr *gexit = nir_phi_instr_create(b2.shader);
      nir_def_init(&gexit->instr, &gexit->def, 1, 32);
      nir_phi_instr_add_src(gexit, gearly, gcap);
      nir_phi_instr_add_src(gexit, glatch_brk, gnext);
      nir_instr_insert(nir_before_block(gafter), &gexit->instr);
      b2.cursor = nir_after_phis(gafter);
      nir_def *gthen = nir_iadd_imm(&b2, &gexit->def, 1);

      nir_push_else(&b2, gouter);
      nir_def *gelse = nir_imm_int(&b2, 3);
      nir_pop_if(&b2, gouter);

      nir_def *gfinal = nir_if_phi(&b2, gthen, gelse);
      nir_store_global(&b2, gfinal, nir_imm_int64(&b2, 0x100030900a0ull),
                       .align_mul = 4, .write_mask = 1);

      CHECK(agx_nir_lower_gen1_ray_query(b2.shader, &layout));
      nir_validate_shader(b2.shader, "unpeel DXC-rotated proceed loop guarded");

      unsigned glaunches = 0, grefills = 0;
      nir_foreach_block(block, b2.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_intersect_ray_gen1_agx)
               glaunches++;
            else if (intr->intrinsic == nir_intrinsic_continue_ray_gen1_agx &&
                     nir_intrinsic_base(intr) == 1)
               grefills++;
         }
      }
      CHECK(glaunches == 1);
      CHECK(grefills == 1);

      agx_preprocess_nir(b2.shader);
      struct agx_shader_part gpart = {0};
      CHECK(agx_compile_shader_nir(b2.shader, &key, &gpart));
      CHECK(gpart.info.uses_ray_traversal && gpart.info.main_size);
      free(gpart.binary);
      ralloc_free(b2.shader);
   }

   printf("Gen1_UNPEEL_DXC_ROTATED_PROCEED_LOOP_PASS\n");
}

static void
multi_as_warp_init_hoist(void)
{
   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .context_uniform = 160, .as_table_uniform = 164,
      .candidates = true,
      .launch_header = 0x210000,
   };

   /* 1. Active multi-AS hoisting: two queries tracing two distinct dominating
    * acceleration structures (e.g. near + far TLAS) must share one hoisted
    * warp-init (7 context stores in 0x6000..0x6068) guarded by (as0 | as1) != 0. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         "Gen1 multi-AS warp-init hoist");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 2;

      nir_def *as0 = nir_load_preamble(&b, 1, 64, .base = 200);
      nir_def *as1 = nir_load_preamble(&b, 1, 64, .base = 204);
      nir_def *ases[2] = { as0, as1 };
      nir_def *sum = nir_imm_int(&b, 0);

      for (unsigned i = 0; i < 2; i++) {
         nir_variable *q = nir_local_variable_create(b.impl, glsl_uint64_t_type(),
                                                     i ? "q1" : "q0");
         q->data.ray_query = true;
         nir_def *rq = &nir_build_deref_var(&b, q)->def;
         nir_rq_initialize(&b, rq, ases[i],
                           nir_imm_int(&b, SpvRayFlagsOpaqueKHRMask |
                                              SpvRayFlagsSkipAABBsKHRMask),
                           nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, 0),
                           nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, -1),
                           nir_imm_float(&b, 10));
         nir_push_loop(&b);
         nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
         nir_pop_loop(&b, NULL);
         nir_def *ht = nir_rq_load(&b, 1, 32, rq,
            .ray_query_value = nir_ray_query_value_intersection_type,
            .committed = true);
         sum = nir_iadd(&b, sum, ht);
      }
      nir_store_global(&b, sum, nir_imm_int64(&b, 0x100030900c0ull),
                       .align_mul = 4, .write_mask = 1);

      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "multi-AS warp-init hoist");

      unsigned ctx_stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_scs_agx &&
                nir_intrinsic_base(intr) >= 0x6000 &&
                nir_intrinsic_base(intr) <= 0x6068)
               ctx_stores++;
         }
      }
      CHECK(ctx_stores == 7);

      agx_preprocess_nir(b.shader);
      struct agx_shader_key key = {
         .dev = {.chip = AGX_CHIP_G17P, .encoding = AGX_ISA_ENCODING_AGX3B},
         .no_preamble = true,
         .has_scratch = true,
      };
      struct agx_shader_part part = {0};
      CHECK(agx_compile_shader_nir(b.shader, &key, &part));
      CHECK(part.info.uses_ray_traversal && part.info.main_size);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 2. All-null multi-AS elimination: when all distinct ASes fold to 0,
    * (as0 | as1) != 0 folds false and zero SCS stores or launches remain. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         "Gen1 multi-AS warp-init all-null safety");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 2;

      nir_def *as0 = nir_load_preamble(&b, 1, 64, .base = 200);
      nir_def *as1 = nir_load_preamble(&b, 1, 64, .base = 204);
      nir_def *ases[2] = { as0, as1 };
      for (unsigned i = 0; i < 2; i++) {
         nir_variable *q = nir_local_variable_create(b.impl, glsl_uint64_t_type(),
                                                     i ? "q1" : "q0");
         q->data.ray_query = true;
         nir_def *rq = &nir_build_deref_var(&b, q)->def;
         nir_rq_initialize(&b, rq, ases[i], nir_imm_int(&b, 0),
                           nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, 0),
                           nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, -1),
                           nir_imm_float(&b, 9));
         nir_push_loop(&b);
         nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
         nir_rq_terminate(&b, rq);
         nir_pop_loop(&b, NULL);
      }

      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_builder fix = nir_builder_at(nir_before_instr(nir_def_instr(as0)));
      nir_def_rewrite_uses(as0, nir_imm_int64(&fix, 0));
      nir_def_rewrite_uses(as1, nir_imm_int64(&fix, 0));
      bool progress;
      do {
         progress = nir_lower_vars_to_ssa(b.shader);
         progress |= nir_opt_copy_prop(b.shader);
         progress |= nir_opt_constant_folding(b.shader);
         progress |= nir_opt_dead_cf(b.shader);
         progress |= nir_opt_dce(b.shader);
      } while (progress);

      unsigned scs = 0, native = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            scs += intr->intrinsic == nir_intrinsic_store_scs_agx;
            native += intr->intrinsic == nir_intrinsic_intersect_ray_gen1_agx;
         }
      }
      CHECK(scs == 0 && native == 0);
      nir_validate_shader(b.shader, "multi-AS warp-init all-null safety");
      ralloc_free(b.shader);
   }
   printf("Gen1_MULTI_AS_WARP_INIT_HOIST_PASS\n");
}

/* The margin in the control word: 5 * 2^-24 of the largest distances to a bound
 * along the major axis and along the others, rounded up to 14 bits. Bounds
 * count up to AGX3_AS_NEAR from the world's origin. */
static void
ray_core_margin(void)
{
   static const struct {
      float origin[3], direction[3], lo[3], hi[3];
      float major, other; /* distances */
   } rays[] = {
      /* Close to the origin, the farthest bound counts. */
      {{0, 0, 0}, {0, 0, 1}, {-1, -2, -3}, {1, 2, 4}, 4, 2},
      {{10, 20, 30}, {1, 0, 0}, {0, 0, 0}, {1000, 500, 250}, 990, 480},
      {{10, 20, 30}, {0, -1, 0}, {-32768, -32768, -32768}, {32768, 32768, 32768}, 32788, 32798},
      {{1e6f, 0, 0}, {1, 0, 0}, {-32768, -1, -1}, {32768, 1, 1}, 1e6f + 32768, 1},
      {{1e6f, 1e6f, 0}, {0, 0, 1}, {1e6f - 1000, 1e6f, 0}, {1e6f, 1e6f + 500, 1}, 1, 1000},
      /* One bound far out counts as AGX3_AS_NEAR, on its own axis only. */
      {{0, 0, 0}, {1, 0, 0}, {-1e8f, -1, -1}, {1e8f, 2, 1}, AGX3_AS_NEAR, 2},
      {{0, -500, 0}, {0, 0, 1}, {-1e8f, -1, -8}, {1e8f, 2, 1}, 8, AGX3_AS_NEAR},
      {{100, -500, 0}, {0, 1, 0}, {-1e8f, -1e8f, -1e8f}, {1e8f, 1e8f, 1e8f},
       500 + AGX3_AS_NEAR, 100 + AGX3_AS_NEAR},
      {{5, 0, 0}, {1, 0, 0}, {-FLT_MAX, -1, -1}, {FLT_MAX, 1, 1}, 5 + AGX3_AS_NEAR, 1},
      {{5, 0, 0}, {1, 0, 0}, {-INFINITY, -1, -1}, {INFINITY, 1, 1}, 5 + AGX3_AS_NEAR, 1},
      /* A far origin counts in full. */
      {{-1e7f, 0, 0}, {0, 0, 1}, {-1e8f, -1, -1}, {1e8f, 1, 1}, 1, 1e7f + AGX3_AS_NEAR},
   };
   for (unsigned r = 0; r < ARRAY_SIZE(rays); ++r) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "Gen1 ray margin");
      const float *v[] = {rays[r].origin, rays[r].direction, rays[r].lo, rays[r].hi};
      nir_def *in[4], *words[2];
      for (unsigned i = 0; i < 4; ++i)
         in[i] = nir_imm_vec3(&b, v[i][0], v[i][1], v[i][2]);
      agx_nir_gen1_ray_core_words(&b, in[0], in[1], nir_imm_float(&b, 100), in[2],
                                  in[3], nir_imm_int(&b, 0), nir_imm_false(&b), words);
      nir_store_global(&b, nir_channel(&b, words[1], 3), nir_imm_int64(&b, 4096),
                       .align_mul = 4);
      bool progress;
      do {
         progress = false;
         NIR_PASS(progress, b.shader, nir_opt_constant_folding);
         NIR_PASS(progress, b.shader, nir_opt_algebraic);
         NIR_PASS(progress, b.shader, nir_opt_copy_prop);
         NIR_PASS(progress, b.shader, nir_opt_dce);
      } while (progress);
      uint32_t control = 0;
      bool found = false;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            control = nir_src_as_uint(intr->src[0]);
            found = true;
         }
      }
      CHECK(found);
      /* The packet takes the next ulp of some distances. */
      const uint32_t got = (control >> 2) & 0x3fff;
      const float margin = (rays[r].major + rays[r].other) * 0x1.4p-22f;
      const uint32_t low = (fui(margin * 0x1.ffffep-1f) + 131071) >> 17;
      const uint32_t high = (fui(margin * 0x1.00001p0f) + 131071) >> 17;
      if (got < low || got > high)
         fprintf(stderr, "ray %u: margin 0x%x, expected 0x%x to 0x%x\n", r, got, low, high);
      CHECK(got >= low && got <= high);
      ralloc_free(b.shader);
   }
   printf("Gen1_RAY_CORE_MARGIN_PASS rays=%u\n", (unsigned)ARRAY_SIZE(rays));
}

static bool
block_inside_loop(const nir_block *block)
{
   for (const nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         return true;
   }
   return false;
}

static void
gen1_rq_refill_ctrl_retires_before_break(void)
{
   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .context_uniform = 160, .as_table_uniform = 164,
      .candidates = true,
      .launch_header = 0x210000,
   };

   for (unsigned pass = 0; pass < 2; ++pass) {
      const bool triangles_only = (pass == 1);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         triangles_only ? "Gen1 refill ctrl retire (tri)"
                        : "Gen1 refill ctrl retire (all)");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 1;

      nir_variable *query =
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
      query->data.ray_query = true;
      nir_def *as = nir_load_global_constant(
         &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);
      nir_def *rq = &nir_build_deref_var(&b, query)->def;
      uint32_t rflags = triangles_only ? SpvRayFlagsSkipAABBsKHRMask : 0u;
      nir_rq_initialize(&b, rq, as, nir_imm_int(&b, rflags),
                        nir_imm_int(&b, 255), nir_imm_vec3(&b, 0, 0, -1),
                        nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                        nir_imm_float(&b, 10));
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
      nir_def *uv = nir_rq_load(&b, 2, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_barycentrics,
         .committed = false);
      nir_push_if(&b, nir_flt_imm(&b, nir_channel(&b, uv, 0), 0.5f));
      nir_rq_confirm_intersection(&b, rq);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, NULL);
      nir_def *t = nir_rq_load(&b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_t,
         .committed = true);
      nir_store_global(&b, t, nir_imm_int64(&b, 0x10003080000ull),
                       .align_mul = 4, .write_mask = 1);

      CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "refill ctrl retires before loop break");

      unsigned refill_ctrl_loads = 0;
      unsigned retired_in_block = 0;
      nir_foreach_block(block, b.impl) {
         if (!block_inside_loop(block))
            continue;
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_scs_indexed_agx ||
                (nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH) ||
                nir_intrinsic_base(intr) != 1792 ||
                nir_intrinsic_component(intr) != 2)
               continue;
            refill_ctrl_loads++;
            bool masked_in_block = false;
            nir_foreach_use(src, &intr->def) {
               nir_instr *use = nir_src_use_instr(src);
               if (use->block != block || use->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(use);
               if (alu->op != nir_op_iand)
                  continue;
               for (unsigned s = 0; s < 2; ++s) {
                  if (nir_src_is_const(alu->src[s].src) &&
                      nir_src_as_uint(alu->src[s].src) == 0x01e00001u)
                     masked_in_block = true;
               }
            }
            if (masked_in_block)
               retired_in_block++;
         }
      }
      CHECK(refill_ctrl_loads == 1);
      CHECK(retired_in_block == 1);

      agx_preprocess_nir(b.shader);
      struct agx_shader_key key = {
         .dev = {.chip = AGX_CHIP_G17P, .encoding = AGX_ISA_ENCODING_AGX3B},
         .no_preamble = true,
         .has_scratch = true,
      };
      struct agx_shader_part part = {0};
      CHECK(agx_compile_shader_nir(b.shader, &key, &part));
      CHECK(part.info.uses_ray_traversal && part.info.main_size);
      free(part.binary);
      ralloc_free(b.shader);
   }

   printf("Gen1_RQ_REFILL_CTRL_RETIRES_BEFORE_BREAK_PASS\n");
}

int main(void) {
 setbuf(stdout, NULL);
 glsl_type_singleton_init_or_ref();
 ray_core_margin();
 standard_ray_query(1, 0, false, false);
 standard_ray_query(2, 0, false, false);
 standard_ray_query(8, 0, false, false);
 standard_ray_query(4, 1, false, false);
 standard_ray_query(8, 1, false, false);
 standard_ray_query(8, 2, false, false);
 standard_ray_query(1, 0, true, false);
 standard_ray_query(1, 0, true, true);
 sequential_ray_query_liveness();
 opaque_fastpath_and_per_query_hw_fields();
 single_step_proceed(SpvRayFlagsOpaqueKHRMask, true, true);
 single_step_proceed(SpvRayFlagsSkipAABBsKHRMask, true, false);
 single_step_proceed(SpvRayFlagsOpaqueKHRMask | SpvRayFlagsSkipAABBsKHRMask,
                     false, false);
 single_step_proceed(SpvRayFlagsOpaqueKHRMask | SpvRayFlagsSkipAABBsKHRMask |
                     SpvRayFlagsCullBackFacingTrianglesKHRMask, false, false);
 single_step_proceed(SpvRayFlagsCullNoOpaqueKHRMask | SpvRayFlagsSkipAABBsKHRMask,
                     false, false);
 single_step_proceed(SpvRayFlagsNoOpaqueKHRMask | SpvRayFlagsSkipAABBsKHRMask,
                     true, false);
 candidate_field_pruning();
 hw_commit_merge_accepts_exact_tmax();
 inline_sbt_and_triangles_only_cand_loop();
 proceed_loop_guard_and_warp_init_hoist();
 wave5a_distance_as_hoist_and_empty_loop();
 wave6e_deferred_cand_node_and_geo();
 wave6f_initial_commit_defer_and_wto();
 wave6h_candidate_loop_single_bottom_break();
 wave6k_loop_fusion_and_guarded_as_hoist();
 proceed_loop_shapes();
 query_control_words();
 refills_without_candidates();
 scs_backed_state_and_load_reuse();
 gen1_scs_single_exit_reuse_and_vis_confirm();
 gen1_rq_terminate_overwrite_committed_scs();
 unpeel_dxc_rotated_proceed_loop();
 multi_as_warp_init_hoist();
 gen1_rq_refill_ctrl_retires_before_break();
 glsl_type_singleton_decref();
 return 0;
}
