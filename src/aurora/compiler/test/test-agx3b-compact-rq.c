/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify AGX3B per-shader compact 88 B/thread Profile 1 SCS eligibility,
 * lowering invariants, candidate-ABI fallback, and compact intersector
 * body generation.
 */

#include "agx3_rt_gen1_aabb.h"
#include "agx3_rt_gen1_clique.h"
#include "agx3_rt_gen1_instance_push.h"
#include "agx3_rt_gen1_runtime_tables.h"
#include "agx3_rt_gen1_triangle.h"
#include "agx_compile.h"
#include "agx_nir.h"
#include "agx_nir_gen1_ray_query.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "agx_test_check.h"

#include <stdio.h>
#include <string.h>

enum rq_test_kind {
   RQ_EMPTY_LOOP,
   RQ_ALPHA_TEST_CONFIRM,
   RQ_PROCEDURAL_GENERATE,
   RQ_CANDIDATE_LOAD_ONLY,
   RQ_SINGLE_STEP_PROCEED,
   RQ_MIXED_TWO_QUERIES,
   RQ_REINITIALIZED,
   /* `if (proceed) { do { ... } while (proceed); }`, as dxil-spirv emits it. */
   RQ_ROTATED_EMPTY,
   RQ_ROTATED_EMPTY_COMPARE,
   RQ_ROTATED_ELSE_STORE,
   RQ_ROTATED_LIVE_PHI,
   RQ_ROTATED_LATCH_OTHER_QUERY,
   RQ_ROTATED_ALPHA_TEST,
};

static void
build_rotated_loop(nir_builder *b, enum rq_test_kind kind, nir_def *rq,
                   nir_def *other)
{
   nir_def *entered = nir_imm_int(b, 1), *skipped = nir_imm_int(b, 0);
   nir_def *first = nir_rq_proceed(b, 1, rq);
   if (kind == RQ_ROTATED_EMPTY_COMPARE)
      first = nir_ine(b, first, nir_imm_false(b));
   nir_push_if(b, first);
   nir_push_loop(b);
   if (kind == RQ_ROTATED_ALPHA_TEST) {
      nir_def *type = nir_rq_load(b, 1, 32, rq, .committed = false,
         .ray_query_value = nir_ray_query_value_intersection_type);
      nir_push_if(b, nir_ieq_imm(b, type, 0));
      nir_rq_confirm_intersection(b, rq);
      nir_pop_if(b, NULL);
   }
   nir_def *next =
      nir_rq_proceed(b, 1, kind == RQ_ROTATED_LATCH_OTHER_QUERY ? other : rq);
   nir_break_if(b, kind == RQ_ROTATED_EMPTY_COMPARE
                      ? nir_ieq(b, nir_imm_false(b), next) : nir_inot(b, next));
   nir_pop_loop(b, NULL);
   if (kind == RQ_ROTATED_ELSE_STORE) {
      nir_push_else(b, NULL);
      nir_store_global(b, skipped, nir_imm_int64(b, 0x200000200ull),
                       .align_mul = 4, .write_mask = 1);
   }
   nir_pop_if(b, NULL);
   if (kind == RQ_ROTATED_LIVE_PHI) {
      nir_def *phi = nir_if_phi(b, entered, skipped);
      nir_store_global(b, phi, nir_imm_int64(b, 0x200000200ull),
                       .align_mul = 4, .write_mask = 1);
   }
}

static nir_shader *
build_rq_shader(enum rq_test_kind kind, uint32_t const_flags, bool dynamic_flags,
                bool load_instance_and_uv, bool load_positions)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b_compact_rq_test");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = 1;

   nir_variable *q = nir_local_variable_create(b.impl, glsl_uint_type(), "rq");
   q->data.ray_query = true;
   nir_deref_instr *qd = nir_build_deref_var(&b, q);

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *as = nir_imm_int64(&b, 0x100000000ull);
   nir_def *flags = nir_imm_int(&b, const_flags);
   if (dynamic_flags)
      flags = nir_ior(&b, nir_iand_imm(&b, gid, 0xffu), flags);
   nir_def *mask = nir_imm_int(&b, 0xff);
   nir_def *origin = nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f);
   nir_def *dir = nir_imm_vec3(&b, 0.0f, 0.0f, 1.0f);
   nir_def *tmin = nir_imm_float(&b, 0.001f);
   nir_def *tmax = nir_imm_float(&b, 100.0f);

   nir_rq_initialize(&b, &qd->def, as, flags, mask, origin, tmin, dir, tmax);

   if (kind == RQ_REINITIALIZED) {
      /* One possible initializer allows procedural hits. */
      nir_push_if(&b, nir_ieq_imm(&b, gid, 0));
      nir_rq_initialize(&b, &qd->def, as, nir_imm_int(&b, 1), mask,
                        origin, tmin, dir, tmax);
      nir_pop_if(&b, NULL);
   }

   if (kind == RQ_SINGLE_STEP_PROCEED || kind == RQ_REINITIALIZED) {
      (void)nir_rq_proceed(&b, 1, &qd->def);
   } else if (kind >= RQ_ROTATED_EMPTY) {
      nir_def *other = NULL;
      if (kind == RQ_ROTATED_LATCH_OTHER_QUERY) {
         nir_variable *q2 =
            nir_local_variable_create(b.impl, glsl_uint_type(), "rq2");
         q2->data.ray_query = true;
         other = &nir_build_deref_var(&b, q2)->def;
         nir_rq_initialize(&b, other, as, flags, mask, origin, tmin, dir, tmax);
      }
      build_rotated_loop(&b, kind, &qd->def, other);
   } else {
      nir_push_loop(&b);
      nir_def *more = nir_rq_proceed(&b, 1, &qd->def);
      nir_push_if(&b, nir_inot(&b, more));
      nir_jump(&b, nir_jump_break);
      nir_push_else(&b, NULL);
      if (kind == RQ_ALPHA_TEST_CONFIRM) {
         nir_def *cand_type = nir_rq_load(&b, 1, 32, &qd->def,
            .committed = false,
            .ray_query_value = nir_ray_query_value_intersection_type);
         nir_push_if(&b, nir_ieq_imm(&b, cand_type, 0));
         nir_rq_confirm_intersection(&b, &qd->def);
         nir_pop_if(&b, NULL);
      } else if (kind == RQ_PROCEDURAL_GENERATE) {
         nir_rq_generate_intersection(&b, &qd->def, nir_imm_float(&b, 2.5f));
      } else if (kind == RQ_CANDIDATE_LOAD_ONLY) {
         nir_def *ct = nir_rq_load(&b, 1, 32, &qd->def,
            .committed = false,
            .ray_query_value = nir_ray_query_value_intersection_t);
         nir_store_global(&b, ct, nir_imm_int64(&b, 0x200000000ull),
                          .align_mul = 4, .write_mask = 1);
      }
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, NULL);
   }

   if (kind == RQ_MIXED_TWO_QUERIES) {
      nir_variable *q2 = nir_local_variable_create(b.impl, glsl_uint_type(), "rq2");
      q2->data.ray_query = true;
      nir_deref_instr *q2d = nir_build_deref_var(&b, q2);
      nir_rq_initialize(&b, &q2d->def, as, nir_imm_int(&b, 0), mask,
                        origin, tmin, dir, tmax);
      nir_push_loop(&b);
      nir_def *m2 = nir_rq_proceed(&b, 1, &q2d->def);
      nir_push_if(&b, nir_inot(&b, m2));
      nir_jump(&b, nir_jump_break);
      nir_push_else(&b, NULL);
      nir_rq_confirm_intersection(&b, &q2d->def);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, NULL);
   }

   nir_def *hit_t = nir_rq_load(&b, 1, 32, &qd->def,
      .committed = true,
      .ray_query_value = nir_ray_query_value_intersection_t);
   nir_def *out = hit_t;
   if (load_instance_and_uv) {
      nir_def *uv = nir_rq_load(&b, 2, 32, &qd->def,
         .committed = true,
         .ray_query_value = nir_ray_query_value_intersection_barycentrics);
      nir_def *inst_id = nir_rq_load(&b, 1, 32, &qd->def,
         .committed = true,
         .ray_query_value = nir_ray_query_value_intersection_instance_id);
      nir_def *cust = nir_rq_load(&b, 1, 32, &qd->def,
         .committed = true,
         .ray_query_value = nir_ray_query_value_intersection_instance_custom_index);
      nir_def *o2w = nir_rq_load(&b, 3, 32, &qd->def,
         .committed = true, .column = 0,
         .ray_query_value = nir_ray_query_value_intersection_object_to_world);
      out = nir_iadd(&b, out, nir_channel(&b, uv, 0));
      out = nir_iadd(&b, out, inst_id);
      out = nir_iadd(&b, out, cust);
      out = nir_iadd(&b, out, nir_channel(&b, o2w, 0));
   }
   if (load_positions) {
      nir_def *pos = nir_rq_load(&b, 3, 32, &qd->def,
         .committed = true, .column = 0,
         .ray_query_value = nir_ray_query_value_intersection_triangle_vertex_positions);
      out = nir_iadd(&b, out, nir_channel(&b, pos, 0));
   }
   nir_store_global(&b, out, nir_imm_int64(&b, 0x200000100ull),
                    .align_mul = 4, .write_mask = 1);
   nir_validate_shader(b.shader, "build_rq_shader");
   return b.shader;
}

static void
check_compact_shader(nir_shader *nir, uint32_t flags, uint32_t expected_control,
                     bool load_instance_and_uv, bool load_positions)
{
   CHECK(agx3b_nir_ray_query_can_use_compact_scs(nir, load_positions));
   if (load_positions)
      CHECK(!agx3b_nir_ray_query_can_use_compact_scs(nir, false));

   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 124,
      .bvh_uniform = 96,
      .status_uniform = 130,
      .candidates = false,
      .launch_header = 0x110000,
      .context_uniform = 160,
      .as_table_uniform = 164,
      .position_fetch = load_positions,
   };
   CHECK(agx_nir_lower_gen1_ray_query(nir, &layout));
   nir_validate_shader(nir, "compact_lowered");

   unsigned intersects = 0;
   unsigned refill_continues = 0;
   unsigned sweep_touches = 0;
   bool saw_mask_1792 = false;
   bool saw_inst_2432 = false;
   bool saw_leaf_1024 = false;
   bool saw_control = false;
   bool saw_candidate_offset = false;
   const bool expect_level1_dist =
      (flags & 0x4u) && !(flags & 0x2u) && ((flags & 0xc0u) != 0xc0u);

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_intersect_ray_gen1_agx) {
               CHECK(nir_intrinsic_base(intr) == 126);
               intersects++;
            } else if (intr->intrinsic == nir_intrinsic_continue_ray_gen1_agx) {
               if (nir_intrinsic_base(intr) == 1)
                  refill_continues++;
            } else if (intr->intrinsic == nir_intrinsic_store_scs_indexed_agx) {
               const unsigned base = nir_intrinsic_base(intr);
               if (base == 1792)
                  saw_mask_1792 = true;
               if (base == 8320 || base == 8960 || base == 9152)
                  saw_candidate_offset = true;
               if (base == 0 && nir_src_is_const(intr->src[0])) {
                  if ((uint32_t)nir_src_comp_as_uint(intr->src[0], 0) ==
                      expected_control)
                     saw_control = true;
               } else if (base == 0 &&
                          nir_def_instr(intr->src[0].ssa)->type == nir_instr_type_alu) {
                  nir_alu_instr *vec = nir_instr_as_alu(nir_def_instr(intr->src[0].ssa));
                  if (vec->op == nir_op_vec2 && nir_src_is_const(vec->src[0].src) &&
                      (uint32_t)nir_src_as_uint(vec->src[0].src) == expected_control)
                     saw_control = true;
               }
            } else if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx) {
               const unsigned base = nir_intrinsic_base(intr);
               if (nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH) {
                  sweep_touches++;
                  continue;
               }
               if (base == 2432)
                  saw_inst_2432 = true;
               if (base == 1024) {
                  CHECK(intr->def.num_components == 2);
                  CHECK(nir_intrinsic_component(intr) == 3);
                  saw_leaf_1024 = true;
               }
               if (base == 8320 || base == 8960 || base == 9152)
                  saw_candidate_offset = true;
            }
         }
      }
   }

   CHECK(intersects == 1);
   CHECK(refill_continues == 0);
   CHECK(saw_mask_1792);
   CHECK(saw_control);
   CHECK(!saw_candidate_offset);
   CHECK(sweep_touches == 12);
   CHECK(saw_inst_2432 == load_instance_and_uv);
   CHECK(saw_leaf_1024 == load_positions);

   /* After SSA + constant folding, only flag16 queries (TerminateOnFirstHit
    * without NoOpaque or dual opacity cull) select the level-1 (+0x20000)
    * distance payload on hit. */
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_dce);
   } while (progress);

   bool saw_level1_dist = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_scs_uniform_agx &&
                nir_intrinsic_base(intr) == 24) {
               nir_instr *idx_instr = nir_def_instr(intr->src[1].ssa);
               if (idx_instr->type == nir_instr_type_alu &&
                   nir_instr_as_alu(idx_instr)->op == nir_op_iadd) {
                  nir_alu_instr *add = nir_instr_as_alu(idx_instr);
                  if ((nir_src_is_const(add->src[0].src) &&
                       nir_src_as_uint(add->src[0].src) == 0x20000u) ||
                      (nir_src_is_const(add->src[1].src) &&
                       nir_src_as_uint(add->src[1].src) == 0x20000u))
                     saw_level1_dist = true;
               } else if (idx_instr->type == nir_instr_type_alu &&
                          nir_instr_as_alu(idx_instr)->op == nir_op_bcsel) {
                  nir_alu_instr *sel = nir_instr_as_alu(idx_instr);
                  for (unsigned s = 1; s <= 2; s++) {
                     nir_instr *arm = nir_def_instr(sel->src[s].src.ssa);
                     if (arm->type == nir_instr_type_alu &&
                         nir_instr_as_alu(arm)->op == nir_op_iadd) {
                        nir_alu_instr *add = nir_instr_as_alu(arm);
                        if ((nir_src_is_const(add->src[0].src) &&
                             nir_src_as_uint(add->src[0].src) == 0x20000u) ||
                            (nir_src_is_const(add->src[1].src) &&
                             nir_src_as_uint(add->src[1].src) == 0x20000u))
                           saw_level1_dist = true;
                     }
                  }
               }
            }
         }
      }
   }
   CHECK(saw_level1_dist == expect_level1_dist);
   ralloc_free(nir);
}

static void
check_compact_lowering(enum rq_test_kind kind, uint32_t flags,
                       uint32_t expected_control,
                       bool load_instance_and_uv, bool load_positions)
{
   check_compact_shader(build_rq_shader(kind, flags, false,
                                        load_instance_and_uv, load_positions),
                        flags, expected_control, load_instance_and_uv,
                        load_positions);
}

/* Shaders that look at the type of a candidate. */
enum typed_body {
   TYPED_ALPHA_TEST,  /* confirms triangles */
   TYPED_ALPHA_COUNT, /* counts them, too */
   TYPED_BOX,         /* generates hits of AABBs */
   TYPED_BOTH,
   TYPED_NO_LOOP,     /* a single step that only stores the type */
};

enum typed_query {
   TYPED_PLAIN,
   TYPED_ARRAY,
   TYPED_COPIED,
   TYPED_UNINITIALIZED,
};

/* Some invocations initialize the query again with @other_flags. */
static nir_shader *
build_typed_shader(enum typed_body body, enum typed_query query,
                   uint32_t flags, uint32_t other_flags)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b_candidate_type_test");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = 1;

   nir_variable *q = nir_local_variable_create(b.impl,
      query == TYPED_ARRAY ? glsl_array_type(glsl_uint_type(), 2, 0)
                           : glsl_uint_type(), "rq");
   q->data.ray_query = true;
   nir_deref_instr *deref = nir_build_deref_var(&b, q);
   if (query == TYPED_ARRAY)
      deref = nir_build_deref_array_imm(&b, deref, 0);
   nir_def *rq = &deref->def;
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   for (unsigned i = 0; i < (other_flags == flags ? 1 : 2); ++i) {
      if (query == TYPED_UNINITIALIZED)
         break;
      if (i)
         nir_push_if(&b, nir_ieq_imm(&b, gid, 0));
      nir_rq_initialize(&b, rq, nir_imm_int64(&b, 0x100000000ull),
                        nir_imm_int(&b, i ? other_flags : flags),
                        nir_imm_int(&b, 0xff), nir_imm_vec3(&b, 0, 0, 0),
                        nir_imm_float(&b, 0.001f), nir_imm_vec3(&b, 0, 0, 1),
                        nir_imm_float(&b, 100.0f));
      if (i)
         nir_pop_if(&b, NULL);
   }
   if (query == TYPED_COPIED) {
      nir_variable *copy =
         nir_local_variable_create(b.impl, glsl_uint_type(), "copy");
      copy->data.ray_query = true;
      nir_copy_var(&b, copy, q);
   }

   nir_def *count = nir_imm_int(&b, 0);
   if (body == TYPED_NO_LOOP) {
      (void)nir_rq_proceed(&b, 1, rq);
      count = nir_rq_load(&b, 1, 32, rq, .committed = false,
         .ray_query_value = nir_ray_query_value_intersection_type);
   } else {
      nir_variable *hits =
         nir_local_variable_create(b.impl, glsl_uint_type(), "hits");
      nir_store_var(&b, hits, count, 1);
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
      nir_def *type = nir_rq_load(&b, 1, 32, rq, .committed = false,
         .ray_query_value = nir_ray_query_value_intersection_type);
      if (body != TYPED_BOX) {
         nir_push_if(&b, nir_ieq_imm(&b, type, 0));
         if (body == TYPED_ALPHA_COUNT) {
            nir_store_var(&b, hits,
                          nir_iadd_imm(&b, nir_load_var(&b, hits), 1), 1);
         }
         nir_rq_confirm_intersection(&b, rq);
         nir_pop_if(&b, NULL);
      }
      if (body == TYPED_BOX || body == TYPED_BOTH) {
         nir_push_if(&b, nir_ieq_imm(&b, type, 1));
         nir_rq_generate_intersection(&b, rq, nir_imm_float(&b, 2.5f));
         nir_pop_if(&b, NULL);
      }
      nir_pop_loop(&b, NULL);
      count = nir_iadd(&b, nir_load_var(&b, hits),
                       nir_rq_load(&b, 1, 32, rq, .committed = true,
                          .ray_query_value =
                             nir_ray_query_value_intersection_t));
   }
   nir_store_global(&b, count, nir_imm_int64(&b, 0x200000100ull),
                    .align_mul = 4, .write_mask = 1);
   if (query != TYPED_COPIED)
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   nir_validate_shader(b.shader, "build_typed_shader");
   return b.shader;
}

struct typed_ops {
   unsigned types, confirms, generates, any;
};

static struct typed_ops
count_typed_ops(nir_shader *nir)
{
   struct typed_ops ops = {0};
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            ops.types += intr->intrinsic == nir_intrinsic_rq_load &&
                         !nir_intrinsic_committed(intr);
            ops.confirms +=
               intr->intrinsic == nir_intrinsic_rq_confirm_intersection;
            ops.generates +=
               intr->intrinsic == nir_intrinsic_rq_generate_intersection;
            ops.any += nir_intrinsic_is_ray_query(intr->intrinsic);
         }
      }
   }
   return ops;
}

/* The ray flags rule out every candidate the shader handles. */
static void
check_type_promotes(enum typed_body body, uint32_t flags, uint32_t other_flags,
                    uint32_t expected_control)
{
   nir_shader *nir = build_typed_shader(body, TYPED_PLAIN, flags, other_flags);
   CHECK(!agx3b_nir_ray_query_can_use_compact_scs(nir, true));
   CHECK(agx_nir_opt_gen1_candidate_type(nir));
   nir_validate_shader(nir, "agx_nir_opt_gen1_candidate_type");
   const struct typed_ops ops = count_typed_ops(nir);
   CHECK(!ops.types && !ops.confirms && !ops.generates);
   CHECK(!agx_nir_opt_gen1_candidate_type(nir));
   if (other_flags == flags) {
      check_compact_shader(nir, flags, expected_control, false, false);
   } else {
      CHECK(agx3b_nir_ray_query_can_use_compact_scs(nir, true));
      ralloc_free(nir);
   }
}

/* The shader still handles a candidate, whether or not its type is known. */
static void
check_type_stays(enum typed_body body, enum typed_query query, uint32_t flags,
                 uint32_t other_flags, bool folds)
{
   nir_shader *nir = build_typed_shader(body, query, flags, other_flags);
   CHECK(agx_nir_opt_gen1_candidate_type(nir) == folds);
   nir_validate_shader(nir, "agx_nir_opt_gen1_candidate_type");
   const struct typed_ops ops = count_typed_ops(nir);
   CHECK((ops.types == 0) == folds);
   CHECK(ops.confirms || ops.generates);
   if (!folds) {
      CHECK(ops.confirms == (body != TYPED_BOX));
      CHECK(ops.generates == (body == TYPED_BOX || body == TYPED_BOTH));
   }
   CHECK(!agx3b_nir_ray_query_can_use_compact_scs(nir, true));
   ralloc_free(nir);
}

static void
check_candidate_types(void)
{
   /* Opaque, CullNoOpaque or SkipTriangles leave no triangle to test. */
   check_type_promotes(TYPED_ALPHA_TEST, 0x1u, 0x1u, 0x4922u);
   check_type_promotes(TYPED_ALPHA_TEST, 0x201u, 0x201u, 0x4922u);
   check_type_promotes(TYPED_ALPHA_TEST, 0x80u, 0x80u, 0x00040122u);
   check_type_promotes(TYPED_ALPHA_TEST, 0x100u, 0x100u, 0x40000122u);
   check_type_promotes(TYPED_ALPHA_COUNT, 0x1u, 0x1u, 0x4922u);
   /* SkipAABBs leaves no box to intersect. */
   check_type_promotes(TYPED_BOX, 0x200u, 0x200u, 0x0122u);
   /* Two initializers may rule out triangles each in its own way. */
   check_type_promotes(TYPED_ALPHA_TEST, 0x1u, 0x80u, 0);
   /* SkipAABBs + no non-opaque triangles folds rq_proceed to false and drops
    * both triangle and AABB candidate paths together. */
   check_type_promotes(TYPED_BOTH, 0x201u, 0x201u, 0x4922u);
   check_type_promotes(TYPED_BOTH, 0x280u, 0x280u, 0x00040122u);
   check_type_promotes(TYPED_BOTH, 0x201u, 0x280u, 0);

   check_type_stays(TYPED_ALPHA_TEST, TYPED_PLAIN, 0x0u, 0x0u, false);
   check_type_stays(TYPED_ALPHA_TEST, TYPED_PLAIN, 0x2u, 0x2u, false);
   check_type_stays(TYPED_ALPHA_TEST, TYPED_PLAIN, 0x3u, 0x3u, false);
   check_type_stays(TYPED_ALPHA_TEST, TYPED_PLAIN, 0x40u, 0x40u, false);
   check_type_stays(TYPED_ALPHA_TEST, TYPED_PLAIN, 0x200u, 0x200u, true);
   check_type_stays(TYPED_ALPHA_TEST, TYPED_PLAIN, 0x202u, 0x202u, true);
   check_type_stays(TYPED_BOX, TYPED_PLAIN, 0x1u, 0x1u, true);
   check_type_stays(TYPED_BOTH, TYPED_PLAIN, 0x1u, 0x1u, true);
   check_type_stays(TYPED_BOTH, TYPED_PLAIN, 0x200u, 0x200u, true);
   /* Initializers that disagree. */
   check_type_stays(TYPED_ALPHA_TEST, TYPED_PLAIN, 0x1u, 0x0u, false);
   check_type_stays(TYPED_ALPHA_TEST, TYPED_PLAIN, 0x0u, 0x1u, false);
   check_type_stays(TYPED_BOTH, TYPED_PLAIN, 0x1u, 0x200u, false);
   /* Queries whose initializers are not known to be all of them. */
   check_type_stays(TYPED_ALPHA_TEST, TYPED_ARRAY, 0x1u, 0x1u, false);
   check_type_stays(TYPED_ALPHA_TEST, TYPED_COPIED, 0x1u, 0x1u, false);
   check_type_stays(TYPED_ALPHA_TEST, TYPED_UNINITIALIZED, 0x1u, 0x1u, false);

   /* The type can be all that is read of a query. */
   nir_shader *nir =
      build_typed_shader(TYPED_NO_LOOP, TYPED_PLAIN, 0x200u, 0x200u);
   CHECK(count_typed_ops(nir).any == 3);
   CHECK(agx_nir_opt_gen1_candidate_type(nir));
   CHECK(count_typed_ops(nir).any == 0);
   ralloc_free(nir);
}

static void
check_candidate_fallback(enum rq_test_kind kind, uint32_t flags,
                         bool dynamic_flags)
{
   /* Without barycentric reads, the load at 1928 can only be a box entry. */
   const bool check_box_t = kind == RQ_REINITIALIZED ||
                            (kind == RQ_SINGLE_STEP_PROCEED && dynamic_flags);
   nir_shader *nir = build_rq_shader(kind, flags, dynamic_flags, !check_box_t,
                                     false);
   CHECK(!agx3b_nir_ray_query_can_use_compact_scs(nir, true));

   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118,
      .bvh_uniform = 96,
      .status_uniform = 128,
      .candidates = true,
      .launch_header = 0x210000,
      .context_uniform = 160,
      .as_table_uniform = 164,
   };
   CHECK(agx_nir_lower_gen1_ray_query(nir, &layout));
   nir_validate_shader(nir, "candidate_lowered");

   unsigned intersects = 0;
   bool saw_box_t = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
                !(nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH) &&
                (nir_intrinsic_base(intr) == 1928 ||
                 (nir_intrinsic_base(intr) == 1920 &&
                  intr->def.num_components >= 3)))
               saw_box_t = true;
            if (intr->intrinsic == nir_intrinsic_intersect_ray_gen1_agx) {
               CHECK(nir_intrinsic_base(intr) == 123);
               intersects++;
            }
         }
      }
   }
   CHECK(intersects >= 1);
   if (check_box_t)
      CHECK(saw_box_t == (kind == RQ_REINITIALIZED || !(flags & 0x200u)));
   ralloc_free(nir);
}

static void
check_compact_runtime_bodies(void)
{
   uint8_t compact[0x4000], cand[0x4000];
   size_t compact_len = 0, cand_len = 0;

   CHECK(agx3b_rt_gen1_compact_triangle_body_generate(compact, sizeof(compact), &compact_len));
   CHECK(agx3_rt_gen1_triangle_body_generate(cand, sizeof(cand), &cand_len));
   CHECK(compact_len > 64 && compact_len < cand_len);

   CHECK(agx3b_rt_gen1_compact_aabb_body_generate(compact, sizeof(compact), &compact_len));
   CHECK(agx3_rt_gen1_aabb_body_generate(cand, sizeof(cand), &cand_len));
   CHECK(compact_len > 64 && compact_len < cand_len);

   CHECK(agx3b_rt_gen1_compact_instance_push_body_generate(compact, sizeof(compact), &compact_len));
   CHECK(agx3_rt_gen1_instance_push_body_generate(cand, sizeof(cand), &cand_len));
   CHECK(compact_len == cand_len && memcmp(compact, cand, compact_len) != 0);

   unsigned clique_count = 0;
   for (unsigned i = 0, slot, source_slot;
        agx3b_rt_gen1_compact_clique_slot(i, &slot, &source_slot); ++i) {
      CHECK(agx3b_rt_gen1_compact_clique_body_generate(slot, compact, sizeof(compact), &compact_len));
      CHECK(agx3_rt_gen1_clique_body_generate(source_slot, cand, sizeof(cand), &cand_len));
      CHECK(compact_len > 64);
      if (slot == 140u)
         CHECK(compact_len < cand_len);
      else if (slot == 147u)
         CHECK(compact_len == cand_len && memcmp(compact, cand, compact_len) != 0);
      else
         CHECK(compact_len == cand_len && memcmp(compact, cand, compact_len) == 0);
      clique_count++;
   }
   CHECK(clique_count == 6);
}

enum flag_expr_kind {
   FLAG_EXPR_PHI_OK,
   FLAG_EXPR_PHI_MISSING_ELIM,
   FLAG_EXPR_PHI_CYCLIC,
   FLAG_EXPR_B2I32_OK,
   FLAG_EXPR_B2I32_NO_OPAQUE,
   FLAG_EXPR_U2U32_U8_OK,
   FLAG_EXPR_U2U32_U16_NO_OPAQUE,
   FLAG_EXPR_EXTRACT_U16_OK,
   FLAG_EXPR_EXTRACT_U8_OK,
   FLAG_EXPR_EXTRACT_U16_HI,
   FLAG_EXPR_UBITFIELD_OK,
   FLAG_EXPR_UBITFIELD_DROP_AABB,
   FLAG_EXPR_IAND_MASK_OK,
   FLAG_EXPR_IAND_MASK_DROP_ELIM,
};

static nir_shader *
build_flag_expr_shader(enum flag_expr_kind kind, bool with_confirm_loop)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b_flag_expr_test");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = 1;

   nir_variable *q = nir_local_variable_create(b.impl, glsl_uint_type(), "rq");
   q->data.ray_query = true;
   nir_deref_instr *qd = nir_build_deref_var(&b, q);

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *cond = nir_ieq_imm(&b, gid, 0);
   nir_def *flags = NULL;

   switch (kind) {
   case FLAG_EXPR_PHI_OK:
   case FLAG_EXPR_PHI_MISSING_ELIM: {
      nir_push_if(&b, cond);
      nir_def *t_flags = nir_imm_int(&b, 0x201u);
      nir_push_else(&b, NULL);
      nir_def *f_flags =
         nir_imm_int(&b, kind == FLAG_EXPR_PHI_OK ? 0x280u : 0x200u);
      nir_pop_if(&b, NULL);
      flags = nir_if_phi(&b, t_flags, f_flags);
      break;
   }
   case FLAG_EXPR_PHI_CYCLIC: {
      nir_variable *fv =
         nir_local_variable_create(b.impl, glsl_uint_type(), "flags");
      nir_store_var(&b, fv, nir_imm_int(&b, 0x201u), 1);
      nir_push_loop(&b);
      nir_def *cur = nir_load_var(&b, fv);
      nir_break_if(&b, cond);
      nir_store_var(&b, fv, nir_iand_imm(&b, cur, ~0x2u), 1);
      nir_pop_loop(&b, NULL);
      flags = nir_load_var(&b, fv);
      break;
   }
   case FLAG_EXPR_B2I32_OK:
      flags = nir_ior_imm(&b, nir_ishl_imm(&b, nir_b2i32(&b, cond), 2), 0x201u);
      break;
   case FLAG_EXPR_B2I32_NO_OPAQUE:
      flags = nir_ior_imm(&b, nir_ishl_imm(&b, nir_b2i32(&b, cond), 1), 0x201u);
      break;
   case FLAG_EXPR_U2U32_U8_OK:
      flags = nir_ior_imm(&b, nir_ishl_imm(&b, nir_u2u32(&b, nir_u2u8(&b, gid)), 10),
                          0x201u);
      break;
   case FLAG_EXPR_U2U32_U16_NO_OPAQUE:
      flags = nir_ior_imm(&b, nir_u2u32(&b, nir_u2u16(&b, gid)), 0x201u);
      break;
   case FLAG_EXPR_EXTRACT_U16_OK: {
      nir_def *sel =
         nir_bcsel(&b, cond, nir_imm_int(&b, 0x201u), nir_imm_int(&b, 0x280u));
      nir_def *packed = nir_ior(&b, sel, nir_ishl_imm(&b, gid, 16));
      flags = nir_extract_u16(&b, packed, nir_imm_int(&b, 0));
      break;
   }
   case FLAG_EXPR_EXTRACT_U8_OK:
      flags = nir_ior_imm(&b,
                          nir_ishl_imm(&b, nir_extract_u8(&b, gid, nir_imm_int(&b, 1)), 16),
                          0x201u);
      break;
   case FLAG_EXPR_EXTRACT_U16_HI: {
      nir_def *packed =
         nir_ior_imm(&b, nir_ishl_imm(&b, gid, 16), 0x201u);
      flags = nir_extract_u16(&b, packed, nir_imm_int(&b, 1));
      break;
   }
   case FLAG_EXPR_UBITFIELD_OK: {
      nir_def *sel =
         nir_bcsel(&b, cond, nir_imm_int(&b, 0x201u), nir_imm_int(&b, 0x280u));
      nir_def *packed = nir_ior(&b, sel, nir_ishl_imm(&b, gid, 12));
      flags = nir_ubitfield_extract(&b, packed, nir_imm_int(&b, 0),
                                    nir_imm_int(&b, 10));
      break;
   }
   case FLAG_EXPR_UBITFIELD_DROP_AABB: {
      nir_def *sel =
         nir_bcsel(&b, cond, nir_imm_int(&b, 0x201u), nir_imm_int(&b, 0x280u));
      flags = nir_ubitfield_extract(&b, sel, nir_imm_int(&b, 0),
                                    nir_imm_int(&b, 8));
      break;
   }
   case FLAG_EXPR_IAND_MASK_OK: {
      nir_def *sel =
         nir_bcsel(&b, cond, nir_imm_int(&b, 0x203u), nir_imm_int(&b, 0x280u));
      flags = nir_iand_imm(&b, sel, ~0x2u);
      break;
   }
   case FLAG_EXPR_IAND_MASK_DROP_ELIM: {
      nir_def *sel =
         nir_bcsel(&b, cond, nir_imm_int(&b, 0x203u), nir_imm_int(&b, 0x280u));
      flags = nir_iand_imm(&b, sel, ~0x82u);
      break;
   }
   }

   nir_rq_initialize(&b, &qd->def, nir_imm_int64(&b, 0x100000000ull), flags,
                     nir_imm_int(&b, 0xff), nir_imm_vec3(&b, 0, 0, 0),
                     nir_imm_float(&b, 0.001f), nir_imm_vec3(&b, 0, 0, 1),
                     nir_imm_float(&b, 100.0f));

   if (with_confirm_loop) {
      /* TraceRays-style candidate loop without rq_load(candidate_type). */
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, &qd->def)));
      nir_rq_confirm_intersection(&b, &qd->def);
      nir_pop_loop(&b, NULL);
   } else {
      (void)nir_rq_proceed(&b, 1, &qd->def);
   }

   nir_def *hit_t = nir_rq_load(&b, 1, 32, &qd->def, .committed = true,
      .ray_query_value = nir_ray_query_value_intersection_t);
   nir_store_global(&b, hit_t, nir_imm_int64(&b, 0x200000100ull),
                    .align_mul = 4, .write_mask = 1);
   if (kind == FLAG_EXPR_PHI_CYCLIC)
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   nir_validate_shader(b.shader, "build_flag_expr_shader");
   return b.shader;
}

static void
check_flag_analysis_exprs(void)
{
   static const struct {
      enum flag_expr_kind kind;
      bool expect_compact;
   } cases[] = {
      {FLAG_EXPR_PHI_OK, true},
      {FLAG_EXPR_PHI_MISSING_ELIM, false},
      {FLAG_EXPR_PHI_CYCLIC, false},
      {FLAG_EXPR_B2I32_OK, true},
      {FLAG_EXPR_B2I32_NO_OPAQUE, false},
      {FLAG_EXPR_U2U32_U8_OK, true},
      {FLAG_EXPR_U2U32_U16_NO_OPAQUE, false},
      {FLAG_EXPR_EXTRACT_U16_OK, true},
      {FLAG_EXPR_EXTRACT_U8_OK, true},
      {FLAG_EXPR_EXTRACT_U16_HI, false},
      {FLAG_EXPR_UBITFIELD_OK, true},
      {FLAG_EXPR_UBITFIELD_DROP_AABB, false},
      {FLAG_EXPR_IAND_MASK_OK, true},
      {FLAG_EXPR_IAND_MASK_DROP_ELIM, false},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      nir_shader *nir = build_flag_expr_shader(cases[i].kind, false);
      CHECK(agx3b_nir_ray_query_can_use_compact_scs(nir, true) ==
            cases[i].expect_compact);
      ralloc_free(nir);
   }

   /* TraceRays-style candidate loop (no candidate_type load) folds rq_proceed
    * to false and promotes to compact SCS when flags rule out all candidates. */
   nir_shader *tr_ok = build_flag_expr_shader(FLAG_EXPR_PHI_OK, true);
   CHECK(!agx3b_nir_ray_query_can_use_compact_scs(tr_ok, true));
   CHECK(agx_nir_opt_gen1_candidate_type(tr_ok));
   nir_validate_shader(tr_ok, "tr_ok_opt");
   CHECK(count_typed_ops(tr_ok).confirms == 0);
   CHECK(!agx_nir_opt_gen1_candidate_type(tr_ok));
   CHECK(agx3b_nir_ray_query_can_use_compact_scs(tr_ok, true));
   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 124,
      .bvh_uniform = 96,
      .status_uniform = 130,
      .candidates = false,
      .launch_header = 0x110000,
      .context_uniform = 160,
      .as_table_uniform = 164,
   };
   CHECK(agx_nir_lower_gen1_ray_query(tr_ok, &layout));
   nir_validate_shader(tr_ok, "tr_ok_lowered");
   ralloc_free(tr_ok);

   /* Negative: if non-opaque triangles remain possible, candidate loop stays. */
   nir_shader *tr_keep =
      build_flag_expr_shader(FLAG_EXPR_PHI_MISSING_ELIM, true);
   CHECK(!agx_nir_opt_gen1_candidate_type(tr_keep));
   CHECK(count_typed_ops(tr_keep).confirms == 1);
   CHECK(!agx3b_nir_ray_query_can_use_compact_scs(tr_keep, true));
   ralloc_free(tr_keep);
}

static void
check_per_query_compact_scs(void)
{
   /* Query 0: dynamic flags + empty draining proceed loop.
    * Query 1: SkipAABBs | Opaque (0x201) + single-step proceed.
    * Each query independently satisfies compact SCS invariants. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b_per_query_compact_test");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 2;

      nir_variable *q0 =
         nir_local_variable_create(b.impl, glsl_uint_type(), "rq0");
      q0->data.ray_query = true;
      nir_variable *q1 =
         nir_local_variable_create(b.impl, glsl_uint_type(), "rq1");
      q1->data.ray_query = true;
      nir_deref_instr *d0 = nir_build_deref_var(&b, q0);
      nir_deref_instr *d1 = nir_build_deref_var(&b, q1);

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *as = nir_imm_int64(&b, 0x100000000ull);
      nir_def *mask = nir_imm_int(&b, 0xff);
      nir_def *origin = nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f);
      nir_def *dir = nir_imm_vec3(&b, 0.0f, 0.0f, 1.0f);
      nir_def *tmin = nir_imm_float(&b, 0.001f);
      nir_def *tmax = nir_imm_float(&b, 100.0f);

      nir_def *dyn_flags = nir_iand_imm(&b, gid, 0xffu);
      nir_def *safe_flags = nir_imm_int(&b, 0x201u);

      nir_rq_initialize(&b, &d0->def, as, dyn_flags, mask, origin, tmin, dir,
                        tmax);
      if (mode == 2) {
         /* mode 2: q0 has observable single-step proceed with dynamic flags. */
         (void)nir_rq_proceed(&b, 1, &d0->def);
      } else {
         nir_push_loop(&b);
         nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, &d0->def)));
         nir_pop_loop(&b, NULL);
      }

      nir_rq_initialize(&b, &d1->def, as, safe_flags, mask, origin, tmin, dir,
                        tmax);
      if (mode == 1) {
         /* mode 1: copy_var aliases q0 and q1 -> must fail closed even though
          * q1 has its own safe initializer. */
         nir_copy_var(&b, q1, q0);
      }
      if (mode == 2) {
         nir_push_loop(&b);
         nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, &d1->def)));
         nir_pop_loop(&b, NULL);
      } else {
         (void)nir_rq_proceed(&b, 1, &d1->def);
      }

      nir_def *t0 = nir_rq_load(&b, 1, 32, &d0->def, .committed = true,
         .ray_query_value = nir_ray_query_value_intersection_t);
      nir_def *t1 = nir_rq_load(&b, 1, 32, &d1->def, .committed = true,
         .ray_query_value = nir_ray_query_value_intersection_t);
      nir_store_global(&b, nir_fadd(&b, t0, t1),
                       nir_imm_int64(&b, 0x200000100ull),
                       .align_mul = 4, .write_mask = 1);
      nir_validate_shader(b.shader, "per_query_compact");

      const bool expect_compact = mode == 0;
      CHECK(agx3b_nir_ray_query_can_use_compact_scs(b.shader, true) ==
            expect_compact);
      if (expect_compact) {
         const struct agx_gen1_ray_query_layout layout = {
            .payload_uniform = 124,
            .bvh_uniform = 96,
            .status_uniform = 130,
            .candidates = false,
            .launch_header = 0x110000,
            .context_uniform = 160,
            .as_table_uniform = 164,
         };
         CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
         nir_validate_shader(b.shader, "per_query_compact_lowered");
         unsigned intersects = 0;
         unsigned refills = 0;
         nir_foreach_function_impl(impl, b.shader) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_intersect_ray_gen1_agx)
                     intersects++;
                  else if (intr->intrinsic == nir_intrinsic_continue_ray_gen1_agx &&
                           nir_intrinsic_base(intr) == 1)
                     refills++;
               }
            }
         }
         CHECK(intersects == 2);
         CHECK(refills == 0);
      }
      ralloc_free(b.shader);
   }
}

static void
check_compact_40_uniform_layout(void)
{
   /* Verify both candidate (alpha-test) and compact (opaque) Gen1 ray-query
    * lowerings keep every load_preamble and intersect_ray_gen1_agx uniform
    * inside the compact 40-half (0..39) reservation, with distinct candidate
    * (u26) vs compact (u28) context uniforms and zero stray reads from legacy
    * uniform slots 40..167. */
   for (unsigned cand = 0; cand < 2; ++cand) {
      nir_shader *nir = build_rq_shader(
         cand ? RQ_ALPHA_TEST_CONFIRM : RQ_EMPTY_LOOP,
         cand ? 0x0u : 0x201u, false, true, false);
      const unsigned expect_ctx = cand ? 26u : 28u;
      const struct agx_gen1_ray_query_layout layout = {
         .payload_uniform = 12,
         .bvh_uniform = 16,
         .status_uniform = 24,
         .context_uniform = 20,
         .as_table_uniform = 32,
         .savebase_uniform = 8,
         .request_uniform = 4,
         .intersect_context_uniform = expect_ctx,
         .launch_header = cand ? 0x210000 : 0x110000,
         .candidates = cand != 0,
      };
      CHECK(agx_nir_lower_gen1_ray_query(nir, &layout));
      nir_validate_shader(nir, "compact_40_layout");

      unsigned preamble_loads = 0;
      unsigned intersects = 0;
      bool saw_request = false, saw_savebase = false, saw_payload = false;
      bool saw_context = false, saw_status = false;
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_preamble) {
                  const unsigned base = nir_intrinsic_base(intr);
                  const unsigned halfs =
                     (intr->def.bit_size / 16u) * intr->def.num_components;
                  CHECK(base + halfs <= 40u);
                  preamble_loads++;
                  saw_request |= base == 4u;
                  saw_savebase |= base == 8u;
                  saw_payload |= base == 12u;
                  saw_context |= base == 20u;
                  saw_status |= base == 24u;
               } else if (intr->intrinsic == nir_intrinsic_intersect_ray_gen1_agx) {
                  CHECK(nir_intrinsic_base(intr) == expect_ctx);
                  intersects++;
               }
            }
         }
      }
      CHECK(preamble_loads > 0 && intersects > 0);
      CHECK(saw_request && saw_savebase && saw_payload && saw_context &&
            saw_status);
      ralloc_free(nir);
   }
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   /* Opaque-only & safe-flag empty-loop ray queries use compact 88 B/thread SCS. */
   check_compact_lowering(RQ_EMPTY_LOOP, 0x1u, 0x4922u, false, false);
   check_compact_lowering(RQ_EMPTY_LOOP, 0x1u | 0x4u | 0x8u | 0x200u,
                          0x4922u, true, true);
   /* No ForceOpaque with empty proceed loop commits opaque hits via 0x0122
    * and cleanly ignores non-opaque triangles and AABBs. */
   check_compact_lowering(RQ_EMPTY_LOOP, 0x0u, 0x0122u, false, false);
   check_compact_lowering(RQ_EMPTY_LOOP, 0x4u | 0x200u, 0x0122u, true, false);

   /* A single Proceed can finish immediately whenever hardware can never
    * suspend for a candidate: SkipAABB plus Opaque / CullNoOpaque / SkipTriangles
    * (with NoOpaque clear and not both opacity culls set). */
   check_compact_lowering(RQ_SINGLE_STEP_PROCEED, 0x201u, 0x4922u, true, false);
   check_compact_lowering(RQ_SINGLE_STEP_PROCEED, 0x205u, 0x4922u, false, false);
   check_compact_lowering(RQ_SINGLE_STEP_PROCEED, 0x211u, 0x4922u, false, false);
   check_compact_lowering(RQ_SINGLE_STEP_PROCEED, 0x280u, 0x00040122u, false, false);
   check_compact_lowering(RQ_SINGLE_STEP_PROCEED, 0x300u, 0x40000122u, false, false);
   check_candidate_fallback(RQ_SINGLE_STEP_PROCEED, 0x200u, false);
   check_candidate_fallback(RQ_SINGLE_STEP_PROCEED, 0x203u, false);
   check_candidate_fallback(RQ_SINGLE_STEP_PROCEED, 0x2c1u, false);
   check_candidate_fallback(RQ_SINGLE_STEP_PROCEED, 0x0u, true);
   check_candidate_fallback(RQ_SINGLE_STEP_PROCEED, 0x200u, true);
   check_candidate_fallback(RQ_REINITIALIZED, 0x201u, false);

   /* Candidate-inspecting, confirm/generate, and mixed shaders
    * stay on the 304 B/thread candidate-queue ABI. */
   check_candidate_fallback(RQ_ALPHA_TEST_CONFIRM, 0x0u, false);
   check_candidate_fallback(RQ_PROCEDURAL_GENERATE, 0x0u, false);
   check_candidate_fallback(RQ_CANDIDATE_LOAD_ONLY, 0x0u, false);
   check_candidate_fallback(RQ_SINGLE_STEP_PROCEED, 0x1u, false);
   check_candidate_fallback(RQ_MIXED_TWO_QUERIES, 0x1u, false);

   /* Empty-loop queries never observe Proceed or candidates, so hardware
    * flags (facing cull, opacity cull, SkipTriangles, NoOpaque, dynamic flags)
    * all qualify for compact Profile 1. */
   check_compact_lowering(RQ_EMPTY_LOOP, 0x10u, 0x0122u, false, false);
   check_compact_lowering(RQ_EMPTY_LOOP, 0x20u, 0x0122u, false, false);
   check_compact_lowering(RQ_EMPTY_LOOP, 0x40u, 0x00020122u, false, false);
   check_compact_lowering(RQ_EMPTY_LOOP, 0x80u, 0x00040122u, false, false);
   check_compact_lowering(RQ_EMPTY_LOOP, 0x100u, 0x40000122u, false, false);
   check_compact_lowering(RQ_EMPTY_LOOP, 0x2u, 0x9122u, false, false);
   check_compact_lowering(RQ_EMPTY_LOOP, 0xc0u, 0x40009122u, false, false);

   /* The same loops with the first Proceed rotated out in front. A shader that
    * can tell if the loop was entered observes candidates. */
   check_compact_lowering(RQ_ROTATED_EMPTY, 0x0u, 0x0122u, true, false);
   check_compact_lowering(RQ_ROTATED_EMPTY, 0x1u, 0x4922u, false, false);
   check_compact_lowering(RQ_ROTATED_EMPTY, 0x4u | 0x200u, 0x0122u, true, false);
   check_compact_lowering(RQ_ROTATED_EMPTY, 0xc0u, 0x40009122u, false, false);
   check_compact_lowering(RQ_ROTATED_EMPTY_COMPARE, 0x0u, 0x0122u, true, false);
   check_candidate_fallback(RQ_ROTATED_ELSE_STORE, 0x0u, false);
   check_candidate_fallback(RQ_ROTATED_LIVE_PHI, 0x0u, false);
   check_candidate_fallback(RQ_ROTATED_LATCH_OTHER_QUERY, 0x0u, false);
   check_candidate_fallback(RQ_ROTATED_ALPHA_TEST, 0x0u, false);

   check_candidate_types();
   check_flag_analysis_exprs();
   check_per_query_compact_scs();
   check_compact_runtime_bodies();
   check_compact_40_uniform_layout();
   glsl_type_singleton_decref();
   puts("agx3b_compact_rq: PASS");
   return 0;
}
