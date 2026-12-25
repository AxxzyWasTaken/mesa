/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_nir_lower_gs.h"
#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_nir.h"
#include "aurora/compiler/agx_nir_gen1_ray_query.h"
#include "nir_builder.h"
#include "poly/nir/poly_nir.h"
#include <stdio.h>

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); return false; \
} } while (0)

static bool
check_variant(nir_shader *nir, bool raster, bool require_query)
{
   if (!nir)
      return !require_query;
   nir_validate_shader(nir, "GS native query split");
   unsigned intersects = 0, context_footers = 0, as_loads = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         CHECK(!nir_intrinsic_is_ray_query(intr->intrinsic));
         if (intr->intrinsic == nir_intrinsic_intersect_ray_gen1_agx)
            ++intersects;
         if (intr->intrinsic == nir_intrinsic_store_scs_agx &&
             nir_intrinsic_base(intr) == 0x6068) {
            CHECK(intr->src[0].ssa->num_components == (raster ? 4 : 2));
            ++context_footers;
         }
         if (intr->intrinsic == nir_intrinsic_load_global_constant &&
             intr->def.bit_size == 64 && nir_src_is_const(intr->src[0]) &&
             nir_src_as_uint(intr->src[0]) == 0x10003000000ull)
            ++as_loads;
      }
   }
   CHECK(nir->info.ray_queries == 0);
   if (require_query)
      CHECK(intersects && context_footers && as_loads);
   return true;
}

static bool
check_split(bool dynamic_count)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "GS AS descriptor query");
   b.shader->info.io_lowered = true;
   b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.vertices_in = 1;
   b.shader->info.gs.vertices_out = 1;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   b.shader->info.outputs_written = VARYING_BIT_POS;
   nir_variable *query = nir_local_variable_create(
      b.impl, glsl_uint64_t_type(), "query");
   query->data.ray_query = true;
   nir_def *rq = &nir_build_deref_var(&b, query)->def;
   /* The bare 64-bit address produced by AS descriptor lowering, loaded at
    * execution time so it observes descriptor updates between draws. */
   nir_def *as = nir_load_global_constant(&b, 1, 64,
      nir_imm_int64(&b, 0x10003000000ull), .align_mul = 8);
   nir_rq_initialize(&b, rq, as, nir_imm_int(&b, 1), nir_imm_int(&b, 255),
      nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0),
      nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 10));
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
   nir_pop_loop(&b, NULL);
   nir_def *type = nir_rq_load(&b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_type,
      .committed = true);
   if (dynamic_count)
      nir_push_if(&b, nir_ine_imm(&b, type, 0));
   nir_store_output(&b, nir_vec4(&b, nir_u2f32(&b, type),
      nir_imm_float(&b, 0), nir_imm_float(&b, 0), nir_imm_float(&b, 1)),
      nir_imm_int(&b, 0), .write_mask = 15, .src_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_POS);
   nir_emit_vertex(&b, 0);
   if (dynamic_count)
      nir_pop_if(&b, NULL);
   nir_shader_gather_info(b.shader, b.impl);
   CHECK(b.shader->info.ray_queries == 1);
   agx_preprocess_nir_g17p(b.shader);
   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118,
      .bvh_uniform = 96,
      .status_uniform = 128,
      .context_uniform = 160,
      .as_table_uniform = 164,
      .launch_header = 0x210000,
      .candidates = true,
      .compute_kernel = true,
      .graphics_stage = true,
   };
   nir_shader *count = NULL, *rast = NULL, *pre_gs = NULL;
   struct poly_gs_info info;
   CHECK(hk_nir_lower_gs(b.shader, &count, &rast, &pre_gs, &info, &layout,
                         HK_GS_RAY_QUERY_NONE, POLY_GS_SIDE_EFFECTS_REPLAY,
                         NULL, false));
   CHECK(rast && rast->info.stage == MESA_SHADER_VERTEX);
   CHECK(!!count == dynamic_count);
   CHECK(check_variant(rast, true, true));
   CHECK(check_variant(b.shader, false, dynamic_count));
   CHECK(check_variant(count, false, dynamic_count));
   ralloc_free(b.shader);
   ralloc_free(count);
   ralloc_free(rast);
   ralloc_free(pre_gs);
   printf("GS query split: dynamic=%u PASS\n", dynamic_count);
   return true;
}

static bool has_loop(nir_shader *nir);
static unsigned count_intrinsics(nir_shader *nir, nir_intrinsic_op op);

/* CTS elects one invocation with CAS, then increments only on a successful
 * query. The geometry prepass must not claim that election. sw_mode lowers
 * the query with a software traversal (AGX2/generic or M5) after the split
 * (binding_model.mutable_descriptor.single.acceleration_structure_khr.*.geom).
 */
static bool
check_atomic_guard(bool native, enum hk_gs_ray_query_mode sw_mode,
                   bool candidates, enum poly_gs_side_effects side_effects)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "GS query atomic guard");
   b.shader->info.io_lowered = true;
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   b.shader->info.outputs_written = VARYING_BIT_POS;
   nir_variable *query = nir_local_variable_create(
      b.impl, glsl_uint64_t_type(), "query");
   query->data.ray_query = true;
   nir_def *rq = &nir_build_deref_var(&b, query)->def;
   nir_def *addr = nir_imm_int64(&b, 0x10004000000ull);
   nir_def *flag = nir_global_atomic_swap(&b, 32, addr,
      nir_imm_int(&b, 0), nir_imm_int(&b, 1),
      .atomic_op = nir_atomic_op_cmpxchg);
   nir_push_if(&b, nir_ieq_imm(&b, flag, 0));
   nir_def *as = nir_load_global_constant(&b, 1, 64,
      nir_imm_int64(&b, 0x10003000000ull), .align_mul = 8);
   nir_rq_initialize(&b, rq, as, nir_imm_int(&b, candidates ? 0 : 1),
      nir_imm_int(&b, 255),
      nir_imm_vec3(&b, 0, 0, 0), nir_imm_float(&b, 1),
      nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 10));
   nir_variable *found = nir_local_variable_create(b.impl, glsl_bool_type(), "found");
   nir_store_var(&b, found, nir_imm_false(&b), 1);
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
   nir_def *type = nir_rq_load(&b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_type,
      .committed = !candidates);
   nir_store_var(&b, found, nir_ior(&b, nir_load_var(&b, found),
      nir_ine_imm(&b, type, 0)), 1);
   nir_pop_loop(&b, NULL);
   nir_push_if(&b, nir_load_var(&b, found));
   nir_global_atomic(&b, 32, addr, nir_imm_int(&b, 1), .atomic_op = nir_atomic_op_iadd);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   for (unsigned i = 0; i < 3; ++i) {
      nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0),
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics.location = VARYING_SLOT_POS);
      nir_emit_vertex(&b, 0);
   }
   nir_shader_gather_info(b.shader, b.impl);
   agx_preprocess_nir_g17p(b.shader);
   nir_shader *count = NULL, *rast = NULL, *pre = NULL;
   struct poly_gs_info info;
   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118,
      .bvh_uniform = 96,
      .status_uniform = 128,
      .context_uniform = 160,
      .as_table_uniform = 164,
      .launch_header = 0x210000,
      .candidates = true,
      .compute_kernel = true,
      .graphics_stage = true,
   };
   CHECK(hk_nir_lower_gs(b.shader, &count, &rast, &pre, &info,
                         native ? &layout : NULL, sw_mode, side_effects,
                         NULL, false));
   CHECK(!count);
   unsigned atomics = 0, queries = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            atomics += op == nir_intrinsic_global_atomic ||
                       op == nir_intrinsic_global_atomic_swap;
            queries += nir_intrinsic_is_ray_query(op) ||
                       op == nir_intrinsic_intersect_ray_gen1_agx;
         }
      }
   }
   const bool sw = sw_mode != HK_GS_RAY_QUERY_NONE;
   if (native || sw) {
      /* Without the query only its election would be left, and that has no
       * other use in the main kernel. */
      CHECK(atomics == 0 && queries == 0);
      if (sw)
         CHECK(!has_loop(b.shader));
   } else {
      /* When no query lowering mode is requested, retain the default Poly
       * side-effect rules. Its queries have not yet been lowered when Poly
       * runs. */
      CHECK(atomics == 1 && queries > 0);
   }
   unsigned swaps = 0, adds = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(rast)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_global_atomic_swap) {
            CHECK(nir_intrinsic_atomic_op(intr) == nir_atomic_op_cmpxchg);
            ++swaps;
         } else if (intr->intrinsic == nir_intrinsic_global_atomic) {
            CHECK(nir_intrinsic_atomic_op(intr) == nir_atomic_op_iadd);
            ++adds;
         }
      }
   }
   CHECK(swaps == 1 && adds == 1);
   nir_validate_shader(b.shader, "GS prepass query policy");
   nir_validate_shader(rast, "GS replay retains query election and success");
   if (native)
      CHECK(check_variant(rast, true, true));
   if (sw) {
      /* The replay keeps the election and runs the lowered traversal. */
      CHECK(count_intrinsics(rast, nir_intrinsic_rq_initialize) == 0);
      CHECK(count_intrinsics(rast, nir_intrinsic_rq_proceed) == 0);
      CHECK(rast->info.ray_queries == 0 && b.shader->info.ray_queries == 0);
      CHECK(has_loop(rast));
   }
   printf("GS query election: native=%u sw_mode=%u candidates=%u PASS\n", native,
          sw_mode, candidates);
   ralloc_free(b.shader); ralloc_free(count); ralloc_free(rast); ralloc_free(pre);
   return true;
}

static unsigned
count_intrinsics(nir_shader *nir, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == op)
            ++n;
      }
   }
   return n;
}

static bool
expr_uses_const_u64(nir_def *def, uint64_t val, unsigned depth)
{
   if (depth > 8)
      return false;
   nir_instr *parent = nir_def_instr(def);
   if (parent->type == nir_instr_type_load_const) {
      nir_load_const_instr *lc = nir_instr_as_load_const(parent);
      return lc->def.bit_size == 64 && lc->value[0].u64 == val;
   }
   if (parent->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(parent);
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         if (expr_uses_const_u64(alu->src[i].src.ssa, val, depth + 1))
            return true;
      }
   }
   return false;
}

static unsigned
count_global_ops_at(nir_shader *nir, nir_intrinsic_op op, uint64_t base_addr)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != op)
            continue;
         unsigned addr_src = op == nir_intrinsic_store_global ? 1 : 0;
         if (expr_uses_const_u64(intr->src[addr_src].ssa, base_addr, 0))
            ++n;
      }
   }
   return n;
}

static bool
has_loop(nir_shader *nir)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      for (nir_cf_node *node = block->cf_node.parent; node; node = node->parent) {
         if (node->type == nir_cf_node_loop)
            return true;
      }
   }
   return false;
}

/* With main_side_effects, API stores, unused atomics, and loops that only feed
 * them stay in the main kernel and are stripped from count and raster
 * variants, and a 0-vertex GS emits no dummy primitive. */
static bool
check_main_side_effects(bool emit_vertices, bool dynamic_emit)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "GS main side effects");
   b.shader->info.io_lowered = true;
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   if (emit_vertices)
      b.shader->info.outputs_written = VARYING_BIT_POS;

   const uint64_t api_base = 0x10004000000ull;
   const uint64_t atomic_addr = 0x10005000000ull;
   nir_variable *iter = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_store_var(&b, iter, nir_imm_int(&b, 0), 1);
   nir_def *base = nir_imm_int64(&b, api_base);
   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iter);
      nir_break_if(&b, nir_uge_imm(&b, i, 1024));
      nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, i, 2)));
      nir_store_global(&b, i, addr, .write_mask = 1, .align_mul = 4);
      nir_store_var(&b, iter, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   /* Unused atomic: runs once in main, stripped from count and rast. */
   nir_global_atomic(&b, 32, nir_imm_int64(&b, atomic_addr),
                     nir_imm_int(&b, 1), .atomic_op = nir_atomic_op_iadd);

   if (emit_vertices) {
      if (dynamic_emit) {
         nir_def *cond = nir_ine_imm(&b, nir_load_primitive_id(&b), 0);
         nir_push_if(&b, cond);
      }
      for (unsigned i = 0; i < 3; ++i) {
         nir_def *pos = nir_load_per_vertex_input(
            &b, 4, 32, nir_imm_int(&b, i), nir_imm_int(&b, 0),
            .io_semantics.location = VARYING_SLOT_POS,
            .io_semantics.num_slots = 1, .dest_type = nir_type_float32);
         nir_store_output(&b, pos, nir_imm_int(&b, 0),
                          .write_mask = 15, .src_type = nir_type_float32,
                          .io_semantics.location = VARYING_SLOT_POS);
         nir_emit_vertex(&b, 0);
      }
      if (dynamic_emit)
         nir_pop_if(&b, NULL);
   }

   nir_shader_gather_info(b.shader, b.impl);
   agx_preprocess_nir_g17p(b.shader);

   nir_shader *count = NULL, *rast = NULL, *pre = NULL;
   struct poly_gs_info info;
   CHECK(hk_nir_lower_gs(b.shader, &count, &rast, &pre, &info, NULL,
                         HK_GS_RAY_QUERY_NONE,
                         POLY_GS_SIDE_EFFECTS_MAIN_IF_INDEPENDENT, NULL, false));
   CHECK(rast);
   CHECK(!!count == (emit_vertices && dynamic_emit));
   nir_validate_shader(b.shader, "GS main side effects");
   nir_validate_shader(rast, "GS rast stripped side effects");
   if (count)
      nir_validate_shader(count, "GS count stripped side effects");

   CHECK(count_global_ops_at(b.shader, nir_intrinsic_store_global, api_base) == 1);
   CHECK(count_global_ops_at(b.shader, nir_intrinsic_global_atomic, atomic_addr) == 1);
   CHECK(has_loop(b.shader));

   CHECK(count_global_ops_at(rast, nir_intrinsic_store_global, api_base) == 0);
   CHECK(count_global_ops_at(rast, nir_intrinsic_global_atomic, atomic_addr) == 0);
   CHECK(!has_loop(rast));

   if (count) {
      CHECK(count_global_ops_at(count, nir_intrinsic_store_global, api_base) == 0);
      CHECK(count_global_ops_at(count, nir_intrinsic_global_atomic, atomic_addr) == 0);
      CHECK(!has_loop(count));
   }

   /* A loop before emission forces dynamic indexing (3 vertices + restart). */
   CHECK(info.max_indices == (emit_vertices ? 4 : 0));

   printf("GS main side effects: emit=%u dynamic=%u PASS\n",
          emit_vertices, dynamic_emit);
   ralloc_free(b.shader);
   ralloc_free(count);
   ralloc_free(rast);
   ralloc_free(pre);
   return true;
}

/* Whether a raster variant still runs the shader: one that loads the outputs of
 * the main kernel has no control flow and reads nothing but constant data. */
static bool
replays_shader(nir_shader *rast)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(rast);
   if (nir_start_block(impl) != nir_impl_last_block(impl))
      return true;
   nir_foreach_instr(instr, nir_start_block(impl)) {
      if (instr->type == nir_instr_type_tex)
         return true;
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_global ||
          intr->intrinsic == nir_intrinsic_store_global ||
          intr->intrinsic == nir_intrinsic_load_subgroup_invocation ||
          intr->intrinsic == nir_intrinsic_load_root_agx)
         return true;
   }
   return false;
}

/* What decides the triangles or the outputs of check_gs_subgroup_append() */
enum append_input {
   APPEND_ROOT,     /* cull: push constant, a root-relative constant load */
   APPEND_UBO,      /* cull: uniform buffer whose address is in the root */
   APPEND_SSBO,     /* cull: storage buffer */
   APPEND_TEXTURE,  /* cull: texel fetch */
   APPEND_SUBGROUP, /* output: subgroup invocation */
   APPEND_ATOMIC,   /* output: result of the append's own atomic */
   APPEND_INPUTS,
};

/* A geometry shader that culls triangles and appends the indices of the others
 * to a list, one atomic per subgroup. The main kernel must do so whatever the
 * outputs depend on: the raster vertex shader runs once for each of the three
 * output vertices, so an append there adds every triangle three times.
 * per_vertex needs the strips, which only replay has. */
static bool
check_gs_subgroup_append(enum append_input input, bool per_vertex)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "GS subgroup append");
   b.shader->info.io_lowered = true;
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_VAR(0);

   const uint64_t counter = 0x10009000000ull;
   const uint64_t indices = 0x1000a000000ull;
   nir_def *addr = nir_iadd_imm(&b, nir_load_root_agx(&b), 256);
   nir_def *limit;
   if (input == APPEND_UBO) {
      nir_def *ubo = nir_load_global_constant(&b, 1, 64, addr, .align_mul = 8,
                                              .access = ACCESS_CAN_SPECULATE);
      limit = nir_load_global_constant(&b, 1, 32, ubo, .align_mul = 4);
   } else if (input == APPEND_SSBO) {
      limit = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x1000e000000ull),
                              .align_mul = 4);
   } else if (input == APPEND_TEXTURE) {
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_uint32;
      tex->coord_components = 2;
      tex->src[0] =
         nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_ivec2(&b, 0, 0));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      limit = nir_channel(&b, &tex->def, 0);
   } else {
      limit = nir_load_global_constant(&b, 1, 32, addr, .align_mul = 4,
                                       .access = ACCESS_CAN_SPECULATE);
   }
   nir_def *prim = nir_load_primitive_id(&b);
   nir_def *visible = nir_ult(&b, prim, limit);
   nir_def *mask = nir_ballot(&b, 1, 32, visible);
   nir_push_if(&b, visible);
   {
      nir_def *last = nir_ufind_msb(&b, mask);
      nir_push_if(&b, nir_ieq(&b, nir_load_subgroup_invocation(&b), last));
      nir_def *old = nir_global_atomic(
         &b, 32, nir_imm_int64(&b, counter),
         nir_imul_imm(&b, nir_bit_count(&b, mask), 3),
         .atomic_op = nir_atomic_op_iadd);
      nir_push_else(&b, NULL);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_pop_if(&b, NULL);
      nir_def *base = nir_shuffle(&b, nir_if_phi(&b, old, zero), last);
      nir_def *lt = nir_load_subgroup_lt_mask(&b, 1, 32);
      nir_def *rank = nir_bit_count(&b, nir_iand(&b, mask, lt));
      nir_def *offset = nir_iadd(&b, base, nir_imul_imm(&b, rank, 3));
      for (unsigned i = 0; i < 3; ++i) {
         nir_def *idx = nir_iadd_imm(&b, nir_imul_imm(&b, prim, 3), i);
         nir_def *bytes = nir_imul_imm(&b, nir_iadd_imm(&b, offset, i), 2);
         nir_store_global(&b, nir_u2u16(&b, idx),
                          nir_iadd_imm(&b, nir_u2u64(&b, bytes), indices),
                          .write_mask = 1, .align_mul = 2);
         nir_def *pos = nir_load_per_vertex_input(
            &b, 4, 32, nir_imm_int(&b, i), nir_imm_int(&b, 0),
            .io_semantics.location = VARYING_SLOT_POS,
            .io_semantics.num_slots = 1, .dest_type = nir_type_float32);
         nir_store_output(&b, pos, nir_imm_int(&b, 0),
                          .write_mask = 15, .src_type = nir_type_float32,
                          .io_semantics.location = VARYING_SLOT_POS);
         nir_def *flat = input == APPEND_SUBGROUP
                            ? nir_load_subgroup_invocation(&b)
                         : input == APPEND_ATOMIC ? base
                                                  : idx;
         nir_store_output(&b, flat, nir_imm_int(&b, 0), .write_mask = 1,
                          .src_type = nir_type_uint32,
                          .io_semantics.location = VARYING_SLOT_VAR0);
         nir_emit_vertex(&b, 0);
      }
   }
   nir_pop_if(&b, NULL);

   nir_shader_gather_info(b.shader, b.impl);
   agx_preprocess_nir_g17p(b.shader);
   nir_shader *count = NULL, *rast = NULL, *pre = NULL;
   struct poly_gs_info info;
   CHECK(hk_nir_lower_gs(
      b.shader, &count, &rast, &pre, &info, NULL, HK_GS_RAY_QUERY_NONE,
      hk_gs_side_effects_mode(AGX_CHIP_G17P), NULL, per_vertex));
   CHECK(count && rast && pre);
   CHECK(info.shape == POLY_GS_SHAPE_DYNAMIC_INDEXED);
   nir_validate_shader(b.shader, "GS subgroup append main");
   nir_validate_shader(rast, "GS subgroup append replay");
   nir_validate_shader(count, "GS subgroup append count");

   const bool replay = per_vertex && input != APPEND_ROOT;
   CHECK(count_global_ops_at(b.shader, nir_intrinsic_global_atomic, counter) ==
         !replay);
   CHECK(count_global_ops_at(b.shader, nir_intrinsic_store_global, indices) ==
         (replay ? 0 : 3));
   CHECK(count_global_ops_at(rast, nir_intrinsic_global_atomic, counter) ==
         replay);
   CHECK(count_global_ops_at(rast, nir_intrinsic_store_global, indices) ==
         (replay ? 3 : 0));
   if (!replay) {
      CHECK(!count_global_ops_at(count, nir_intrinsic_global_atomic, counter));
      CHECK(!count_global_ops_at(count, nir_intrinsic_store_global, indices));
   }

   /* Only a shader whose outputs may differ in a replay stores them */
   if (!per_vertex) {
      const bool capture = input != APPEND_ROOT;
      CHECK(info.per_vertex_outputs == 0);
      CHECK(info.per_vertex_stride_B == (capture ? 3 * 16 * 2 : 0));
      CHECK(!capture || !replays_shader(rast));
   }

   printf("GS subgroup append input=%u per_vertex=%u: PASS\n", input,
          per_vertex);
   ralloc_free(b.shader);
   ralloc_free(count);
   ralloc_free(rast);
   ralloc_free(pre);
   return true;
}

/* Under MAIN_IF_INDEPENDENT, an output-feeding atomic followed by an unused
 * atomic must both stay in main, so neither atomic is duplicated or reordered
 * between main and rast. */
static bool
check_dependent_atomic_reorder(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "GS atomic reorder");
   b.shader->info.io_lowered = true;
   b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.vertices_in = 1;
   b.shader->info.gs.vertices_out = 1;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   b.shader->info.outputs_written = VARYING_BIT_POS;

   const uint64_t slot_addr = 0x10006000000ull;
   nir_def *addr = nir_imm_int64(&b, slot_addr);
   nir_def *old = nir_global_atomic(&b, 32, addr, nir_imm_int(&b, 1),
                                    .atomic_op = nir_atomic_op_iadd);
   nir_global_atomic(&b, 32, addr, nir_imm_int(&b, 7),
                     .atomic_op = nir_atomic_op_xchg);
   nir_store_output(&b, nir_vec4(&b, nir_u2f32(&b, old), nir_imm_float(&b, 0),
                                 nir_imm_float(&b, 0), nir_imm_float(&b, 1)),
                    nir_imm_int(&b, 0), .write_mask = 15,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_emit_vertex(&b, 0);

   nir_shader_gather_info(b.shader, b.impl);
   agx_preprocess_nir_g17p(b.shader);

   nir_shader *count = NULL, *rast = NULL, *pre = NULL;
   struct poly_gs_info info;
   CHECK(hk_nir_lower_gs(b.shader, &count, &rast, &pre, &info, NULL,
                         HK_GS_RAY_QUERY_NONE,
                         POLY_GS_SIDE_EFFECTS_MAIN_IF_INDEPENDENT, NULL, false));
   CHECK(!count && rast);
   nir_validate_shader(b.shader, "GS atomic reorder main");
   nir_validate_shader(rast, "GS atomic reorder rast");

   CHECK(count_global_ops_at(b.shader, nir_intrinsic_global_atomic,
                             slot_addr) == 2);
   CHECK(count_intrinsics(rast, nir_intrinsic_global_atomic) == 0);
   CHECK(!replays_shader(rast));

   printf("GS dependent atomic reorder: PASS\n");
   ralloc_free(b.shader);
   ralloc_free(count);
   ralloc_free(rast);
   ralloc_free(pre);
   return true;
}

/* Under MAIN_IF_INDEPENDENT, a shader that reads global, image, or texture
 * memory for its outputs alongside an API write must not run again in rast,
 * where it could observe post-main writes (including lowered buffer-texel 2D
 * fetches and lowered image atomics). */
static bool
check_dependent_mutable_read(unsigned kind)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "GS mutable read");
   b.shader->info.io_lowered = true;
   b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.vertices_in = 1;
   b.shader->info.gs.vertices_out = 1;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   b.shader->info.outputs_written = VARYING_BIT_POS;

   const uint64_t write_addr = 0x10007000000ull;
   nir_def *read_val = NULL;
   if (kind == 3) {
      /* Lowered UBO read (load_global_constant) that may alias a dependent
       * SSBO store to the same address. */
      read_val = nir_load_global_constant(&b, 1, 32,
                                          nir_imm_int64(&b, write_addr),
                                          .align_mul = 4);
      nir_store_global(&b, nir_iadd_imm(&b, read_val, 1),
                       nir_imm_int64(&b, write_addr), .write_mask = 1,
                       .align_mul = 4);
   } else {
      nir_store_global(&b, nir_imm_int(&b, 42), nir_imm_int64(&b, write_addr),
                       .write_mask = 1, .align_mul = 4);

      if (kind == 0) {
         read_val = nir_load_global(&b, 1, 32, nir_imm_int64(&b, write_addr),
                                    .align_mul = 4);
      } else if (kind == 1) {
         nir_def *v = nir_bindless_image_load(
            &b, 4, 32, nir_imm_int64(&b, 0), nir_imm_ivec4(&b, 0, 0, 0, 0),
            nir_imm_int(&b, 0), nir_imm_int(&b, 0),
            .image_dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_uint32);
         read_val = nir_channel(&b, v, 0);
      } else if (kind == 4) {
         /* The root is private, but a pointer stored there may alias the
          * write. Even the vertex output buffer's field offset is unsafe
          * when the base is the root instead of the vertex parameters. */
         nir_def *addr = nir_iadd_imm(
            &b, nir_load_root_agx(&b),
            offsetof(struct poly_vertex_params, output_buffer));
         nir_def *ptr = nir_load_global_constant(&b, 1, 64, addr,
                                                 .align_mul = 8,
                                                 .access = ACCESS_CAN_SPECULATE);
         read_val = nir_load_global_constant(&b, 1, 32, ptr, .align_mul = 4,
                                              .access = ACCESS_CAN_SPECULATE);
      } else {
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
         tex->op = nir_texop_txf;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_uint32;
         tex->coord_components = 2;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                           nir_imm_ivec2(&b, 0, 0));
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         read_val = nir_channel(&b, &tex->def, 0);
      }
   }

   nir_store_output(&b, nir_vec4(&b, nir_u2f32(&b, read_val),
                                 nir_imm_float(&b, 0), nir_imm_float(&b, 0),
                                 nir_imm_float(&b, 1)),
                    nir_imm_int(&b, 0), .write_mask = 15,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_emit_vertex(&b, 0);

   nir_shader_gather_info(b.shader, b.impl);
   agx_preprocess_nir_g17p(b.shader);

   nir_shader *count = NULL, *rast = NULL, *pre = NULL;
   struct poly_gs_info info;
   CHECK(hk_nir_lower_gs(b.shader, &count, &rast, &pre, &info, NULL,
                         HK_GS_RAY_QUERY_NONE,
                         POLY_GS_SIDE_EFFECTS_MAIN_IF_INDEPENDENT, NULL, false));
   CHECK(!count && rast);
   nir_validate_shader(b.shader, "GS mutable read main");
   nir_validate_shader(rast, "GS mutable read rast");

   CHECK(count_global_ops_at(b.shader, nir_intrinsic_store_global,
                             write_addr) == 1);
   CHECK(!replays_shader(rast));

   printf("GS dependent mutable read kind=%u: PASS\n", kind);
   ralloc_free(b.shader);
   ralloc_free(count);
   ralloc_free(rast);
   ralloc_free(pre);
   return true;
}

/* Under explicit POLY_GS_SIDE_EFFECTS_MAIN, an unused atomic alongside a
 * separate SSBO read controlling emission keeps executing once in main, never
 * repeated in count or per-vertex rast. Also verify chip policy selection
 * routes M5 (G17G/G17S/G17C), native AGX3, and AGX2 to MAIN_IF_INDEPENDENT,
 * while G18G stays on REPLAY. */
static bool
check_main_mode_unused_atomic_with_ssbo_read(void)
{
   CHECK(hk_gs_side_effects_mode(AGX_CHIP_G17G) ==
         POLY_GS_SIDE_EFFECTS_MAIN_IF_INDEPENDENT);
   CHECK(hk_gs_side_effects_mode(AGX_CHIP_G17S) ==
         POLY_GS_SIDE_EFFECTS_MAIN_IF_INDEPENDENT);
   CHECK(hk_gs_side_effects_mode(AGX_CHIP_G17C) ==
         POLY_GS_SIDE_EFFECTS_MAIN_IF_INDEPENDENT);
   CHECK(hk_gs_side_effects_mode(AGX_CHIP_G17P) ==
         POLY_GS_SIDE_EFFECTS_MAIN_IF_INDEPENDENT);
   CHECK(hk_gs_side_effects_mode(AGX_CHIP_G13G) ==
         POLY_GS_SIDE_EFFECTS_MAIN_IF_INDEPENDENT);
   CHECK(hk_gs_side_effects_mode(AGX_CHIP_G18G) == POLY_GS_SIDE_EFFECTS_REPLAY);

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "GS MAIN atomic plus SSBO read");
   b.shader->info.io_lowered = true;
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   b.shader->info.outputs_written = VARYING_BIT_POS;

   const uint64_t counter_addr = 0x10008000000ull;
   const uint64_t ssbo_addr = 0x10008100000ull;
   nir_global_atomic(&b, 32, nir_imm_int64(&b, counter_addr),
                     nir_imm_int(&b, 1), .atomic_op = nir_atomic_op_iadd);
   nir_def *flag = nir_load_global(&b, 1, 32, nir_imm_int64(&b, ssbo_addr),
                                   .align_mul = 4);
   nir_push_if(&b, nir_ine_imm(&b, flag, 0));
   for (unsigned i = 0; i < 3; ++i) {
      nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0),
                       .write_mask = 15, .src_type = nir_type_float32,
                       .io_semantics.location = VARYING_SLOT_POS);
      nir_emit_vertex(&b, 0);
   }
   nir_pop_if(&b, NULL);

   nir_shader_gather_info(b.shader, b.impl);
   agx_preprocess_nir_g17p(b.shader);

   nir_shader *count = NULL, *rast = NULL, *pre = NULL;
   struct poly_gs_info info;
   CHECK(hk_nir_lower_gs(b.shader, &count, &rast, &pre, &info, NULL,
                         HK_GS_RAY_QUERY_NONE, POLY_GS_SIDE_EFFECTS_MAIN, NULL, false));
   CHECK(count && rast);
   nir_validate_shader(b.shader, "GS M5 atomic + SSBO read main");
   nir_validate_shader(count, "GS M5 atomic + SSBO read count");
   nir_validate_shader(rast, "GS M5 atomic + SSBO read rast");

   CHECK(count_global_ops_at(b.shader, nir_intrinsic_global_atomic, counter_addr) == 1);
   CHECK(count_global_ops_at(count, nir_intrinsic_global_atomic, counter_addr) == 0);
   CHECK(count_global_ops_at(rast, nir_intrinsic_global_atomic, counter_addr) == 0);

   printf("GS M5 atomic + SSBO read: PASS\n");
   ralloc_free(b.shader);
   ralloc_free(count);
   ralloc_free(rast);
   ralloc_free(pre);
   return true;
}

/* Stripping an unused atomic in replay must also strip fence_mem_to_tex_agx
 * when no atomics remain, so a loop is not kept alive for the fence alone. */
static bool
check_main_side_effects_fence_strip(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "GS fence_mem_to_tex strip");
   b.shader->info.io_lowered = true;
   b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.vertices_in = 1;
   b.shader->info.gs.vertices_out = 1;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   b.shader->info.outputs_written = VARYING_BIT_POS;

   const uint64_t atomic_addr = 0x10009000000ull;
   const uint64_t count_addr = 0x1000a000000ull;
   /* A run-time trip count, so no unroll limit can remove the loop before
    * the GS lowering sees it. */
   nir_def *trips = nir_load_global(&b, 1, 32, nir_imm_int64(&b, count_addr),
                                    .align_mul = 4);
   nir_variable *iter = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_store_var(&b, iter, nir_imm_int(&b, 0), 1);
   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iter);
      nir_break_if(&b, nir_uge(&b, i, trips));
      nir_global_atomic(&b, 32, nir_imm_int64(&b, atomic_addr),
                        nir_imm_int(&b, 1), .atomic_op = nir_atomic_op_iadd);
      nir_fence_mem_to_tex_agx(&b);
      nir_store_var(&b, iter, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0),
                    .write_mask = 15, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_emit_vertex(&b, 0);

   nir_shader_gather_info(b.shader, b.impl);
   agx_preprocess_nir_g17p(b.shader);

   nir_shader *count = NULL, *rast = NULL, *pre = NULL;
   struct poly_gs_info info;
   CHECK(hk_nir_lower_gs(b.shader, &count, &rast, &pre, &info, NULL,
                         HK_GS_RAY_QUERY_NONE,
                         POLY_GS_SIDE_EFFECTS_MAIN_IF_INDEPENDENT, NULL, false));
   CHECK(rast);
   nir_validate_shader(b.shader, "GS fence strip main");
   nir_validate_shader(rast, "GS fence strip rast");

   CHECK(count_intrinsics(b.shader, nir_intrinsic_fence_mem_to_tex_agx) == 1);
   CHECK(has_loop(b.shader));
   CHECK(count_intrinsics(rast, nir_intrinsic_fence_mem_to_tex_agx) == 0);
   CHECK(!has_loop(rast));

   printf("GS main side effects fence strip: PASS\n");
   ralloc_free(b.shader);
   ralloc_free(count);
   ralloc_free(rast);
   ralloc_free(pre);
   return true;
}

/* Under MAIN_IF_INDEPENDENT, a subgroup operation that feeds both a store and
 * an output (e.g. subgroupElect()) must run only in main so both use the same
 * subgroup execution. */
static bool
check_dependent_subgroup(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "GS dependent subgroup");
   b.shader->info.io_lowered = true;
   b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.vertices_in = 1;
   b.shader->info.gs.vertices_out = 1;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_VAR(0);

   const uint64_t write_addr = 0x1000a000000ull;
   nir_def *elected = nir_b2i32(&b, nir_elect(&b, 1));
   nir_store_global(&b, elected, nir_imm_int64(&b, write_addr),
                    .write_mask = 1, .align_mul = 4);
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0),
                    .write_mask = 15, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_store_output(&b, elected, nir_imm_int(&b, 0),
                    .write_mask = 1, .src_type = nir_type_uint32,
                    .io_semantics.location = VARYING_SLOT_VAR0);
   nir_emit_vertex(&b, 0);

   nir_shader_gather_info(b.shader, b.impl);
   agx_preprocess_nir_g17p(b.shader);

   nir_shader *count = NULL, *rast = NULL, *pre = NULL;
   struct poly_gs_info info;
   CHECK(hk_nir_lower_gs(b.shader, &count, &rast, &pre, &info, NULL,
                         HK_GS_RAY_QUERY_NONE,
                         POLY_GS_SIDE_EFFECTS_MAIN_IF_INDEPENDENT, NULL, false));
   CHECK(!count && rast);
   nir_validate_shader(b.shader, "GS dependent subgroup main");
   nir_validate_shader(rast, "GS dependent subgroup rast");

   CHECK(count_global_ops_at(b.shader, nir_intrinsic_store_global,
                             write_addr) == 1);
   CHECK(!replays_shader(rast));

   printf("GS dependent subgroup: PASS\n");
   ralloc_free(b.shader);
   ralloc_free(count);
   ralloc_free(rast);
   ralloc_free(pre);
   return true;
}

/* Under MAIN_IF_INDEPENDENT, a memory barrier that a replay would keep (e.g.
 * memoryBarrierImage() in a store loop) stays in main with the stores. */
static bool
check_dependent_barrier(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "GS dependent barrier");
   b.shader->info.io_lowered = true;
   b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.vertices_in = 1;
   b.shader->info.gs.vertices_out = 1;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   b.shader->info.outputs_written = VARYING_BIT_POS;

   const uint64_t write_addr = 0x1000b000000ull;
   nir_variable *iter = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_store_var(&b, iter, nir_imm_int(&b, 0), 1);
   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iter);
      nir_break_if(&b, nir_uge_imm(&b, i, 1024));
      nir_store_global(&b, i, nir_imm_int64(&b, write_addr),
                       .write_mask = 1, .align_mul = 4);
      nir_barrier(&b, .memory_scope = SCOPE_DEVICE,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_image);
      nir_store_var(&b, iter, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0),
                    .write_mask = 15, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_emit_vertex(&b, 0);

   nir_shader_gather_info(b.shader, b.impl);
   agx_preprocess_nir_g17p(b.shader);

   nir_shader *count = NULL, *rast = NULL, *pre = NULL;
   struct poly_gs_info info;
   CHECK(hk_nir_lower_gs(b.shader, &count, &rast, &pre, &info, NULL,
                         HK_GS_RAY_QUERY_NONE,
                         POLY_GS_SIDE_EFFECTS_MAIN_IF_INDEPENDENT, NULL, false));
   CHECK(rast);
   nir_validate_shader(b.shader, "GS dependent barrier main");
   nir_validate_shader(rast, "GS dependent barrier rast");

   CHECK(count_global_ops_at(b.shader, nir_intrinsic_store_global,
                             write_addr) == 1);
   CHECK(!replays_shader(rast));

   printf("GS dependent barrier: PASS\n");
   ralloc_free(b.shader);
   ralloc_free(count);
   ralloc_free(rast);
   ralloc_free(pre);
   return true;
}

/* Under MAIN_IF_INDEPENDENT, a clustered boolean reduction lowered through the
 * G16G preprocessing path becomes quad_ballot_agx; it too
 * must run only in main so main and rast cannot observe different quads. */
static bool
check_dependent_quad_ballot(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "GS dependent quad_ballot_agx");
   b.shader->info.io_lowered = true;
   b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.vertices_in = 1;
   b.shader->info.gs.vertices_out = 1;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_VAR(0);

   const uint64_t write_addr = 0x1000c000000ull;
   nir_def *cond = nir_ine_imm(&b, nir_load_primitive_id(&b), 0);
   nir_def *reduced = nir_b2i32(
      &b, nir_reduce(&b, cond, .reduction_op = nir_op_ior, .cluster_size = 4));
   nir_store_global(&b, reduced, nir_imm_int64(&b, write_addr),
                    .write_mask = 1, .align_mul = 4);
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0),
                    .write_mask = 15, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_store_output(&b, reduced, nir_imm_int(&b, 0),
                    .write_mask = 1, .src_type = nir_type_uint32,
                    .io_semantics.location = VARYING_SLOT_VAR0);
   nir_emit_vertex(&b, 0);

   nir_shader_gather_info(b.shader, b.impl);
   agx_preprocess_nir_native(b.shader, AGX_CHIP_G16G);
   CHECK(count_intrinsics(b.shader, nir_intrinsic_quad_ballot_agx) == 1);

   nir_shader *count = NULL, *rast = NULL, *pre = NULL;
   struct poly_gs_info info;
   CHECK(hk_nir_lower_gs(b.shader, &count, &rast, &pre, &info, NULL,
                         HK_GS_RAY_QUERY_NONE,
                         POLY_GS_SIDE_EFFECTS_MAIN_IF_INDEPENDENT, NULL, false));
   CHECK(!count && rast);
   nir_validate_shader(b.shader, "GS dependent quad_ballot_agx main");
   nir_validate_shader(rast, "GS dependent quad_ballot_agx rast");

   CHECK(count_global_ops_at(b.shader, nir_intrinsic_store_global,
                             write_addr) == 1);
   CHECK(!replays_shader(rast));

   printf("GS dependent quad_ballot_agx: PASS\n");
   ralloc_free(b.shader);
   ralloc_free(count);
   ralloc_free(rast);
   ralloc_free(pre);
   return true;
}

/* Under MAIN_IF_INDEPENDENT, the probe must see the same post-lower_gs_inputs
 * loop body as the real raster variant, so a loop that fails to unroll after
 * input lowering and keeps an atomic use in raster never retains the atomic in
 * both main and raster. */
static bool
check_dependent_unroll_mismatch(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "GS unroll mismatch");
   b.shader->info.io_lowered = true;
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 1;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_VAR(0);

   const uint64_t atomic_addr = 0x1000d000000ull;
   nir_def *old = nir_global_atomic(&b, 32, nir_imm_int64(&b, atomic_addr),
                                    nir_imm_int(&b, 1),
                                    .atomic_op = nir_atomic_op_iadd);

   /* Bound the loop by load_invocation_id + 32 so agx_preprocess_nir_native()
    * keeps it rolled, while poly_nir_lower_gs_with_options() folds
    * invocation_id to 0 before opt_lowered_gs(). After lower_gs_inputs()
    * expands the per-vertex load, the loop is too large to unroll, so the
    * unreachable reference to the atomic result would stay live in rast. */
   nir_variable *iter = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *acc = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_def *limit = nir_iadd_imm(&b, nir_load_invocation_id(&b), 32);
   nir_store_var(&b, iter, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, acc, nir_imm_int(&b, 0), 1);
   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iter);
      nir_break_if(&b, nir_uge(&b, i, limit));
      nir_def *v = nir_load_per_vertex_input(
         &b, 1, 32, nir_iand_imm(&b, i, 1), nir_imm_int(&b, 0),
         .io_semantics.location = VARYING_SLOT_VAR0,
         .io_semantics.num_slots = 1, .dest_type = nir_type_uint32);
      nir_def *cur = nir_iadd(&b, nir_load_var(&b, acc), v);
      /* Unreachable iteration referencing the atomic result. */
      cur = nir_bcsel(&b, nir_ieq_imm(&b, i, 99), old, cur);
      nir_store_var(&b, acc, cur, 1);
      nir_store_var(&b, iter, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0),
                    .write_mask = 15, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_store_output(&b, nir_load_var(&b, acc), nir_imm_int(&b, 0),
                    .write_mask = 1, .src_type = nir_type_uint32,
                    .io_semantics.location = VARYING_SLOT_VAR0);
   nir_emit_vertex(&b, 0);

   nir_shader_gather_info(b.shader, b.impl);
   agx_preprocess_nir_native(b.shader, AGX_CHIP_G16G);
   CHECK(has_loop(b.shader));

   nir_shader *count = NULL, *rast = NULL, *pre = NULL;
   struct poly_gs_info info;
   CHECK(hk_nir_lower_gs(b.shader, &count, &rast, &pre, &info, NULL,
                         HK_GS_RAY_QUERY_NONE,
                         POLY_GS_SIDE_EFFECTS_MAIN_IF_INDEPENDENT, NULL, false));
   CHECK(!count && rast);
   nir_validate_shader(b.shader, "GS unroll mismatch main");
   nir_validate_shader(rast, "GS unroll mismatch rast");

   unsigned main_atomics =
      count_global_ops_at(b.shader, nir_intrinsic_global_atomic, atomic_addr);
   unsigned rast_atomics =
      count_global_ops_at(rast, nir_intrinsic_global_atomic, atomic_addr);
   CHECK(!replays_shader(rast));
   CHECK(main_atomics == 1 && rast_atomics == 0);

   printf("GS dependent unroll mismatch: PASS\n");
   ralloc_free(b.shader);
   ralloc_free(count);
   ralloc_free(rast);
   ralloc_free(pre);
   return true;
}

static bool
check_no_unlowered_elect(nir_shader *nir)
{
   if (!nir)
      return true;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            CHECK(nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_elect);
         }
      }
   }
   return true;
}

/* The main kernel of a geometry shader as the backend gets it on AGX3B. */
static bool
check_gs_main_compiles_g17p(nir_shader *gs)
{
   gs->info.stage = MESA_SHADER_COMPUTE;
   gs->info.workgroup_size[0] = 32;
   gs->info.workgroup_size[1] = 1;
   gs->info.workgroup_size[2] = 1;
   nir_foreach_block(block, nir_shader_get_entrypoint(gs)) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_geometry_param_buffer_poly ||
             intr->intrinsic == nir_intrinsic_load_vertex_param_buffer_poly) {
            nir_builder lb = nir_builder_at(nir_before_instr(instr));
            nir_def *p = nir_load_preamble(&lb, 1, 64, .base = 176);
            nir_def_replace(&intr->def, p);
         }
      }
   }
   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G17P, .encoding = AGX_ISA_ENCODING_AGX3B},
      .no_preamble = true,
      .has_scratch = true,
   };
   struct agx_shader_part part = {0};
   CHECK(agx_compile_shader_nir(gs, &key, &part));
   CHECK(part.info.uses_ray_traversal && part.info.main_size);
   free(part.binary);
   return true;
}

static bool
check_gen1_gs_rq_compile_g17p(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "GS Gen1 RQ G17P compile");
   b.shader->info.io_lowered = true;
   b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.vertices_in = 1;
   b.shader->info.gs.vertices_out = 1;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   b.shader->info.outputs_written = VARYING_BIT_POS;

   nir_variable *query =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
   query->data.ray_query = true;
   nir_def *rq = &nir_build_deref_var(&b, query)->def;
   nir_def *as = nir_load_global_constant(&b, 1, 64,
      nir_imm_int64(&b, 0x10004000100ull), .align_mul = 8);
   nir_rq_initialize(&b, rq, as, nir_imm_int(&b, 0), nir_imm_int(&b, 255),
      nir_imm_vec3(&b, 0, 0, 0), nir_imm_float(&b, 0),
      nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 9));
   nir_def *hit = nir_rq_proceed(&b, 1, rq);
   nir_if *nif = nir_push_if(&b, hit);
   nir_store_output(&b, nir_vec4(&b, nir_b2f32(&b, hit), nir_imm_float(&b, 0),
                                 nir_imm_float(&b, 0), nir_imm_float(&b, 1)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_emit_vertex(&b, 0);
   nir_pop_if(&b, nif);
   nir_shader_gather_info(b.shader, b.impl);
   agx_preprocess_nir_g17p(b.shader);

   const struct agx_gen1_ray_query_layout rq_layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .context_uniform = 160, .as_table_uniform = 164,
      .launch_header = 0x210000,
      .candidates = true, .graphics_stage = true, .compute_kernel = true,
   };
   nir_shader *count = NULL, *rast = NULL, *pre = NULL;
   struct poly_gs_info info;
   CHECK(hk_nir_lower_gs(b.shader, &count, &rast, &pre, &info, &rq_layout,
                         HK_GS_RAY_QUERY_NONE, POLY_GS_SIDE_EFFECTS_REPLAY,
                         NULL, false));
   CHECK(check_no_unlowered_elect(b.shader));
   CHECK(check_no_unlowered_elect(count));
   CHECK(check_no_unlowered_elect(rast));
   CHECK(check_no_unlowered_elect(pre));

   CHECK(rast != NULL);
   CHECK(check_gs_main_compiles_g17p(b.shader));

   printf("GS Gen1 RQ G17P compile: PASS\n");
   ralloc_free(b.shader);
   ralloc_free(count);
   ralloc_free(rast);
   ralloc_free(pre);
   return true;
}

static bool
is_indexed(nir_src src)
{
   nir_deref_instr *deref = nir_src_as_deref(src);
   return deref && nir_deref_instr_has_indirect(deref);
}

static bool
check_no_indexed_temp(nir_shader *nir)
{
   if (!nir)
      return true;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_deref ||
             intr->intrinsic == nir_intrinsic_store_deref)
            CHECK(!is_indexed(intr->src[0]));
      }
   }
   return true;
}

static nir_def *
indexed_query(nir_builder *b, nir_variable *queries, nir_variable *i)
{
   return &nir_build_deref_array(b, nir_build_deref_var(b, queries),
                                 nir_load_var(b, i))->def;
}

/* A loop counter picks the query. The lowering keeps the state of each query in
 * an array of its own, which the same counter indexes: the main kernel must not
 * reach the backend with those. 17 results are more than
 * AGX_SCRATCH_ARRAY_THRESHOLD_B, so they take the way through scratch. */
static bool
check_gen1_gs_rq_array(unsigned length)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "GS Gen1 RQ array");
   b.shader->info.io_lowered = true;
   b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.vertices_in = 1;
   b.shader->info.gs.vertices_out = 1;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   b.shader->info.outputs_written = VARYING_BIT_POS;

   nir_variable *queries = nir_local_variable_create(
      b.impl, glsl_array_type(glsl_uint64_t_type(), length, 0), "queries");
   queries->data.ray_query = true;
   nir_variable *i = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *sum =
      nir_local_variable_create(b.impl, glsl_uint_type(), "sum");
   nir_def *as = nir_load_global_constant(&b, 1, 64,
      nir_imm_int64(&b, 0x10004000100ull), .align_mul = 8);

   nir_store_var(&b, i, nir_imm_int(&b, 0), 1);
   nir_push_loop(&b);
   nir_break_if(&b, nir_uge_imm(&b, nir_load_var(&b, i), length));
   nir_def *origin = nir_vec3(&b, nir_u2f32(&b, nir_load_var(&b, i)),
                              nir_imm_float(&b, 0), nir_imm_float(&b, 0));
   nir_rq_initialize(&b, indexed_query(&b, queries, i), as,
      nir_imm_int(&b, 1 /* opaque */), nir_imm_int(&b, 255), origin,
      nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 9));
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b,
      nir_rq_proceed(&b, 1, indexed_query(&b, queries, i))));
   nir_pop_loop(&b, NULL);
   nir_store_var(&b, i, nir_iadd_imm(&b, nir_load_var(&b, i), 1), 1);
   nir_pop_loop(&b, NULL);

   nir_store_var(&b, i, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, sum, nir_imm_int(&b, 0), 1);
   nir_push_loop(&b);
   nir_break_if(&b, nir_uge_imm(&b, nir_load_var(&b, i), length));
   nir_def *type = nir_rq_load(&b, 1, 32, indexed_query(&b, queries, i),
      .ray_query_value = nir_ray_query_value_intersection_type,
      .committed = true);
   nir_store_var(&b, sum, nir_iadd(&b, nir_load_var(&b, sum), type), 1);
   nir_store_var(&b, i, nir_iadd_imm(&b, nir_load_var(&b, i), 1), 1);
   nir_pop_loop(&b, NULL);

   nir_def *hits = nir_load_var(&b, sum);
   nir_push_if(&b, nir_ine_imm(&b, hits, 0));
   nir_store_output(&b, nir_vec4(&b, nir_u2f32(&b, hits), nir_imm_float(&b, 0),
                                 nir_imm_float(&b, 0), nir_imm_float(&b, 1)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_emit_vertex(&b, 0);
   nir_pop_if(&b, NULL);
   nir_shader_gather_info(b.shader, b.impl);
   agx_preprocess_nir_g17p(b.shader);

   /* Without a query that is still indexed the rest shows nothing. */
   bool indexed = false;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_rq_initialize)
            indexed |= is_indexed(nir_instr_as_intrinsic(instr)->src[0]);
      }
   }
   CHECK(indexed);

   const struct agx_gen1_ray_query_layout rq_layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .context_uniform = 160, .as_table_uniform = 164,
      .launch_header = 0x210000,
      .candidates = true, .graphics_stage = true, .compute_kernel = true,
   };
   nir_shader *count = NULL, *rast = NULL, *pre = NULL;
   struct poly_gs_info info;
   CHECK(hk_nir_lower_gs(b.shader, &count, &rast, &pre, &info, &rq_layout,
                         HK_GS_RAY_QUERY_NONE, POLY_GS_SIDE_EFFECTS_REPLAY,
                         NULL, false));
   CHECK(rast != NULL);
   CHECK(check_no_indexed_temp(b.shader));
   CHECK(check_no_indexed_temp(count));
   CHECK(check_no_indexed_temp(rast));
   CHECK((b.shader->scratch_size != 0) ==
         (length * 16 > AGX_SCRATCH_ARRAY_THRESHOLD_B));
   CHECK(check_gs_main_compiles_g17p(b.shader));

   printf("GS Gen1 RQ array of %u: PASS\n", length);
   ralloc_free(b.shader);
   ralloc_free(count);
   ralloc_free(rast);
   ralloc_free(pre);
   return true;
}


extern bool hk_nir_lower_ray_queries(struct nir_shader *shader);

/* M1/M2 software ray-query lowering must flatten multi-dimensional ray-query
 * arrays (e.g. q[2][2], q[2][3], q[2][2][2]) to 1D state arrays of size
 * glsl_get_aoa_size(type) for both constant and dynamic indices. */
static bool
check_sw_aoa_ray_queries(void)
{
   /* Case 1: q[2][2] with constant indices */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "sw_rq_aoa_const");
      const struct glsl_type *t =
         glsl_array_type(glsl_array_type(glsl_uint64_t_type(), 2, 0), 2, 0);
      nir_variable *arr = nir_local_variable_create(b.impl, t, "q2x2");
      arr->data.ray_query = true;
      b.shader->info.ray_queries++;

      nir_def *as = nir_imm_int64(&b, 0x100000000ull);
      nir_deref_instr *d01 = nir_build_deref_array_imm(
         &b, nir_build_deref_array_imm(&b, nir_build_deref_var(&b, arr), 0), 1);
      nir_deref_instr *d10 = nir_build_deref_array_imm(
         &b, nir_build_deref_array_imm(&b, nir_build_deref_var(&b, arr), 1), 0);

      nir_rq_initialize(&b, &d01->def, as, nir_imm_int(&b, 1), nir_imm_int(&b, 0xff),
                        nir_imm_vec3(&b, 0, 0, 0), nir_imm_float(&b, 0.001f),
                        nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 100.0f));
      nir_rq_initialize(&b, &d10->def, as, nir_imm_int(&b, 1), nir_imm_int(&b, 0xff),
                        nir_imm_vec3(&b, 1, 0, 0), nir_imm_float(&b, 0.001f),
                        nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 100.0f));
      (void)nir_rq_proceed(&b, 1, &d01->def);
      (void)nir_rq_proceed(&b, 1, &d10->def);
      nir_def *r0 = nir_rq_load(&b, 1, 32, &d01->def, .committed = true,
                                .ray_query_value = nir_ray_query_value_intersection_type);
      nir_def *r1 = nir_rq_load(&b, 1, 32, &d10->def, .committed = true,
                                .ray_query_value = nir_ray_query_value_intersection_type);
      nir_store_global(&b, nir_iadd(&b, r0, r1),
                       nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

      nir_validate_shader(b.shader, "sw aoa const built");
      CHECK(hk_nir_lower_ray_queries(b.shader));
      nir_validate_shader(b.shader, "sw aoa const lowered");
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic)
               CHECK(!nir_intrinsic_is_ray_query(nir_instr_as_intrinsic(instr)->intrinsic));
         }
      }
      ralloc_free(b.shader);
   }

   /* Case 2: q[2][3] with dynamic loop indices & q[2][2][2] 3D array */
   for (int dims = 2; dims <= 3; ++dims) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         dims == 2 ? "sw_rq_aoa_dyn_2d" : "sw_rq_aoa_dyn_3d");
      const struct glsl_type *t = dims == 2
         ? glsl_array_type(glsl_array_type(glsl_uint64_t_type(), 3, 0), 2, 0)
         : glsl_array_type(glsl_array_type(glsl_array_type(glsl_uint64_t_type(), 2, 0), 2, 0), 2, 0);
      const unsigned expect_len = dims == 2 ? 6u : 8u;
      nir_variable *arr = nir_local_variable_create(b.impl, t, "q_aoa");
      arr->data.ray_query = true;
      b.shader->info.ray_queries++;

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *i0 = nir_umod_imm(&b, gid, 2);
      nir_def *i1 = nir_umod_imm(&b, nir_ushr_imm(&b, gid, 1), dims == 2 ? 3 : 2);
      nir_deref_instr *d = nir_build_deref_array(
         &b, nir_build_deref_array(&b, nir_build_deref_var(&b, arr), i0), i1);
      if (dims == 3) {
         nir_def *i2 = nir_umod_imm(&b, nir_ushr_imm(&b, gid, 2), 2);
         d = nir_build_deref_array(&b, d, i2);
      }
      nir_rq_initialize(&b, &d->def, nir_imm_int64(&b, 0x100000000ull),
                        nir_imm_int(&b, 1), nir_imm_int(&b, 0xff),
                        nir_imm_vec3(&b, 0, 0, 0), nir_imm_float(&b, 0.001f),
                        nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 100.0f));
      (void)nir_rq_proceed(&b, 1, &d->def);
      nir_def *r = nir_rq_load(&b, 1, 32, &d->def, .committed = true,
                               .ray_query_value = nir_ray_query_value_intersection_type);
      nir_store_global(&b, r, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

      nir_validate_shader(b.shader, "sw aoa dyn built");
      CHECK(hk_nir_lower_ray_queries(b.shader));
      nir_validate_shader(b.shader, "sw aoa dyn lowered");
      bool saw_len = false;
      nir_foreach_function_temp_variable(v, b.impl) {
         if (glsl_type_is_array(v->type) && glsl_get_length(v->type) == expect_len)
            saw_len = true;
      }
      CHECK(saw_len);
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic)
               CHECK(!nir_intrinsic_is_ray_query(nir_instr_as_intrinsic(instr)->intrinsic));
         }
      }
      ralloc_free(b.shader);
   }
   printf("SW AoA ray queries: PASS\n");
   return true;
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   bool valid = check_atomic_guard(false, HK_GS_RAY_QUERY_NONE, false,
                                   POLY_GS_SIDE_EFFECTS_REPLAY);
   valid &= check_atomic_guard(true, HK_GS_RAY_QUERY_NONE, false,
                               POLY_GS_SIDE_EFFECTS_REPLAY);
   valid &= check_atomic_guard(true, HK_GS_RAY_QUERY_NONE, true,
                               POLY_GS_SIDE_EFFECTS_REPLAY);
   valid &= check_atomic_guard(true, HK_GS_RAY_QUERY_NONE, false,
                               POLY_GS_SIDE_EFFECTS_MAIN_IF_INDEPENDENT);
   valid &= check_atomic_guard(true, HK_GS_RAY_QUERY_NONE, true,
                               POLY_GS_SIDE_EFFECTS_MAIN_IF_INDEPENDENT);
   valid &= check_atomic_guard(false, HK_GS_RAY_QUERY_SW, false,
                               POLY_GS_SIDE_EFFECTS_REPLAY);
   valid &= check_atomic_guard(false, HK_GS_RAY_QUERY_SW, false,
                               POLY_GS_SIDE_EFFECTS_MAIN_IF_INDEPENDENT);
   valid &= check_atomic_guard(false, HK_GS_RAY_QUERY_M5_SW, false,
                               POLY_GS_SIDE_EFFECTS_REPLAY);
   valid &= check_atomic_guard(false, HK_GS_RAY_QUERY_M5_SW, false,
                               POLY_GS_SIDE_EFFECTS_MAIN_IF_INDEPENDENT);
   for (unsigned dynamic = 0; dynamic < 2; ++dynamic)
      valid &= check_split(dynamic);
   valid &= check_main_side_effects(false, false);
   valid &= check_main_side_effects(true, false);
   valid &= check_main_side_effects(true, true);
   for (unsigned input = 0; input < APPEND_INPUTS; ++input) {
      valid &= check_gs_subgroup_append(input, false);
      valid &= check_gs_subgroup_append(input, true);
   }
   valid &= check_dependent_atomic_reorder();
   for (unsigned kind = 0; kind < 5; ++kind)
      valid &= check_dependent_mutable_read(kind);
   valid &= check_main_mode_unused_atomic_with_ssbo_read();
   valid &= check_main_side_effects_fence_strip();
   valid &= check_dependent_subgroup();
   valid &= check_dependent_barrier();
   valid &= check_dependent_quad_ballot();
   valid &= check_dependent_unroll_mismatch();
   valid &= check_gen1_gs_rq_compile_g17p();
   valid &= check_gen1_gs_rq_array(3);
   valid &= check_gen1_gs_rq_array(17);
   valid &= check_sw_aoa_ray_queries();
   glsl_type_singleton_decref();
   return valid ? 0 : 1;
}
