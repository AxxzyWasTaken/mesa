/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_nir_lower_gs.h"
#include "hk_nir_ray_tracing.h"
#include "aurora/compiler/agx_nir_gen1_ray_query.h"
#include "compiler/nir/nir_builder.h"
#include "poly/geometry.h"
#include "poly/nir/poly_nir.h"

bool
hk_nir_lower_gs_ex(nir_shader *gs, nir_shader **count, nir_shader **rast,
                   nir_shader **rast_sw, nir_shader **pre_gs,
                   struct poly_gs_info *info,
                   const struct agx_gen1_ray_query_layout *rq_layout,
                   enum hk_gs_ray_query_mode sw_ray_queries,
                   enum poly_gs_side_effects side_effects,
                   poly_nir_remove_dead_fn remove_dead, bool per_vertex)
{
   /* rq_layout is supplied only by the G17P native ray-query profile. */
   assert(!(rq_layout && sw_ray_queries != HK_GS_RAY_QUERY_NONE));
   poly_nir_lower_gs_with_options(
      gs, count, rast, pre_gs, info,
      rq_layout != NULL || sw_ray_queries != HK_GS_RAY_QUERY_NONE,
      side_effects, remove_dead, per_vertex);

   if (rast_sw && *rast) {
      *rast_sw = nir_shader_clone(NULL, *rast);
      if (!*rast_sw)
         return false;
   }

   /* Software traversals (AGX2/generic and M5) work in every stage, so each
    * variant lowers its own queries. Poly has stripped the API stores and
    * atomics a variant must not repeat, and with them every query only those
    * fed, before the traversal loop exists. Lowered first, that loop is
    * control flow Poly cannot delete: an atomic whose result only guards a
    * query stays in the main kernel of a replayed GS, and a first-invocation
    * compare-and-swap then runs twice (binding_model.mutable_descriptor.single.
    * acceleration_structure_khr.*.geom: 30 cases).
    */
   if (sw_ray_queries != HK_GS_RAY_QUERY_NONE) {
      nir_shader *variants[] = {gs, count ? *count : NULL, *rast,
                                rast_sw ? *rast_sw : NULL,
                                pre_gs ? *pre_gs : NULL};
      for (unsigned i = 0; i < ARRAY_SIZE(variants); ++i) {
         nir_shader *nir = variants[i];
         if (!nir)
            continue;

         nir_opt_ray_queries(nir);
         nir_remove_dead_variables(nir, nir_var_function_temp | nir_var_shader_temp,
                                    NULL);
         nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
         if (!nir->info.ray_queries)
            continue;

         if (sw_ray_queries == HK_GS_RAY_QUERY_M5_SW) {
            nir_opt_ray_query_ranges(nir);
            hk_nir_lower_m5_ray_queries(nir, NULL);
         } else {
            nir_opt_ray_query_ranges(nir);
            hk_nir_lower_ray_queries(nir);
         }
         nir->info.ray_queries = 0;
      }

      return true;
   }

   if (!rq_layout)
      return true;

   /* Poly clones the GS for rasterization and changes its stage to VERTEX.
    * Native queries must be lowered after that split: the pre-raster/count
    * shaders use the CDM query context, while the raster replay uses the
    * graphics context. Lowering before Poly bakes the CDM ABI into the vertex
    * replay, including a two-component context load where graphics needs four.
    * It also lets Poly strip query-internal global stores as GS side effects.
    */
   struct agx_gen1_ray_query_layout cdm_layout = *rq_layout;
   cdm_layout.graphics_stage = false;
   nir_shader *variants[] = {gs, count ? *count : NULL, *rast,
                             rast_sw ? *rast_sw : NULL};
   for (unsigned i = 0; i < ARRAY_SIZE(variants); ++i) {
      nir_shader *nir = variants[i];
      if (!nir)
         continue;

      nir_opt_ray_queries(nir);
      agx_nir_opt_gen1_candidate_type(nir);
      nir_remove_dead_variables(nir, nir_var_function_temp | nir_var_shader_temp,
                                 NULL);
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      if (!nir->info.ray_queries)
         continue;

      nir_opt_ray_query_ranges(nir);
      const struct agx_gen1_ray_query_layout *use_layout =
         (i == 3) ? &cdm_layout : rq_layout;
      if (!agx_nir_lower_gen1_ray_query_late(nir, use_layout))
         return false;
   }

   return true;
}

bool
hk_nir_lower_gs(nir_shader *gs, nir_shader **count, nir_shader **rast,
                nir_shader **pre_gs, struct poly_gs_info *info,
                const struct agx_gen1_ray_query_layout *rq_layout,
                enum hk_gs_ray_query_mode sw_ray_queries,
                enum poly_gs_side_effects side_effects,
                poly_nir_remove_dead_fn remove_dead, bool per_vertex)
{
   return hk_nir_lower_gs_ex(gs, count, rast, NULL, pre_gs, info, rq_layout,
                             sw_ray_queries, side_effects, remove_dead,
                             per_vertex);
}

struct hk_gs_rast_sw_state {
   uint32_t vp_root_offset_B;
   uint64_t outputs_written;
};

static nir_def *
hk_load_conservative_vp(nir_builder *b, uint32_t vp_root_offset_B)
{
   nir_def *addr = nir_iadd_imm(b, nir_load_root_agx(b), vp_root_offset_B);
   return nir_load_global_constant(b, 1, 64, addr, .align_mul = 8,
                                   .access = ACCESS_CAN_SPECULATE);
}

static nir_def *
hk_load_index_from_vp(nir_builder *b, nir_def *vp, nir_def *id)
{
   nir_def *index_size = nir_load_global_constant(
      b, 1, 32,
      nir_iadd_imm(b, vp, offsetof(struct poly_vertex_params, index_size_B)),
      .align_mul = 4);
   nir_def *pulled;
   nir_push_if(b, nir_ine_imm(b, index_size, 0));
   {
      nir_def *ib = nir_load_global_constant(
         b, 1, 64,
         nir_iadd_imm(b, vp, offsetof(struct poly_vertex_params, index_buffer)),
         .align_mul = 8);
      nir_def *range_el = nir_load_global_constant(
         b, 1, 32,
         nir_iadd_imm(
            b, vp, offsetof(struct poly_vertex_params, index_buffer_range_el)),
         .align_mul = 4);
      nir_def *oob = nir_uge(b, id, range_el);
      nir_def *safe_id = nir_bcsel(b, oob, nir_imm_int(b, 0), id);
      nir_def *el4, *el12;
      nir_push_if(b, nir_ieq_imm(b, index_size, 4));
      {
         nir_def *a4 =
            nir_iadd(b, ib, nir_ishl_imm(b, nir_u2u64(b, safe_id), 2));
         el4 = nir_load_global_constant(b, 1, 32, a4, .align_mul = 4);
      }
      nir_push_else(b, NULL);
      {
         nir_def *el2, *el1;
         nir_push_if(b, nir_ieq_imm(b, index_size, 2));
         {
            nir_def *a2 =
               nir_iadd(b, ib, nir_ishl_imm(b, nir_u2u64(b, safe_id), 1));
            el2 = nir_u2u32(
               b, nir_load_global_constant(b, 1, 16, a2, .align_mul = 2));
         }
         nir_push_else(b, NULL);
         {
            nir_def *a1 = nir_iadd(b, ib, nir_u2u64(b, safe_id));
            el1 = nir_u2u32(
               b, nir_load_global_constant(b, 1, 8, a1, .align_mul = 1));
         }
         nir_pop_if(b, NULL);
         el12 = nir_if_phi(b, el2, el1);
      }
      nir_pop_if(b, NULL);
      nir_def *el = nir_if_phi(b, el4, el12);
      pulled = nir_bcsel(b, oob, nir_imm_int(b, 0), el);
   }
   nir_pop_if(b, NULL);
   return nir_if_phi(b, pulled, id);
}

static bool
lower_gs_rast_sw_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct hk_gs_rast_sw_state *st = data;
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_vertex_id:
   case nir_intrinsic_load_raw_vertex_id:
   case nir_intrinsic_load_vertex_id_zero_base: {
      nir_def *vp = hk_load_conservative_vp(b, st->vp_root_offset_B);
      nir_def *id = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
      nir_def_replace(&intr->def, hk_load_index_from_vp(b, vp, id));
      return true;
   }

   case nir_intrinsic_load_instance_id: {
      nir_def *inst = nir_channel(b, nir_load_global_invocation_id(b, 32), 1);
      nir_def_replace(&intr->def, inst);
      return true;
   }

   case nir_intrinsic_store_output: {
      nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
      nir_def *vp = hk_load_conservative_vp(b, st->vp_root_offset_B);
      nir_def *out_buf = nir_load_global_constant(
         b, 1, 64,
         nir_iadd_imm(b, vp,
                      offsetof(struct poly_vertex_params, output_buffer)),
         .align_mul = 8);
      nir_def *nr_verts = nir_load_global_constant(
         b, 1, 32,
         nir_iadd_imm(b, vp,
                      offsetof(struct poly_vertex_params, verts_per_instance)),
         .align_mul = 4);
      nir_def *gid = nir_load_global_invocation_id(b, 32);
      nir_def *linear_id = nir_iadd(
         b, nir_imul(b, nir_channel(b, gid, 1), nr_verts),
         nir_channel(b, gid, 0));

      const unsigned stride_slots = util_bitcount64(st->outputs_written);
      nir_def *slot_offs;
      if (nir_src_is_const(intr->src[1])) {
         unsigned loc = sem.location + nir_src_as_uint(intr->src[1]);
         slot_offs = nir_imm_int(
            b, util_bitcount64(st->outputs_written & BITFIELD64_MASK(loc)));
      } else {
         nir_def *loc = nir_iadd_imm(b, intr->src[1].ssa, sem.location);
         nir_def *below =
            nir_iadd_imm(b, nir_ishl(b, nir_imm_int64(b, 1), loc), -1);
         nir_def *masked = nir_iand_imm(b, below, st->outputs_written);
         slot_offs = nir_iadd(
            b, nir_bit_count(b, nir_unpack_64_2x32_split_x(b, masked)),
            nir_bit_count(b, nir_unpack_64_2x32_split_y(b, masked)));
      }
      nir_def *el =
         nir_iadd(b, nir_imul_imm(b, linear_id, stride_slots), slot_offs);
      nir_def *byte_offs = nir_iadd_imm(
         b, nir_ishl_imm(b, nir_u2u64(b, el), 4),
         nir_intrinsic_component(intr) * 4);
      nir_def *addr = nir_iadd(b, out_buf, byte_offs);

      assert(nir_src_bit_size(intr->src[0]) <= 32);
      nir_store_global(b, nir_u2u32(b, intr->src[0].ssa), addr,
                       .write_mask = nir_intrinsic_write_mask(intr),
                       .align_mul = 4);
      nir_instr_remove(&intr->instr);
      return true;
   }

   default:
      return false;
   }
}

bool
hk_nir_lower_gs_rast_sw(nir_shader *rast_sw, uint32_t vp_root_offset_B)
{
   struct hk_gs_rast_sw_state st = {
      .vp_root_offset_B = vp_root_offset_B,
      .outputs_written = rast_sw->info.outputs_written,
   };
   bool progress = nir_shader_intrinsics_pass(
      rast_sw, lower_gs_rast_sw_instr, nir_metadata_none, &st);
   rast_sw->info.stage = MESA_SHADER_COMPUTE;
   memset(&rast_sw->info.cs, 0, sizeof(rast_sw->info.cs));
   rast_sw->xfb_info = NULL;
   return progress;
}

/* Expand deferred conservative-rasterization outputs in the terminal block of
 * the rasterization vertex shader. Keeping the dilation loops to position and
 * barycentric weights avoids carrying up to 31 interpolated varyings live
 * across the polygon emission loops and eliminates vertex scratch spills. */
void
hk_nir_conservative_expand_outputs(nir_shader *rast,
                                   const struct poly_passthrough_gs_key *key,
                                   unsigned vertices_out)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(rast);
   nir_block *last = nir_impl_last_block(impl);
   nir_def *weights = NULL, *nopersp = NULL;

   nir_foreach_instr_safe(instr, last) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_store_output)
         continue;
      const unsigned loc = nir_intrinsic_io_semantics(intr).location;
      if (loc == VARYING_SLOT_VAR0) {
         weights = intr->src[0].ssa;
         nir_instr_remove(instr);
      } else if (loc == VARYING_SLOT_VAR1 && (key->barycentrics & 2)) {
         nopersp = intr->src[0].ssa;
         nir_instr_remove(instr);
      }
   }

   assert(weights && weights->num_components == 4);
   assert(!(key->barycentrics & 2) || (nopersp && nopersp->num_components == 2));

   nir_builder b = nir_builder_at(nir_after_impl(impl));
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *k0 = nir_channel(&b, weights, 0);
   nir_def *k1 = nir_channel(&b, weights, 1);
   nir_def *k2 = nir_channel(&b, weights, 2);
   nir_def *deg_v = nir_channel(&b, weights, 3);
   nir_def *is_deg = nir_ult_imm(&b, deg_v, 3);

   nir_def *gp = nir_load_geometry_param_buffer_poly(&b);
   nir_def *flat_outputs = nir_load_global(
      &b, 1, 64,
      nir_iadd_imm(&b, gp, offsetof(struct poly_geometry_params, flat_outputs)),
      .align_mul = 8);
   nir_def *provoking_last = nir_i2b(&b, nir_load_provoking_last(&b));

   const unsigned step = key->prim == MESA_PRIM_TRIANGLES_ADJACENCY ? 2 : 1;
   const uint64_t inputs =
      key->outputs & ~(VARYING_BIT_BOUNDING_BOX0 | VARYING_BIT_BOUNDING_BOX1);
   const uint64_t outputs =
      (inputs | (key->primitive_id ? VARYING_BIT_PRIMITIVE_ID : 0)) &
      ~VARYING_BIT_PSIZ;

   u_foreach_bit64(loc, outputs) {
      if (loc == VARYING_SLOT_POS)
         continue;

      const unsigned comps = hk_conservative_components(key, loc);
      const nir_alu_type type = key->output_types[loc];

      if (loc == VARYING_SLOT_PRIMITIVE_ID && key->primitive_id) {
         nir_def *val = hk_conservative_load_input(&b, key, loc, zero);
         nir_store_output(&b, val, zero, .src_type = type, .component = 0,
                          .io_semantics.location = VARYING_SLOT_PRIMITIVE_ID,
                          .io_semantics.num_slots = 1);
         continue;
      }

      nir_def *v[3];
      for (unsigned i = 0; i < 3; ++i)
         v[i] = hk_conservative_load_input(&b, key, loc, nir_imm_int(&b, i * step));

      nir_def *flat = nir_bcsel(&b, provoking_last, v[2], v[0]);
      nir_def *deg_val = nir_bcsel(&b, nir_ieq_imm(&b, deg_v, 0), v[0],
                                   nir_bcsel(&b, nir_ieq_imm(&b, deg_v, 1), v[1], v[2]));
      nir_def *interp = NULL;
      if (loc != VARYING_SLOT_LAYER && loc != VARYING_SLOT_VIEWPORT &&
          loc != VARYING_SLOT_PRIMITIVE_ID &&
          nir_alu_type_get_type_size(type) == 32) {
         interp = nir_fadd(&b,
                           nir_fadd(&b, nir_fmul(&b, v[0], k0),
                                    nir_fmul(&b, v[1], k1)),
                           nir_fmul(&b, v[2], k2));
      }

      for (unsigned c = 0; c < comps; ++c) {
         unsigned component = c;
         const unsigned slot = hk_conservative_output_slot(key, loc, &component);
         nir_def *channel = nir_channel(&b, flat, c);
         if (interp) {
            nir_def *is_flat = nir_ine_imm(
               &b, nir_iand_imm(&b, flat_outputs, BITFIELD64_BIT(slot)), 0);
            channel = nir_bcsel(&b, is_flat, channel, nir_channel(&b, interp, c));
         }
         channel = nir_bcsel(&b, is_deg, nir_channel(&b, deg_val, c), channel);
         nir_store_output(&b, channel, zero, .src_type = type,
                          .component = component, .io_semantics.location = slot,
                          .io_semantics.num_slots = 1);
      }
   }

   if (key->barycentrics & 1) {
      nir_store_output(&b, nir_vec2(&b, k0, k1), zero, .write_mask = 0x3,
                       .src_type = nir_type_float32,
                       .io_semantics.location = POLY_BARYCENTRIC_SLOT,
                       .io_semantics.num_slots = 1);
   }
   if (key->barycentrics & 2) {
      nir_store_output(&b, nopersp, zero, .write_mask = 0x3,
                       .src_type = nir_type_float32,
                       .io_semantics.location = POLY_BARYCENTRIC_NOPERSPECTIVE_SLOT,
                       .io_semantics.num_slots = 1);
   }

   poly_nir_lower_gs_rast_inputs(rast, key->prim, vertices_out,
                                 key->vertex_indices, step);

   uint64_t written = hk_conservative_outputs_written(key, outputs) & ~VARYING_BIT_PSIZ;
   if (key->vertex_indices)
      written |= BITFIELD64_BIT(POLY_VERTEX_INDEX_SLOT);
   if (key->barycentrics & 1)
      written |= BITFIELD64_BIT(POLY_BARYCENTRIC_SLOT);
   if (key->barycentrics & 2)
      written |= BITFIELD64_BIT(POLY_BARYCENTRIC_NOPERSPECTIVE_SLOT);
   rast->info.outputs_written = written;
   nir_progress(true, impl, nir_metadata_none);
}
