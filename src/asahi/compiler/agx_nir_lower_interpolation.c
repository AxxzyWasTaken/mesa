/*
 * Copyright 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "compiler/shader_enums.h"
#include "agx_compile.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_builder_opcodes.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"

/*
 * In AGX, the values of fragment shader inputs are represented as coefficient
 * vectors <A, B, C>, which are dotted with <x, y, 1> to perform interpolation.
 * x and y are relative to the tile. In other words, A and B are the
 * screen-space partial derivatives of the input, and C is the value at the
 * corner of the tile.
 *
 * For some interpolation modes, the dot product happens in the iterator
 * hardware. Other modes are implemented in this file, by lowering to math on
 * the coefficient vectors.
 */

/* XXX: It's not clear what this is for, but seems necessary */
static nir_def *
cf_valid(nir_builder *b, nir_def *cf)
{
   nir_def *bit = nir_ieq_imm(b, nir_iand_imm(b, nir_channel(b, cf, 0), 1), 0);

   /* XXX: Apple's compiler actually checks that the significand is nonzero and
    * the exponent is 0 or 1. This is probably a typo -- it doesn't make any
    * logical sense.  Presumably they just meant to check for denorms, so let's
    * do that. Either way the tests pass.
    */
   nir_def *cf01 = nir_trim_vector(b, cf, 2);

   /* Reduce the per-channel check to one boolean: interpolate_at_offset
    * selects a scalar with it. A vec2 condition made bcsel produce a vec2,
    * which nir_vec hid for wider loads but a single-component
    * interpolateAtSample/Offset result stored it as-is and failed NIR
    * validation (pipeline.*.misc.interpolate_at_sample_no_sample_shading).
    */
   return nir_ior(b, bit, nir_ball(b, nir_fisnormal(b, cf01)));
}

static nir_def *
cf_constant_marker(nir_builder *b, nir_def *cf)
{
   /* Native HAL200 constant planes store unscaled C, with a nonzero
    * significand and exponent 0 or 1 in A. Test the native marker directly
    * so an ordinary coefficient with its low bit set remains a plane. */
   nir_def *a = nir_channel(b, cf, 0);
   nir_def *exponent_small =
      nir_ult_imm(b, nir_iand_imm(b, a, 0x7f800000), 0x01000000);
   nir_def *significand = nir_ine_imm(b, nir_iand_imm(b, a, 0x007fffff), 0);
   return nir_iand(b, exponent_small, significand);
}

static nir_def *
interpolate_at_offset(nir_builder *b, nir_def *cf, nir_def *offset,
                      bool perspective, bool native)
{
   /* Get the coordinate of the pixel within the tile */
   nir_def *pixel_coords = nir_load_pixel_coord(b);
   nir_def *tile_offs = nir_umod_imm(b, pixel_coords, 32);

   /* Convert to float, getting the center of the pixel */
   nir_def *center = nir_fadd_imm(b, nir_u2f32(b, tile_offs), 0.5);

   /* Calculate the location to interpolate. offset is defined relative to the
    * center of the pixel and is a float.
    */
   nir_def *pos = nir_fadd(b, center, nir_f2f32(b, offset));

   /* Interpolate with the given coefficients */
   nir_def *interp = nir_ffma_weak(b, nir_channel(b, pos, 1), nir_channel(b, cf, 1),
                                   nir_channel(b, cf, 2));

   interp = nir_ffma_weak(b, nir_channel(b, pos, 0), nir_channel(b, cf, 0), interp);

   /* Divide by RHW. This load will be lowered recursively. */
   if (perspective) {
      nir_def *bary = nir_load_barycentric_at_offset(
         b, 32, offset, .interp_mode = INTERP_MODE_NOPERSPECTIVE);

      nir_def *rhw = nir_load_interpolated_input(
         b, 1, 32, bary, nir_imm_int(b, 0), .component = 3,
         .io_semantics = {
            .location = VARYING_SLOT_POS,
            .num_slots = 1,
         });

      interp = nir_fdiv(b, interp, rhw);
   }

   if (native)
      return nir_bcsel(b, cf_constant_marker(b, cf), nir_channel(b, cf, 2),
                       interp);

   /* Replace invalid interpolations with the constant channel */
   return nir_bcsel(b, cf_valid(b, cf), interp, nir_channel(b, cf, 2));
}

static nir_def *
interpolate_flat(nir_builder *b, nir_def *coefficients)
{
   /* Same value anywhere, so just take the constant (affine) component. For
    * triangle fans with the first provoking vertex, the CF layout is slightly
    * different. I am unsure why, but Apple does the same and the bcsel is
    * required for corrctness.
    */
   return nir_bcsel(b, nir_load_is_first_fan_agx(b),
                    nir_channel(b, coefficients, 1),
                    nir_channel(b, coefficients, 2));
}

static nir_def *
interpolate_flat_explicit(nir_builder *b, nir_def *coefficients,
                          unsigned vertex)
{
   /* Logical vertex `vertex` maps to hardware vertex `(provoking + vertex) % 3`
    * in agx_link_varyings_vs_fs(). AGX_SHADE_MODEL_FLAT_VERTEX_1 stores the
    * flat value in coefficient B (channel 1), while FLAT_VERTEX_0 and
    * FLAT_VERTEX_2 store it in C (channel 2).
    */
   assert(vertex < 3);

   nir_def *use_b;
   if (vertex == 0) {
      /* (provoking + 0) % 3 == 1  <=>  provoking == 1 */
      use_b = nir_load_is_first_fan_agx(b);
   } else if (vertex == 1) {
      /* (provoking + 1) % 3 == 1  <=>  provoking == 0 */
      nir_def *is_fan = nir_load_is_first_fan_agx(b);
      nir_def *is_last = nir_ine_imm(b, nir_load_provoking_last(b), 0);
      use_b = nir_inot(b, nir_ior(b, is_fan, is_last));
   } else {
      /* (provoking + 2) % 3 == 1  <=>  provoking == 2 */
      use_b = nir_ine_imm(b, nir_load_provoking_last(b), 0);
   }

   return nir_bcsel(b, use_b, nir_channel(b, coefficients, 1),
                    nir_channel(b, coefficients, 2));
}

static bool
is_barycentric_coord_intrinsic(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_load_barycentric_coord_pixel:
   case nir_intrinsic_load_barycentric_coord_centroid:
   case nir_intrinsic_load_barycentric_coord_sample:
   case nir_intrinsic_load_barycentric_coord_at_sample:
   case nir_intrinsic_load_barycentric_coord_at_offset:
      return true;
   default:
      return false;
   }
}

static bool
is_per_vertex_input_intrinsic(nir_intrinsic_op op)
{
   return op == nir_intrinsic_load_input_vertex ||
          op == nir_intrinsic_load_per_vertex_input;
}

static nir_def *
lower_barycentric_coord(nir_builder *b, nir_intrinsic_instr *intr)
{
   bool perspective =
      nir_intrinsic_interp_mode(intr) != INTERP_MODE_NOPERSPECTIVE;
   enum glsl_interp_mode mode =
      perspective ? INTERP_MODE_SMOOTH : INTERP_MODE_NOPERSPECTIVE;
   gl_varying_slot slot =
      perspective ? AGX_BARYCENTRIC_PERSP_SLOT : AGX_BARYCENTRIC_LINEAR_SLOT;

   nir_def *bary;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_barycentric_coord_pixel:
      bary = nir_load_barycentric_pixel(b, 32, .interp_mode = mode);
      break;
   case nir_intrinsic_load_barycentric_coord_centroid:
      bary = nir_load_barycentric_centroid(b, 32, .interp_mode = mode);
      break;
   case nir_intrinsic_load_barycentric_coord_sample:
      bary = nir_load_barycentric_sample(b, 32, .interp_mode = mode);
      break;
   case nir_intrinsic_load_barycentric_coord_at_sample:
      bary = nir_load_barycentric_at_sample(b, 32, intr->src[0].ssa,
                                            .interp_mode = mode);
      break;
   case nir_intrinsic_load_barycentric_coord_at_offset:
      bary = nir_load_barycentric_at_offset(b, 32, intr->src[0].ssa,
                                            .interp_mode = mode);
      break;
   default:
      UNREACHABLE("not a barycentric coord intrinsic");
   }

   /* Hardware AGX_COEFFICIENT_SOURCE_BARYCENTRIC_COORD provides 2 components
    * (u, v); reconstruct the third weight as (1 - u - v). For at_offset, the
    * emitted load_interpolated_input is lowered immediately on the next
    * iteration of nir_shader_lower_instructions().
    */
   nir_def *uv = nir_load_interpolated_input(
      b, 2, 32, bary, nir_imm_int(b, 0),
      .component = 0,
      .dest_type = nir_type_float32,
      .io_semantics = {
         .location = slot,
         .num_slots = 1,
      });

   nir_def *u = nir_channel(b, uv, 0);
   nir_def *v = nir_channel(b, uv, 1);
   nir_def *w = nir_fsub(b, nir_fsub(b, nir_imm_float(b, 1.0f), u), v);
   nir_def *res = nir_vec3(b, u, v, w);
   return nir_f2fN(b, res, intr->def.bit_size);
}

static nir_def *
lower_per_vertex_channel(nir_builder *b, nir_intrinsic_instr *load,
                         unsigned channel)
{
   nir_src *vtx_src = &load->src[0];
   nir_def *offset = nir_get_io_offset_src(load)->ssa;
   unsigned comp = nir_intrinsic_component(load) + channel;
   nir_io_semantics sem = nir_intrinsic_io_semantics(load);

   nir_def *val;
   if (nir_src_is_const(*vtx_src)) {
      unsigned v = nir_src_as_uint(*vtx_src);
      if (v >= 3)
         v = 0;

      nir_def *cf = nir_load_coefficients_agx(
         b, offset, .component = comp, .interp_mode = INTERP_MODE_FLAT,
         .flags = v + 1, .io_semantics = sem);
      val = interpolate_flat_explicit(b, cf, v);
   } else {
      nir_def *vals[3];
      for (unsigned v = 0; v < 3; ++v) {
         nir_def *cf = nir_load_coefficients_agx(
            b, offset, .component = comp, .interp_mode = INTERP_MODE_FLAT,
            .flags = v + 1, .io_semantics = sem);
         vals[v] = interpolate_flat_explicit(b, cf, v);
      }

      nir_def *vtx = vtx_src->ssa;
      val = nir_bcsel(b, nir_ieq_imm(b, vtx, 0), vals[0],
                      nir_bcsel(b, nir_ieq_imm(b, vtx, 1), vals[1], vals[2]));
   }

   if (val->bit_size != load->def.bit_size) {
      assert(load->def.bit_size == 16 && val->bit_size == 32);

      val = nir_convert_to_bit_size(
         b, val, nir_alu_type_get_base_type(nir_intrinsic_dest_type(load)),
         load->def.bit_size);
   }

   return val;
}

static enum glsl_interp_mode
interp_mode_for_load(nir_intrinsic_instr *load)
{
   if (load->intrinsic == nir_intrinsic_load_input)
      return INTERP_MODE_FLAT;
   else
      return nir_intrinsic_interp_mode(nir_src_as_intrinsic(load->src[0]));
}

static bool
needs_lower(const nir_instr *instr, UNUSED const void *_)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);

   if (is_barycentric_coord_intrinsic(load->intrinsic) ||
       is_per_vertex_input_intrinsic(load->intrinsic))
      return true;

   /* at_offset barycentrics need to be lowered */
   if (load->intrinsic == nir_intrinsic_load_interpolated_input) {
      return (nir_src_as_intrinsic(load->src[0])->intrinsic ==
              nir_intrinsic_load_barycentric_at_offset);
   }

   /* Flat shading always lowered */
   return (load->intrinsic == nir_intrinsic_load_input);
}

static nir_def *
interpolate_channel(nir_builder *b, nir_intrinsic_instr *load,
                    unsigned channel, bool layer_as_varying)
{
   nir_def *coefficients = nir_load_coefficients_agx(
      b, nir_get_io_offset_src(load)->ssa,
      .component = nir_intrinsic_component(load) + channel,
      .interp_mode = interp_mode_for_load(load),
      .io_semantics = nir_intrinsic_io_semantics(load));

   if (load->intrinsic == nir_intrinsic_load_input) {
      nir_def *flat;

      if (nir_intrinsic_io_semantics(load).location == VARYING_SLOT_LAYER &&
          !layer_as_varying)
         flat = nir_load_layer_id(b);
      else
         flat = interpolate_flat(b, coefficients);

      /* A coefficient register is 32-bit, but storageInputOutput16 permits a
       * logical 16-bit fragment input.  agx_nir_lower_uvs.c widened the value
       * type-correctly before ST_VARY, so narrow it back the same way here.
       * The interpolated path does its own narrowing in agx_compile.c; this is
       * the flat half of the same contract.
       */
      if (flat->bit_size != load->def.bit_size) {
         assert(load->def.bit_size == 16 && flat->bit_size == 32);

         flat = nir_convert_to_bit_size(
            b, flat, nir_alu_type_get_base_type(nir_intrinsic_dest_type(load)),
            load->def.bit_size);
      }

      return flat;
   } else {
      nir_intrinsic_instr *bary = nir_src_as_intrinsic(load->src[0]);

      nir_def *interp = interpolate_at_offset(
         b, coefficients, bary->src[0].ssa,
         nir_intrinsic_interp_mode(bary) != INTERP_MODE_NOPERSPECTIVE,
         layer_as_varying);

      return nir_f2fN(b, interp, load->def.bit_size);
   }
}

static nir_def *
lower(nir_builder *b, nir_instr *instr, void *data)
{
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   const bool layer_as_varying = *(const bool *)data;

   if (is_barycentric_coord_intrinsic(intr->intrinsic))
      return lower_barycentric_coord(b, intr);

   /* Each component is loaded separated */
   nir_def *values[NIR_MAX_VEC_COMPONENTS] = {NULL};
   for (unsigned i = 0; i < intr->def.num_components; ++i) {
      if (is_per_vertex_input_intrinsic(intr->intrinsic))
         values[i] = lower_per_vertex_channel(b, intr, i);
      else
         values[i] = interpolate_channel(b, intr, i, layer_as_varying);
   }

   return nir_vec(b, values, intr->def.num_components);
}

bool
agx_nir_lower_interpolation(nir_shader *s, bool layer_as_varying)
{
   assert(s->info.stage == MESA_SHADER_FRAGMENT);

   return nir_shader_lower_instructions(s, needs_lower, lower,
                                        &layer_as_varying);
}
