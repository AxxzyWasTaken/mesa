/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* If the outputs of a geometry shader with side effects depend on memory, the
 * main kernel stores them and the raster variant loads them, so that the side
 * effects happen once. Lower such shaders, fill in the IDs of every primitive
 * of a draw, and keep what the main kernel stores. The raster variant must then
 * give each vertex the outputs that its primitive has emitted for it, and both
 * must stay within the memory that the driver allocates.
 */
#include "poly/geometry.h"
#include "nir_builder.h"
#include "poly_nir.h"

#include <stdio.h>
#include <string.h>

#define GEOMETRY_PARAMS 0x10000
#define BUFFER          0x100000
#define API_READ        0x900000
#define API_WRITE       0xa00000
#define MAX_WORDS       8192

struct draw {
   struct poly_geometry_params params;
   uint32_t prim, instance;
   uint32_t raw_vertex, raw_instance;
   uint32_t words[MAX_WORDS];
   bool stored[MAX_WORDS];
};

/* What the application's memory holds when the main kernel reads it for a
 * primitive. Nothing else tells the shader which primitive it has. */
static uint32_t
read_value(const struct draw *draw)
{
   return 7 + 128 * (draw->prim + 8 * draw->instance);
}

/* Added to it for a component of an output, so any two of a draw differ */
static uint32_t
output_offset(unsigned vertex, unsigned slot, unsigned component)
{
   return component + 4 * (slot + 4 * vertex);
}

static nir_def *
build_output(nir_builder *b, nir_def *read, unsigned vertex, unsigned slot,
             unsigned components)
{
   nir_def *comps[4];
   for (unsigned c = 0; c < components; ++c)
      comps[c] = nir_iadd_imm(b, read, output_offset(vertex, slot, c));
   return nir_vec(b, comps, components);
}

static nir_shader *
build_gs(const nir_shader_compiler_options *options, enum mesa_prim output,
         unsigned vertices, bool dynamic)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, options, "geometry shader with a side effect");
   b.shader->info.io_lowered = true;
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = output;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = vertices;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   nir_def *read = nir_load_global(&b, 1, 32, nir_imm_int64(&b, API_READ));
   nir_store_global(&b, read, nir_imm_int64(&b, API_WRITE));
   if (dynamic)
      nir_push_if(&b, nir_ine_imm(&b, read, 0));
   for (unsigned v = 0; v < vertices; ++v) {
      nir_store_output(&b, build_output(&b, read, v, 0, 4), nir_imm_int(&b, 0),
                       .src_type = nir_type_uint32,
                       .io_semantics.location = VARYING_SLOT_POS);
      nir_store_output(&b, nir_imm_float(&b, 1.0), nir_imm_int(&b, 0),
                       .src_type = nir_type_float32,
                       .io_semantics.location = VARYING_SLOT_PSIZ);
      nir_store_output(&b, nir_u2u16(&b, build_output(&b, read, v, 1, 2)),
                       nir_imm_int(&b, 0), .src_type = nir_type_uint16,
                       .io_semantics.location = VARYING_SLOT_VAR0);
      nir_store_output(&b, build_output(&b, read, v, 2, 3), nir_imm_int(&b, 0),
                       .src_type = nir_type_uint32,
                       .io_semantics.location = VARYING_SLOT_VAR3);
      nir_emit_vertex(&b, 0);
   }
   if (dynamic)
      nir_pop_if(&b, NULL);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static bool
specialize(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct draw *draw = data;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *value = NULL;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_geometry_param_buffer_poly:
      value = nir_imm_int64(b, GEOMETRY_PARAMS);
      break;
   case nir_intrinsic_load_global_invocation_id:
      value = nir_imm_ivec3(b, draw->prim, draw->instance, 0);
      break;
   case nir_intrinsic_load_vertex_id:
      value = nir_imm_int(b, draw->raw_vertex);
      break;
   case nir_intrinsic_load_instance_id:
      value = nir_imm_int(b, draw->raw_instance);
      break;
   case nir_intrinsic_load_global:
      /* A second read, in the raster variant, could give anything */
      if (b->shader->info.stage != MESA_SHADER_GEOMETRY)
         return false;
      value = nir_imm_int(b, read_value(draw));
      break;
   case nir_intrinsic_load_global_constant: {
      if (!nir_src_is_const(intr->src[0]))
         return false;
      const uint64_t addr = nir_src_as_uint(intr->src[0]);
      const unsigned size_B = intr->def.bit_size / 8 * intr->def.num_components;
      if (addr >= GEOMETRY_PARAMS && intr->def.num_components == 1 &&
          addr + size_B <= GEOMETRY_PARAMS + sizeof(draw->params)) {
         uint64_t word = 0;
         memcpy(&word,
                (const uint8_t *)&draw->params + (addr - GEOMETRY_PARAMS),
                size_B);
         value = nir_imm_intN_t(b, word, intr->def.bit_size);
      } else if (addr >= BUFFER && intr->def.bit_size == 32 &&
                 addr + size_B <= BUFFER + sizeof(draw->words)) {
         nir_def *comps[4];
         for (unsigned c = 0; c < intr->def.num_components; ++c) {
            const unsigned word = (addr - BUFFER) / 4 + c;
            if (!draw->stored[word])
               return false;
            comps[c] = nir_imm_int(b, draw->words[word]);
         }
         value = nir_vec(b, comps, intr->def.num_components);
      } else {
         return false;
      }
      break;
   }
   default:
      return false;
   }
   nir_def_replace(&intr->def, value);
   return true;
}

static nir_shader *
fill_in(const nir_shader *variant, struct draw *draw)
{
   nir_shader *nir = nir_shader_clone(NULL, variant);
   nir_lower_global_vars_to_local(nir);
   bool progress;
   do {
      progress = nir_shader_intrinsics_pass(nir, specialize,
                                            nir_metadata_control_flow, draw);
      progress |= nir_lower_vars_to_ssa(nir);
      progress |= nir_opt_constant_folding(nir);
      progress |= nir_opt_algebraic(nir);
      progress |= nir_opt_copy_prop(nir);
      progress |= nir_opt_dead_cf(nir);
      progress |= nir_opt_dce(nir);
   } while (progress);
   nir_validate_shader(nir, "after filling in the draw");
   return nir;
}

/* Keep what the main kernel stores, and count its application stores. */
static bool
run_main(const nir_shader *main, struct draw *draw, uint64_t size_B,
         unsigned *api_stores)
{
   nir_shader *nir = fill_in(main, draw);
   bool valid = true;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_global ||
             !nir_src_is_const(intr->src[1]))
            continue;
         const uint64_t addr = nir_src_as_uint(intr->src[1]);
         *api_stores += addr == API_WRITE;
         if (addr < BUFFER || addr >= API_READ)
            continue;

         const unsigned comps = nir_src_num_components(intr->src[0]);
         if (!nir_src_is_const(intr->src[0]) ||
             addr + comps * 4 > BUFFER + size_B) {
            valid = false;
            continue;
         }
         for (unsigned c = 0; c < comps; ++c) {
            const unsigned word = (addr - BUFFER) / 4 + c;
            valid &= !draw->stored[word];
            draw->stored[word] = true;
            draw->words[word] = nir_src_comp_as_uint(intr->src[0], c);
         }
      }
   }
   ralloc_free(nir);
   return valid;
}

/* Whether the raster variant gives this vertex its outputs, and only those. */
static bool
check_vertex(const nir_shader *rast, struct draw *draw, unsigned vertex)
{
   static const struct {
      gl_varying_slot location;
      unsigned components;
      uint32_t mask;
   } slots[] = {
      {VARYING_SLOT_POS, 4, UINT32_MAX},
      {VARYING_SLOT_VAR0, 2, UINT16_MAX},
      {VARYING_SLOT_VAR3, 3, UINT32_MAX},
   };
   nir_shader *nir = fill_in(rast, draw);
   unsigned found = 0;
   bool valid = true;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output) {
            valid = false;
            continue;
         }
         const unsigned location = nir_intrinsic_io_semantics(intr).location;
         for (unsigned s = 0; s < ARRAY_SIZE(slots); ++s) {
            if (slots[s].location != location)
               continue;
            u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
               const uint32_t want =
                  (read_value(draw) + output_offset(vertex, s, c)) &
                  slots[s].mask;
               valid &= nir_src_is_const(intr->src[0]) &&
                        nir_src_comp_as_uint(intr->src[0], c) == want;
               found++;
            }
         }
      }
   }
   if (!valid || found != 4 + 2 + 3) {
      nir_print_shader(nir, stderr);
      valid = false;
   }
   ralloc_free(nir);
   return valid;
}

static bool
check_draw(enum mesa_prim output, unsigned vertices, bool dynamic,
           uint32_t prims, uint32_t instances)
{
   static const nir_shader_compiler_options options = {0};
   const uint32_t wg_size[3] = {64, 1, 1};
   nir_shader *gs = build_gs(&options, output, vertices, dynamic);
   nir_shader *count = NULL, *rast = NULL, *pre = NULL;
   struct poly_gs_info info;
   poly_nir_lower_gs_with_options(gs, &count, &rast, &pre, &info, false,
                                  POLY_GS_SIDE_EFFECTS_MAIN_IF_INDEPENDENT,
                                  NULL, false);
   nir_validate_shader(gs, "main kernel");
   nir_validate_shader(rast, "raster variant");

   static struct draw draw;
   memset(&draw, 0, sizeof(draw));
   poly_geometry_params_init(&draw.params, MESA_PRIM_TRIANGLES, wg_size);
   poly_geometry_params_set_draw(&draw.params, MESA_PRIM_TRIANGLES, info.shape,
                                 info.max_indices, prims * 3, instances);
   draw.params.per_vertex_stride_B = info.per_vertex_stride_B;
   draw.params.per_vertex_buffer = BUFFER;
   const uint64_t size_B =
      (uint64_t)draw.params.input_primitives * info.per_vertex_stride_B;

   unsigned api_stores = 0;
   bool valid = size_B && size_B <= sizeof(draw.words) &&
                (info.shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) == dynamic;
   for (draw.instance = 0; valid && draw.instance < instances;
        ++draw.instance) {
      for (draw.prim = 0; draw.prim < prims; ++draw.prim)
         valid &= run_main(gs, &draw, size_B, &api_stores);
   }
   valid &= api_stores == prims * instances;

   for (draw.instance = 0; valid && draw.instance < instances;
        ++draw.instance) {
      for (draw.prim = 0; valid && draw.prim < prims; ++draw.prim) {
         for (unsigned v = 0; valid && v < vertices; ++v) {
            /* The IDs that the draw of each shape gives the vertex */
            switch (info.shape) {
            case POLY_GS_SHAPE_DYNAMIC_INDEXED:
               draw.raw_instance = 0;
               draw.raw_vertex =
                  ((draw.instance << draw.params.primitives_log2) + draw.prim) *
                     util_next_power_of_two(vertices) +
                  v;
               break;
            case POLY_GS_SHAPE_STATIC_PER_INSTANCE:
               draw.raw_instance = draw.instance;
               draw.raw_vertex = draw.prim * info.max_indices + v;
               break;
            default:
               draw.raw_instance = draw.instance * prims + draw.prim;
               draw.raw_vertex = v;
               break;
            }
            valid &= check_vertex(rast, &draw, v);
         }
      }
   }

   printf(
      "GS capture: output %u, %u vertices, shape %u, %u x %u primitives: %s\n",
      output, vertices, info.shape, instances, prims, valid ? "PASS" : "FAIL");
   ralloc_free(gs);
   ralloc_free(count);
   ralloc_free(rast);
   ralloc_free(pre);
   return valid;
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   bool valid = true;
   for (unsigned dynamic = 0; dynamic < 2; ++dynamic) {
      valid &= check_draw(MESA_PRIM_POINTS, 1, dynamic, 5, 2);
      valid &= check_draw(MESA_PRIM_LINE_STRIP, 2, dynamic, 5, 2);
      valid &= check_draw(MESA_PRIM_TRIANGLE_STRIP, 3, dynamic, 5, 3);
      valid &= check_draw(MESA_PRIM_TRIANGLE_STRIP, 5, dynamic, 3, 2);
   }
   glsl_type_singleton_decref();
   return valid ? 0 : 1;
}
