/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#ifndef HK_NIR_LOWER_GS_H
#define HK_NIR_LOWER_GS_H

#include "aurora/lib/agx_chip.h"
#include "compiler/nir/nir_builder.h"
#include "nir.h"
#include "poly/nir/poly_nir.h"

struct agx_gen1_ray_query_layout;
struct poly_gs_info;

/* Select where geometry-shader side effects run for a given chip.
 * Generations whose pre-raster CDM path can launch a MESA_SHADER_GEOMETRY
 * main kernel (AGX2 via hk_dispatch_with_usc(), native AGX3 via
 * hk_dispatch_g17p_native(), and M5 via hk_dispatch_m5_native()) move side
 * effects to main, keeping side-effect-only loops off the tiler and running
 * them once per primitive instead of once per output vertex. G18G's
 * hk_dispatch_g17g_native() rejects non-compute stages and indirect grids, and
 * hk_dispatch_with_usc_launch() rejects non-AGX2 command-stream generations,
 * so those keep replay until they have a graphics-stage CDM launcher. */
static inline enum poly_gs_side_effects
hk_gs_side_effects_mode(enum agx_chip chip)
{
   const bool supports_gs_main_cdm =
      agx_chip_native_agx3(chip) || agx_chip_g17_m5(chip) ||
      agx_chip_command_stream_generation(chip) == AGX_CS_GENERATION_AGX2;
   return supports_gs_main_cdm ? POLY_GS_SIDE_EFFECTS_MAIN_IF_INDEPENDENT
                               : POLY_GS_SIDE_EFFECTS_REPLAY;
}

enum hk_gs_ray_query_mode {
   HK_GS_RAY_QUERY_NONE = 0,
   HK_GS_RAY_QUERY_SW,
   HK_GS_RAY_QUERY_M5_SW,
};

/* Split a GS, then lower native queries for each execution stage (rq_layout,
 * G17P) or a software traversal (sw_ray_queries: AGX2/generic or M5). Returns
 * success, not pass progress. The caller owns all output NIR even on failure.
 * side_effects and remove_dead are those of
 * poly_nir_lower_gs_with_options().
 */
bool hk_nir_lower_gs(nir_shader *gs, nir_shader **count, nir_shader **rast,
                     nir_shader **pre_gs, struct poly_gs_info *info,
                     const struct agx_gen1_ray_query_layout *rq_layout,
                     enum hk_gs_ray_query_mode sw_ray_queries,
                     enum poly_gs_side_effects side_effects,
                     poly_nir_remove_dead_fn remove_dead, bool per_vertex);

bool hk_nir_lower_gs_ex(nir_shader *gs, nir_shader **count, nir_shader **rast,
                        nir_shader **rast_sw, nir_shader **pre_gs,
                        struct poly_gs_info *info,
                        const struct agx_gen1_ray_query_layout *rq_layout,
                        enum hk_gs_ray_query_mode sw_ray_queries,
                        enum poly_gs_side_effects side_effects,
                        poly_nir_remove_dead_fn remove_dead, bool per_vertex);

bool hk_nir_lower_gs_rast_sw(nir_shader *rast_sw, uint32_t vp_root_offset_B);

/* The number of components of a varying slot of the input vertices, which have
 * the cull distances packed behind the clip distances. */
static inline unsigned
hk_conservative_components(const struct poly_passthrough_gs_key *key,
                           unsigned loc)
{
   assert(loc != VARYING_SLOT_CULL_DIST0 && loc != VARYING_SLOT_CULL_DIST1);
   if (loc != VARYING_SLOT_CLIP_DIST0 && loc != VARYING_SLOT_CLIP_DIST1)
      return key->output_components[loc];

   const unsigned words =
      key->clip_distance_array_size + key->cull_distance_array_size;
   return MIN2(words - 4 * (loc - VARYING_SLOT_CLIP_DIST0), 4);
}

/* The output component for one of those. The geometry shader leaves the clipper
 * no distances, so agx_nir_separate_cull_distances() cannot tell the arrays in
 * its outputs apart. Put the cull distances in their own slots here. */
static inline unsigned
hk_conservative_output_slot(const struct poly_passthrough_gs_key *key,
                            unsigned loc, unsigned *component)
{
   if (loc != VARYING_SLOT_CLIP_DIST0 && loc != VARYING_SLOT_CLIP_DIST1)
      return loc;

   const unsigned word = 4 * (loc - VARYING_SLOT_CLIP_DIST0) + *component;
   if (word < key->clip_distance_array_size)
      return loc;

   const unsigned i = word - key->clip_distance_array_size;
   *component = i % 4;
   return VARYING_SLOT_CULL_DIST0 + i / 4;
}

static inline uint64_t
hk_conservative_outputs_written(const struct poly_passthrough_gs_key *key,
                                uint64_t outputs)
{
   uint64_t written = 0;
   u_foreach_bit64(loc, outputs) {
      const unsigned comps = hk_conservative_components(key, loc);
      for (unsigned c = 0; c < comps; ++c) {
         unsigned component = c;
         written |=
            BITFIELD64_BIT(hk_conservative_output_slot(key, loc, &component));
      }
   }
   return written;
}

/* Load one varying slot of an input vertex. If the vertices carry no
 * gl_PrimitiveID to copy, it is the index of the input triangle. */
static inline nir_def *
hk_conservative_load_input(nir_builder *b,
                           const struct poly_passthrough_gs_key *key,
                           unsigned loc, nir_def *vertex)
{
   if (loc == VARYING_SLOT_PRIMITIVE_ID && key->primitive_id)
      return nir_load_primitive_id(b);

   unsigned adjusted_loc = loc;
   nir_def *offset = nir_imm_int(b, 0);
   unsigned num_slots = 1;
   unsigned comps = key->output_components[loc];
   if (loc == VARYING_SLOT_CLIP_DIST1 || loc == VARYING_SLOT_CULL_DIST1) {
      adjusted_loc--;
      offset = nir_imm_int(b, 1);
   }
   if (adjusted_loc == VARYING_SLOT_CLIP_DIST0 ||
       adjusted_loc == VARYING_SLOT_CULL_DIST0) {
      num_slots = key->cull_distance_array_size + key->clip_distance_array_size;
      comps = (loc > adjusted_loc) ? (num_slots - 4) : MIN2(num_slots, 4);
   }
   nir_io_semantics sem = {
      .location = adjusted_loc,
      .num_slots = num_slots,
   };
   nir_alu_type type =
      (loc == VARYING_SLOT_POS) ? nir_type_float32 : key->output_types[loc];
   return nir_load_per_vertex_input(b, comps, nir_alu_type_get_type_size(type),
                                    vertex, offset, .io_semantics = sem,
                                    .dest_type = type);
}

void hk_nir_conservative_expand_outputs(
   nir_shader *rast, const struct poly_passthrough_gs_key *key,
   unsigned vertices_out);

#endif
