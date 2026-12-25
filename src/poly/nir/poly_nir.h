/*
 * Copyright 2023 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "poly/geometry.h"
#include "nir.h"
#include "nir_xfb_info.h"
#include "shader_enums.h"

struct nir_def *poly_load_per_vertex_input(struct nir_builder *b,
                                           nir_intrinsic_instr *intr,
                                           struct nir_def *vertex);

nir_def *poly_nir_load_vertex_id(struct nir_builder *b, nir_def *id);

nir_def *poly_nir_load_instance_offset(struct nir_builder *b);

bool poly_nir_lower_sw_vs(struct nir_shader *s);

bool poly_nir_lower_vs_before_gs(struct nir_shader *vs);

struct poly_gs_info {
   /* Output primitive mode for geometry shaders */
   enum mesa_prim mode;

   /* Number of words per primitive in the count buffer */
   unsigned count_words;

   /* Per-input primitive stride of the output index buffer */
   unsigned max_indices;

   /* Whether the GS includes transform feedback at a compile-time level */
   bool xfb;

   /* Whether a prefix sum is required on the count outputs. Implies xfb */
   bool prefix_sum;

   /* Whether the GS writes to a stream other than stream #0 */
   bool multistream;

   /* Shape of the rasterization draw, named by the instance ID */
   enum poly_gs_shape shape;

   /* Static topology used if shape = POLY_GS_SHAPE_STATIC_INDEXED */
   uint8_t topology[64];

   /* Bytes per input primitive of the outputs stored for each vertex
    * (poly_geometry_params::per_vertex_stride_B), and the outputs that the
    * rasterization variant stores for PerVertexKHR fragment inputs. The latter
    * is zero if the main kernel stores them for the rasterization variant
    * (POLY_GS_SIDE_EFFECTS_MAIN_IF_INDEPENDENT). */
   uint32_t per_vertex_stride_B;
   uint64_t per_vertex_outputs;
};

/* Optional driver pass that removes dead work NIR DCE keeps, such as a
 * lowered ray query, so the API side effects it guarded can be stripped. */
typedef bool (*poly_nir_remove_dead_fn)(struct nir_shader *shader);

bool poly_nir_lower_gs(struct nir_shader *gs, struct nir_shader **gs_count,
                       struct nir_shader **gs_copy, struct nir_shader **pre_gs,
                       struct poly_gs_info *info);

enum poly_gs_side_effects {
   /* Legacy mode: keep API stores and atomics in the count and raster
    * variants and strip them from the main kernel. */
   POLY_GS_SIDE_EFFECTS_REPLAY = 0,
   /* Perform API stores and atomics once per invocation in the main kernel
    * and strip them from the count and raster variants (M5). */
   POLY_GS_SIDE_EFFECTS_MAIN,
   /* Use POLY_GS_SIDE_EFFECTS_MAIN only when the shader has no unlowered ray
    * queries, replay drops every API side effect, and replay retains no
    * application memory/UBO/image/texture loads, barriers, subgroup/quadgroup
    * ops, or shader clocks. Otherwise the main kernel performs them too, and
    * stores the outputs of each vertex for the raster variant to load. Shaders
    * with ray queries, transform feedback, several streams or per_vertex fall
    * back to POLY_GS_SIDE_EFFECTS_REPLAY. */
   POLY_GS_SIDE_EFFECTS_MAIN_IF_INDEPENDENT,
};

/* G17P native GS replay may discard unobserved invocation-local queries.
 *
 * side_effects selects whether API stores and atomics run in replay or in the
 * main kernel; when running in main, remove_dead is an optional driver pass
 * for work NIR DCE keeps (M5). */
bool poly_nir_lower_gs_with_options(struct nir_shader *gs,
                                    struct nir_shader **gs_count,
                                    struct nir_shader **gs_copy,
                                    struct nir_shader **pre_gs,
                                    struct poly_gs_info *info,
                                    bool eliminate_local_ray_queries,
                                    enum poly_gs_side_effects side_effects,
                                    poly_nir_remove_dead_fn remove_dead,
                                    bool per_vertex);

bool poly_nir_lower_gs_rast_inputs(struct nir_shader *rast,
                                   enum mesa_prim input_primitive,
                                   unsigned vertices_out,
                                   bool write_vertex_indices,
                                   unsigned vertex_step);

bool poly_nir_lower_tcs(struct nir_shader *tcs,
                        bool can_ignore_shader_out_barriers);

/* Compact factor addressing is qualified only on G17P. */
bool poly_nir_lower_tcs_with_options(struct nir_shader *tcs,
                                     bool can_ignore_shader_out_barriers,
                                     bool compact_levels);

bool poly_nir_write_tes_patch_id(struct nir_shader *tes);

bool poly_nir_lower_tes(struct nir_shader *tes, bool to_hw_vs);

uint64_t poly_tcs_per_vertex_outputs(const struct nir_shader *nir);

unsigned poly_tcs_output_stride(const struct nir_shader *nir);

bool poly_nir_lower_sysvals(struct nir_shader *nir);

struct poly_passthrough_gs_key {
   /* Bit mask of outputs written by the VS/TES, to be passed through */
   uint64_t outputs;

   /* Type of each output varying written by the VS/TES */
   nir_alu_type output_types[NUM_TOTAL_VARYING_SLOTS];

   /* Number of components written for each output by the VS/TES */
   unsigned output_components[NUM_TOTAL_VARYING_SLOTS];

   /* Clip/cull sizes, implies clip/cull written in output */
   uint8_t clip_distance_array_size;
   uint8_t cull_distance_array_size;

   /* Also write POLY_VERTEX_INDEX_SLOT */
   bool vertex_indices;

   /* Also write POLY_BARYCENTRIC_SLOT (bit 0) and/or
    * POLY_BARYCENTRIC_NOPERSPECTIVE_SLOT (bit 1) */
   uint8_t barycentrics;

   /* Also write gl_PrimitiveID, which the VS/TES does not: the index of the
    * input primitive. For draws that rasterize several primitives for each of
    * these, which the hardware would number instead. */
   bool primitive_id;

   /* Transform feedback buffer strides */
   uint8_t xfb_stride[MAX_XFB_BUFFERS];

   /* Decomposed primitive */
   enum mesa_prim prim;

   /* Transform feedback info. Must use poly_passthrough_gs_key_size to get the
    * key size */
    nir_xfb_info xfb_info;
 };

static inline size_t
poly_passthrough_gs_key_size(uint16_t output_count)
{
   return (sizeof(struct poly_passthrough_gs_key) - sizeof(nir_xfb_info)) +
      nir_xfb_info_size(output_count);
}


/* A passthrough geometry shader with poly_passthrough_gs_key::vertex_indices
 * gives every vertex it emits, in components 0-2 of this flat output, the
 * indices of its primitive's vertices 0, 1 and 2 (the last repeated for lines
 * and points) in the vertex output buffer (poly_vertex_output_address()). A
 * fragment shader reads its primitive's vertices there, as the stage before
 * wrote them, however the rasterizer clipped the primitive.
 */
#define POLY_VERTEX_INDEX_SLOT VARYING_SLOT_COL0

/* With poly_passthrough_gs_key::barycentrics, the weights of vertices 0 and 1
 * at each vertex it emits, (1, 0), (0, 1) or (0, 0): to interpolate
 * perspective-correct, and linearly. */
#define POLY_BARYCENTRIC_SLOT VARYING_SLOT_COL1
#define POLY_BARYCENTRIC_NOPERSPECTIVE_SLOT VARYING_SLOT_FOGC

/* The index in the vertex output buffer of vertex @vert of the primitive a
 * geometry shader invocation reads. */
struct nir_def *poly_nir_gs_input_vertex(struct nir_builder *b,
                                         struct nir_def *vert);

void poly_nir_passthrough_gs(struct nir_builder *b, const void *key_);
