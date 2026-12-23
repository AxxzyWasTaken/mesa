#pragma once
#include "compiler/nir/nir.h"
struct agx_gen1_ray_query_layout {
   unsigned payload_uniform, bvh_uniform, status_uniform;
   uint32_t launch_header;
   unsigned context_uniform, as_table_uniform;
   unsigned dispatch_group_count_offset;
   bool candidates;
   bool fragment_shader;
   bool graphics_stage;
   bool compute_kernel;
   bool position_fetch;
};
#define AGX_GEN1_VERTEX_DIRECTORY_VA UINT64_C(0x10040000000)
#define AGX_GEN1_VERTEX_DIRECTORY_BYTES 0x8000u
nir_def *agx_nir_gen1_vertex_position_address(struct nir_builder *b, nir_def *instance,
                                              nir_def *geometry, nir_def *primitive);
/* Adapt queries that were lowered with graphics_stage to a compute kernel, for
 * the software variant of a vertex shader. */
bool agx_nir_gen1_ray_query_for_kernel(nir_shader *shader);
/* Fold the type of candidates that the ray flags leave only one type for. Run
 * it before choosing a layout with agx3b_nir_ray_query_can_use_compact_scs().
 * It can remove the last ray query of a shader. */
bool agx_nir_opt_gen1_candidate_type(nir_shader *shader);
bool agx3b_nir_ray_query_can_use_compact_scs(const nir_shader *shader,
                                             bool position_fetch);
/* Run it before agx_preprocess_nir(): an array of queries that the shader
 * indexes becomes arrays of temporaries, and only preprocessing removes those. */
bool agx_nir_lower_gen1_ray_query(nir_shader *shader,
   const struct agx_gen1_ray_query_layout *layout);
/* The same for a shader that agx_preprocess_nir() has already seen. */
bool agx_nir_lower_gen1_ray_query_late(nir_shader *shader,
   const struct agx_gen1_ray_query_layout *layout);

/* Native G17P candidate profile: 20-byte records, ten records per lane.
 * These helpers read an existing queue; they do not proceed or confirm it. */
struct agx_gen1_ray_candidate {
   nir_def *compressed_address, *flags, *barycentrics, *distance;
};
struct nir_builder;
struct agx_gen1_ray_candidate
agx_nir_gen1_load_candidate(struct nir_builder *b, nir_def *query,
                            nir_def *lane, nir_def *index);

nir_def *agx_nir_gen1_candidate_instance_pointer(struct nir_builder *b,
                                                nir_def *query, nir_def *lane);

nir_def *agx_nir_gen1_refill_candidate_queue(struct nir_builder *b, nir_def *query,
                                        nir_def *lane, nir_def *id,
                                        nir_def *best_distance);
