/*
 * Copyright 2024 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdint.h>
#include "agx_pack.h"
#include "shader_enums.h"
#include "../compiler/agx_mesh_abi.h"

struct nir_shader;

/* Matches the hardware order */

enum uvs_group {
   UVS_POSITION,
   UVS_VARYINGS,
   UVS_PSIZ,
   UVS_LAYER_VIEWPORT,
   UVS_CLIP_DIST,
   UVS_NUM_GROUP,
};

/**
 * Represents an "unlinked" UVS layout. This is computable from an unlinked
 * vertex shader without knowing the associated fragment shader. The various UVS
 * groups have fixed offsets, but the varyings within the varying group have
 * indeterminate order since we don't yet know the fragment shader interpolation
 * qualifiers.
 */
#ifdef __cplusplus
extern "C" {
#endif

struct agx_unlinked_uvs_layout {
   /* Bit i set <===> components[i] != 0 && i != POS && i != PSIZ. For fast
    * iteration of user varyings.
    */
   uint64_t written;

   /* Fully packed data structure */
   struct agx_vdm_state_vertex_outputs_packed vdm;

   /* Partial data structure, must be merged with FS selects */
   struct agx_output_select_packed osel;

   /* Offset of each group in the UVS in words. */
   uint8_t group_offs[UVS_NUM_GROUP];

   /* Size of the UVS allocation in words. >= last group_offs element */
   uint8_t size;

   /* Size of the UVS_VARYINGS */
   uint8_t user_size;

   bool mesh_primitive_page : 1;

   /* The shader is compiled without its fragment shader with each varying
    * at a placeholder UVS index, the index agx_assign_uvs() gives it with no
    * flat or linear inputs, and lists those writes
    * (agx_shader_info::agx3_uvs_reloc_count). Linking it rewrites them for
    * the fragment shader's qualifiers (agx_uvs_relocation_map()), so no index
    * is computed at run time and each varying sits in the smooth, flat or
    * linear range the clipper and the coefficients need.
    */
   bool relocatable : 1;

   /* Number of 32-bit components written for each slot. TODO: Model 16-bit.
    *
    * Invariant: sum_{slot} (components[slot]) =
    *            group_offs[PSIZ] - group_offs[VARYINGS]
    */
   uint8_t components[VARYING_SLOT_MAX];
};
static_assert(sizeof(struct agx_unlinked_uvs_layout) == 88, "packed");

static inline bool
agx_uvs_has_point_size(const struct agx_unlinked_uvs_layout *layout)
{
   return layout->group_offs[UVS_LAYER_VIEWPORT] ==
          layout->group_offs[UVS_PSIZ] + 1;
}

/* The slots of gl_ClipDistance and gl_CullDistance. The latter follow the
 * former in the CLIP_DIST slots, unless agx_nir_separate_cull_distances() moved
 * them to the CULL_DIST slots.
 */
#define AGX_DISTANCE_SLOTS                                                     \
   (VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1 | VARYING_BIT_CULL_DIST0 | \
    VARYING_BIT_CULL_DIST1)

/* A flat input is one in neither interpolation mask of the shader info, and so
 * is one that the fragment shader does not read. The linker removes the outputs
 * for the latter, except the distances, which the clipper needs. Count those as
 * smooth in the info of the fragment shader or the stage before it, so that
 * only the distances read flat are in neither mask.
 */
void agx_nir_link_unread_distances(struct nir_shader *s,
                                   uint64_t fs_inputs_read);

/* Give the stage before a fragment shader the qualifiers with which that reads
 * the distances. nir_opt_varyings() did so for the slots that they had before
 * agx_nir_separate_cull_distances().
 */
void agx_nir_link_distances(struct nir_shader *producer,
                            const struct nir_shader *fs);

#define AGX_MAX_INTERPOLATED_WORDS 124u

unsigned agx_nir_user_words(struct nir_shader *s);

/* Supply the API's default Layer for drivers transporting it as a varying. */
bool agx_nir_lower_default_layer(struct nir_shader *s);

/* A non-negative layer_zero_root_offset names a 16-bit root table field that,
 * when set, sends the fixed-function layer to zero. The varying a fragment
 * shader reads keeps the written value.
 */
bool agx_nir_lower_uvs(struct nir_shader *s,
                       struct agx_unlinked_uvs_layout *layout,
                       bool layer_as_varying, bool relocatable,
                       int layer_zero_root_offset);

/**
 * Represents a linked UVS layout.
 */
struct agx_varyings_vs {
   /* Associated linked hardware data structures */
   struct agx_varying_counts_packed counts_32, counts_16;

   /* If the user varying slot is written, this is the base index that the first
    * component of the slot is written to. The next components are found in the
    * next indices. Otherwise 0, aliasing position.
    */
   unsigned slots[VARYING_SLOT_MAX];
};

/* The vertex and the fragment side must pass the same flat_mask and linear_mask
 * for the slots in layout->written. For the distances that takes
 * agx_nir_link_unread_distances() on both.
 */
void agx_assign_uvs(struct agx_varyings_vs *varyings,
                    const struct agx_unlinked_uvs_layout *layout,
                    uint64_t flat_mask, uint64_t linear_mask);

/* Replace the qualifiers of a fragment shader by masks that stand for the UVS
 * indices agx_assign_uvs() gives the written slots with them. Two fragment
 * shaders get the same masks exactly if all these indices are the same. The
 * new masks give the same indices as the old ones, and they are zero for the
 * placeholder indices of a relocatable layout. They do not give the same
 * VARYING COUNTS. Of the layout, this reads `written` and
 * `mesh_primitive_page` only.
 */
void agx_uvs_placement_masks(const struct agx_unlinked_uvs_layout *layout,
                             uint64_t *flat_mask, uint64_t *linear_mask);

/* For a relocatable layout, map each placeholder UVS index to the index the
 * layout linked with these fragment interpolation qualifiers gives the same
 * component (agx_assign_uvs()). Every other index maps to itself.
 */
void agx_uvs_relocation_map(const struct agx_unlinked_uvs_layout *layout,
                            uint64_t flat_mask, uint64_t linear_mask,
                            uint8_t map[256]);

struct agx_varyings_fs;

/* An input that the rasterizer makes, not the vertex shader: gl_PointCoord, and
 * the texture coordinates that it replaces in point sprites. */
static inline bool
agx_slot_is_point_coord(gl_varying_slot slot, uint8_t sprite_coord_enable)
{
   return slot == VARYING_SLOT_PNTC ||
          (slot >= VARYING_SLOT_TEX0 && slot <= VARYING_SLOT_TEX7 &&
           (sprite_coord_enable & BITFIELD_BIT(slot - VARYING_SLOT_TEX0)));
}

void agx_link_varyings_vs_fs(void *out, struct agx_varyings_vs *vs,
                             unsigned nr_user_indices,
                             struct agx_varyings_fs *fs,
                             unsigned provoking_vertex,
                             uint8_t sprite_coord_enable,
                             bool *generate_primitive_id);

/* For a GPU where agx_chip_uses_shade_model_5() holds (M5 family),
 * rewrite the smooth perspective bindings of a table that
 * agx_link_varyings_vs_fs() linked into out from shade model 7 to 5.
 */
void agx_cf_bindings_select_perspective(void *out,
                                        const struct agx_varyings_fs *fs);

#ifdef __cplusplus
}
#endif
