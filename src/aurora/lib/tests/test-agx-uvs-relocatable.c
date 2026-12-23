/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "agx3_vary_core.h"
#include "agx_compile.h"
#include "agx_uvs.h"
#include "nir_builder.h"
#include <stdio.h>
#include <string.h>

/* A vertex shader compiled without its fragment shader writes every varying
 * at a constant placeholder UVS index, including an array it indexes at run
 * time, and linking places each varying in the range of the fragment shader's
 * qualifier. The same holds with the layer written as a varying and its
 * fixed-function copy sent to zero by a root table flag.
 *
 * Clip and cull distances go to the range of their qualifier too.
 */

static nir_shader *
build_vs(bool known_qualifiers, bool layer)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "uvs");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), zero,
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS,
                                     .num_slots = 1});
   nir_store_output(&b, nir_imm_float(&b, 1), zero, .write_mask = 1,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_VAR0,
                                     .num_slots = 1});
   /* VAR1..VAR3, indexed by the vertex ID */
   nir_store_output(&b, nir_imm_vec2(&b, 2, 3),
                    nir_umod_imm(&b, nir_load_vertex_id(&b), 3),
                    .write_mask = 0x3, .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_VAR1,
                                     .num_slots = 3});
   b.shader->info.outputs_written =
      VARYING_BIT_POS | BITFIELD64_RANGE(VARYING_SLOT_VAR0, 4);
   if (layer) {
      nir_store_output(&b, nir_load_instance_id(&b), zero, .write_mask = 1,
                       .src_type = nir_type_uint32,
                       .io_semantics = {.location = VARYING_SLOT_LAYER,
                                        .num_slots = 1});
      b.shader->info.outputs_written |= VARYING_BIT_LAYER;
   }
   b.shader->info.known_interpolation_qualifiers = known_qualifiers;
   return b.shader;
}

/* NIR_PASS validates the lowered shader in debug builds: every placeholder
 * store must be dominated by its index. */
static bool
check_relocatable(bool layer)
{
   nir_shader *s = build_vs(false, layer);
   struct agx_unlinked_uvs_layout layout = {0};
   agx_nir_lower_uvs(s, &layout, layer, true, layer ? 8 : -1);
   NIR_PASS(_, s, nir_opt_constant_folding);
   NIR_PASS(_, s, nir_opt_copy_prop);

   bool ok = layout.relocatable && layout.components[VARYING_SLOT_VAR0] == 1;
   for (unsigned i = 1; i <= 3; ++i)
      ok &= layout.components[VARYING_SLOT_VAR0 + i] == 2;

   unsigned stores = 0, layer_zero_flags = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            ok &= intr->intrinsic != nir_intrinsic_load_uvs_index_agx;
            if (intr->intrinsic == nir_intrinsic_store_uvs_agx) {
               ok &= nir_src_is_const(intr->src[1]);
               stores++;
            }
            layer_zero_flags +=
               intr->intrinsic == nir_intrinsic_load_global_constant;
         }
      }
   }
   /* Position, VAR0, and both components of each array element, then the
    * layer varying and the packed layer/viewport word. */
   ok &= stores == 4 + 1 + 3 * 2 + (layer ? 2 : 0);
   ok &= layer_zero_flags == layer;
   if (layer) {
      ralloc_free(s);
      return ok;
   }

   /* VAR0 flat and VAR2 noperspective: each moves to its range, after the
    * smooth words, and the map sends its placeholder there. */
   const uint64_t flat = VARYING_BIT_VAR(0), linear = VARYING_BIT_VAR(2);
   struct agx_varyings_vs placeholder, linked;
   uint8_t map[AGX3_UVS_RELOC_MAP_SIZE];
   agx_assign_uvs(&placeholder, &layout, 0, 0);
   agx_assign_uvs(&linked, &layout, flat, linear);
   agx_uvs_relocation_map(&layout, flat, linear, map);
   const unsigned smooth_end = layout.group_offs[UVS_VARYINGS] + 2 + 2;
   ok &= linked.slots[VARYING_SLOT_VAR0] == smooth_end;
   ok &= linked.slots[VARYING_SLOT_VAR2] == smooth_end + 1;
   for (unsigned i = 0; i <= 3; ++i) {
      const unsigned loc = VARYING_SLOT_VAR0 + i;
      for (unsigned c = 0; c < layout.components[loc]; ++c)
         ok &= map[placeholder.slots[loc] + c] == linked.slots[loc] + c;
   }

   ralloc_free(s);
   return ok;
}

/* A shader that knows its fragment shader's qualifiers is not relocated. */
static bool
check_linked(void)
{
   nir_shader *s = build_vs(true, false);
   struct agx_unlinked_uvs_layout layout = {0};
   agx_nir_lower_uvs(s, &layout, false, true, -1);
   const bool ok = !layout.relocatable;
   ralloc_free(s);
   return ok;
}

/* Count vector extents before scalarization and check the final group
 * boundaries with one word left for Layer and with no space left. */
static bool
check_full_interface(unsigned tail, bool explicit_layer)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "full");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *vec = nir_imm_vec4(&b, 0, 0, 0, 1);
   nir_store_output(&b, vec, zero, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS,
                                     .num_slots = 1});
   for (unsigned i = 0; i < 31; ++i) {
      nir_store_output(&b, vec, zero, .write_mask = i == 30 ? BITFIELD_MASK(tail) : 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics = {.location = VARYING_SLOT_VAR0 + i,
                                        .num_slots = 1});
   }
   b.shader->info.outputs_written =
      VARYING_BIT_POS | BITFIELD64_RANGE(VARYING_SLOT_VAR0, 31);
   if (explicit_layer) {
      nir_store_output(&b, nir_imm_int(&b, 1), zero, .write_mask = 1,
                       .src_type = nir_type_int32,
                       .io_semantics = {.location = VARYING_SLOT_LAYER,
                                        .num_slots = 1});
      b.shader->info.outputs_written |= VARYING_BIT_LAYER;
   }

   const unsigned words = agx_nir_user_words(b.shader);
   bool ok = words == 120 + tail + explicit_layer;
   if (words < 124)
      agx_nir_lower_default_layer(b.shader);
   struct agx_unlinked_uvs_layout layout = {0};
   agx_nir_lower_uvs(b.shader, &layout, true, false, -1);
   struct agx_varyings_vs linked;
   agx_assign_uvs(&linked, &layout, VARYING_BIT_VAR(1), VARYING_BIT_VAR(2));
   ok &= layout.user_size == 124 && layout.group_offs[UVS_PSIZ] == 128;
   ok &= layout.size == 128 + (tail == 3);
   ok &= !!linked.slots[VARYING_SLOT_LAYER] == (tail == 3);
   ralloc_free(b.shader);
   return ok;
}

/* Constant non-zero slot offsets on a sub-vec4 varying array must fold into
 * io_semantics.location so store_uvs_agx targets the tightly packed UVS slot
 * (not base + offset * 4) in both relocatable and linked modes. */
static bool
check_const_offset_subvec4(bool linked_mode)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "const-off");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), zero, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS,
                                     .num_slots = 1});
   for (unsigned i = 0; i < 3; ++i) {
      nir_store_output(&b, nir_imm_ivec2(&b, (int)(100 + i * 2), (int)(101 + i * 2)),
                       nir_imm_int(&b, i), .write_mask = 0x3,
                       .src_type = nir_type_uint32,
                       .io_semantics = {.location = VARYING_SLOT_VAR0,
                                        .num_slots = 3});
   }
   b.shader->info.outputs_written =
      VARYING_BIT_POS | BITFIELD64_RANGE(VARYING_SLOT_VAR0, 3);
   b.shader->info.known_interpolation_qualifiers = linked_mode;
   b.shader->info.perspective_varyings = BITFIELD64_RANGE(VARYING_SLOT_VAR0, 3);

   struct agx_unlinked_uvs_layout layout = {0};
   agx_nir_lower_uvs(b.shader, &layout, false, !linked_mode, -1);
   NIR_PASS(_, b.shader, nir_opt_constant_folding);
   NIR_PASS(_, b.shader, nir_opt_copy_prop);

   struct agx_varyings_vs assigned;
   agx_assign_uvs(&assigned, &layout, 0, 0);

   bool ok = layout.size == 4 + 3 * 2;
   unsigned matched_mask = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_uvs_agx)
               continue;
            if (!nir_src_is_const(intr->src[1])) {
               ok = false;
               continue;
            }
            const unsigned idx = nir_src_as_uint(intr->src[1]);
            ok &= idx < layout.size;
            if (nir_src_is_const(intr->src[0])) {
               const uint32_t val = nir_src_as_uint(intr->src[0]);
               if (val >= 100 && val < 106) {
                  const unsigned elem = (val - 100) / 2;
                  const unsigned comp = (val - 100) % 2;
                  const unsigned expect =
                     assigned.slots[VARYING_SLOT_VAR0 + elem] + comp;
                  ok &= idx == expect;
                  matched_mask |= 1u << (val - 100);
               }
            }
         }
      }
   }
   ok &= matched_mask == 0x3fu;
   ralloc_free(b.shader);
   return ok;
}

/* What the fragment shader does with gl_ClipDistance[0], gl_CullDistance[0]. */
enum distance_read {
   DISTANCE_UNREAD,
   DISTANCE_SMOOTH,
   DISTANCE_LINEAR,
   DISTANCE_FLAT,
   DISTANCE_READS,
};

enum distance_link {
   LINK_PIPELINE, /* the stages are compiled together */
   LINK_SEPARATE, /* a relocatable vertex shader, linked at draw time */
   LINK_GL,       /* as the GL driver, which has no flat distances */
   DISTANCE_LINKS,
};

/* The varyings: a smooth one, a flat one and the distances. The vertex shader
 * copies attribute i to varying i, the fragment shader varying i to colour i. */
static const struct {
   gl_varying_slot slot;
   unsigned comps;
} distance_vars[] = {
   {VARYING_SLOT_VAR0, 2},
   {VARYING_SLOT_VAR1, 1},
   {VARYING_SLOT_CLIP_DIST0, 2},
};

static nir_shader *
build_distance_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "dist vs");
   nir_def *zero = nir_imm_int(&b, 0);
   for (unsigned i = 0; i <= ARRAY_SIZE(distance_vars); ++i) {
      const bool pos = i == ARRAY_SIZE(distance_vars);
      const unsigned comps = pos ? 4 : distance_vars[i].comps;
      nir_def *value = nir_load_input(
         &b, comps, 32, zero, .base = i, .dest_type = nir_type_float32,
         .io_semantics = {.location = VERT_ATTRIB_GENERIC0 + i,
                          .num_slots = 1});
      nir_store_output(&b, value, zero, .src_type = nir_type_float32,
                       .io_semantics = {.location = pos ? VARYING_SLOT_POS
                                                        : distance_vars[i].slot,
                                        .num_slots = 1});
   }
   b.shader->info.clip_distance_array_size = 1;
   b.shader->info.cull_distance_array_size = 1;
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static nir_def *
load_varying(nir_builder *b, enum distance_read mode, gl_varying_slot slot,
             unsigned component, unsigned comps)
{
   const nir_io_semantics sem = {.location = slot, .num_slots = 1};
   nir_def *zero = nir_imm_int(b, 0);
   if (mode == DISTANCE_FLAT) {
      return nir_load_input(b, comps, 32, zero, .component = component,
                            .io_semantics = sem, .dest_type = nir_type_float32);
   }

   nir_def *bary = nir_load_barycentric_pixel(
      b, 32,
      .interp_mode = mode == DISTANCE_LINEAR ? INTERP_MODE_NOPERSPECTIVE
                                             : INTERP_MODE_SMOOTH);
   return nir_load_interpolated_input(
      b, comps, 32, bary, zero, .component = component, .io_semantics = sem,
      .dest_type = nir_type_float32);
}

static nir_shader *
build_distance_fs(enum distance_read read)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "dist fs");
   nir_def *zero = nir_imm_int(&b, 0);
   for (unsigned i = 0; i < ARRAY_SIZE(distance_vars); ++i) {
      const enum distance_read mode = i == 0   ? DISTANCE_SMOOTH
                                      : i == 1 ? DISTANCE_FLAT
                                               : read;
      if (mode == DISTANCE_UNREAD)
         continue;

      nir_def *value = load_varying(&b, mode, distance_vars[i].slot, 0,
                                    distance_vars[i].comps);
      nir_store_output(
         &b, value, zero, .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0 + i, .num_slots = 1});
   }
   b.shader->info.clip_distance_array_size = 1;
   b.shader->info.cull_distance_array_size = 1;
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static void
optimize_distance_shader(nir_shader *s, void *data)
{
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, s, nir_opt_copy_prop);
      NIR_PASS(progress, s, nir_opt_constant_folding);
      NIR_PASS(progress, s, nir_opt_cse);
      NIR_PASS(progress, s, nir_opt_dce);
   } while (progress);
}

/* The UVS index that the vertex shader stores component c of attribute i to,
 * among the varyings or among the clip distances, or -1. */
static int
stored_uvs_index(nir_shader *vs, const struct agx_unlinked_uvs_layout *layout,
                 unsigned i, unsigned c, bool clip)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(vs)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
         if (store->intrinsic != nir_intrinsic_store_uvs_agx ||
             !nir_src_is_const(store->src[1]))
            continue;
         const nir_scalar value =
            nir_scalar_chase_movs(nir_get_scalar(store->src[0].ssa, 0));
         if (!nir_scalar_is_intrinsic(value) ||
             nir_scalar_intrinsic_op(value) != nir_intrinsic_load_input)
            continue;
         nir_intrinsic_instr *load = nir_def_as_intrinsic(value.def);
         const unsigned index = nir_src_as_uint(store->src[1]);
         if (nir_intrinsic_io_semantics(load).location ==
                VERT_ATTRIB_GENERIC0 + i &&
             nir_intrinsic_component(load) + value.comp == c &&
             (index >= layout->group_offs[UVS_CLIP_DIST]) == clip)
            return index;
      }
   }
   return -1;
}

/* The varying component that the fragment shader writes to component c of
 * colour i. Linking can move it. */
static bool
fragment_input(nir_shader *fs, unsigned i, unsigned c, unsigned *slot,
               unsigned *component)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(fs)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
         if (store->intrinsic != nir_intrinsic_store_output ||
             nir_intrinsic_io_semantics(store).location !=
                FRAG_RESULT_DATA0 + i)
            continue;
         const nir_scalar value =
            nir_scalar_chase_movs(nir_get_scalar(store->src[0].ssa, c));
         if (!nir_scalar_is_intrinsic(value))
            return false;
         nir_intrinsic_instr *load = nir_def_as_intrinsic(value.def);
         *slot = nir_intrinsic_io_semantics(load).location;
         *component = nir_intrinsic_component(load) + value.comp;
         return true;
      }
   }
   return false;
}

/* The shade model of a flat binding of the distances, and whether its words are
 * among the flat ones of the vertex. */
static bool
check_flat_binding(struct agx_varyings_vs *linked, unsigned user_size,
                   unsigned smooth, unsigned flat, unsigned provoking,
                   enum agx_shade_model shade_model)
{
   struct agx_varyings_fs fs = {
      .nr_cf = 2,
      .nr_bindings = 1,
      .bindings[0] = {.slot = VARYING_SLOT_CLIP_DIST0, .count = 2},
   };
   uint8_t table[AGX_CF_BINDING_HEADER_LENGTH + AGX_CF_BINDING_LENGTH] = {0};
   bool generate_primitive_id;
   agx_link_varyings_vs_fs(table, linked, user_size, &fs, provoking, 0,
                           &generate_primitive_id);
   agx_unpack(NULL, table + AGX_CF_BINDING_HEADER_LENGTH, CF_BINDING, cfg);

   /* W comes before the varyings of each vertex. */
   return cfg.shade_model == shade_model && cfg.components == 2 &&
          cfg.base_slot >= 1 + smooth && cfg.base_slot + 2 <= 1 + smooth + flat;
}

/* The clipper interpolates the smooth and linear words of the vertex and copies
 * the flat ones, so distances that are read flat must be among the latter
 * (issue #3664). Any other read leaves them where they are. The vertex shader
 * must store each word where the fragment shader finds it. */
static bool
check_distance_qualifiers(enum distance_read read, enum distance_link link)
{
   nir_shader *vs = build_distance_vs(), *fs = build_distance_fs(read);
   if (link != LINK_SEPARATE) {
      nir_shader *stages[] = {vs, fs};
      nir_opt_varyings_bulk(stages, ARRAY_SIZE(stages), true, UINT32_MAX,
                            UINT32_MAX, optimize_distance_shader, NULL, NULL);
      agx_nir_link_unread_distances(vs,
                                    link == LINK_GL ? 0 : fs->info.inputs_read);
   }

   agx_nir_link_unread_distances(fs, fs->info.inputs_read);
   const uint64_t linear = fs->info.linear_varyings;
   uint64_t flat = ~(linear | fs->info.perspective_varyings);
   if (link == LINK_GL)
      flat &= fs->info.inputs_read & ~AGX_DISTANCE_SLOTS;

   NIR_PASS(_, vs, nir_lower_io_to_scalar, nir_var_shader_out, NULL, NULL);
   NIR_PASS(_, vs, agx_nir_lower_cull_distance_vs);
   struct agx_unlinked_uvs_layout layout = {0};
   agx_nir_lower_uvs(vs, &layout, false, link == LINK_SEPARATE, -1);
   optimize_distance_shader(vs, NULL);

   struct agx_varyings_vs linked;
   uint8_t map[AGX3_UVS_RELOC_MAP_SIZE];
   agx_assign_uvs(&linked, &layout, flat, linear);
   agx_uvs_relocation_map(&layout, flat, linear, map);

   bool ok = layout.relocatable == (link == LINK_SEPARATE);
   for (unsigned i = 0; i < ARRAY_SIZE(distance_vars); ++i) {
      const bool distance = distance_vars[i].slot == VARYING_SLOT_CLIP_DIST0;
      for (unsigned c = 0; c < distance_vars[i].comps; ++c) {
         const int index = stored_uvs_index(vs, &layout, i, c, false);
         unsigned slot = distance_vars[i].slot, component = c;
         if (!distance || read != DISTANCE_UNREAD)
            ok &= fragment_input(fs, i, c, &slot, &component);
         ok &= index >= 0 && map[index] == linked.slots[slot] + component;
      }
   }
   /* The clipper always gets the clip distance, and no cull distance. */
   ok &= stored_uvs_index(vs, &layout, 2, 0, true) ==
         layout.group_offs[UVS_CLIP_DIST];
   ok &= stored_uvs_index(vs, &layout, 2, 1, true) == -1;

   /* agx_nir_lower_cull_distance_vs() adds a linear word. */
   unsigned smooth = 2, num_flat = 1, num_linear = 1;
   if (read == DISTANCE_LINEAR)
      num_linear += 2;
   else if (read == DISTANCE_FLAT && link != LINK_GL)
      num_flat += 2;
   else
      smooth += 2;
   agx_unpack(NULL, &linked.counts_32, VARYING_COUNTS, counts);
   ok &= counts.smooth == smooth && counts.flat == num_flat &&
         counts.linear == num_linear;

   if (read == DISTANCE_FLAT && link != LINK_GL) {
      ok &= check_flat_binding(&linked, layout.user_size, smooth, num_flat, 0,
                               AGX_SHADE_MODEL_FLAT_VERTEX_0);
      ok &= check_flat_binding(&linked, layout.user_size, smooth, num_flat, 2,
                               AGX_SHADE_MODEL_FLAT_VERTEX_2);
   }

   ralloc_free(vs);
   ralloc_free(fs);
   return ok;
}

/* The same with a number of clip and of cull distances, which share slots. The
 * vertex shader copies attributes 2 and 3 to the words of the two slots, and
 * the fragment shader word i to component i % 4 of colour 2 + i / 4. */
static nir_shader *
build_mixed_distance_vs(unsigned clips, unsigned culls)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "mixed dist vs");
   const struct {
      gl_varying_slot slot;
      unsigned comps;
   } vars[] = {
      {VARYING_SLOT_VAR0, 2},
      {VARYING_SLOT_VAR1, 1},
      {VARYING_SLOT_CLIP_DIST0, MIN2(clips + culls, 4)},
      {VARYING_SLOT_CLIP_DIST1, MAX2(clips + culls, 4) - 4},
      {VARYING_SLOT_POS, 4},
   };
   nir_def *zero = nir_imm_int(&b, 0);
   for (unsigned i = 0; i < ARRAY_SIZE(vars); ++i) {
      if (!vars[i].comps)
         continue;
      nir_def *value = nir_load_input(
         &b, vars[i].comps, 32, zero, .base = i, .dest_type = nir_type_float32,
         .io_semantics = {.location = VERT_ATTRIB_GENERIC0 + i,
                          .num_slots = 1});
      nir_store_output(
         &b, value, zero, .src_type = nir_type_float32,
         .io_semantics = {.location = vars[i].slot, .num_slots = 1});
   }
   b.shader->info.clip_distance_array_size = clips;
   b.shader->info.cull_distance_array_size = culls;
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

/* An array that is not read is not declared either, so without clip distances
 * the cull distances are packed at another place than in the vertex shader. */
static nir_shader *
build_mixed_distance_fs(unsigned clips, unsigned culls,
                        enum distance_read clip_read,
                        enum distance_read cull_read)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "mixed dist fs");
   nir_def *colours[4] = {
      load_varying(&b, DISTANCE_SMOOTH, VARYING_SLOT_VAR0, 0, 2),
      load_varying(&b, DISTANCE_FLAT, VARYING_SLOT_VAR1, 0, 1),
   };
   const unsigned declared_clips = clip_read == DISTANCE_UNREAD ? 0 : clips;
   nir_def *words[8];
   for (unsigned i = 0; i < ARRAY_SIZE(words); ++i) {
      const bool clip = i < clips;
      const enum distance_read mode = i >= clips + culls ? DISTANCE_UNREAD
                                      : clip             ? clip_read
                                                         : cull_read;
      const unsigned word = clip ? i : i - clips + declared_clips;
      words[i] = mode == DISTANCE_UNREAD
                    ? nir_imm_float(&b, 0)
                    : load_varying(&b, mode, VARYING_SLOT_CLIP_DIST0 + word / 4,
                                   word % 4, 1);
   }
   colours[2] = nir_vec(&b, words, 4);
   colours[3] = nir_vec(&b, words + 4, 4);
   for (unsigned i = 0; i < ARRAY_SIZE(colours); ++i) {
      nir_store_output(
         &b, colours[i], nir_imm_int(&b, 0), .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0 + i, .num_slots = 1});
   }
   b.shader->info.clip_distance_array_size = declared_clips;
   b.shader->info.cull_distance_array_size =
      cull_read == DISTANCE_UNREAD ? 0 : culls;
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

/* gl_ClipDistance and gl_CullDistance can have different qualifiers, although
 * they share slots (issue #3740). Each word must be among those that the
 * clipper treats as its qualifier says, and be where the fragment shader finds
 * it. The passes run in the order of the Vulkan driver. */
static bool
check_mixed_distances(unsigned clips, unsigned culls,
                      enum distance_read clip_read,
                      enum distance_read cull_read, enum distance_link link)
{
   nir_shader *vs = build_mixed_distance_vs(clips, culls);
   nir_shader *fs = build_mixed_distance_fs(clips, culls, clip_read, cull_read);
   if (link == LINK_PIPELINE) {
      agx_nir_link_distance_inputs(fs, vs);
      nir_shader *stages[] = {vs, fs};
      nir_opt_varyings_bulk(stages, ARRAY_SIZE(stages), true, UINT32_MAX,
                            UINT32_MAX, optimize_distance_shader, NULL, NULL);
   }
   agx_nir_separate_cull_distances(fs);
   optimize_distance_shader(fs, NULL);
   if (link == LINK_PIPELINE)
      agx_nir_link_distances(vs, fs);

   agx_nir_link_unread_distances(fs, fs->info.inputs_read);
   const uint64_t linear = fs->info.linear_varyings;
   const uint64_t flat = ~(linear | fs->info.perspective_varyings);

   NIR_PASS(_, vs, nir_lower_io_to_scalar, nir_var_shader_out, NULL, NULL);
   NIR_PASS(_, vs, agx_nir_lower_cull_distance_vs);
   NIR_PASS(_, vs, agx_nir_separate_cull_distances);
   /* A second time does nothing */
   bool ok = !agx_nir_separate_cull_distances(vs) &&
             !agx_nir_separate_cull_distances(fs);

   struct agx_unlinked_uvs_layout layout = {0};
   agx_nir_lower_uvs(vs, &layout, false, link == LINK_SEPARATE, -1);
   optimize_distance_shader(vs, NULL);

   struct agx_varyings_vs linked;
   uint8_t map[AGX3_UVS_RELOC_MAP_SIZE];
   agx_assign_uvs(&linked, &layout, flat, linear);
   agx_uvs_relocation_map(&layout, flat, linear, map);
   agx_unpack(NULL, &linked.counts_32, VARYING_COUNTS, counts);

   ok &= layout.relocatable == (link == LINK_SEPARATE);
   ok &= layout.size - layout.group_offs[UVS_CLIP_DIST] == clips;
   for (unsigned i = 0; i < clips + culls; ++i) {
      const bool clip = i < clips;
      const enum distance_read mode = clip ? clip_read : cull_read;

      /* The clipper gets the clip distances, and no cull distance. */
      ok &= stored_uvs_index(vs, &layout, 2 + i / 4, i % 4, true) ==
            (clip ? (int)(layout.group_offs[UVS_CLIP_DIST] + i) : -1);
      if (mode == DISTANCE_UNREAD)
         continue;

      const int index = stored_uvs_index(vs, &layout, 2 + i / 4, i % 4, false);
      const unsigned expected = clip ? 4 * VARYING_SLOT_CLIP_DIST0 + i
                                     : 4 * VARYING_SLOT_CULL_DIST0 + i - clips;
      unsigned slot = 0, component = 0;
      ok &= fragment_input(fs, 2 + i / 4, i % 4, &slot, &component);
      ok &= 4 * slot + component == expected;
      ok &= index >= 0 && map[index] == linked.slots[slot] + component;

      /* After the position come the smooth, the flat and the linear words. */
      const unsigned flat_base = 4 + counts.smooth;
      const unsigned linear_base = flat_base + counts.flat;
      const unsigned word = linked.slots[slot] + component;
      ok &= mode == DISTANCE_SMOOTH ? word >= 4 && word < flat_base
            : mode == DISTANCE_FLAT
               ? word >= flat_base && word < linear_base
               : word >= linear_base && word < linear_base + counts.linear;
   }

   ralloc_free(vs);
   ralloc_free(fs);
   return ok;
}

/* Writing only element 1 of a varying array yields a single written varying
 * slot (single_vary=true): store_uvs_agx must target group_offs[UVS_VARYINGS]
 * without adding offset * 4 past layout.size. */
static bool
check_const_offset_sparse_single_vary(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "sparse");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), zero, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS,
                                     .num_slots = 1});
   nir_store_output(&b, nir_imm_ivec2(&b, 200, 201), nir_imm_int(&b, 1),
                    .write_mask = 0x3, .src_type = nir_type_uint32,
                    .io_semantics = {.location = VARYING_SLOT_VAR0,
                                     .num_slots = 3});
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_VAR(1);
   b.shader->info.known_interpolation_qualifiers = true;
   b.shader->info.perspective_varyings = VARYING_BIT_VAR(1);

   struct agx_unlinked_uvs_layout layout = {0};
   agx_nir_lower_uvs(b.shader, &layout, false, false, -1);
   NIR_PASS(_, b.shader, nir_opt_constant_folding);
   NIR_PASS(_, b.shader, nir_opt_copy_prop);

   bool ok = layout.size == 6 && layout.components[VARYING_SLOT_VAR0] == 0 &&
             layout.components[VARYING_SLOT_VAR1] == 2;
   unsigned matched = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_uvs_agx)
               continue;
            if (!nir_src_is_const(intr->src[1])) {
               ok = false;
               continue;
            }
            const unsigned idx = nir_src_as_uint(intr->src[1]);
            ok &= idx < layout.size;
            if (nir_src_is_const(intr->src[0])) {
               const uint32_t val = nir_src_as_uint(intr->src[0]);
               if (val == 200 || val == 201) {
                  ok &= idx == layout.group_offs[UVS_VARYINGS] + (val - 200);
                  matched |= 1u << (val - 200);
               }
            }
         }
      }
   }
   ok &= matched == 0x3u;
   ralloc_free(b.shader);
   return ok;
}

/* Constant offset=1 on VARYING_SLOT_CLIP_DIST0 resolves to CLIP_DIST1:
 * - when clip_distance_array_size == 4 (cull distance in CLIP_DIST1), no
 *   out-of-bounds UVS_CLIP_DIST store may be emitted past clip_base + 3;
 * - when clip_distance_array_size == 6, clip components 4..5 write clip_base+4..5. */
static bool
check_const_offset_clip_cull(unsigned clip_size)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "clip-off");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), zero, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS,
                                     .num_slots = 1});
   nir_store_output(&b, nir_imm_ivec2(&b, 300, 301), nir_imm_int(&b, 1),
                    .write_mask = 0x3, .src_type = nir_type_uint32,
                    .io_semantics = {.location = VARYING_SLOT_CLIP_DIST0,
                                     .num_slots = 2});
   nir_store_output(&b, nir_imm_int(&b, 400), zero, .write_mask = 0x1,
                    .src_type = nir_type_uint32,
                    .io_semantics = {.location = VARYING_SLOT_VAR0,
                                     .num_slots = 1});
   b.shader->info.outputs_written =
      VARYING_BIT_POS | VARYING_BIT_CLIP_DIST1 | VARYING_BIT_VAR(0);
   b.shader->info.clip_distance_array_size = clip_size;
   b.shader->info.known_interpolation_qualifiers = true;
   b.shader->info.perspective_varyings =
      VARYING_BIT_CLIP_DIST1 | VARYING_BIT_VAR(0);

   struct agx_unlinked_uvs_layout layout = {0};
   agx_nir_lower_uvs(b.shader, &layout, false, false, -1);
   NIR_PASS(_, b.shader, nir_opt_constant_folding);
   NIR_PASS(_, b.shader, nir_opt_copy_prop);

   const unsigned clip_base = layout.group_offs[UVS_CLIP_DIST];
   const unsigned vary_base = layout.group_offs[UVS_VARYINGS];
   const unsigned vary_end = vary_base + layout.user_size;
   unsigned clip_hits = 0, vary_300_hits = 0, vary_400_hits = 0;
   bool ok = clip_base == vary_end && clip_base + clip_size == layout.size;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_uvs_agx)
               continue;
            if (!nir_src_is_const(intr->src[1])) {
               ok = false;
               continue;
            }
            const unsigned idx = nir_src_as_uint(intr->src[1]);
            ok &= idx < layout.size;
            if (!nir_src_is_const(intr->src[0]))
               continue;
            const uint32_t val = nir_src_as_uint(intr->src[0]);
            if (val == 300 || val == 301) {
               if (idx >= clip_base && idx < clip_base + clip_size) {
                  ok &= clip_size == 6 && idx == clip_base + 4 + (val - 300);
                  clip_hits |= 1u << (val - 300);
               } else {
                  ok &= idx >= vary_base && idx < vary_end;
                  vary_300_hits++;
               }
            } else if (val == 400) {
               ok &= idx >= vary_base && idx < vary_end;
               vary_400_hits++;
            }
         }
      }
   }
   ok &= vary_300_hits == 2 && vary_400_hits == 1;
   ok &= clip_hits == (clip_size == 6 ? 0x3u : 0u);
   ralloc_free(b.shader);
   return ok;
}

/* gl_PrimitiveID is a flat word even if the fragment shader's masks leave it
 * out, and its placeholder moves with it. */
static bool
check_primitive_id(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "prim-id");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), zero, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS,
                                     .num_slots = 1});
   nir_store_output(&b, nir_load_vertex_id(&b), zero, .write_mask = 0x1,
                    .src_type = nir_type_uint32,
                    .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_ID,
                                     .num_slots = 1});
   nir_store_output(&b, nir_imm_vec2(&b, 1, 2), zero, .write_mask = 0x3,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_VAR0,
                                     .num_slots = 1});
   b.shader->info.outputs_written =
      VARYING_BIT_POS | VARYING_BIT_PRIMITIVE_ID | VARYING_BIT_VAR(0);

   struct agx_unlinked_uvs_layout layout = {0};
   agx_nir_lower_uvs(b.shader, &layout, false, true, -1);

   struct agx_varyings_vs linked, placeholder;
   uint8_t map[AGX3_UVS_RELOC_MAP_SIZE];
   agx_assign_uvs(&placeholder, &layout, 0, 0);
   agx_assign_uvs(&linked, &layout, 0, VARYING_BIT_VAR(0));
   agx_uvs_relocation_map(&layout, 0, VARYING_BIT_VAR(0), map);
   agx_unpack(NULL, &placeholder.counts_32, VARYING_COUNTS, smooth_var);
   agx_unpack(NULL, &linked.counts_32, VARYING_COUNTS, linear_var);

   bool ok = smooth_var.smooth == 2 && smooth_var.flat == 1 &&
             smooth_var.linear == 0;
   ok &= linear_var.smooth == 0 && linear_var.flat == 1 &&
         linear_var.linear == 2;
   ok &= placeholder.slots[VARYING_SLOT_PRIMITIVE_ID] == 6;
   ok &= linked.slots[VARYING_SLOT_PRIMITIVE_ID] == 4;
   ok &= map[6] == 4;
   ralloc_free(b.shader);
   return ok;
}

/* Two fragment shaders must get the same masks exactly if linking gives every
 * varying the same index for both. Try each set of these slots with each
 * qualifier of every slot. */
static bool
check_placement_masks(void)
{
   static const struct {
      gl_varying_slot slot;
      unsigned comps;
   } slots[] = {
      {VARYING_SLOT_CLIP_DIST0, 2},
      {VARYING_SLOT_LAYER, 1},          /* always flat */
      {VARYING_SLOT_CULL_PRIMITIVE, 1}, /* always linear */
      {VARYING_SLOT_VIEW_INDEX, 1},     /* never flat */
      {VARYING_SLOT_VAR0, 4},
      {VARYING_SLOT_VAR1, 1},
      {VARYING_SLOT_VAR2, 3},
   };
   static struct {
      uint64_t flat, linear;
      uint8_t map[AGX3_UVS_RELOC_MAP_SIZE];
   } seen[3 * 3 * 3 * 3 * 3 * 3 * 3];
   static_assert(ARRAY_SIZE(slots) == 7, "seen[] holds 3^7 entries");

   bool ok = true;
   for (unsigned set = 1; set < BITFIELD_BIT(ARRAY_SIZE(slots)); ++set) {
      struct agx_unlinked_uvs_layout layout = {
         .relocatable = true,
         .group_offs[UVS_VARYINGS] = 4,
      };
      unsigned combinations = 1;
      u_foreach_bit(i, set) {
         layout.written |= BITFIELD64_BIT(slots[i].slot);
         layout.components[slots[i].slot] = slots[i].comps;
         combinations *= 3;
      }

      unsigned count = 0;
      for (unsigned c = 0; c < combinations; ++c) {
         uint64_t qualifier[3] = {0}; /* smooth, flat, linear */
         unsigned digits = c;
         u_foreach_bit(i, set) {
            qualifier[digits % 3] |= BITFIELD64_BIT(slots[i].slot);
            digits /= 3;
         }
         /* gl_Layer is an integer. */
         if (qualifier[2] & VARYING_BIT_LAYER)
            continue;

         uint64_t flat = qualifier[1], linear = qualifier[2];
         agx_uvs_placement_masks(&layout, &flat, &linear);

         /* A caller that remembers the masks compares no more than this. */
         const struct agx_unlinked_uvs_layout bare = {
            .written = layout.written,
         };
         uint64_t flat2 = qualifier[1], linear2 = qualifier[2];
         agx_uvs_placement_masks(&bare, &flat2, &linear2);
         ok &= flat2 == flat && linear2 == linear;

         /* A program linked without a fragment shader has zero masks. */
         if (c == 0)
            ok &= !flat && !linear;

         uint8_t map[AGX3_UVS_RELOC_MAP_SIZE];
         agx_uvs_relocation_map(&layout, qualifier[1], qualifier[2], map);
         for (unsigned i = 0; i < count; ++i) {
            const bool same_masks =
               seen[i].flat == flat && seen[i].linear == linear;
            ok &= same_masks == !memcmp(seen[i].map, map, sizeof(map));
         }

         seen[count].flat = flat;
         seen[count].linear = linear;
         memcpy(seen[count].map, map, sizeof(map));
         count++;

         /* The new masks must link the same program as the old ones. */
         agx_uvs_relocation_map(&layout, flat, linear, map);
         ok &= !memcmp(seen[count - 1].map, map, sizeof(map));
      }
   }
   return ok;
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   bool ok = true;
   if (!check_relocatable(false)) {
      fprintf(stderr, "relocatable layout: FAIL\n");
      ok = false;
   }
   if (!check_relocatable(true)) {
      fprintf(stderr, "relocatable layout, layer zeroed: FAIL\n");
      ok = false;
   }
   if (!check_linked()) {
      fprintf(stderr, "linked layout: FAIL\n");
      ok = false;
   }
   if (!check_placement_masks()) {
      fprintf(stderr, "one pair of masks per placement: FAIL\n");
      ok = false;
   }
   if (!check_full_interface(3, false) || !check_full_interface(3, true) ||
       !check_full_interface(4, false)) {
      fprintf(stderr, "full vertex interface: FAIL\n");
      ok = false;
   }
   if (!check_const_offset_subvec4(false) || !check_const_offset_subvec4(true)) {
      fprintf(stderr, "const offset sub-vec4 array: FAIL\n");
      ok = false;
   }
   if (!check_primitive_id()) {
      fprintf(stderr, "flat primitive ID: FAIL\n");
      ok = false;
   }
   if (!check_const_offset_sparse_single_vary()) {
      fprintf(stderr, "const offset sparse single vary: FAIL\n");
      ok = false;
   }
   if (!check_const_offset_clip_cull(4) || !check_const_offset_clip_cull(6)) {
      fprintf(stderr, "const offset clip/cull distance: FAIL\n");
      ok = false;
   }
   for (unsigned i = 0; i < DISTANCE_READS * DISTANCE_LINKS; ++i) {
      const unsigned read = i / DISTANCE_LINKS, link = i % DISTANCE_LINKS;
      if (!check_distance_qualifiers(read, link)) {
         fprintf(stderr, "distance qualifiers, read %u, link %u: FAIL\n", read,
                 link);
         ok = false;
      }
   }
   static const uint8_t distance_sizes[][2] = {
      {1, 1}, {3, 2}, {2, 3}, {1, 4}, {4, 1}, {5, 3}, {3, 5},
   };
   for (unsigned i = 0;
        i < ARRAY_SIZE(distance_sizes) * DISTANCE_READS * DISTANCE_READS * 2;
        ++i) {
      const enum distance_link link = i % 2 ? LINK_SEPARATE : LINK_PIPELINE;
      const unsigned clip_read = i / 2 % DISTANCE_READS;
      const unsigned cull_read = i / 2 / DISTANCE_READS % DISTANCE_READS;
      const uint8_t *size =
         distance_sizes[i / 2 / DISTANCE_READS / DISTANCE_READS];
      if (!check_mixed_distances(size[0], size[1], clip_read, cull_read,
                                 link)) {
         fprintf(stderr,
                 "%u clip distances, read %u, and %u cull distances, read %u, "
                 "link %u: FAIL\n",
                 size[0], clip_read, size[1], cull_read, link);
         ok = false;
      }
   }
   glsl_type_singleton_decref();
   return ok ? 0 : 1;
}
