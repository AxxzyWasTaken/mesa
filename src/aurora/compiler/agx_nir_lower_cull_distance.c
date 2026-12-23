/*
 * Copyright 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/macros.h"
#include "agx_compile.h"
#include "agx_nir.h"
#include "glsl_types.h"
#include "nir_builder_opcodes.h"
#include "shader_enums.h"

/*
 * Lower cull distance to discard. From the spec:
 *
 *    If the cull distance for any enabled cull half-space is negative for all
 *    of the vertices of the primitive under consideration, the primitive is
 *    discarded.
 *
 * We don't have a direct way to read the cull distance at non-provoking
 * vertices in the fragment shader. Instead, we interpolate the quantity:
 *
 *    cull distance >= 0.0 ? 1.0 : 0.0
 *
 * Then, the discard condition is equivalent to:
 *
 *    "quantity is zero for all vertices of the primitive"
 *
 * which by linearity is equivalent to:
 *
 *    quantity is zero somewhere in the primitive and quantity has zero
 *    first-order screen space derivatives.
 *
 * which we can determine with ease in the fragment shader.
 */

static bool
lower_write(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   const bool mesh = intr->intrinsic == nir_intrinsic_store_per_vertex_output;
   if (intr->intrinsic != nir_intrinsic_store_output && !mesh)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location != VARYING_SLOT_CLIP_DIST0 &&
       sem.location != VARYING_SLOT_CLIP_DIST1)
      return false;

   signed loc = sem.location + nir_src_as_uint(intr->src[mesh ? 2 : 1]);
   unsigned total_component =
      (loc - VARYING_SLOT_CLIP_DIST0) * 4 +
      nir_intrinsic_component(intr);

   unsigned base = b->shader->info.clip_distance_array_size;
   if (total_component < base)
      return false;

   unsigned component = total_component - base;

   if (component >= b->shader->info.cull_distance_array_size)
      return false;

   assert(nir_src_num_components(intr->src[0]) == 1 && "must be scalarized");

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *offs = nir_imm_int(b, component / 4);
   nir_def *v = nir_b2f32(b, nir_fge_imm(b, intr->src[0].ssa, 0.0));

   if (mesh) {
      nir_store_per_vertex_output(b, v, intr->src[1].ssa, offs,
                                 .component = component % 4,
                                 .src_type = nir_type_float32,
                                 .io_semantics.location = VARYING_SLOT_CULL_PRIMITIVE,
                                 .io_semantics.num_slots = 2);
   } else {
      nir_store_output(b, v, offs, .component = component % 4,
                       .src_type = nir_type_float32,
                       .io_semantics.location = VARYING_SLOT_CULL_PRIMITIVE,
                       .io_semantics.num_slots = 2);
   }

   return true;
}

bool
agx_nir_lower_cull_distance_vs(nir_shader *s)
{
   assert(s->info.stage == MESA_SHADER_VERTEX ||
          s->info.stage == MESA_SHADER_TESS_EVAL ||
          s->info.stage == MESA_SHADER_MESH);

   nir_shader_intrinsics_pass(s, lower_write, nir_metadata_control_flow, NULL);

   s->info.outputs_written |=
      BITFIELD64_RANGE(VARYING_SLOT_CULL_PRIMITIVE,
                       DIV_ROUND_UP(s->info.cull_distance_array_size, 4));
   return true;
}

/*
 * gl_ClipDistance and gl_CullDistance are two arrays, each with an
 * interpolation qualifier of its own, but nir_merge_clip_cull_distance_vars()
 * packs the cull distances behind the clip distances in the CLIP_DIST slots.
 * A slot of the vertex output and a coefficient binding have one qualifier, so
 * once nothing needs the packed form, the cull distances move to the CULL_DIST
 * slots.
 *
 * Distances are counted here in words from CLIP_DIST0.x. The CULL_DIST slots
 * follow the CLIP_DIST ones, so they start at word 8.
 */
#define CULL_DIST_WORD 8
static_assert(VARYING_SLOT_CULL_DIST0 ==
                 VARYING_SLOT_CLIP_DIST0 + CULL_DIST_WORD / 4,
              "word order");

#define DISTANCE_SLOTS                                                         \
   (VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1 | VARYING_BIT_CULL_DIST0 | \
    VARYING_BIT_CULL_DIST1)

struct distance_move {
   /* The sizes of the arrays as they are packed now */
   unsigned clip, cull;

   /* The sizes afterwards, and the word that the cull distances move to */
   unsigned new_clip, new_cull, cull_word;

   /* Whether to move PerVertexKHR inputs too */
   bool per_vertex;
};

/* Returns the new word of a distance, or -1 if it is past the end of its array
 * afterwards. */
static int
moved_word(const struct distance_move *move, unsigned word)
{
   if (word < move->clip)
      return word < move->new_clip ? (int)word : -1;

   const unsigned i = word - move->clip;
   if (i >= move->cull)
      return word;

   return i < move->new_cull ? (int)(move->cull_word + i) : -1;
}

static void
set_distance_word(nir_intrinsic_instr *intr, unsigned word)
{
   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   sem.location = VARYING_SLOT_CLIP_DIST0 + word / 4;
   nir_intrinsic_set_io_semantics(intr, sem);
   nir_intrinsic_set_component(intr, word % 4);
}

static bool
move_distance(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct distance_move *move = data;
   const bool fs = b->shader->info.stage == MESA_SHADER_FRAGMENT;
   const bool store = !nir_intrinsic_infos[intr->intrinsic].has_dest;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_input_vertex:
      if (!move->per_vertex)
         return false;
      FALLTHROUGH;
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input:
      if (!fs)
         return false;
      break;
   case nir_intrinsic_store_output:
   case nir_intrinsic_store_per_vertex_output:
      if (fs)
         return false;
      break;
   default:
      return false;
   }

   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location != VARYING_SLOT_CLIP_DIST0 &&
       sem.location != VARYING_SLOT_CLIP_DIST1)
      return false;

   nir_src *offset = nir_get_io_offset_src(intr);
   unsigned word = 4 * (sem.location - VARYING_SLOT_CLIP_DIST0) +
                   nir_intrinsic_component(intr);

   b->cursor = nir_before_instr(&intr->instr);

   /* An access with a computed index stays in the array whose base it has. */
   if (!nir_src_is_const(*offset)) {
      const int to = moved_word(move, word);
      if (to == (int)word)
         return false;

      if (to >= 0) {
         set_distance_word(intr, to);
      } else {
         if (!store) {
            nir_def_rewrite_uses(
               &intr->def,
               nir_undef(b, intr->def.num_components, intr->def.bit_size));
         }
         nir_instr_remove(&intr->instr);
      }
      return true;
   }

   word += 4 * nir_src_as_uint(*offset);

   const unsigned mask = store ? nir_intrinsic_write_mask(intr)
                               : BITFIELD_MASK(intr->def.num_components);
   bool moves = false;
   u_foreach_bit(c, mask)
      moves |= moved_word(move, word + c) != (int)(word + c);

   if (!moves)
      return false;

   /* The components can be of both arrays, so access each on its own. */
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *channels[NIR_MAX_VEC_COMPONENTS];
   u_foreach_bit(c, mask) {
      const int to = moved_word(move, word + c);
      if (to < 0) {
         if (!store)
            channels[c] = nir_undef(b, 1, intr->def.bit_size);
         continue;
      }

      nir_intrinsic_instr *one =
         nir_intrinsic_instr_create(b->shader, intr->intrinsic);
      nir_intrinsic_copy_const_indices(one, intr);
      one->num_components = 1;
      for (unsigned i = 0; i < nir_intrinsic_infos[intr->intrinsic].num_srcs;
           ++i)
         one->src[i] = nir_src_for_ssa(intr->src[i].ssa);
      *nir_get_io_offset_src(one) = nir_src_for_ssa(zero);

      if (store) {
         one->src[0] = nir_src_for_ssa(nir_channel(b, intr->src[0].ssa, c));
         nir_intrinsic_set_write_mask(one, 1);
      } else {
         nir_def_init(&one->instr, &one->def, 1, intr->def.bit_size);
         channels[c] = &one->def;
      }

      nir_io_semantics one_sem = sem;
      one_sem.num_slots = 1;
      nir_intrinsic_set_io_semantics(one, one_sem);
      set_distance_word(one, to);
      nir_builder_instr_insert(b, &one->instr);
   }

   if (!store) {
      nir_def_rewrite_uses(&intr->def,
                           nir_vec(b, channels, intr->def.num_components));
   }

   nir_instr_remove(&intr->instr);
   return true;
}

static bool
gather_distance_outputs(UNUSED nir_builder *b, nir_intrinsic_instr *intr,
                        void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output &&
       intr->intrinsic != nir_intrinsic_store_per_vertex_output)
      return false;

   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   const nir_src *offset = nir_get_io_offset_src(intr);
   uint64_t *written = data;
   *written |= nir_src_is_const(*offset)
                  ? BITFIELD64_BIT(sem.location + nir_src_as_uint(*offset))
                  : BITFIELD64_RANGE(sem.location, sem.num_slots);
   return false;
}

static bool
move_distances(nir_shader *s, struct distance_move *move)
{
   if (!nir_shader_intrinsics_pass(s, move_distance, nir_metadata_control_flow,
                                   move))
      return false;

   if (s->info.stage == MESA_SHADER_FRAGMENT) {
      nir_shader_gather_info(s, nir_shader_get_entrypoint(s));
   } else {
      uint64_t written = 0;
      nir_shader_intrinsics_pass(s, gather_distance_outputs, nir_metadata_all,
                                 &written);
      s->info.outputs_written = (s->info.outputs_written & ~DISTANCE_SLOTS) |
                                (written & DISTANCE_SLOTS);
   }

   return true;
}

bool
agx_nir_separate_cull_distances(nir_shader *s)
{
   const unsigned clip = s->info.clip_distance_array_size;
   const unsigned cull = s->info.cull_distance_array_size;

   return cull && move_distances(s, &(struct distance_move){
                                       .clip = clip,
                                       .cull = cull,
                                       .new_clip = clip,
                                       .new_cull = cull,
                                       .cull_word = CULL_DIST_WORD,
                                    });
}

bool
agx_nir_link_distance_inputs(nir_shader *fs, const nir_shader *producer)
{
   assert(fs->info.stage == MESA_SHADER_FRAGMENT);

   struct distance_move move = {
      .clip = fs->info.clip_distance_array_size,
      .cull = fs->info.cull_distance_array_size,
      .new_clip = producer->info.clip_distance_array_size,
      .new_cull = producer->info.cull_distance_array_size,
      .cull_word = producer->info.clip_distance_array_size,
      .per_vertex = true,
   };
   assert(move.new_clip + move.new_cull <= CULL_DIST_WORD);

   fs->info.clip_distance_array_size = move.new_clip;
   fs->info.cull_distance_array_size = move.new_cull;

   return move_distances(fs, &move);
}

bool
agx_nir_lower_cull_distance_fs(nir_shader *s, unsigned nr_distances)
{
   assert(s->info.stage == MESA_SHADER_FRAGMENT);
   assert(nr_distances > 0);

   nir_builder b_ =
      nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));
   nir_builder *b = &b_;

   /* Test each half-space */
   nir_def *culled = nir_imm_false(b);

   for (unsigned i = 0; i < nr_distances; ++i) {
      /* Load the coefficient vector for this half-space. Imaginapple
       * partial derivatives and the value somewhere.
       */
      nir_def *cf = nir_load_coefficients_agx(
         b, nir_imm_int(b, 0), .component = i & 3,
         .io_semantics.location = VARYING_SLOT_CULL_PRIMITIVE + (i / 4),
         .io_semantics.num_slots = DIV_ROUND_UP(nr_distances, 4),
         .interp_mode = INTERP_MODE_NOPERSPECTIVE);

      /* If the coefficients are identically zero, then the quantity is
       * zero across the primtive <==> cull distance is negative across the
       * primitive <==> the primitive is culled.
       */
      nir_def *zero = nir_ball(b, nir_feq_imm(b, cf, 0));

      /* A constant plane may carry a marker in A instead of a zero
       * derivative: a nonzero significand with exponent 0 or 1, C holding the
       * constant (the rule cf_valid() and cf_constant_marker() in
       * interpolation lowering use). Comparing the marker with floating zero
       * would leave an all-negative cull half-space visible. The test is exact
       * whether or not a GPU tags its constant planes: an untagged constant
       * plane has A == 0 and falls through to the zero test, and a real
       * derivative of this 0/1 quantity across a primitive inside the
       * viewport can never be that small. So it is not a per-chip option.
       */
      nir_def *a = nir_channel(b, cf, 0);
      nir_def *small_exponent =
         nir_ult_imm(b, nir_iand_imm(b, a, 0x7f800000), 0x01000000);
      nir_def *significand =
         nir_ine_imm(b, nir_iand_imm(b, a, 0x007fffff), 0);
      nir_def *constant = nir_iand(b, small_exponent, significand);
      zero = nir_bcsel(b, constant,
                       nir_feq_imm(b, nir_channel(b, cf, 2), 0), zero);

      culled = nir_ior(b, culled, zero);
   }

   /* Emulate primitive culling by discarding fragments */
   nir_demote_if(b, culled);

   s->info.inputs_read |= BITFIELD64_RANGE(VARYING_SLOT_CULL_PRIMITIVE,
                                           DIV_ROUND_UP(nr_distances, 4));

   s->info.fs.uses_discard = true;
   return nir_progress(true, b->impl, nir_metadata_control_flow);
}
