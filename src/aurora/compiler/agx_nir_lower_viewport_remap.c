/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The part of the viewport transform that the hardware cannot do.
 *
 * Window coordinates have a limited range in the hardware. For a viewport whose
 * guard band gets out of it, the driver programs another viewport and the last
 * vertex stage moves the position to match (agx_viewport_axis()). The root table
 * holds the address of one struct agx_viewport_remap per viewport, or zero if
 * the hardware can take all viewports of the draw. That is the case for every
 * viewport inside of a framebuffer. The positions then stay as they are to the
 * last bit, and the driver only has shaders with this pass where it must.
 */

#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"

/* sizeof(struct agx_viewport_remap), as a shift. */
#define REMAP_SHIFT 4

/* As many viewports as the drivers and the hardware have. */
#define MAX_VIEWPORTS 16

static nir_def *
load_table(nir_builder *b, unsigned root_B)
{
   return nir_load_global_constant(
      b, 1, 64, nir_iadd_imm(b, nir_load_root_agx(b), root_B), .align_mul = 8,
      .access = ACCESS_CAN_SPECULATE);
}

/* Returns the new x and y in out. viewport is the index of the viewport, or NULL
 * for the first one. */
static void
remap(nir_builder *b, nir_def *table, nir_def *viewport, nir_def *x, nir_def *y,
      nir_def *w, nir_def *out[2])
{
   if (viewport) {
      nir_def *index =
         nir_umin_imm(b, nir_u2u32(b, viewport), MAX_VIEWPORTS - 1);
      table = nir_iadd(b, table,
                       nir_u2u64(b, nir_ishl_imm(b, index, REMAP_SHIFT)));
   }

   /* Two shaders that compute the same position have to end up with the same
    * position here too (agx_nir_preserve_position_order()). */
   const uint32_t fp = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_no_reassoc | nir_fp_no_transform;

   nir_def *c = nir_load_global_constant(b, 4, 32, table, .align_mul = 16);
   out[0] = nir_ffma(b, x, nir_channel(b, c, 0),
                     nir_fmul(b, w, nir_channel(b, c, 2)));
   out[1] = nir_ffma(b, y, nir_channel(b, c, 1),
                     nir_fmul(b, w, nir_channel(b, c, 3)));

   b->fp_math_ctrl = fp;
}

/* For the vertex, tessellation evaluation or geometry shader whose outputs the
 * hardware rasterizes. Those store each output once, in their last block.
 *
 * root_B is the offset of the address in the root table. */
bool
agx_nir_lower_viewport_remap(nir_shader *s, unsigned root_B)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_block *block = nir_impl_last_block(impl);
   nir_scalar pos[4] = {{0}};
   nir_def *viewport = NULL;
   nir_intrinsic_instr *stores[4];
   unsigned nr_stores = 0;
   nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;

      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_store_output)
         continue;

      const unsigned slot = nir_intrinsic_io_semantics(intr).location;
      if (slot == VARYING_SLOT_VIEWPORT) {
         viewport = intr->src[0].ssa;
      } else if (slot == VARYING_SLOT_POS) {
         assert(intr->src[0].ssa->bit_size == 32);
         assert(nr_stores < ARRAY_SIZE(stores));
         stores[nr_stores++] = intr;

         u_foreach_bit(i, nir_intrinsic_write_mask(intr)) {
            pos[nir_intrinsic_component(intr) + i] =
               nir_get_scalar(intr->src[0].ssa, i);
         }
      }
   }

   /* Without a position, nothing is drawn. */
   if (!pos[0].def || !pos[1].def || !pos[3].def)
      return false;

   /* The new position depends on x, y, w and, if written, the viewport index.
    * Place the conditional remap as early as all of those are ready so later
    * varying computations stay below the branch instead of crossing it live.
    * Move only the output stores that precede that point across the branch so
    * every store_output still lands in the final block. */
   nir_instr *anchor = NULL;
   nir_foreach_instr(instr, block) {
      if (instr == nir_def_instr(pos[0].def) ||
          instr == nir_def_instr(pos[1].def) ||
          instr == nir_def_instr(pos[3].def) ||
          (viewport && instr == nir_def_instr(viewport))) {
         anchor = instr;
      }
   }

   const bool after_anchor = anchor && anchor->type != nir_instr_type_phi;
   if (after_anchor) {
      nir_instr *move_after = anchor;
      nir_foreach_instr_safe(instr, block) {
         if (instr == anchor)
            break;

         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_store_output) {
            nir_instr_move(nir_after_instr(move_after), instr);
            move_after = instr;
         }
      }
   }

   nir_builder b = nir_builder_at(
      after_anchor ? nir_after_instr(anchor)
                   : nir_before_block_after_phis(block));
   nir_def *x = nir_mov_scalar(&b, pos[0]);
   nir_def *y = nir_mov_scalar(&b, pos[1]);
   nir_def *w = nir_mov_scalar(&b, pos[3]);
   nir_def *table = load_table(&b, root_B);

   nir_def *xy[2];
   nir_push_if(&b, nir_ine_imm(&b, table, 0));
   {
      remap(&b, table, viewport, x, y, w, xy);
   }
   nir_pop_if(&b, NULL);
   xy[0] = nir_if_phi(&b, xy[0], x);
   xy[1] = nir_if_phi(&b, xy[1], y);

   for (unsigned i = 0; i < nr_stores; ++i) {
      nir_def *value = stores[i]->src[0].ssa;
      const unsigned component = nir_intrinsic_component(stores[i]);

      b.cursor = nir_before_instr(&stores[i]->instr);
      u_foreach_bit(c, nir_intrinsic_write_mask(stores[i])) {
         if (component + c < 2)
            value = nir_vector_insert_imm(&b, value, xy[component + c], c);
      }
      nir_src_rewrite(&stores[i]->src[0], value);
   }

   return nir_progress(true, impl, nir_metadata_none);
}

/* For the epilogue of a mesh shader, which runs in the first subgroup and has
 * the vertices to export in threadgroup memory. After this their positions are
 * those for the hardware, so it has to be the last to look at them.
 *
 * position_B is the address of x of the first vertex. Each component has a plane
 * of its own, plane_stride_B apart. The high half of the word at
 * layer_viewport_B, if that is not negative, is the viewport of the vertex. */
void
agx_nir_remap_mesh_viewport(nir_builder *b, unsigned root_B, nir_def *count,
                            unsigned max_vertices, unsigned position_B,
                            unsigned plane_stride_B, int layer_viewport_B)
{
   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_def *table = load_table(b, root_B);

   nir_push_if(b, nir_ine_imm(b, table, 0));
   for (unsigned vertex = 0; vertex < max_vertices; vertex += 32) {
      nir_def *index = nir_iadd_imm(b, lane, vertex);
      nir_push_if(b, nir_ult(b, index, nir_u2u32(b, count)));
      {
         nir_def *offset = nir_imul_imm(b, index, 4);
         nir_def *pos[4] = {NULL};
         for (unsigned c = 0; c < 4; ++c) {
            if (c != 2) {
               pos[c] = nir_load_shared(
                  b, 1, 32,
                  nir_iadd_imm(b, offset, position_B + plane_stride_B * c),
                  .align_mul = 4);
            }
         }

         nir_def *viewport = NULL;
         if (layer_viewport_B >= 0) {
            viewport = nir_ushr_imm(
               b,
               nir_load_shared(b, 1, 32,
                               nir_iadd_imm(b, offset, layer_viewport_B),
                               .align_mul = 4),
               16);
         }

         nir_def *xy[2];
         remap(b, table, viewport, pos[0], pos[1], pos[3], xy);
         for (unsigned c = 0; c < 2; ++c) {
            nir_store_shared(
               b, xy[c],
               nir_iadd_imm(b, offset, position_B + plane_stride_B * c),
               .write_mask = 1, .align_mul = 4);
         }
      }
      nir_pop_if(b, NULL);
   }

   /* The export reads the positions outside of this subgroup. */
   nir_barrier(b, .execution_scope = SCOPE_SUBGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
   nir_pop_if(b, NULL);
}
