/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/bitset.h"
#include "util/u_dynarray.h"

/*
 * Selective scalarization, sinking, and uniform-select guarding for fragment
 * shader varyings (load_interpolated_input).
 *
 * When a fragment shader uses derivatives (ddx/ddy) inside control flow,
 * nir_move_load_input is disabled across the entire shader, pinning every
 * varying in the entry block even when individual channels never feed
 * derivatives or subgroup/quad ops. That extends varying live ranges across
 * heavy early blocks (increasing GPR pressure), evaluates unused channels on
 * discarded quadgroups before sample_mask_agx, and evaluates all arms of
 * uniform-selected varyings (such as runtime fog/material mode selects).
 *
 * This pass performs three semantics-preserving steps for fragment shaders:
 *
 * 1. Selective scalarization: split constant-offset multi-component
 *    load_interpolated_input into scalar channels when at least one channel is
 *    dead, sinks to a deeper block, sinks past sample_mask_agx, or feeds a
 *    uniform bcsel guard. On AGX3, varying interpolation is already scalar per
 *    channel; on AGX2, contiguous channels staying in the same block remain
 *    grouped so ITER vector loads are preserved.
 *
 * 2. Post-sample_mask_agx and LCA sinking:
 *    - Sink pure scalar ALU instructions that sit before sample_mask_agx in a
 *      block, consume a non-cross-lane varying (without widening live register
 *      pressure across sample_mask_agx), and whose uses are all strictly after
 *      sample_mask_agx.
 *    - Sink non-cross-lane load_interpolated_input intrinsics to the dominance
 *      LCA of their uses (never into a deeper loop, never past
 *      load_local_pixel_agx), placing them right before their first use (after
 *      sample_mask_agx when all uses follow it).
 *
 * 3. Uniform bcsel guarding: wrap same-block scalar bcsels sharing a uniform
 *    condition in a uniform `if` when their exclusive backward slices contain
 *    non-cross-lane load_interpolated_input intrinsics (iterated to catch
 *    nested uniform selects).
 *
 * On AGX3, the fragment-input entry protocol (fragment_input_started) requires
 * an unconditional input or pixel-center smooth varying (which emits
 * rhw_interp_agx3 at shader entry) in the start block before any branch. We
 * never move the last varying out of the start block unless that entry
 * condition is guaranteed.
 */

#define AGX_SINK_VARY_MAX_ARM_INSTRS 128
#define AGX_SINK_VARY_MAX_GROUP_SELS 16

static bool
is_sinkable_varying_intr(const nir_intrinsic_instr *intr)
{
   if (intr->intrinsic != nir_intrinsic_load_interpolated_input)
      return false;
   if (intr->def.bit_size != 16 && intr->def.bit_size != 32)
      return false;
   if (!nir_src_is_const(intr->src[1]))
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location == VARYING_SLOT_POS)
      return false;
   if (nir_src_as_uint(intr->src[1]) != 0 && sem.location < VARYING_SLOT_VAR0)
      return false;

   nir_instr *bary_instr = nir_def_instr(intr->src[0].ssa);
   if (bary_instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_op bary_op = nir_instr_as_intrinsic(bary_instr)->intrinsic;
   return bary_op == nir_intrinsic_load_barycentric_pixel ||
          bary_op == nir_intrinsic_load_barycentric_centroid ||
          bary_op == nir_intrinsic_load_barycentric_sample ||
          bary_op == nir_intrinsic_load_barycentric_at_sample;
}

static bool
is_smooth_pixel_varying(const nir_intrinsic_instr *intr)
{
   if (intr->intrinsic != nir_intrinsic_load_interpolated_input)
      return false;
   nir_instr *bary_instr = nir_def_instr(intr->src[0].ssa);
   if (bary_instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *bary = nir_instr_as_intrinsic(bary_instr);
   if (bary->intrinsic != nir_intrinsic_load_barycentric_pixel)
      return false;
   enum glsl_interp_mode mode = nir_intrinsic_interp_mode(bary);
   return mode == INTERP_MODE_SMOOTH || mode == INTERP_MODE_NONE;
}

static bool
intrinsic_is_per_lane_safe(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_load_interpolated_input:
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_coefficients_agx:
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_at_sample:
   case nir_intrinsic_load_barycentric_at_offset:
   case nir_intrinsic_load_barycentric_sample:
   case nir_intrinsic_load_preamble:
   case nir_intrinsic_store_preamble:
   case nir_intrinsic_load_constant_agx:
   case nir_intrinsic_load_agx:
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_global_bounded:
   case nir_intrinsic_load_global_constant_bounded:
   case nir_intrinsic_load_global_offset:
   case nir_intrinsic_load_global_constant_offset:
   case nir_intrinsic_load_global_predicated_agx:
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ubo_vec4:
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_get_ssbo_size:
   case nir_intrinsic_get_ubo_size:
   case nir_intrinsic_load_scratch:
   case nir_intrinsic_store_scratch:
   case nir_intrinsic_load_deref:
   case nir_intrinsic_store_deref:
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_store:
   case nir_intrinsic_image_sparse_load:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_image_size:
   case nir_intrinsic_image_levels:
   case nir_intrinsic_image_samples:
   case nir_intrinsic_image_samples_identical:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_bindless_image_sparse_load:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
   case nir_intrinsic_bindless_image_size:
   case nir_intrinsic_bindless_image_levels:
   case nir_intrinsic_bindless_image_samples:
   case nir_intrinsic_bindless_image_samples_identical:
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_levels:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_deref_samples_identical:
   case nir_intrinsic_image_heap_load:
   case nir_intrinsic_image_heap_store:
   case nir_intrinsic_image_heap_sparse_load:
   case nir_intrinsic_image_heap_atomic:
   case nir_intrinsic_image_heap_atomic_swap:
   case nir_intrinsic_image_heap_size:
   case nir_intrinsic_image_heap_levels:
   case nir_intrinsic_image_heap_samples:
   case nir_intrinsic_image_heap_samples_identical:
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
   case nir_intrinsic_global_atomic_agx:
   case nir_intrinsic_global_atomic_swap_agx:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap:
   case nir_intrinsic_load_pixel_coord:
   case nir_intrinsic_load_frag_coord:
   case nir_intrinsic_load_point_coord:
   case nir_intrinsic_load_front_face:
   case nir_intrinsic_load_back_face_agx:
   case nir_intrinsic_load_sample_id:
   case nir_intrinsic_load_sample_pos:
   case nir_intrinsic_load_sample_pos_or_center:
   case nir_intrinsic_load_sample_mask_in:
   case nir_intrinsic_load_frag_shading_rate:
   case nir_intrinsic_load_layer_id:
   case nir_intrinsic_load_primitive_id:
   case nir_intrinsic_load_helper_invocation:
   case nir_intrinsic_is_helper_invocation:
   case nir_intrinsic_load_sysval_agx:
   case nir_intrinsic_load_root_agx:
   case nir_intrinsic_load_descriptor_set_agx:
   case nir_intrinsic_load_texture_handle_agx:
   case nir_intrinsic_load_sampler_handle_agx:
   case nir_intrinsic_load_from_texture_handle_agx:
   case nir_intrinsic_load_texture_descriptor_word_agx:
   case nir_intrinsic_load_image_descriptor_word_agx:
   case nir_intrinsic_load_image_block_size_agx:
   case nir_intrinsic_bindless_image_agx:
   case nir_intrinsic_bindless_sampler_agx:
   case nir_intrinsic_hk_border_sampler_agx:
   case nir_intrinsic_unpack_local_pixel_agx:
   case nir_intrinsic_unpack_format_agx:
   case nir_intrinsic_pack_format_agx:
   case nir_intrinsic_load_sample_groups_agx:
   case nir_intrinsic_load_polygon_stipple_agx:
   case nir_intrinsic_load_api_sample_mask_agx:
   case nir_intrinsic_load_alpha_to_coverage_agx:
   case nir_intrinsic_load_active_samples_agx:
   case nir_intrinsic_load_sample_positions_agx:
   case nir_intrinsic_load_sample_positions_hi_agx:
   case nir_intrinsic_load_samples_log2_agx:
   case nir_intrinsic_load_tex_sprite_mask_agx:
   case nir_intrinsic_load_exported_agx:
   case nir_intrinsic_export_agx:
   case nir_intrinsic_store_output:
   case nir_intrinsic_store_zs_agx:
   case nir_intrinsic_store_local_pixel_agx:
   case nir_intrinsic_load_local_pixel_agx:
   case nir_intrinsic_sample_mask_agx:
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if:
   case nir_intrinsic_demote_samples:
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_store_agx:
   case nir_intrinsic_store_global:
   case nir_intrinsic_store_global_bounded:
   case nir_intrinsic_store_global_offset:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_as_uniform:
   case nir_intrinsic_convert_alu_types:
      return true;
   default:
      return false;
   }
}

static bool
tex_is_per_lane_safe(const nir_tex_instr *tex)
{
   if (nir_tex_instr_has_implicit_derivative(tex))
      return false;

   switch (tex->op) {
   case nir_texop_txl:
   case nir_texop_txd:
   case nir_texop_txf:
   case nir_texop_txf_ms:
   case nir_texop_tg4:
   case nir_texop_txs:
   case nir_texop_query_levels:
   case nir_texop_texture_samples:
   case nir_texop_samples_identical:
      return true;
   default:
      return false;
   }
}

struct cross_lane_info {
   BITSET_WORD *defs;
   uint8_t *var_comp_mask; /* per-component cross-lane mask for varying defs */
   unsigned num_defs;
};

static bool
mark_src_cross_lane_cb(nir_src *src, void *state)
{
   struct {
      struct cross_lane_info *info;
      struct util_dynarray *wl;
   } *ctx = state;

   nir_def *def = src->ssa;
   nir_instr *di = nir_def_instr(def);
   if (di->type == nir_instr_type_intrinsic &&
       nir_instr_as_intrinsic(di)->intrinsic ==
          nir_intrinsic_load_interpolated_input) {
      ctx->info->var_comp_mask[def->index] |=
         BITFIELD_MASK(def->num_components);
   }

   if (!BITSET_TEST(ctx->info->defs, def->index)) {
      BITSET_SET(ctx->info->defs, def->index);
      util_dynarray_append(ctx->wl, def);
   }
   return true;
}

static void
compute_cross_lane_info(nir_function_impl *impl, struct cross_lane_info *info,
                        void *mem_ctx)
{
   nir_index_ssa_defs(impl);
   info->num_defs = impl->ssa_alloc;
   info->defs = rzalloc_array(mem_ctx, BITSET_WORD,
                              BITSET_WORDS(info->num_defs));
   info->var_comp_mask = rzalloc_array(mem_ctx, uint8_t, info->num_defs);

   struct util_dynarray wl = UTIL_DYNARRAY_INIT;
   struct {
      struct cross_lane_info *info;
      struct util_dynarray *wl;
   } cb_ctx = {info, &wl};

   /* Seed from all cross-lane instructions (derivatives, implicit-deriv tex,
    * subgroup/quad intrinsics, calls, and any unknown intrinsics). */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         bool is_cross_lane = false;
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            is_cross_lane = !intrinsic_is_per_lane_safe(intr->intrinsic);
         } else if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            is_cross_lane = !tex_is_per_lane_safe(tex);
         } else if (instr->type == nir_instr_type_call ||
                    instr->type == nir_instr_type_cmat_call) {
            is_cross_lane = true;
         }

         if (is_cross_lane)
            nir_foreach_src(instr, mark_src_cross_lane_cb, &cb_ctx);
      }
   }

   /* Reverse propagate through all instruction types (ALU, phi, tex,
    * intrinsic, deref, etc.), preserving exact per-component sensitivity when
    * ALU reads load_interpolated_input while still visiting the varying's own
    * sources (e.g. load_barycentric_at_offset / indirect offsets). */
   while (util_dynarray_num_elements(&wl, nir_def *) > 0) {
      nir_def *def = util_dynarray_pop(&wl, nir_def *);
      nir_instr *instr = nir_def_instr(def);

      if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         unsigned num_srcs = nir_op_infos[alu->op].num_inputs;
         for (unsigned s = 0; s < num_srcs; ++s) {
            nir_def *sdef = alu->src[s].src.ssa;
            nir_instr *si = nir_def_instr(sdef);
            if (si->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(si)->intrinsic ==
                   nir_intrinsic_load_interpolated_input) {
               unsigned read_mask = 0;
               unsigned ncomp = nir_ssa_alu_instr_src_components(alu, s);
               for (unsigned c = 0; c < ncomp; ++c)
                  read_mask |= BITFIELD_BIT(alu->src[s].swizzle[c]);
               info->var_comp_mask[sdef->index] |= read_mask;
            }
            if (!BITSET_TEST(info->defs, sdef->index)) {
               BITSET_SET(info->defs, sdef->index);
               util_dynarray_append(&wl, sdef);
            }
         }
      } else {
         nir_foreach_src(instr, mark_src_cross_lane_cb, &cb_ctx);
      }
   }

   util_dynarray_fini(&wl);
}

static unsigned
block_loop_depth(nir_block *block)
{
   unsigned depth = 0;
   for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         depth++;
   }
   return depth;
}

static nir_block *
src_use_block(nir_src *use)
{
   if (nir_src_is_if(use)) {
      nir_if *nif = nir_src_use_if(use);
      return nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
   }

   nir_instr *ui = nir_src_use_instr(use);
   if (ui->type == nir_instr_type_phi) {
      nir_phi_src *ps = exec_node_data(nir_phi_src, use, src);
      return ps->pred;
   }
   return ui->block;
}

static nir_block *
compute_sunk_lca(nir_block *src_block, nir_block *use_lca)
{
   if (!use_lca)
      return src_block;
   if (!nir_block_dominates(src_block, use_lca))
      return src_block;

   unsigned src_depth = block_loop_depth(src_block);
   nir_block *lca = use_lca;
   while (lca != src_block && block_loop_depth(lca) > src_depth)
      lca = lca->imm_dom;
   return lca;
}

static bool
is_pixel_interlock_start(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic == nir_intrinsic_load_local_pixel_agx ||
       intr->intrinsic == nir_intrinsic_store_local_pixel_agx ||
       intr->intrinsic == nir_intrinsic_load_sample_groups_agx ||
       intr->intrinsic == nir_intrinsic_begin_invocation_interlock)
      return true;

   return intr->intrinsic == nir_intrinsic_load_output &&
          nir_intrinsic_io_semantics(intr).fb_fetch_output;
}

static nir_instr *
block_first_pixel_interlock(nir_block *block)
{
   nir_foreach_instr(instr, block) {
      if (is_pixel_interlock_start(instr))
         return instr;
   }
   return NULL;
}

static bool
instr_is_before_block_interlock(const nir_instr *target)
{
   nir_foreach_instr(instr, target->block) {
      if (instr == target)
         return true;
      if (is_pixel_interlock_start(instr))
         return false;
   }
   return true;
}

/* Compute the set of blocks strictly reachable after a pixel-interlock start
 * in some predecessor block. Forward CFG reachability from successors of any
 * block containing a pixel-interlock start covers both blocks dominated by an
 * earlier load_local_pixel_agx and merge blocks / loop backedges reachable
 * after a conditional interlock. */
static BITSET_WORD *
compute_post_interlock_blocks(nir_function_impl *impl, void *mem_ctx)
{
   BITSET_WORD *post =
      rzalloc_array(mem_ctx, BITSET_WORD, BITSET_WORDS(impl->num_blocks));
   nir_block **worklist = ralloc_array(mem_ctx, nir_block *, impl->num_blocks);
   unsigned wl_len = 0;

   nir_foreach_block(block, impl) {
      if (!block_first_pixel_interlock(block))
         continue;
      for (unsigned s = 0; s < 2; ++s) {
         nir_block *succ = block->successors[s];
         if (succ && succ != impl->end_block &&
             !BITSET_TEST(post, succ->index)) {
            BITSET_SET(post, succ->index);
            worklist[wl_len++] = succ;
         }
      }
   }

   for (unsigned i = 0; i < wl_len; ++i) {
      nir_block *b = worklist[i];
      for (unsigned s = 0; s < 2; ++s) {
         nir_block *succ = b->successors[s];
         if (succ && succ != impl->end_block &&
             !BITSET_TEST(post, succ->index)) {
            BITSET_SET(post, succ->index);
            worklist[wl_len++] = succ;
         }
      }
   }

   return post;
}

static bool
block_has_pre_interlock_sample_mask(nir_block *block,
                                    const BITSET_WORD *post_interlock)
{
   if (BITSET_TEST(post_interlock, block->index))
      return false;

   nir_foreach_instr(instr, block) {
      if (is_pixel_interlock_start(instr))
         return false;
      if (instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_sample_mask_agx)
         return true;
   }
   return false;
}

static bool
varying_has_smooth_pixel_anywhere(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             is_smooth_pixel_varying(nir_instr_as_intrinsic(instr)))
            return true;
      }
   }
   return false;
}

static unsigned
count_start_block_varyings(nir_function_impl *impl)
{
   unsigned count = 0;
   nir_block *start = nir_start_block(impl);
   nir_foreach_instr(instr, start) {
      if (instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_load_interpolated_input)
         count++;
   }
   return count;
}

/* Check whether a multi-component load_interpolated_input has only
 * component-addressable ALU users (scalar ALU or vec2/3/4 where each source
 * reads a single component). */
static bool
varying_uses_all_scalar_extractable(nir_def *def)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;
      nir_instr *ui = nir_src_use_instr(use);
      if (ui->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *alu = nir_instr_as_alu(ui);
      unsigned src_idx = container_of(use, nir_alu_src, src) - alu->src;
      unsigned ncomp = nir_ssa_alu_instr_src_components(alu, src_idx);
      if (ncomp != 1)
         return false;
   }
   return true;
}

static nir_intrinsic_instr *
clone_varying_slice(nir_builder *b, nir_intrinsic_instr *orig,
                    unsigned first_comp, unsigned num_comps)
{
   nir_intrinsic_instr *ni =
      nir_intrinsic_instr_create(b->shader, orig->intrinsic);
   ni->num_components = num_comps;
   ni->src[0] = nir_src_for_ssa(orig->src[0].ssa);
   ni->src[1] = nir_src_for_ssa(orig->src[1].ssa);
   nir_intrinsic_set_base(ni, nir_intrinsic_base(orig));
   nir_intrinsic_set_component(ni, nir_intrinsic_component(orig) + first_comp);
   nir_intrinsic_set_dest_type(ni, nir_intrinsic_dest_type(orig));
   nir_intrinsic_set_io_semantics(ni, nir_intrinsic_io_semantics(orig));
   nir_def_init(&ni->instr, &ni->def, num_comps, orig->def.bit_size);
   ni->def.divergent = orig->def.divergent;
   nir_builder_instr_insert(b, &ni->instr);
   return ni;
}

static bool
scalarize_varyings(nir_function_impl *impl, const struct cross_lane_info *cl,
                   const BITSET_WORD *post_interlock, bool is_agx3)
{
   bool progress = false;
   nir_builder b = nir_builder_create(impl);

   nir_foreach_block(block, impl) {
      if (BITSET_TEST(post_interlock, block->index))
         continue;

      nir_instr *block_lpl = block_first_pixel_interlock(block);
      nir_foreach_instr_safe(instr, block) {
         if (instr == block_lpl)
            break;
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (!is_sinkable_varying_intr(intr) || intr->def.num_components <= 1)
            continue;
         if (!varying_uses_all_scalar_extractable(&intr->def))
            continue;

         const unsigned ncomp = intr->def.num_components;
         const uint8_t cl_mask = cl->var_comp_mask[intr->def.index];
         bool comp_used[4] = {false};
         nir_block *comp_lca[4] = {NULL};
         bool comp_wants_split[4] = {false};

         nir_foreach_use(use, &intr->def) {
            nir_alu_instr *alu = nir_instr_as_alu(nir_src_use_instr(use));
            unsigned src_idx = container_of(use, nir_alu_src, src) - alu->src;
            unsigned c = alu->src[src_idx].swizzle[0];
            assert(c < ncomp);
            comp_used[c] = true;
            nir_block *ub = src_use_block(use);
            comp_lca[c] = comp_lca[c] ? nir_dominance_lca(comp_lca[c], ub) : ub;

            if (alu->op == nir_op_bcsel &&
                (src_idx == 1 || src_idx == 2) &&
                !alu->src[0].src.ssa->divergent &&
                !BITSET_TEST(post_interlock, ub->index) &&
                instr_is_before_block_interlock(&alu->instr))
               comp_wants_split[c] = true;
         }

         bool worth_splitting = false;
         const unsigned src_depth = block_loop_depth(block);
         for (unsigned c = 0; c < ncomp; ++c) {
            if (!comp_used[c]) {
               worth_splitting = true;
               continue;
            }
            if (cl_mask & BITFIELD_BIT(c))
               continue;
            comp_lca[c] = compute_sunk_lca(block, comp_lca[c]);
            while (comp_lca[c] != block && comp_lca[c]->imm_dom &&
                   (BITSET_TEST(post_interlock, comp_lca[c]->index) ||
                    block_loop_depth(comp_lca[c]) > src_depth))
               comp_lca[c] = comp_lca[c]->imm_dom;
            if (!BITSET_TEST(post_interlock, comp_lca[c]->index) &&
                block_loop_depth(comp_lca[c]) <= src_depth &&
                (comp_lca[c] != block || comp_wants_split[c] ||
                 block_has_pre_interlock_sample_mask(comp_lca[c],
                                                     post_interlock)))
               worth_splitting = true;
         }

         if (!worth_splitting)
            continue;

         b.cursor = nir_before_instr(instr);
         nir_def *comp_def[4] = {NULL};
         unsigned comp_swiz[4] = {0};

         if (is_agx3) {
            /* AGX3 lowers every channel to its own scalar interp_agx3, so
             * full scalarization has zero instruction overhead. */
            for (unsigned c = 0; c < ncomp; ++c) {
               if (!comp_used[c])
                  continue;
               nir_intrinsic_instr *ni = clone_varying_slice(&b, intr, c, 1);
               comp_def[c] = &ni->def;
               comp_swiz[c] = 0;
            }
         } else {
            /* On AGX2, keep contiguous channels sharing the same non-split
             * target block grouped so ITER stays vectorized. */
            unsigned c = 0;
            while (c < ncomp) {
               if (!comp_used[c]) {
                  c++;
                  continue;
               }
               bool c_cl = (cl_mask & BITFIELD_BIT(c)) != 0;
               bool c_split =
                  !c_cl && (comp_wants_split[c] ||
                            block_has_pre_interlock_sample_mask(
                               comp_lca[c], post_interlock));
               unsigned end = c + 1;
               if (!c_split) {
                  while (end < ncomp && comp_used[end]) {
                     bool e_cl = (cl_mask & BITFIELD_BIT(end)) != 0;
                     bool e_split =
                        !e_cl && (comp_wants_split[end] ||
                                  block_has_pre_interlock_sample_mask(
                                     comp_lca[end], post_interlock));
                     if (e_cl != c_cl || e_split ||
                         (!c_cl && comp_lca[end] != comp_lca[c]))
                        break;
                     end++;
                  }
               }
               nir_intrinsic_instr *ni =
                  clone_varying_slice(&b, intr, c, end - c);
               for (unsigned k = c; k < end; ++k) {
                  comp_def[k] = &ni->def;
                  comp_swiz[k] = k - c;
               }
               c = end;
            }
         }

         nir_foreach_use_safe(use, &intr->def) {
            nir_alu_instr *alu = nir_instr_as_alu(nir_src_use_instr(use));
            unsigned src_idx = container_of(use, nir_alu_src, src) - alu->src;
            unsigned c = alu->src[src_idx].swizzle[0];
            nir_src_rewrite(use, comp_def[c]);
            alu->src[src_idx].swizzle[0] = comp_swiz[c];
         }

         nir_instr_remove(instr);
         progress = true;
      }
   }

   return progress;
}

static bool
instr_is_varying_def(const nir_def *def)
{
   const nir_instr *i = nir_def_instr(def);
   return i->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(i)->intrinsic ==
             nir_intrinsic_load_interpolated_input;
}

/* Sink pure scalar ALU instructions that sit before sample_mask_agx in a block
 * when all of their uses are strictly after sample_mask_agx and they consume a
 * non-cross-lane varying (without widening live register pressure across the
 * sample_mask_agx). This exposes those varyings for post-kill sinking. */
static bool
sink_alu_past_sample_mask(nir_function_impl *impl,
                          const struct cross_lane_info *cl,
                          const BITSET_WORD *post_interlock)
{
   bool progress = false;

   impl->valid_metadata &= ~nir_metadata_instr_index;

   nir_foreach_block(block, impl) {
      if (BITSET_TEST(post_interlock, block->index))
         continue;

      nir_intrinsic_instr *last_sm = NULL;
      nir_instr *first_lpl = NULL;
      unsigned idx = 0;
      nir_foreach_instr(instr, block) {
         instr->index = idx++;
         if (!first_lpl && is_pixel_interlock_start(instr))
            first_lpl = instr;
         if (!first_lpl && instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_sample_mask_agx)
            last_sm = nir_instr_as_intrinsic(instr);
      }

      if (!last_sm)
         continue;

      /* Forward pass before last_sm: mark non-cross-lane sinkable varyings and
       * scalar non-cross-lane ALU chains fed by them (without introducing > 1
       * non-varying divergent operand or widening operand bit-size) so multi-op
       * varying chains sink in reverse order and expose the varying itself. */
      nir_foreach_instr(instr, block)
         instr->pass_flags = 0;

      nir_foreach_instr(scan, block) {
         if (scan == &last_sm->instr)
            break;

         if (scan->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(scan);
            if (is_sinkable_varying_intr(intr) &&
                !cl->var_comp_mask[intr->def.index])
               scan->pass_flags = 1u;
         } else if (scan->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(scan);
            if (alu->def.num_components != 1 ||
                BITSET_TEST(cl->defs, alu->def.index))
               continue;

            bool has_var_chain_src = false;
            unsigned non_var_div_srcs = 0;
            bool wide_div_src = false;
            unsigned num_srcs = nir_op_infos[alu->op].num_inputs;
            nir_def *seen_div = NULL;
            for (unsigned s = 0; s < num_srcs; ++s) {
               nir_def *sdef = alu->src[s].src.ssa;
               nir_instr *si = nir_def_instr(sdef);
               if (instr_is_varying_def(sdef)) {
                  if (!cl->var_comp_mask[sdef->index] &&
                      is_sinkable_varying_intr(nir_instr_as_intrinsic(si))) {
                     has_var_chain_src = true;
                     continue;
                  }
               } else if (si->block == block && si->pass_flags) {
                  has_var_chain_src = true;
               }
               if (!sdef->divergent)
                  continue;
               if (nir_ssa_alu_instr_src_components(alu, s) != 1 ||
                   sdef->bit_size > alu->def.bit_size)
                  wide_div_src = true;
               if (sdef != seen_div) {
                  seen_div = sdef;
                  non_var_div_srcs++;
               }
            }
            if (has_var_chain_src && non_var_div_srcs <= 1 && !wide_div_src)
               scan->pass_flags = 1u;
         }
      }

      const unsigned sm_idx = last_sm->instr.index;
      nir_instr *cursor_prev = nir_instr_prev(&last_sm->instr);
      while (cursor_prev) {
         nir_instr *instr = cursor_prev;
         cursor_prev = nir_instr_prev(instr);

         if (instr->type != nir_instr_type_alu || !instr->pass_flags)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);

         /* Verify every use is strictly after last_sm. */
         bool all_after_sm = true;
         bool has_any_use = false;
         nir_foreach_use_including_if(use, &alu->def) {
            has_any_use = true;
            if (nir_src_is_if(use)) {
               nir_block *ub = src_use_block(use);
               if (ub != block && !nir_block_dominates(block, ub)) {
                  all_after_sm = false;
                  break;
               }
               continue;
            }
            nir_instr *ui = nir_src_use_instr(use);
            if (ui->type == nir_instr_type_phi) {
               nir_block *pred = src_use_block(use);
               if (!nir_block_dominates(block, pred)) {
                  all_after_sm = false;
                  break;
               }
               continue;
            }
            if (ui->block == block) {
               if (ui->index <= sm_idx) {
                  all_after_sm = false;
                  break;
               }
            } else if (!nir_block_dominates(block, ui->block)) {
               all_after_sm = false;
               break;
            }
         }

         if (!has_any_use || !all_after_sm)
            continue;

         nir_instr_move(nir_after_instr(&last_sm->instr), instr);
         instr->index = sm_idx + 1;
         progress = true;
      }
   }

   return progress;
}

static bool
sink_varyings_to_lca(nir_function_impl *impl, const struct cross_lane_info *cl,
                     const BITSET_WORD *post_interlock, bool is_agx3)
{
   bool progress = false;
   nir_block *start = nir_start_block(impl);
   const bool has_smooth_pixel = varying_has_smooth_pixel_anywhere(impl);
   unsigned start_varyings = count_start_block_varyings(impl);

   nir_foreach_block(block, impl) {
      if (BITSET_TEST(post_interlock, block->index))
         continue;

      nir_instr *block_lpl = block_first_pixel_interlock(block);
      nir_foreach_instr_safe(instr, block) {
         if (instr == block_lpl)
            break;
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (!is_sinkable_varying_intr(intr))
            continue;
         if (cl->var_comp_mask[intr->def.index] != 0)
            continue;

         nir_block *use_lca = NULL;
         nir_foreach_use_including_if(use, &intr->def) {
            nir_block *ub = src_use_block(use);
            use_lca = use_lca ? nir_dominance_lca(use_lca, ub) : ub;
         }
         if (!use_lca)
            continue;

         const unsigned src_depth = block_loop_depth(block);
         nir_block *target = compute_sunk_lca(block, use_lca);
         while (target != block && target->imm_dom &&
                (BITSET_TEST(post_interlock, target->index) ||
                 block_loop_depth(target) > src_depth))
            target = target->imm_dom;
         if (BITSET_TEST(post_interlock, target->index) ||
             block_loop_depth(target) > src_depth)
            continue;

         /* On AGX3, preserve fragment_input_started in start_block before any
          * branch unless a smooth pixel varying guarantees rhw_interp_agx3 at
          * entry or another varying stays in start_block. */
         if (is_agx3 && block == start && target != start &&
             !has_smooth_pixel && start_varyings <= 1)
            continue;

         /* Find the earliest non-phi user inside target block, clamped to
          * stay strictly before the block's first pixel-interlock barrier. */
         nir_instr *first_user = NULL;
         nir_instr *target_lpl = NULL;
         nir_foreach_instr(ti, target) {
            if (is_pixel_interlock_start(ti)) {
               target_lpl = ti;
               break;
            }
            if (ti->type == nir_instr_type_phi)
               continue;
            bool uses_var = false;
            nir_foreach_use(use, &intr->def) {
               if (nir_src_use_instr(use) == ti) {
                  uses_var = true;
                  break;
               }
            }
            if (uses_var) {
               first_user = ti;
               break;
            }
         }

         nir_instr *stop = first_user ? first_user : target_lpl;

         if (target == block) {
            /* Inside the same block, only move if it crosses a sample_mask_agx
             * strictly before stop (moving after sample_mask_agx skips
             * interpolation on killed quadgroups without widening any pixel
             * interlock). */
            if (!stop)
               continue;
            bool crosses_sm = false;
            for (nir_instr *scan = nir_instr_next(instr);
                 scan && scan != stop; scan = nir_instr_next(scan)) {
               if (scan->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(scan)->intrinsic ==
                      nir_intrinsic_sample_mask_agx) {
                  crosses_sm = true;
                  break;
               }
            }
            if (!crosses_sm)
               continue;
            nir_instr_move(nir_before_instr(stop), instr);
            progress = true;
            continue;
         }

         nir_cursor dest = stop ? nir_before_instr(stop)
                                : nir_after_block_before_jump(target);
         nir_instr_move(dest, instr);
         if (block == start)
            start_varyings--;
         progress = true;
      }
   }

   return progress;
}

static bool
instr_allowed_in_uniform_guard_arm(nir_instr *instr,
                                   const struct cross_lane_info *cl,
                                   bool *is_varying_out)
{
   *is_varying_out = false;
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      return alu->def.num_components == 1 &&
             !BITSET_TEST(cl->defs, alu->def.index);
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (!is_sinkable_varying_intr(intr))
         return false;
      if (cl->var_comp_mask[intr->def.index] != 0)
         return false;
      *is_varying_out = true;
      return true;
   }
   default:
      return false;
   }
}

static bool
try_guard_uniform_varying_bcsel_once(nir_function_impl *impl,
                                     const struct cross_lane_info *cl,
                                     const BITSET_WORD *post_interlock,
                                     bool is_agx3)
{
   nir_block *start = nir_start_block(impl);
   const bool has_smooth_pixel = varying_has_smooth_pixel_anywhere(impl);
   const unsigned start_varyings = count_start_block_varyings(impl);

   impl->valid_metadata &= ~nir_metadata_instr_index;

   nir_foreach_block(block, impl) {
      if (BITSET_TEST(post_interlock, block->index))
         continue;

      unsigned idx = 0;
      unsigned first_lpl_idx = UINT32_MAX;
      nir_foreach_instr(instr, block) {
         if (first_lpl_idx == UINT32_MAX && is_pixel_interlock_start(instr))
            first_lpl_idx = idx;
         instr->index = idx++;
         instr->pass_flags = 0;
      }

      /* Walk backwards so outer uniform bcsels wrap inner ones cleanly,
       * staying strictly before the block's first pixel-interlock barrier so
       * load_local_pixel_agx is never wrapped in a newly created guard if. */
      nir_foreach_instr_reverse(instr, block) {
         if (instr->index >= first_lpl_idx)
            continue;
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *last_sel = nir_instr_as_alu(instr);
         if (last_sel->op != nir_op_bcsel || last_sel->def.num_components != 1 ||
             (last_sel->def.bit_size != 16 && last_sel->def.bit_size != 32))
            continue;

         nir_def *cond = last_sel->src[0].src.ssa;
         if (cond->divergent || cond->bit_size != 1 ||
             cond->num_components != 1 || last_sel->src[0].swizzle[0] != 0)
            continue;
         if (last_sel->src[1].src.ssa->num_components != 1 ||
             last_sel->src[2].src.ssa->num_components != 1)
            continue;

         /* Group independent scalar bcsels in this block sharing `cond` that
          * can legally be placed together at `last_sel`. */
         nir_alu_instr *sels[AGX_SINK_VARY_MAX_GROUP_SELS];
         unsigned num_sels = 0;
         sels[num_sels++] = last_sel;
         const unsigned last_idx = last_sel->instr.index;

         nir_foreach_use(use, cond) {
            nir_instr *ui = nir_src_use_instr(use);
            if (ui == &last_sel->instr || ui->block != block ||
                ui->index >= last_idx || ui->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *sel = nir_instr_as_alu(ui);
            if (sel->op != nir_op_bcsel || use != &sel->src[0].src ||
                sel->def.num_components != 1 ||
                (sel->def.bit_size != 16 && sel->def.bit_size != 32) ||
                sel->src[1].src.ssa->num_components != 1 ||
                sel->src[2].src.ssa->num_components != 1)
               continue;

            /* Ensure sel has no user in this block at or before last_sel. */
            bool has_early_use = false;
            nir_foreach_use_including_if(u2, &sel->def) {
               if (nir_src_is_if(u2))
                  continue;
               nir_instr *u2i = nir_src_use_instr(u2);
               if (u2i->block == block && u2i->index <= last_idx) {
                  has_early_use = true;
                  break;
               }
            }
            if (has_early_use)
               continue;

            if (num_sels < AGX_SINK_VARY_MAX_GROUP_SELS)
               sels[num_sels++] = sel;
         }

         /* Clear pass_flags for this block before collecting exclusive arms:
          * bit 0 = in sels group, bit 1 = in arm[0] (then), bit 2 = in arm[1]
          * (else). */
         nir_foreach_instr(bi, block)
            bi->pass_flags = 0;
         for (unsigned j = 0; j < num_sels; ++j)
            sels[j]->instr.pass_flags = 1u;

         nir_instr *arm_instrs[2][AGX_SINK_VARY_MAX_ARM_INSTRS];
         unsigned arm_count[2] = {0, 0};
         unsigned arm_varyings[2] = {0, 0};

         for (nir_instr *scan = nir_instr_prev(&last_sel->instr); scan;
              scan = nir_instr_prev(scan)) {
            if (scan->pass_flags)
               continue;
            nir_def *sdef = nir_instr_def(scan);
            if (!sdef || sdef == cond)
               continue;

            bool is_var = false;
            if (!instr_allowed_in_uniform_guard_arm(scan, cl, &is_var))
               continue;

            unsigned side_mask = 0; /* bit 0 = then, bit 1 = else */
            bool ok = true;
            nir_foreach_use_including_if(use, sdef) {
               if (nir_src_is_if(use)) {
                  ok = false;
                  break;
               }
               nir_instr *ui = nir_src_use_instr(use);
               if (ui->block != block) {
                  ok = false;
                  break;
               }
               if (ui->pass_flags & 1u) {
                  nir_alu_instr *sel = nir_instr_as_alu(ui);
                  if (use == &sel->src[1].src)
                     side_mask |= 1u;
                  else if (use == &sel->src[2].src)
                     side_mask |= 2u;
                  else {
                     ok = false;
                     break;
                  }
               } else if (ui->pass_flags & 2u) {
                  side_mask |= 1u;
               } else if (ui->pass_flags & 4u) {
                  side_mask |= 2u;
               } else {
                  ok = false;
                  break;
               }
               if (side_mask == 3u) {
                  ok = false;
                  break;
               }
            }

            if (!ok || side_mask == 0)
               continue;

            unsigned arm = (side_mask == 1u) ? 0u : 1u;
            if (arm_count[arm] >= AGX_SINK_VARY_MAX_ARM_INSTRS)
               continue;

            scan->pass_flags = (arm == 0) ? 2u : 4u;
            arm_instrs[arm][arm_count[arm]++] = scan;
            if (is_var)
               arm_varyings[arm]++;
         }

         const unsigned total_var = arm_varyings[0] + arm_varyings[1];
         const bool profitable =
            (arm_varyings[0] >= 1 && arm_varyings[1] >= 1) || total_var >= 3;
         if (!profitable)
            continue;

         if (is_agx3 && block == start && !has_smooth_pixel &&
             start_varyings <= total_var)
            continue;

         nir_builder b = nir_builder_at(nir_before_instr(&last_sel->instr));
         nir_if *nif = nir_push_if(&b, cond);
         for (unsigned arm = 0; arm < 2; ++arm) {
            nir_block *dest = arm == 0 ? nir_if_first_then_block(nif)
                                       : nir_if_first_else_block(nif);
            while (arm_count[arm] > 0) {
               nir_instr *mi = arm_instrs[arm][--arm_count[arm]];
               nir_instr_move(nir_after_block(dest), mi);
            }
         }
         nir_pop_if(&b, nif);

         for (unsigned j = 0; j < num_sels; ++j) {
            nir_alu_instr *sel = sels[j];
            nir_def *phi =
               nir_if_phi(&b, sel->src[1].src.ssa, sel->src[2].src.ssa);
            nir_def_replace(&sel->def, phi);
         }

         return true;
      }
   }

   return false;
}

bool
agx_nir_opt_sink_varyings(nir_shader *shader, bool is_agx3)
{
   /* Split epilogs with ordered pixel interlock run inside a main-opened
    * interlock, so never sink varyings inside them. Inline-blend / fbfetch
    * main fragment shaders are handled using precise per-block pixel-interlock
    * barriers. */
   if (shader->info.stage != MESA_SHADER_FRAGMENT ||
       (shader->info.internal && shader->info.fs.pixel_interlock_ordered))
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_metadata_require(impl, nir_metadata_block_index |
                                 nir_metadata_dominance |
                                 nir_metadata_dominance_lca |
                                 nir_metadata_divergence);

   void *mem_ctx = ralloc_context(NULL);
   struct cross_lane_info cl;
   compute_cross_lane_info(impl, &cl, mem_ctx);
   BITSET_WORD *post_interlock = compute_post_interlock_blocks(impl, mem_ctx);

   bool impl_progress = false;
   if (scalarize_varyings(impl, &cl, post_interlock, is_agx3)) {
      impl_progress = true;
      nir_progress(true, impl, nir_metadata_control_flow);
      nir_opt_copy_prop(shader);
      nir_opt_dce(shader);
      nir_divergence_analysis(shader);
      nir_metadata_require(impl, nir_metadata_block_index |
                                    nir_metadata_dominance |
                                    nir_metadata_dominance_lca |
                                    nir_metadata_divergence);
      /* Recompute cross-lane indices after creating scalar varyings. */
      ralloc_free(mem_ctx);
      mem_ctx = ralloc_context(NULL);
      compute_cross_lane_info(impl, &cl, mem_ctx);
      post_interlock = compute_post_interlock_blocks(impl, mem_ctx);
   }

   if (sink_alu_past_sample_mask(impl, &cl, post_interlock))
      impl_progress = true;

   if (sink_varyings_to_lca(impl, &cl, post_interlock, is_agx3))
      impl_progress = true;

   ralloc_free(mem_ctx);

   bool guard_progress = false;
   for (unsigned iter = 0; iter < 8; ++iter) {
      if (iter > 0 || impl_progress) {
         nir_progress(true, impl, nir_metadata_none);
         nir_divergence_analysis(shader);
         nir_metadata_require(impl, nir_metadata_block_index |
                                       nir_metadata_dominance |
                                       nir_metadata_dominance_lca |
                                       nir_metadata_divergence);
      }
      mem_ctx = ralloc_context(NULL);
      compute_cross_lane_info(impl, &cl, mem_ctx);
      post_interlock = compute_post_interlock_blocks(impl, mem_ctx);
      bool stepped =
         try_guard_uniform_varying_bcsel_once(impl, &cl, post_interlock,
                                              is_agx3);
      ralloc_free(mem_ctx);
      if (!stepped)
         break;
      guard_progress = true;
   }

   if (impl_progress || guard_progress) {
      nir_progress(true, impl, nir_metadata_none);
      if (impl->preamble && impl->preamble->impl)
         nir_progress(false, impl->preamble->impl, nir_metadata_all);
      return true;
   }

   nir_shader_preserve_all_metadata(shader);
   return false;
}
