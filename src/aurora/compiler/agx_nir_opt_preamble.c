/*
 * Copyright 2022 Alyssa Rosenzweig
 * Copyright 2021 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "aurora/lib/agx_abi.h"
#include "compiler/nir/nir_builder.h"
#include "util/format/u_format.h"
#include "util/macros.h"
#include "util/u_debug.h"
#include "agx_compiler.h"
#include "agx_shader_profile.h"
#include "agx_nir.h"
#include "util/bitset.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "nir.h"
#include "nir_builder_opcodes.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"
#include "nir_opcodes.h"

static nir_preamble_class
preamble_class(nir_def *def)
{
   nir_intrinsic_instr *intr = nir_def_as_intrinsic_or_null(def);
   if (!intr || (nir_intrinsic_has_desc_set(intr) &&
                 nir_intrinsic_desc_set(intr) >= 32 /* encoding restriction */))
      return nir_preamble_class_general;

   if (intr->intrinsic == nir_intrinsic_bindless_image_agx)
      return nir_preamble_class_image;
   else if (intr->intrinsic == nir_intrinsic_bindless_sampler_agx)
      return nir_preamble_class_sampler;
   else
      return nir_preamble_class_general;
}

static void
def_size(nir_def *def, unsigned *size, unsigned *align,
         nir_preamble_class *class)
{
   unsigned bit_size = MAX2(def->bit_size, 16);

   *size = (bit_size * def->num_components) / 16;
   *align = bit_size / 16;
   *class = preamble_class(def);
}

static void
def_size_agx3(nir_def *def, unsigned *size, unsigned *align,
              nir_preamble_class *class)
{
   def_size(def, size, align, class);
   nir_intrinsic_instr *intr = nir_def_as_intrinsic_or_null(def);
   if (intr && intr->intrinsic == nir_intrinsic_bindless_image_agx &&
       intr->src[0].ssa->bit_size == 64) {
      /* Reserve the 64-bit descriptor payload exported in general uniforms.
       * The opaque image token itself is only 32 bits. */
      *class = nir_preamble_class_general;
      *size = *align = 4;
   }

   /* Widen scalar half exports to a pair-aligned uniform COPY. */
   if (*class == nir_preamble_class_general && def->num_components == 1 &&
       def->bit_size <= 16) {
      *size = 2;
      *align = 2;
   }
}

static bool
all_uses_float(nir_def *def)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;

      nir_instr *use_instr = nir_src_use_instr(use);
      if (use_instr->type != nir_instr_type_alu)
         return false;

      nir_alu_instr *use_alu = nir_instr_as_alu(use_instr);
      unsigned src_index = ~0;
      for (unsigned i = 0; i < nir_op_infos[use_alu->op].num_inputs; i++) {
         if (&use_alu->src[i].src == use) {
            src_index = i;
            break;
         }
      }

      assert(src_index != ~0);
      nir_alu_type src_type = nir_alu_type_get_base_type(
         nir_op_infos[use_alu->op].input_types[src_index]);

      if (src_type != nir_type_float)
         return false;

      /* No float modifiers on G13 */
      if (use_alu->op == nir_op_fmax || use_alu->op == nir_op_fmin)
         return false;
   }

   return true;
}

static float
alu_cost(nir_alu_instr *alu)
{
   /* TODO: Model 64-bit better */
   if (alu->def.bit_size == 64)
      return 10.0f;

   switch (alu->op) {
   case nir_op_fsat:
   case nir_op_f2fmp:
   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2bf:
   case nir_op_fadd:
   case nir_op_fmul:
   case nir_op_ffma:
   case nir_op_iadd:
   case nir_op_inot:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_feq:
   case nir_op_flt:
   case nir_op_fge:
   case nir_op_fneu:
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_ilt:
   case nir_op_ige:
   case nir_op_ult:
   case nir_op_uge:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_imin:
   case nir_op_imax:
   case nir_op_umin:
   case nir_op_umax:
   case nir_op_isub:
   case nir_op_ineg:
   case nir_op_bcsel:
   case nir_op_b2b1:
   case nir_op_b2b32:
   case nir_op_b2i8:
   case nir_op_b2i16:
   case nir_op_b2i32:
   case nir_op_b2f16:
   case nir_op_b2f32:
   case nir_op_i2i32:
   case nir_op_i2i16:
   case nir_op_u2u32:
   case nir_op_u2u16:
   case nir_op_u2u8:
   case nir_op_i2i8:
   case nir_op_iadd_sat:
   case nir_op_isub_sat:
   case nir_op_uadd_sat:
   case nir_op_iabs:
      /* SCIB */
      return 1.0;

   case nir_op_usub_sat:
      /* Emits iadd + icmpsel on AGX. */
      return 2.0;

   case nir_op_ffloor:
   case nir_op_fceil:
   case nir_op_ftrunc:
   case nir_op_fround_even:
   case nir_op_bit_count:
   case nir_op_bitfield_reverse:
   case nir_op_ufind_msb:
   case nir_op_imul:
   case nir_op_imadshl_agx:
   case nir_op_imsubshl_agx:
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr:
   case nir_op_flog2:
   case nir_op_fexp2:
   case nir_op_extr_agx:
   case nir_op_ubitfield_extract:
   case nir_op_f2i8:
   case nir_op_f2i16:
   case nir_op_f2i32:
   case nir_op_f2i32_sat:
   case nir_op_f2u8:
   case nir_op_f2u16:
   case nir_op_f2u32:
   case nir_op_f2u32_sat:
   case nir_op_i2fmp:
   case nir_op_i2f16:
   case nir_op_i2f32:
   case nir_op_u2fmp:
   case nir_op_u2f16:
   case nir_op_u2f32:
   case nir_op_interleave:
      /* IC */
      return 4.0;

   case nir_op_frcp:
      /* IC */
      return 6.0;

   case nir_op_frsq:
      /* IC */
      return 8.0;

   case nir_op_fsqrt:
      /* IC + F32 */
      return 8.5;

   case nir_op_imul_high:
   case nir_op_umul_high:
   case nir_op_imul_2x32_64:
   case nir_op_umul_2x32_64:
      /* IC */
      return 8.0;

   case nir_op_fsin_agx:
      /* 2 IC + 1 F32 in parallel */
      return 8.5;

   case nir_op_fneg:
   case nir_op_fabs:
   case nir_op_f2f32:
      /* Float source modifiers will be propagated */
      return all_uses_float(&alu->def) ? 0.0 : 1.0;

   case nir_op_mov:
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
   case nir_op_pack_32_2x16_split:
   case nir_op_pack_64_2x32_split:
   case nir_op_unpack_64_2x32_split_x:
   case nir_op_unpack_64_2x32_split_y:
   case nir_op_unpack_32_2x16_split_x:
   case nir_op_unpack_32_2x16_split_y:
   case nir_op_extract_i8:
   case nir_op_extract_u8:
   case nir_op_extract_i16:
   case nir_op_extract_u16:
      /* We optimistically assume that moves get coalesced */
      return 0.0;

   default:
      /* Shrug */
      return 2.0;
   }
}

static float
instr_cost(nir_instr *instr, const void *data)
{
   switch (instr->type) {
   case nir_instr_type_intrinsic:
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
      case nir_intrinsic_load_global:
      case nir_intrinsic_load_agx:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_load_ubo:
         return 10.0;
      case nir_intrinsic_ddx:
      case nir_intrinsic_ddx_fine:
      case nir_intrinsic_ddx_coarse:
      case nir_intrinsic_ddy:
      case nir_intrinsic_ddy_fine:
      case nir_intrinsic_ddy_coarse:
         return 1.0;
      case nir_intrinsic_bindless_image_agx:
      case nir_intrinsic_bindless_sampler_agx:
         /* It's worth promoting even with a constant source, but it doesn't
          * turn into instructions so should be less than any other normal
          * instruction... But just enough to get over the image rewrite_cost.
          */
         return 2.5;
      default:
         /* Assume it's a sysval or something */
         return 0.0;
      }

   case nir_instr_type_tex:
      /* Texturing involes lots of memory bandwidth */
      return 20.0;

   case nir_instr_type_alu:
      return alu_cost(nir_instr_as_alu(instr));

   default:
      return 1.0;
   }
}

#define BRANCH_COST             8.0f
#define BRANCH_AROUND_LOOP_COST 2.0f

/* Uniform slots run out in big shaders. Code under an if may never run, so
 * divide its claim on them per level: otherwise the many small loads of a
 * cold branch outbid the vectors every fragment reads, and the shader spills
 * to hold those. The rewrite cost scales the same way, so this reorders the
 * candidates without dropping any while slots are free.
 *
 * data is a preamble_weight_ctx carrying the set of ifs that stay branches
 * (surviving_branches), or NULL for no weighting. An if that the later
 * nir_opt_peephole_select turns into selects runs for every invocation that
 * reaches it, so it does not count. Loops multiply the weight by 8 per level
 * (capped at 64) so uniform loads executed or used inside loops outbid
 * top-level single-use loads when the uniform file fills up.
 *
 * In fragment shaders, the second if only divides the weight by three more, and
 * deeper ones do not count. Large material shaders nest the ifs of their
 * features. With the full discount for every level, even a long chain of
 * descriptor and constant loads in there was worth less than one instruction at
 * the top level. Now three loads in a row are worth more than that. Raising the
 * weight further makes more shaders spill.
 *
 * The ifs around a loop only halve the weight of what is in the loop. Most of
 * them check that the loop has anything to do, or are feature switches. Once
 * they let the loop run, every iteration repeats its loads and may wait for
 * them. With the full discount, a load in a loop under three such ifs was worth
 * less than a single instruction at the top level.
 *
 * Ray tracing kernels inline their hit shaders many ifs deep and repeat one
 * descriptor table load at dozens of sites. Depth says little about how often
 * those run, so never discount below the weight of two ifs there: what the
 * sites save together can then win a uniform. */
#define MAX_DOMINANT_EARLY_OUT_GUARDS 6

struct preamble_weight_ctx {
   const struct set *branches;
   const nir_cf_node *dominant_guards[MAX_DOMINANT_EARLY_OUT_GUARDS];
   unsigned num_dominant_guards;
   /* No code is worth less than this, however many ifs it is in. */
   float min_weight;
   /* Divides the weight for each branch inside the innermost loop. Below 1
    * it raises the weight: 0.25 makes such a value four times as important.
    */
   float loop_branch_cost;
   /* When the uniform file saturates, avoid promoting individual single-bit
    * flag tests on a shared 32-bit uniform word so the word itself is exported
    * once (2 halves) instead of 2*N halves for N bit tests. */
   bool reclaim_bitmask_flags;
   /* Two-tier exact live-pressure sets over hot_pressure_impl when a saturated
    * high-pressure shader needs uniform storage to relieve register pressure
    * peaks instead of spending slots on low-pressure scalar ALU. */
   const nir_function_impl *hot_pressure_impl;
   const BITSET_WORD *hot_pressure_mid;
   const BITSET_WORD *hot_pressure_peak;
   unsigned hot_pressure_alloc;
};

static bool
is_dominant_early_out_guard(const struct preamble_weight_ctx *wctx,
                            const nir_cf_node *node)
{
   if (!wctx || !node)
      return false;
   for (unsigned i = 0; i < wctx->num_dominant_guards; ++i) {
      if (wctx->dominant_guards[i] == node)
         return true;
   }
   return false;
}

static bool
is_branch(const struct set *branches, nir_cf_node *node)
{
   return branches && node && _mesa_set_search(branches, node);
}

static unsigned
count_cf_blocks(struct exec_list *list)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         n++;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         n += count_cf_blocks(&nif->then_list);
         n += count_cf_blocks(&nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         n += count_cf_blocks(&nir_cf_node_as_loop(node)->body);
      }
   }
   return n;
}

static bool
cf_list_is_single_empty_block(struct exec_list *list)
{
   if (!exec_list_is_singular(list))
      return false;
   nir_cf_node *node = exec_node_data(nir_cf_node, exec_list_get_head(list),
                                      node);
   if (node->type != nir_cf_node_block)
      return false;
   return exec_list_is_empty(&nir_cf_node_as_block(node)->instr_list);
}

/* Detect a dominant top-level bounds or early-out guard (e.g. compute
 * `if (gid < dims)` or fragment `if (visible) { main_body }`) wrapping > 80%
 * of main's blocks, plus any nested early-return guard chain
 * (`if (early_exit) { tiny_stub } else { >= 75% of remaining body }`) produced
 * by nir_lower_returns, so those guards do not incur the /8 cold-branch
 * penalty per level and preserve relative priority against speculative inner
 * branches. Small setup ifs (such as `if (local_invocation_index == 0)`
 * shared-memory initialization) preceding the guard are tolerated. */
static void
find_dominant_early_out_guards(nir_shader *nir,
                               struct preamble_weight_ctx *wctx)
{
   wctx->num_dominant_guards = 0;
   const bool is_compute = mesa_shader_stage_is_compute(nir->info.stage);
   const bool is_fragment = nir->info.stage == MESA_SHADER_FRAGMENT;
   if (!is_compute && !is_fragment)
      return;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return;

   struct exec_list *cur_list = &impl->body;
   for (unsigned depth = 0; depth < MAX_DOMINANT_EARLY_OUT_GUARDS; ++depth) {
      const unsigned total = count_cf_blocks(cur_list);
      if (total == 0)
         break;

      nir_if *guard = NULL;
      unsigned best_blocks = 0;
      foreach_list_typed(nir_cf_node, node, node, cur_list) {
         if (node->type == nir_cf_node_loop)
            return;
         if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            const unsigned n = count_cf_blocks(&nif->then_list) +
                               count_cf_blocks(&nif->else_list);
            if (n > best_blocks) {
               best_blocks = n;
               guard = nif;
            }
         }
      }
      if (!guard)
         break;

      const unsigned then_blocks = count_cf_blocks(&guard->then_list);
      const unsigned else_blocks = count_cf_blocks(&guard->else_list);
      const unsigned dominant = MAX2(then_blocks, else_blocks);
      const unsigned minor = MIN2(then_blocks, else_blocks);
      const unsigned wrapped = then_blocks + else_blocks;
      const bool one_arm_empty =
         cf_list_is_single_empty_block(&guard->else_list) ||
         cf_list_is_single_empty_block(&guard->then_list);

      bool accept = false;
      if (depth == 0) {
         if (is_fragment) {
            accept = minor <= 2u && dominant >= 8u &&
                     dominant * 5u > total * 4u;
         } else {
            accept = dominant * 5u > total * 4u ||
                     (one_arm_empty && wrapped * 5u > total * 4u);
         }
      } else {
         accept = minor <= 2u && dominant >= 8u &&
                  dominant * 4u >= total * 3u;
      }
      if (!accept)
         break;

      wctx->dominant_guards[wctx->num_dominant_guards++] = &guard->cf_node;
      cur_list = then_blocks >= else_blocks ? &guard->then_list
                                            : &guard->else_list;
   }
}

static float
agx_profile_loop_branch_cost(nir_shader *nir)
{
   /* Prefer the uniforms feeding the inner fog walk, where a dependent load
    * can drain the loop. In the composite pass, leave room for shared values
    * above the conditional samples. */
   const struct agx_shader_profile *profile = agx_shader_profile(nir);
   if (profile->kind == AGX_PROFILE_FOG)
      return 0.25f;
   if (profile->remat == AGX_REMAT_COMPOSITE)
      return 4.0f;
   return 2.0f;
}

static float
execution_weight(nir_block *block, const void *data)
{
   float weight = 1.0f;
   const struct preamble_weight_ctx *wctx = data;
   if (!wctx)
      return weight;
   bool in_loop = false;
   for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop) {
         in_loop = true;
         break;
      }
   }
   bool past_loop = false;
   for (nir_cf_node *node = block->cf_node.parent; node; node = node->parent) {
      if (is_dominant_early_out_guard(wctx, node))
         continue;
      if (node->type == nir_cf_node_loop) {
         weight *= 8.0f;
         past_loop = true;
      } else if (is_branch(wctx->branches, node)) {
         if (past_loop)
            weight /= BRANCH_AROUND_LOOP_COST;
         else
            weight /= in_loop ? wctx->loop_branch_cost : BRANCH_COST;
      }
   }
   weight = MIN2(weight, 64.0f);
   return MAX2(weight, wctx->min_weight);
}

static void
collect_ifs(struct exec_list *list, struct util_dynarray *ifs)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         util_dynarray_append(ifs, nif);
         collect_ifs(&nif->then_list, ifs);
         collect_ifs(&nif->else_list, ifs);
      } else if (node->type == nir_cf_node_loop) {
         collect_ifs(&nir_cf_node_as_loop(node)->body, ifs);
      }
   }
}

/* Return true if `nif` has the shape nir_opt_collapse_if() can collapse with a
 * child if (<block> <child_if> <block> and empty else_list on both).
 */
static bool
if_may_collapse(nir_if *nif)
{
   if (exec_list_length(&nif->then_list) != 3 ||
       !nir_cf_list_is_empty_block(&nif->else_list))
      return false;

   nir_cf_node *mid = nir_cf_node_next(&nir_if_first_then_block(nif)->cf_node);
   if (!mid || mid->type != nir_cf_node_if)
      return false;

   return nir_cf_list_is_empty_block(&nir_cf_node_as_if(mid)->else_list);
}

static bool
alu_is_counted_by_peephole_select(const nir_alu_instr *alu)
{
   switch (alu->op) {
   case nir_op_fsat:
   case nir_op_mov:
   case nir_op_fneg:
   case nir_op_ineg:
   case nir_op_fabs:
   case nir_op_iabs:
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
   case nir_op_vec5:
   case nir_op_vec8:
   case nir_op_vec16:
   case nir_op_fmul:
   case nir_op_fmulz:
      return false;
   default:
      return true;
   }
}

/* Return true if `block` contains an instruction that neither nir_opt_preamble
 * can hoist nor nir_opt_peephole_select(flatten) can flatten (or pushes the
 * count of divergent counted ALU instructions strictly above `alu_limit`).
 */
static bool
block_prevents_flatten(nir_block *block,
                       const nir_opt_peephole_select_options *flatten,
                       bool count_div_alu, unsigned alu_limit,
                       unsigned *div_alu_count)
{
   const bool unlimited = flatten->limit == ~0u;

   nir_foreach_instr(instr, block) {
      switch (instr->type) {
      case nir_instr_type_jump:
      case nir_instr_type_call:
      case nir_instr_type_cmat_call:
         return true;
      case nir_instr_type_tex:
         if (!unlimited && nir_instr_as_tex(instr)->def.divergent)
            return true;
         break;
      case nir_instr_type_intrinsic: {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_terminate:
         case nir_intrinsic_terminate_if:
         case nir_intrinsic_demote:
         case nir_intrinsic_demote_if:
            if (!unlimited && !flatten->discard_ok)
               return true;
            break;
         case nir_intrinsic_load_global:
         case nir_intrinsic_load_agx:
         case nir_intrinsic_load_shared:
         case nir_intrinsic_load_scratch:
         case nir_intrinsic_image_load:
         case nir_intrinsic_bindless_image_load:
         case nir_intrinsic_image_deref_load:
            if (!unlimited && intr->def.divergent)
               return true;
            break;
         default:
            /* Any side-effecting intrinsic (stores, atomics, barriers, etc.)
             * cannot be hoisted into the preamble or flattened. */
            if (!(nir_intrinsic_infos[intr->intrinsic].flags &
                  NIR_INTRINSIC_CAN_ELIMINATE))
               return true;
            break;
         }
         break;
      }
      case nir_instr_type_alu:
         if (count_div_alu) {
            const nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->def.divergent && alu_is_counted_by_peephole_select(alu)) {
               if (++(*div_alu_count) > alu_limit)
                  return true;
            }
         }
         break;
      default:
         break;
      }
   }

   return false;
}

static bool
if_provably_survives_flatten(nir_if *nif,
                             const nir_opt_peephole_select_options *flatten);

static bool
cf_list_has_surviving_cf(struct exec_list *list,
                         const nir_opt_peephole_select_options *flatten)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop)
         return true;
      if (node->type == nir_cf_node_if &&
          if_provably_survives_flatten(nir_cf_node_as_if(node), flatten))
         return true;
   }
   return false;
}

/* Return true if `nif` is guaranteed to remain a branch after nir_opt_preamble
 * followed by nir_opt_peephole_select(flatten), without cloning the shader.
 */
static bool
if_provably_survives_flatten(nir_if *nif,
                             const nir_opt_peephole_select_options *flatten)
{
   if (if_may_collapse(nif))
      return false;

   nir_block *then_block = nir_if_first_then_block(nif);
   nir_block *else_block = nir_if_first_else_block(nif);
   if (nir_if_last_then_block(nif) != then_block ||
       nir_if_last_else_block(nif) != else_block) {
      return cf_list_has_surviving_cf(&nif->then_list, flatten) ||
             cf_list_has_surviving_cf(&nif->else_list, flatten);
   }

   const bool unlimited = flatten->limit == ~0u;
   const bool count_div_alu =
      !unlimited && nif->control != nir_selection_control_flatten;
   const unsigned alu_limit =
      nif->control == nir_selection_control_dont_flatten ? 0u : flatten->limit;
   unsigned div_alu_count = 0;

   return block_prevents_flatten(then_block, flatten, count_div_alu, alu_limit,
                                 &div_alu_count) ||
          block_prevents_flatten(else_block, flatten, count_div_alu, alu_limit,
                                 &div_alu_count);
}

/* The ifs of the main program that are still branches once flatten, the
 * nir_opt_peephole_select that runs after the constant program is formed,
 * has seen it. Found by forming an unweighted constant program on a clone and
 * flattening that, so the rule is the select pass's own. Without flatten, or
 * when every if is provably un-flattenable, skip the shader clone and return
 * every if directly. */
static struct set *
surviving_branches(nir_shader *nir, const nir_opt_preamble_options *options,
                   const unsigned *sizes,
                   const nir_opt_peephole_select_options *flatten,
                   bool *exceeded_480_out)
{
   struct util_dynarray ifs = UTIL_DYNARRAY_INIT;
   collect_ifs(&nir_shader_get_entrypoint(nir)->body, &ifs);
   if (!ifs.size) {
      util_dynarray_fini(&ifs);
      return NULL;
   }

   bool all_survive = !flatten;
   if (flatten) {
      all_survive = true;
      util_dynarray_foreach(&ifs, nir_if *, nif) {
         if (!if_provably_survives_flatten(*nif, flatten)) {
            all_survive = false;
            break;
         }
      }
   }

   struct set *branches = NULL;
   if (!all_survive) {
      struct util_dynarray clone_ifs = UTIL_DYNARRAY_INIT;
      struct util_dynarray left = UTIL_DYNARRAY_INIT;
      unsigned used[nir_preamble_num_classes];
      memcpy(used, sizes, sizeof(used));

      nir_shader *clone = nir_shader_clone(NULL, nir);
      collect_ifs(&nir_shader_get_entrypoint(clone)->body, &clone_ifs);
      nir_opt_preamble(clone, options, used);
      if (exceeded_480_out && used[nir_preamble_class_general] > 480u)
         *exceeded_480_out = true;
      nir_opt_peephole_select(clone, flatten);
      collect_ifs(&nir_shader_get_entrypoint(clone)->body, &left);

      if (left.size) {
         branches = _mesa_pointer_set_create(NULL);
         /* Both walks see the same ifs in the same order, and the select pass
          * creates no ifs. */
         struct set *standing = _mesa_pointer_set_create(NULL);
         util_dynarray_foreach(&left, nir_if *, nif)
            _mesa_set_add(standing, *nif);
         for (unsigned i = 0; i < util_dynarray_num_elements(&ifs, nir_if *);
              ++i) {
            if (_mesa_set_search(standing, *util_dynarray_element(
                                              &clone_ifs, nir_if *, i)))
               _mesa_set_add(branches,
                             *util_dynarray_element(&ifs, nir_if *, i));
         }
         _mesa_set_destroy(standing, NULL);
      }
      ralloc_free(clone);
      util_dynarray_fini(&clone_ifs);
      util_dynarray_fini(&left);
   } else {
      branches = _mesa_pointer_set_create(NULL);
      util_dynarray_foreach(&ifs, nir_if *, nif)
         _mesa_set_add(branches, *nif);
   }

   util_dynarray_fini(&ifs);
   return branches;
}

static nir_block *
src_use_block(const nir_src *use)
{
   if (nir_src_is_if(use)) {
      return nir_cf_node_as_block(
         nir_cf_node_prev(&nir_src_use_if(use)->cf_node));
   }

   nir_instr *parent = nir_src_use_instr(use);
   if (parent->type == nir_instr_type_phi) {
      nir_phi_src *ps = exec_node_data(nir_phi_src, use, src);
      return ps->pred;
   }
   return parent->block;
}

static const nir_cf_node *
enclosing_loop(const nir_block *block)
{
   for (const nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         return n;
   }
   return NULL;
}

static bool
is_readonly_reorderable_load_agx(const nir_intrinsic_instr *intr)
{
   if (intr->intrinsic != nir_intrinsic_load_agx)
      return false;
   const enum gl_access_qualifier acc = nir_intrinsic_access(intr);
   return (acc & ACCESS_CAN_REORDER) && (acc & ACCESS_NON_WRITEABLE);
}

static bool
g17p_is_span_bonus_instr(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_intrinsic) {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_global_constant:
         return true;
      case nir_intrinsic_load_agx:
         return is_readonly_reorderable_load_agx(intr);
      default:
         return false;
      }
   }

   if (instr->type == nir_instr_type_alu) {
      switch (nir_instr_as_alu(instr)->op) {
      case nir_op_bounds_agx:
      case nir_op_pack_64_2x32_split:
      case nir_op_pack_64_2x32:
         return true;
      default:
         return false;
      }
   }

   return false;
}

static void
apply_hot_pressure_cost(const nir_instr *instr, const nir_def *def,
                        const struct preamble_weight_ctx *wctx, float *base,
                        float *weight)
{
   if (!wctx || !wctx->hot_pressure_peak || !def ||
       def->index >= wctx->hot_pressure_alloc ||
       nir_cf_node_get_function(&instr->block->cf_node) !=
          wctx->hot_pressure_impl)
      return;

   const bool is_peak = BITSET_TEST(wctx->hot_pressure_peak, def->index);
   const bool is_mid = !is_peak && wctx->hot_pressure_mid &&
                       BITSET_TEST(wctx->hot_pressure_mid, def->index);
   if (!is_peak && !is_mid)
      return;

   /* A convergent value held live on the shader's global register-pressure
    * peak reduces occupancy across every block of the shader even when it
    * sits inside conditional control flow. Drop the branch discount and
    * prioritize loads, 64-bit address packs, and phis on the peak over
    * scalar ALU (whose base cost may intentionally be discounted for
    * single-use cheap ops). */
   bool is_load = false;
   bool is_addr_pack = false;
   if (instr->type == nir_instr_type_intrinsic) {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      is_load = intr->intrinsic == nir_intrinsic_load_constant_agx ||
                intr->intrinsic == nir_intrinsic_load_ubo ||
                intr->intrinsic == nir_intrinsic_load_global_constant ||
                is_readonly_reorderable_load_agx(intr);
   } else if (instr->type == nir_instr_type_alu) {
      const nir_op op = nir_instr_as_alu(instr)->op;
      is_addr_pack =
         op == nir_op_pack_64_2x32_split || op == nir_op_pack_64_2x32;
   }

   if (is_load) {
      *weight = MAX2(*weight, 1.0f);
      *base = MAX2(*base, 1.0f) * (is_peak ? 6.0f : 3.0f);
   } else if (is_addr_pack) {
      /* 64-bit address packs have base=0 in alu_cost() because moves are
       * assumed coalesced, so give them a non-zero base floor proportional
       * to their 4-half footprint to prevent scalar ALU from evicting them. */
      *weight = MAX2(*weight, 1.0f);
      *base = MAX2(*base, 2.0f) * (is_peak ? 6.0f : 3.0f);
   } else if (instr->type == nir_instr_type_phi) {
      *weight = MAX2(*weight, 1.0f);
      *base = MAX2(*base, 1.0f) * (is_peak ? 12.0f : 6.0f);
   } else if (*base > 0.0f) {
      /* Preserve base=0 (free float source modifiers / coalesced moves) and
       * single-use cheap ALU discounting relative to multi-use ALU and loads. */
      *weight = MAX2(*weight, 1.0f);
      *base *= is_peak ? 3.0f : 1.75f;
   }
}

static float
g17p_span_and_use_multiplier(const nir_def *def)
{
   const nir_block *def_blk = nir_def_block(def);
   const nir_cf_node *def_loop = enclosing_loop(def_blk);
   unsigned min_blk = def_blk->index;
   unsigned max_blk = def_blk->index;
   unsigned num_uses = 0;
   const nir_block *seen[4] = {0};
   unsigned distinct_use_blocks = 0;
   bool crosses_loop = false;

   nir_foreach_use_including_if(use, def) {
      num_uses++;
      const nir_block *ub = src_use_block(use);
      if (ub->index < min_blk)
         min_blk = ub->index;
      if (ub->index > max_blk)
         max_blk = ub->index;
      if (enclosing_loop(ub) != def_loop)
         crosses_loop = true;

      if (distinct_use_blocks < ARRAY_SIZE(seen)) {
         bool found = false;
         for (unsigned i = 0; i < distinct_use_blocks; ++i) {
            if (seen[i] == ub) {
               found = true;
               break;
            }
         }
         if (!found)
            seen[distinct_use_blocks++] = ub;
      }
   }

   float mult = 1.0f;
   if (num_uses >= 2)
      mult *= 1.0f + 0.5f * (float)MIN2(num_uses - 1, 4u);
   if (crosses_loop || (max_blk - min_blk >= 4u) || distinct_use_blocks >= 4u)
      mult *= 2.0f;

   return MIN2(mult, 6.0f);
}

static bool
agx3_is_single_use_cheap_uniform_alu(const nir_alu_instr *alu)
{
   if (alu->def.bit_size > 32)
      return false;

   switch (alu->op) {
   case nir_op_fmul:
   case nir_op_fadd:
   case nir_op_ffma:
   case nir_op_bcsel:
   case nir_op_fneg:
   case nir_op_fabs:
      break;
   default:
      return false;
   }

   unsigned uses = 0;
   nir_foreach_use_including_if(use, &alu->def) {
      if (++uses > 1)
         return false;
   }
   if (uses != 1)
      return false;

   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
      if (alu->src[i].src.ssa->divergent)
         return false;
   }

   return true;
}

static bool
agx3_is_bindless_descriptor_instr(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_bindless_image_agx:
   case nir_intrinsic_bindless_sampler_agx:
      return true;
   default:
      return false;
   }
}

/* Return true if `def` feeds a texture/sampler/image descriptor, offset, or
 * LOD/bias operand within a small forwarding cone. Descriptor table fetches
 * incur memory latency, register staging, and WAR hazards if left in main, so
 * they keep a fragment-parity execution-weight floor and elevated priority
 * even inside nested compute control flow. */
static bool
agx3_def_feeds_tex_or_image_descriptor(const nir_def *def, unsigned depth,
                                       unsigned *budget)
{
   if (depth == 0 || *budget == 0)
      return false;
   (*budget)--;

   nir_foreach_use(use, def) {
      nir_instr *parent = nir_src_use_instr(use);
      if (parent->type == nir_instr_type_tex) {
         nir_tex_instr *tex = nir_instr_as_tex(parent);
         for (unsigned i = 0; i < tex->num_srcs; ++i) {
            if (&tex->src[i].src == use) {
               switch (tex->src[i].src_type) {
               case nir_tex_src_texture_handle:
               case nir_tex_src_sampler_handle:
               case nir_tex_src_texture_offset:
               case nir_tex_src_sampler_offset:
               case nir_tex_src_lod:
               case nir_tex_src_bias:
                  return true;
               default:
                  break;
               }
            }
         }
         continue;
      }

      if (parent->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(parent);
         switch (intr->intrinsic) {
         case nir_intrinsic_bindless_image_agx:
         case nir_intrinsic_bindless_sampler_agx:
            return true;
         case nir_intrinsic_bindless_image_load:
         case nir_intrinsic_bindless_image_store:
         case nir_intrinsic_bindless_image_store_block_agx:
         case nir_intrinsic_bindless_image_size:
         case nir_intrinsic_bindless_image_samples:
         case nir_intrinsic_bindless_image_atomic:
         case nir_intrinsic_bindless_image_atomic_swap:
            if (&intr->src[0] == use)
               return true;
            break;
         default:
            break;
         }
         continue;
      }

      if (parent->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(parent);
         switch (alu->op) {
         case nir_op_mov:
         case nir_op_u2u16:
         case nir_op_u2u32:
         case nir_op_u2u64:
         case nir_op_pack_64_2x32_split:
         case nir_op_pack_64_2x32:
         case nir_op_pack_32_2x16_split:
         case nir_op_vec2:
         case nir_op_vec3:
         case nir_op_vec4:
         case nir_op_fadd:
         case nir_op_f2f16:
         case nir_op_f2fmp:
         case nir_op_fmax:
         case nir_op_fmax_agx:
            if (agx3_def_feeds_tex_or_image_descriptor(&alu->def, depth - 1,
                                                       budget))
               return true;
            break;
         default:
            break;
         }
      }
   }

   return false;
}

static bool
agx3_is_descriptor_load_instr(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_load_constant_agx:
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_global_constant:
      break;
   default:
      return false;
   }

   unsigned budget = 16u;
   return agx3_def_feeds_tex_or_image_descriptor(
      &nir_instr_as_intrinsic(instr)->def, 3u, &budget);
}

static float
def_use_execution_weight(const nir_def *def, const void *data)
{
   float weight = execution_weight(nir_def_block(def), data);
   if (!data)
      return weight;
   nir_foreach_use_including_if(use, def) {
      float w = execution_weight(src_use_block(use), data);
      if (w > weight)
         weight = w;
   }
   return weight;
}

static float
instr_cost_g17p(nir_instr *instr, const void *data)
{
   nir_def *def = nir_instr_def(instr);
   float weight = def ? def_use_execution_weight(def, data)
                      : execution_weight(instr->block, data);
   float base = instr_cost(instr, data);
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_fabs && alu->def.bit_size <= 32)
         base = 1.0f;
   }

   if (def && data) {
      if (agx3_is_bindless_descriptor_instr(instr)) {
         weight = MAX2(weight, 1.0f / 24.0f);
         base = 10.0f * g17p_span_and_use_multiplier(def);
      } else if (g17p_is_span_bonus_instr(instr)) {
         base *= g17p_span_and_use_multiplier(def);
         if (agx3_is_descriptor_load_instr(instr)) {
            weight = MAX2(weight, 1.0f / 24.0f);
            base *= 2.0f;
         } else if (instr->type == nir_instr_type_alu) {
            unsigned budget = 16u;
            if (agx3_def_feeds_tex_or_image_descriptor(def, 2u, &budget))
               weight = MAX2(weight, 1.0f / 24.0f);
         }
      } else if (instr->type == nir_instr_type_alu &&
                 agx3_is_single_use_cheap_uniform_alu(nir_instr_as_alu(instr))) {
         base *= 0.25f;
      }
      apply_hot_pressure_cost(instr, def, data, &base, &weight);
   }

   return base * weight;
}

/* On AGX3C, native uniform-operand float instructions never fold fabs(u), and
 * only fold fneg(u) on fadd and the addend (src 2) of ffma. Give fabs(u) and
 * non-foldable fneg(u) non-zero cost so loop-invariant modified uniforms are
 * precomputed once in the constant program instead of copied and negated per
 * thread or per loop iteration. */
static bool
agx3c_fneg_all_uses_fold_uniform(const nir_def *def)
{
   bool any = false;
   nir_foreach_use_including_if(use, def) {
      any = true;
      if (nir_src_is_if(use))
         return false;
      nir_instr *parent = nir_src_use_instr(use);
      if (parent->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *alu = nir_instr_as_alu(parent);
      if (alu->op == nir_op_fadd)
         continue;
      if (alu->op == nir_op_ffma && use == &alu->src[2].src)
         continue;
      return false;
   }
   return any;
}

static bool
traces_rays(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_intersect_ray_agx ||
                op == nir_intrinsic_intersect_ray_gen1_agx)
               return true;
         }
      }
   }
   return false;
}

static float
min_execution_weight(nir_shader *nir)
{
   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      return 1.0f / 24.0f;

   return traces_rays(nir) ? 1.0f / 64.0f : 0.0f;
}

static unsigned
block_loop_depth(const nir_block *block)
{
   unsigned d = 0;
   for (const nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         d++;
   }
   return d;
}

static float
agx3c_execution_weight(nir_def *def, const void *data)
{
   nir_block *def_blk = nir_def_block(def);
   float weight = execution_weight(def_blk, data);
   if (!data)
      return weight;

   const unsigned def_ld = block_loop_depth(def_blk);
   nir_foreach_use_including_if(use, def) {
      nir_block *ub = src_use_block(use);
      if (block_loop_depth(ub) > def_ld) {
         float w = execution_weight(ub, data);
         if (w > weight)
            weight = w;
      }
   }
   return weight;
}

static bool
agx3c_is_load_bonus_instr(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_constant_agx:
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_global_constant:
      return true;
   case nir_intrinsic_load_agx:
      return is_readonly_reorderable_load_agx(intr);
   default:
      return false;
   }
}

static bool
agx3c_is_addr_pack_instr(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_pack_64_2x32_split && alu->op != nir_op_pack_64_2x32)
      return false;

   nir_foreach_use(use, &alu->def) {
      nir_instr *parent = nir_src_use_instr(use);
      if (parent->type == nir_instr_type_tex)
         return true;
      if (parent->type == nir_instr_type_intrinsic) {
         switch (nir_instr_as_intrinsic(parent)->intrinsic) {
         case nir_intrinsic_load_constant_agx:
         case nir_intrinsic_load_agx:
         case nir_intrinsic_store_agx:
         case nir_intrinsic_global_atomic_agx:
         case nir_intrinsic_global_atomic_swap_agx:
         case nir_intrinsic_bindless_image_agx:
         case nir_intrinsic_bindless_sampler_agx:
            return true;
         default:
            break;
         }
      }
   }
   return false;
}

static float
agx3c_span_and_use_multiplier(const nir_def *def, bool count_same_block_uses)
{
   const nir_block *def_blk = nir_def_block(def);
   const nir_cf_node *def_loop = enclosing_loop(def_blk);
   unsigned min_blk = def_blk->index;
   unsigned max_blk = def_blk->index;
   unsigned num_uses = 0;
   const nir_block *seen[4] = {0};
   unsigned distinct_use_blocks = 0;
   bool crosses_loop = false;

   nir_foreach_use_including_if(use, def) {
      num_uses++;
      const nir_block *ub = src_use_block(use);
      if (ub->index < min_blk)
         min_blk = ub->index;
      if (ub->index > max_blk)
         max_blk = ub->index;
      if (enclosing_loop(ub) != def_loop)
         crosses_loop = true;

      if (distinct_use_blocks < ARRAY_SIZE(seen)) {
         bool found = false;
         for (unsigned i = 0; i < distinct_use_blocks; ++i) {
            if (seen[i] == ub) {
               found = true;
               break;
            }
         }
         if (!found)
            seen[distinct_use_blocks++] = ub;
      }
   }

   float mult = 1.0f;
   if (count_same_block_uses && num_uses >= 2)
      mult *= 1.0f + 0.25f * (float)MIN2(num_uses - 1, 4u);
   else if (!count_same_block_uses && distinct_use_blocks >= 2)
      mult *= 1.0f + 0.25f * (float)(distinct_use_blocks - 1);
   if (crosses_loop || (max_blk - min_blk >= 4u) || distinct_use_blocks >= 4u)
      mult *= 1.5f;

   return MIN2(mult, 2.5f);
}

static float
instr_cost_agx3c(nir_instr *instr, const void *data)
{
   nir_def *def = nir_instr_def(instr);
   float weight = def ? agx3c_execution_weight(def, data)
                      : execution_weight(instr->block, data);
   float base = instr_cost(instr, data);
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->def.bit_size <= 32) {
         if (alu->op == nir_op_fabs ||
             (alu->op == nir_op_fneg &&
              !agx3c_fneg_all_uses_fold_uniform(&alu->def)))
            base = 1.0f;
      }
   }

   if (def && data) {
      if (agx3_is_bindless_descriptor_instr(instr)) {
         weight = MAX2(weight, 1.0f / 24.0f);
         base = 10.0f * agx3c_span_and_use_multiplier(def, true);
      } else if (agx3c_is_load_bonus_instr(instr)) {
         base *= agx3c_span_and_use_multiplier(def, false);
         if (agx3_is_descriptor_load_instr(instr)) {
            weight = MAX2(weight, 1.0f / 24.0f);
            base *= 2.0f;
         }
      } else if (agx3c_is_addr_pack_instr(instr)) {
         unsigned budget = 16u;
         if (agx3_def_feeds_tex_or_image_descriptor(def, 2u, &budget))
            weight = MAX2(weight, 1.0f / 24.0f);
         base = 12.0f * agx3c_span_and_use_multiplier(def, true);
      } else if (instr->type == nir_instr_type_alu &&
                 nir_instr_as_alu(instr)->op == nir_op_bounds_agx) {
         base *= agx3c_span_and_use_multiplier(def, true);
      } else if (instr->type == nir_instr_type_alu &&
                 agx3_is_single_use_cheap_uniform_alu(nir_instr_as_alu(instr))) {
         base *= 0.25f;
      }
      apply_hot_pressure_cost(instr, def, data, &base, &weight);
   }
   return base * weight;
}

static float
fog_uniform_cost(nir_instr *instr, const void *data)
{
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->def.num_components == 1 &&
          (intr->intrinsic == nir_intrinsic_load_constant_agx ||
           intr->intrinsic == nir_intrinsic_load_ubo))
         return 50.0f * execution_weight(instr->block, data);
   }
   return instr_cost_agx3c(instr, data);
}

/* G17P's vertex output store reads its 16-bit index from the uniform file
 * (agx_instr_accepts_uniform), so an index computed in the preamble -- an
 * unlinked vertex shader's per-draw slot plus the component -- costs the
 * main program nothing. */
static bool
g17p_uniform_uvs_index(const nir_src *use)
{
   nir_instr *parent = nir_src_use_instr(use);
   if (parent->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(parent);
   return intr->intrinsic == nir_intrinsic_store_uvs_agx &&
          use == &intr->src[1] && use->ssa->bit_size == 16 &&
          use->ssa->num_components == 1;
}

static float
rewrite_cost_impl(nir_def *def, bool g17p, bool free_load_base,
                  bool free_store_base)
{
   bool mov_needed = false, vectorizable = true;
   nir_foreach_use(use, def) {
      nir_instr *parent_instr = nir_src_use_instr(use);
      if (g17p && g17p_uniform_uvs_index(use)) {
         continue;
      } else if ((free_load_base || free_store_base) &&
                 parent_instr->type == nir_instr_type_intrinsic &&
                 def->bit_size == 64 && def->num_components == 1) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(parent_instr);
         if (free_load_base && use == &intr->src[0] &&
             (intr->intrinsic == nir_intrinsic_load_agx ||
              intr->intrinsic == nir_intrinsic_load_constant_agx))
            continue;
         if (free_store_base &&
             ((use == &intr->src[1] &&
               intr->intrinsic == nir_intrinsic_store_agx) ||
              (use == &intr->src[0] &&
               (intr->intrinsic == nir_intrinsic_global_atomic_agx ||
                intr->intrinsic == nir_intrinsic_global_atomic_swap_agx))))
            continue;
         mov_needed = true;
         vectorizable = false;
         break;
      } else if (parent_instr->type == nir_instr_type_tex) {
         /* TODO: Maybe check the source index, but biases can be uniform */
         break;
      } else if (parent_instr->type == nir_instr_type_phi) {
         /* Assume we'd eat a move anyway */
      } else if (parent_instr->type != nir_instr_type_alu) {
         mov_needed = true;
         vectorizable = false;
         break;
      } else {
         nir_alu_instr *alu = nir_instr_as_alu(parent_instr);
         if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 ||
             alu->op == nir_op_vec4) {
            mov_needed = true;
            break;
         } else if (alu->op == nir_op_mov) {
            mov_needed = true;
            vectorizable = false;
         } else {
            /* Assume for non-moves that the const is folded into the src */
         }
      }
   }

   return mov_needed ? ((float)(def->num_components * def->bit_size) /
                        (vectorizable ? 32.0 : 16.0))
                     : 0;
}

static float
rewrite_cost(nir_def *def, const void *data)
{
   return rewrite_cost_impl(def, false, false, false);
}

static float
rewrite_cost_g17p(nir_def *def, const void *data)
{
   /* A phi is worth what its arms are, one if deeper than it sits. */
   const struct preamble_weight_ctx *wctx = data;
   nir_block *block = nir_def_block(def);
   float weight = def_use_execution_weight(def, data);
   if (wctx && nir_def_instr(def)->type == nir_instr_type_phi &&
       is_branch(wctx->branches, nir_cf_node_prev(&block->cf_node)) &&
       !is_dominant_early_out_guard(wctx, nir_cf_node_prev(&block->cf_node)))
      weight /= 8.0f;

   return rewrite_cost_impl(def, true, true, true) * weight;
}

/* G18G (AGX3D) keeps the unweighted AGX3C rewrite cost until qualified. */
static float
rewrite_cost_agx3d(nir_def *def, const void *data)
{
   if (def->bit_size < 32 && def->num_components > 1)
      return 1e30f;
   return rewrite_cost_impl(def, true, false, false);
}

/* AGX3C publishes constant-program results with 32-bit uniform copies only
 * (agx3_pack_binary), so a narrow vector has no export form there: keep it
 * out of the preamble and let its scalar or 32-bit uses be hoisted instead. */
static float
rewrite_cost_agx3c(nir_def *def, const void *data)
{
   if (def->bit_size < 32 && def->num_components > 1)
      return 1e30f;
   const struct preamble_weight_ctx *wctx = data;
   nir_block *block = nir_def_block(def);
   float weight = agx3c_execution_weight(def, data);
   if (wctx && nir_def_instr(def)->type == nir_instr_type_phi &&
       is_branch(wctx->branches, nir_cf_node_prev(&block->cf_node)) &&
       !is_dominant_early_out_guard(wctx, nir_cf_node_prev(&block->cf_node)))
      weight /= 8.0f;

   return rewrite_cost_impl(def, true, true, true) * weight;
}

/* A bound less a constant that an index is compared with. x < sat(n - c) is
 * x + c < n without the add where x + c cannot wrap, as the robust uniform
 * buffer lowering uses it. In the main shader the subtraction costs what the
 * add would. So it is worth a uniform only if one is left over: see
 * export_reduced_bounds().
 */
static bool
is_reduced_bound(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_usub_sat || alu->def.bit_size != 32 ||
       alu->def.num_components != 1 || !nir_src_is_const(alu->src[1].src) ||
       list_is_empty(&alu->def.uses))
      return false;

   nir_foreach_use_including_if(use, &alu->def) {
      if (nir_src_is_if(use) ||
          nir_src_use_instr(use)->type != nir_instr_type_alu)
         return false;

      const nir_op op = nir_instr_as_alu(nir_src_use_instr(use))->op;
      if (op != nir_op_ult && op != nir_op_uge)
         return false;
   }

   return true;
}

static bool
avoid_instr(const nir_instr *instr, const void *data)
{
   return is_reduced_bound(instr);
}

static bool
in_loop(const nir_block *block)
{
   for (const nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         return true;
   }
   return false;
}

/*
 * On the AGX3B encoding, a 16-bit float ALU instruction that reads a 16-bit
 * operand from the uniform file runs slower than one that reads it from a
 * register, while 32-bit operands read from the uniform file cost nothing
 * extra. Compiled for every AGX3B GPU, our own fp16 FMA loop kernels read
 * their 16-bit loop-invariant operands from registers and their 32-bit ones
 * from the uniform file.
 *
 * So a 16-bit float value that code inside a loop reads is computed in the
 * shader, once per invocation into a register, instead of being stored to
 * the uniform file by the preamble. Its own inputs can still come from the
 * preamble.
 */
static bool
keep_half_loop_operand_in_registers(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.bit_size != 16 ||
       nir_alu_type_get_base_type(nir_op_infos[alu->op].output_type) !=
          nir_type_float)
      return false;
   nir_foreach_use(src, &alu->def) {
      if (in_loop(nir_src_use_instr(src)->block))
         return true;
   }
   return false;
}

/* On AGX3C, texture_sample reads handles directly from uniforms only when
 * both texture and sampler handles are uniform 64-bit values placed in the
 * low uniform file (<= 252). A zero-extended 64-bit pack
 * `pack_64_2x32_split(lo32, 0)` that has no eligible direct-uniform consumer
 * (such as a sampler handle paired only with dynamic bindless texture handles)
 * would waste 2 uniform halves on literal 0x0 and still be copied into a GPR
 * pair in the main shader. Keep the pack out of the preamble so only the
 * 32-bit index is exported.
 */
static bool
agx3c_is_zero_hi_pack64(const nir_alu_instr *alu)
{
   if (alu->def.bit_size != 64 || alu->def.num_components != 1)
      return false;

   if (alu->op == nir_op_pack_64_2x32_split) {
      return nir_src_is_const(alu->src[1].src) &&
             nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[0]) == 0;
   }

   return alu->op == nir_op_u2u64 && alu->src[0].src.ssa->bit_size == 32;
}

/* Conservative check for whether a texture/sampler partner handle can itself
 * be hoisted into the preamble. A load inside control flow without
 * ACCESS_CAN_SPECULATE cannot move to the preamble even when its result is
 * convergent, so a sampler handle paired only with such a texture handle will
 * never be consumed as a direct uniform pair on AGX3C.
 */
static bool
agx3c_in_divergent_if(const nir_block *block)
{
   for (const nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_if &&
          nir_cf_node_as_if(n)->condition.ssa->divergent)
         return true;
   }
   return false;
}

/* Exact check for whether a texture/sampler partner handle can be hoisted into
 * the preamble: nir_opt_preamble can clone uniform ifs, so only a non-speculatable
 * load under a divergent if (or a divergent/constant expression) is guaranteed
 * to stay in the main shader.
 */
static bool
agx3c_handle_expr_can_move_to_preamble(nir_def *def, unsigned depth)
{
   if (!def || def->divergent || depth > 4)
      return false;

   nir_instr *instr = nir_def_instr(def);
   switch (instr->type) {
   case nir_instr_type_load_const:
      return false;
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (agx3c_is_zero_hi_pack64(alu) || alu->op == nir_op_mov ||
          alu->op == nir_op_u2u32)
         return agx3c_handle_expr_can_move_to_preamble(alu->src[0].src.ssa,
                                                       depth + 1);
      return true;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_preamble)
         return true;
      if (intr->intrinsic == nir_intrinsic_load_constant_agx ||
          intr->intrinsic == nir_intrinsic_load_agx ||
          intr->intrinsic == nir_intrinsic_load_global_constant) {
         if (agx3c_in_divergent_if(instr->block) &&
             !(nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE))
            return false;
         return true;
      }
      return true;
   }
   default:
      return true;
   }
}

static bool
agx3_zero_hi_pack_has_direct_uniform_use(const nir_def *def,
                                         mesa_shader_stage stage, bool agx3b,
                                         bool allow_mixed_handles)
{
   const bool sample_uniform_stage =
      agx3b || stage == MESA_SHADER_FRAGMENT || stage == MESA_SHADER_COMPUTE;

   nir_foreach_use(use, def) {
      nir_instr *parent = nir_src_use_instr(use);
      if (parent->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(parent);
         switch (intr->intrinsic) {
         case nir_intrinsic_bindless_image_agx:
         case nir_intrinsic_bindless_sampler_agx:
         case nir_intrinsic_load_agx:
         case nir_intrinsic_load_constant_agx:
         case nir_intrinsic_store_agx:
         case nir_intrinsic_global_atomic_agx:
         case nir_intrinsic_global_atomic_swap_agx:
            return true;
         default:
            break;
         }
         continue;
      }

      if (parent->type != nir_instr_type_tex)
         continue;

      nir_tex_instr *tex = nir_instr_as_tex(parent);
      const unsigned s = (const nir_tex_src *)use - tex->src;
      const nir_tex_src_type st = tex->src[s].src_type;
      if (st == nir_tex_src_texture_offset &&
          (tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms))
         return true;

      if (sample_uniform_stage &&
          (st == nir_tex_src_texture_offset ||
           st == nir_tex_src_sampler_handle)) {
         const nir_tex_src_type partner_type =
            st == nir_tex_src_texture_offset ? nir_tex_src_sampler_handle
                                             : nir_tex_src_texture_offset;
         const int p = nir_tex_instr_src_index(tex, partner_type);
         if (p >= 0 &&
             ((allow_mixed_handles &&
               nir_def_instr(tex->src[p].src.ssa)->type !=
                  nir_instr_type_load_const) ||
              agx3c_handle_expr_can_move_to_preamble(tex->src[p].src.ssa, 0)))
            return true;
         if (agx3b && st == nir_tex_src_texture_offset &&
             tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE &&
             (p < 0 ||
              nir_def_instr(tex->src[p].src.ssa)->type ==
                 nir_instr_type_load_const))
            return true;
      }
   }

   return false;
}

static bool
agx3_avoid_zero_hi_pack_impl(const nir_instr *instr, bool agx3b,
                             bool allow_mixed_handles)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (!agx3c_is_zero_hi_pack64(alu))
      return false;

   const nir_function_impl *impl = nir_cf_node_get_function(&instr->block->cf_node);
   return !agx3_zero_hi_pack_has_direct_uniform_use(
      &alu->def, impl->function->shader->info.stage, agx3b,
      allow_mixed_handles);
}

/* Match a uniform 32-bit single-bit or low-mask extraction whose results are
 * exclusively compared against zero (feature-flag bitmask testing). */
static bool
match_bitmask_test_extract(const nir_alu_instr *alu, nir_def **word_out,
                           unsigned *comp_out)
{
   if (alu->def.divergent || alu->def.bit_size != 32 ||
       alu->def.num_components != 1 || list_is_empty(&alu->def.uses))
      return false;

   nir_scalar base = {0};
   if (alu->op == nir_op_iand) {
      int const_src = -1;
      for (unsigned s = 0; s < 2; ++s) {
         if (nir_src_is_const(alu->src[s].src)) {
            const_src = (int)s;
            break;
         }
      }
      if (const_src < 0 || nir_src_is_const(alu->src[1 - const_src].src))
         return false;
      const uint32_t mask = (uint32_t)nir_src_comp_as_uint(
         alu->src[const_src].src, alu->src[const_src].swizzle[0]);
      if (mask == 0 || mask == UINT32_MAX ||
          (mask > 0xffu && !util_is_power_of_two_nonzero(mask)))
         return false;
      base = nir_scalar_chase_movs(nir_scalar_resolved(
         alu->src[1 - const_src].src.ssa, alu->src[1 - const_src].swizzle[0]));
   } else if (alu->op == nir_op_ubfe || alu->op == nir_op_ubitfield_extract) {
      if (!nir_src_is_const(alu->src[1].src) ||
          !nir_src_is_const(alu->src[2].src))
         return false;
      const unsigned off = (unsigned)nir_src_comp_as_uint(
         alu->src[1].src, alu->src[1].swizzle[0]);
      const unsigned bits = (unsigned)nir_src_comp_as_uint(
         alu->src[2].src, alu->src[2].swizzle[0]);
      if (off >= 32 || bits != 1)
         return false;
      base = nir_scalar_chase_movs(
         nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
   } else if (alu->op == nir_op_ushr) {
      if (!nir_src_is_const(alu->src[1].src) ||
          nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[0]) != 31)
         return false;
      base = nir_scalar_chase_movs(
         nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
   } else {
      return false;
   }

   if (!base.def || base.def->divergent || base.def->bit_size != 32 ||
       nir_scalar_is_const(base))
      return false;

   /* Every use of the extracted bit/mask must be a scalar zero comparison. */
   nir_foreach_use_including_if(use, &alu->def) {
      if (nir_src_is_if(use))
         return false;
      nir_instr *parent = nir_src_use_instr(use);
      if (parent->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *cmp = nir_instr_as_alu(parent);
      if ((cmp->op != nir_op_ine && cmp->op != nir_op_ieq) ||
          cmp->def.divergent || cmp->def.bit_size != 1 ||
          cmp->def.num_components != 1)
         return false;
      const unsigned other = use == &cmp->src[0].src ? 1 : 0;
      if (!nir_src_is_const(cmp->src[other].src) ||
          nir_src_comp_as_uint(cmp->src[other].src, cmp->src[other].swizzle[0]) !=
             0)
         return false;
   }

   *word_out = base.def;
   *comp_out = base.comp;
   return true;
}

static bool
count_word_bitmask_tests_in_uses(const nir_def *root, unsigned root_comp,
                                 const nir_def *cur, unsigned cur_comp,
                                 unsigned depth, unsigned *count)
{
   nir_foreach_use(use, cur) {
      nir_instr *parent = nir_src_use_instr(use);
      if (parent->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(parent);
      if (alu->op == nir_op_mov && depth == 0 && alu->def.num_components == 1 &&
          alu->src[0].swizzle[0] == cur_comp) {
         if (count_word_bitmask_tests_in_uses(root, root_comp, &alu->def, 0, 1,
                                              count))
            return true;
         continue;
      }
      nir_def *w = NULL;
      unsigned wc = 0;
      if (match_bitmask_test_extract(alu, &w, &wc) &&
          w == root && wc == root_comp) {
         if (++(*count) >= 3u)
            return true;
      }
   }
   return false;
}

static bool
word_has_multi_bitmask_tests(const nir_def *word, unsigned comp)
{
   unsigned count = 0;
   return count_word_bitmask_tests_in_uses(word, comp, word, comp, 0, &count);
}

static bool
is_reclaimed_bitmask_cmp(const nir_alu_instr *cmp)
{
   if ((cmp->op != nir_op_ine && cmp->op != nir_op_ieq) ||
       cmp->def.divergent || cmp->def.bit_size != 1 ||
       cmp->def.num_components != 1)
      return false;

   for (unsigned s = 0; s < 2; ++s) {
      if (!nir_src_is_const(cmp->src[s].src) ||
          nir_src_comp_as_uint(cmp->src[s].src, cmp->src[s].swizzle[0]) != 0)
         continue;
      const nir_instr *other = nir_def_instr(cmp->src[1 - s].src.ssa);
      if (other->type != nir_instr_type_alu)
         return false;
      nir_def *word = NULL;
      unsigned comp = 0;
      if (match_bitmask_test_extract(nir_instr_as_alu(other), &word, &comp) &&
          word_has_multi_bitmask_tests(word, comp))
         return true;
   }
   return false;
}

static bool
is_reclaimed_bitmask_instr(const nir_instr *instr, const void *data)
{
   const struct preamble_weight_ctx *wctx = data;
   if (!wctx || !wctx->reclaim_bitmask_flags ||
       instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_iand:
   case nir_op_ubfe:
   case nir_op_ubitfield_extract:
   case nir_op_ushr: {
      nir_def *word = NULL;
      unsigned comp = 0;
      return match_bitmask_test_extract(alu, &word, &comp) &&
             word_has_multi_bitmask_tests(word, comp);
   }
   case nir_op_ine:
   case nir_op_ieq:
      return is_reclaimed_bitmask_cmp(alu);
   case nir_op_inot: {
      if (alu->def.divergent || alu->def.bit_size != 1 ||
          alu->def.num_components != 1)
         return false;
      const nir_instr *src_i = nir_def_instr(alu->src[0].src.ssa);
      return src_i->type == nir_instr_type_alu &&
             is_reclaimed_bitmask_cmp(nir_instr_as_alu(src_i));
   }
   default:
      return false;
   }
}

static unsigned
count_reclaimable_bitmask_flags(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   unsigned count = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         const nir_alu_instr *alu = nir_instr_as_alu(instr);
         if ((alu->op == nir_op_ine || alu->op == nir_op_ieq) &&
             is_reclaimed_bitmask_cmp(alu)) {
            if (++count >= 6u)
               return count;
         }
      }
   }
   return count;
}

static bool
agx3c_avoid_zero_hi_pack(const nir_instr *instr, const void *data)
{
   return is_reduced_bound(instr) ||
          is_reclaimed_bitmask_instr(instr, data) ||
          agx3_avoid_zero_hi_pack_impl(instr, false, true);
}

static bool
agx3d_avoid_zero_hi_pack(const nir_instr *instr, const void *data)
{
   return is_reduced_bound(instr) ||
          agx3_avoid_zero_hi_pack_impl(instr, false, false);
}

static bool
agx3b_avoid_instr(const nir_instr *instr, const void *data)
{
   return is_reduced_bound(instr) ||
          is_reclaimed_bitmask_instr(instr, data) ||
          keep_half_loop_operand_in_registers(instr, data) ||
          agx3_avoid_zero_hi_pack_impl(instr, true, false);
}

static const nir_opt_preamble_options preamble_options = {
   .drawid_uniform = true,
   .subgroup_size_uniform = true,
   /* not supported in hardware */
   .load_workgroup_size_allowed = false,
   .def_size = def_size,
   .instr_cost_cb = instr_cost,
   .rewrite_cost_cb = rewrite_cost,
   .avoid_instr_cb = avoid_instr,

   /* Custom-border emulation and DXVK's per-sample descriptor reads repeat
    * one uniform expression at every guarded sample site; give them one slot
    * so the storage is left for the remaining descriptor work.
    */
   .share_equal_values = true,

   /* Vectorized constant buffer loads have components that nothing reads, or
    * only what moves to the preamble with them. Large material shaders fill
    * the storage, so each such component keeps another load in the main shader.
    */
   .trim_unused_components = true,

   /* hardware size is 512, but it's polite to leave some wiggle room to push
    * hot constants so we don't end up rematerializing all over the place.
    * 480 seems to be a sweetspot, based on a few minutes of shader-db.
    */
   .preamble_storage_size[nir_preamble_class_general] = 480,

   /* We have at least 32 texture state registers. TODO: check for more? */
   .preamble_storage_size[nir_preamble_class_image] = 32,

   /* We have at least 16 sampler state registers. TODO: check for more? */
   .preamble_storage_size[nir_preamble_class_sampler] = 16,
};

struct preamble_image {
   int16_t heap;
   uint8_t bit_size;
};

/*
 * Bindless image handles can't be stored to uniforms, so we move them back to
 * the main shader. Effectively un-optimizing the preamble.
 */
static bool
lower_store_preamble(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct preamble_image *images = data;
   if (intr->intrinsic != nir_intrinsic_store_preamble ||
       nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
      return false;

   nir_intrinsic_instr *handle = nir_src_as_intrinsic(intr->src[0]);
   if (!handle || handle->intrinsic != nir_intrinsic_bindless_image_agx)
      return false;

   images[nir_intrinsic_base(intr)] = (struct preamble_image) {
      .heap = nir_intrinsic_desc_set(handle),
      .bit_size = handle->src[0].ssa->bit_size,
   };
   nir_src_rewrite(&intr->src[0], handle->src[0].ssa);
   return true;
}

static bool
lower_preamble(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic == nir_intrinsic_bindless_sampler_agx) {
      /* Rematerialize bindless_sampler_agx before store_preamble with only the
       * byte offset (first source), not the sampler index.
       */
      nir_foreach_use_safe(use, &intr->def) {
         nir_instr *parent = nir_src_use_instr(use);
         if (parent->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *pintr = nir_instr_as_intrinsic(parent);
         if (pintr->intrinsic != nir_intrinsic_store_preamble ||
             nir_intrinsic_preamble_class(pintr) != nir_preamble_class_sampler)
            continue;

         b->cursor = nir_before_src(use);
         nir_def *repl =
            nir_bindless_sampler_agx(b, intr->src[0].ssa, nir_undef(b, 1, 16),
                                     .desc_set = nir_intrinsic_desc_set(intr));
         nir_src_rewrite(use, repl);
      }

      /* Replace other uses with just the sampler index. */
      nir_def_replace(&intr->def, intr->src[1].ssa);
      return true;
   }

   if (intr->intrinsic != nir_intrinsic_load_preamble)
      return false;

   struct preamble_image *images = data;
   b->cursor = nir_after_instr(&intr->instr);

   unsigned base = nir_intrinsic_base(intr);
   nir_def *new_ = NULL;
   bool ts = nir_intrinsic_preamble_class(intr) == nir_preamble_class_image;
   bool ss = nir_intrinsic_preamble_class(intr) == nir_preamble_class_sampler;
   if (nir_intrinsic_preamble_class(intr) == nir_preamble_class_general &&
       images[base].heap >= 0) {
      /* Reload the exported descriptor payload, then recreate the opaque
       * token for its users. The token's own width is not the payload width.
       */
      intr->def.bit_size = images[base].bit_size;
      new_ = nir_bindless_image_agx(b, &intr->def,
                                   .desc_set = images[base].heap);
   }

   nir_foreach_use_safe(use, &intr->def) {
      nir_instr *parent = nir_src_use_instr(use);

      if (parent->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *pintr = nir_instr_as_intrinsic(parent);

         if (ts) {
            nir_rewrite_image_intrinsic(pintr, nir_imm_intN_t(b, base / 2, 16),
                                        nir_image_intrinsic_type_default);
         } else if (new_ != NULL &&
                    pintr->intrinsic != nir_intrinsic_bindless_image_agx) {
            nir_src_rewrite(use, new_);
         }
      } else if (parent->type == nir_instr_type_tex) {
         nir_tex_instr *tex = nir_instr_as_tex(parent);
         nir_tex_src *src = (nir_tex_src *)use;

         if (src->src_type == nir_tex_src_sampler_handle && ss) {
            nir_steal_tex_src(tex, nir_tex_src_sampler_handle);
            tex->sampler_index = base;
         } else if (src->src_type == nir_tex_src_texture_handle && ts) {
            nir_steal_tex_src(tex, nir_tex_src_texture_handle);
            tex->texture_index = base / 2;
         } else if (src->src_type == nir_tex_src_texture_handle) {
            assert(new_ != NULL);
            nir_src_rewrite(use, new_);
         }
      }
   }

   return true;
}

/*
 * The flag a preamble store exports: the 1-bit value itself, or, once
 * widen_half_exports() has run, the bool of its word bcsel(flag, 1, 0), which
 * sets *word.
 */
static nir_scalar
flag_store_value(nir_intrinsic_instr *store, bool *word)
{
   nir_def *value = store->src[0].ssa;
   *word = false;
   if (value->num_components != 1)
      return (nir_scalar){NULL, 0};
   if (value->bit_size == 1)
      return nir_get_scalar(value, 0);

   nir_alu_instr *sel = nir_def_as_alu_or_null(value);
   if (value->bit_size == 32 && sel && sel->op == nir_op_bcsel &&
       nir_src_bit_size(sel->src[0].src) == 1 &&
       /* ALU sources are swizzled: a constant source can be a vector of
        * which the select reads one component. */
       nir_src_is_const(sel->src[1].src) &&
       nir_src_comp_as_uint(sel->src[1].src, sel->src[1].swizzle[0]) == 1 &&
       nir_src_is_const(sel->src[2].src) &&
       nir_src_comp_as_uint(sel->src[2].src, sel->src[2].swizzle[0]) == 0) {
      *word = true;
      return nir_get_scalar(sel->src[0].src.ssa, sel->src[0].swizzle[0]);
   }
   return (nir_scalar){NULL, 0};
}

/*
 * A preamble boolean that the main program only selects on is exported as the
 * half 1.0 or 0.0 and compared against zero where it is used. This is Apple's
 * G17P shape for a select on a constant-program flag: the constant program
 * converts the flag once, and every select reads the uniform directly as its
 * comparand (agx3_alu_fcmp_select, f42 = 3), instead of copying the 0/1 half
 * into a register for each integer select.
 *
 * With @branches, a flag the main program also branches on is exported the
 * same way when its store is already a word with zeroes on top
 * (widen_half_exports(), G17P): the word is nonzero exactly when the flag is
 * set, and a branch compares that aligned word against zero in place, as
 * Apple's loop guard does (agx_lower_uniform_sources.c, uniform_imm_compare),
 * instead of copying the half into a register for each branch. Called again
 * after nir_opt_peephole_select, which turns most early flag branches into
 * selects, so each use takes the form it ends up with.
 */
bool
agx_nir_export_select_flags_as_halves(nir_shader *nir, bool branches)
{
   nir_function_impl *main = nir_shader_get_entrypoint(nir);
   if (!main->preamble)
      return false;
   nir_function_impl *pre = nir_shader_get_preamble(nir);

   BITSET_DECLARE(flag, 512);
   BITSET_DECLARE(other, 512);
   BITSET_DECLARE(branch, 512);
   BITSET_DECLARE(word, 512);
   BITSET_ZERO(flag);
   BITSET_ZERO(other);
   BITSET_ZERO(branch);
   BITSET_ZERO(word);

   nir_foreach_block(block, main) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_preamble ||
             nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
            continue;
         const unsigned base = nir_intrinsic_base(intr);
         const unsigned halves =
            MAX2(intr->def.bit_size, 16) * intr->def.num_components / 16;
         if (base + halves > 512)
            return false;

         bool selects_only = intr->def.bit_size == 1 &&
                             intr->def.num_components == 1;
         nir_foreach_use_including_if(use, &intr->def) {
            if (!selects_only)
               break;
            if (nir_src_is_if(use)) {
               selects_only = branches;
               BITSET_SET(branch, base);
               continue;
            }
            nir_instr *parent = nir_src_use_instr(use);
            selects_only =
               parent->type == nir_instr_type_alu &&
               nir_instr_as_alu(parent)->op == nir_op_bcsel &&
               use == &nir_instr_as_alu(parent)->src[0].src;
         }
         if (selects_only)
            BITSET_SET(flag, base);
         else
            BITSET_SET_RANGE(other, base, base + halves - 1);
      }
   }

   nir_foreach_block(block, pre) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_preamble ||
             nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
            continue;
         const unsigned base = nir_intrinsic_base(intr);
         bool is_word;
         if (base >= 512)
            continue;
         if (!flag_store_value(intr, &is_word).def)
            BITSET_SET(other, base);
         else if (is_word)
            BITSET_SET(word, base);
      }
   }

   BITSET_ANDNOT(flag, flag, other);
   /* A branch reads the whole word: only a word with zeroes on top. */
   BITSET_ANDNOT(branch, branch, word);
   BITSET_ANDNOT(flag, flag, branch);
   if (BITSET_IS_EMPTY(flag))
      return false;

   nir_foreach_block(block, pre) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_preamble ||
             nir_intrinsic_preamble_class(intr) != nir_preamble_class_general ||
             nir_intrinsic_base(intr) >= 512 ||
             !BITSET_TEST(flag, nir_intrinsic_base(intr)))
            continue;
         bool is_word;
         nir_scalar value = flag_store_value(intr, &is_word);
         nir_builder b = nir_builder_at(nir_before_instr(instr));
         nir_def *half = nir_bcsel(&b, nir_mov_scalar(&b, value),
                                   nir_imm_float16(&b, 1.0),
                                   nir_imm_float16(&b, 0.0));
         nir_src_rewrite(&intr->src[0], is_word ? nir_u2u32(&b, half) : half);
      }
   }

   nir_foreach_block(block, main) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_preamble ||
             nir_intrinsic_preamble_class(intr) != nir_preamble_class_general ||
             !BITSET_TEST(flag, nir_intrinsic_base(intr)) ||
             intr->def.bit_size != 1 /* or the word added below */)
            continue;
         nir_builder b = nir_builder_at(nir_after_instr(instr));
         nir_def *word_value = NULL;
         nir_foreach_use_including_if_safe(use, &intr->def) {
            if (!nir_src_is_if(use))
               continue;
            if (!word_value) {
               word_value = nir_load_preamble(&b, 1, 32,
                                              .base = nir_intrinsic_base(intr));
            }
            b.cursor = nir_before_src(use);
            nir_src_rewrite(use, nir_ine_imm(&b, word_value, 0));
         }
         b.cursor = nir_after_instr(instr);
         intr->def.bit_size = 16;
         nir_def *set = nir_fneu_imm(&b, &intr->def, 0.0);
         nir_def_rewrite_uses_after(&intr->def, set);
      }
   }

   nir_progress(true, pre, nir_metadata_control_flow);
   nir_progress(true, main, nir_metadata_control_flow);
   return true;
}

static bool
is_finite_nonzero_f16_bits(uint16_t bits)
{
   const uint16_t exp = bits & 0x7c00u;
   return exp != 0 && exp != 0x7c00u;
}

/* Match a 32-bit zero-extended FP16 boolean flag stored by opt_preamble_flag:
 * either `u2u32(bcsel(c, nz_f16, +0.0h))` or a constant-folded
 * `bcsel(c, 0x0000xxxx, 0x00000000)` where `xxxx` is finite non-zero FP16.
 * Because +0.0h encodes as 0x00000000 and the non-zero arm encodes as a
 * non-zero 32-bit word, `fneu(u16, 0.0h)` and `ine(u32, 0)` are identical. */
static bool
store_is_word_f16_flag(const nir_intrinsic_instr *store)
{
   if (store->src[0].ssa->num_components != 1 ||
       store->src[0].ssa->bit_size != 32)
      return false;

   nir_scalar s = nir_scalar_chase_movs(nir_scalar_resolved(store->src[0].ssa, 0));
   if (!nir_scalar_is_alu(s))
      return false;

   if (nir_scalar_alu_op(s) == nir_op_u2u32) {
      nir_scalar inner = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      if (!nir_scalar_is_alu(inner) || nir_scalar_alu_op(inner) != nir_op_bcsel ||
          inner.def->bit_size != 16)
         return false;
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 1));
      nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 2));
      if (!nir_scalar_is_const(a) || !nir_scalar_is_const(b))
         return false;
      uint16_t va = (uint16_t)nir_scalar_as_uint(a);
      uint16_t vb = (uint16_t)nir_scalar_as_uint(b);
      return (va == 0 && is_finite_nonzero_f16_bits(vb)) ||
             (vb == 0 && is_finite_nonzero_f16_bits(va));
   }

   if (nir_scalar_alu_op(s) == nir_op_bcsel) {
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 2));
      if (!nir_scalar_is_const(a) || !nir_scalar_is_const(b))
         return false;
      uint32_t va = (uint32_t)nir_scalar_as_uint(a);
      uint32_t vb = (uint32_t)nir_scalar_as_uint(b);
      return (va == 0 && (vb >> 16) == 0 && is_finite_nonzero_f16_bits(vb)) ||
             (vb == 0 && (va >> 16) == 0 && is_finite_nonzero_f16_bits(va));
   }

   return false;
}

static bool
rewrite_preamble_flag_ifs_in_list(nir_builder *b, struct exec_list *cf_list,
                                  const BITSET_WORD *valid_word)
{
   bool progress = false;

   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         bool invert = false;
         nir_scalar cond = nir_scalar_chase_movs(
            nir_scalar_resolved(nif->condition.ssa, 0));
         while (nir_scalar_is_alu(cond) &&
                nir_scalar_alu_op(cond) == nir_op_inot &&
                cond.def->bit_size == 1 && cond.def->num_components == 1) {
            invert = !invert;
            cond = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
         }

         if (nir_scalar_is_alu(cond) &&
             (nir_scalar_alu_op(cond) == nir_op_fneu ||
              nir_scalar_alu_op(cond) == nir_op_feq)) {
            if (nir_scalar_alu_op(cond) == nir_op_feq)
               invert = !invert;
            for (unsigned i = 0; i < 2; ++i) {
               nir_scalar lhs =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, i));
               nir_scalar rhs =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1 - i));
               if (!nir_scalar_is_const(rhs) || rhs.def->bit_size != 16 ||
                   nir_scalar_as_float(rhs) != 0.0)
                  continue;
               if (lhs.def->bit_size != 16 || lhs.def->num_components != 1 ||
                   lhs.comp != 0)
                  continue;
               nir_instr *li = nir_def_instr(lhs.def);
               if (li->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(li);
               if (intr->intrinsic != nir_intrinsic_load_preamble ||
                   nir_intrinsic_preamble_class(intr) !=
                      nir_preamble_class_general)
                  continue;
               unsigned base = nir_intrinsic_base(intr);
               if (base >= 512 || !BITSET_TEST(valid_word, base))
                  continue;

               b->cursor = nir_before_cf_node(&nif->cf_node);
               nir_def *word = nir_load_preamble(b, 1, 32, .base = base);
               nir_def *new_cond =
                  invert ? nir_ieq_imm(b, word, 0) : nir_ine_imm(b, word, 0);
               nir_src_rewrite(&nif->condition, new_cond);
               progress = true;
               break;
            }
         }

         progress |= rewrite_preamble_flag_ifs_in_list(b, &nif->then_list,
                                                       valid_word);
         progress |= rewrite_preamble_flag_ifs_in_list(b, &nif->else_list,
                                                       valid_word);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |=
            rewrite_preamble_flag_ifs_in_list(b, &loop->body, valid_word);
         progress |= rewrite_preamble_flag_ifs_in_list(b, &loop->continue_list,
                                                       valid_word);
      }
   }

   return progress;
}

/* Late passes (such as guard_uniform_blend and sink_varyings) can turn
 * `bcsel(fneu(load_preamble_16(base), 0.0h), ...)` into an `if` after
 * opt_preamble_flag has already run. Lower those branch conditions back to
 * native 32-bit `ine(load_preamble_32(base), 0)` when `@preamble` uniquely
 * writes a zero-extended FP16 flag word at `base`. */
bool
agx_nir_opt_preamble_flag_ifs(nir_shader *shader)
{
   nir_function_impl *main = nir_shader_get_entrypoint(shader);
   if (!main || !main->preamble || !main->preamble->impl) {
      if (main)
         nir_no_progress(main);
      return false;
   }
   nir_function_impl *pre = main->preamble->impl;

   BITSET_DECLARE(valid_word, 512) = {0};
   BITSET_DECLARE(seen_half, 512) = {0};
   BITSET_DECLARE(dirty_half, 512) = {0};

   nir_foreach_block(block, pre) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_preamble ||
             nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
            continue;

         const unsigned base = nir_intrinsic_base(intr);
         const unsigned halves =
            MAX2(intr->src[0].ssa->bit_size, 16) *
            intr->src[0].ssa->num_components / 16;
         const bool unconditional = block->cf_node.parent == &pre->cf_node;
         const bool ok = unconditional && !(base & 1u) && base + 2 <= 512 &&
                         store_is_word_f16_flag(intr);

         for (unsigned h = base; h < MIN2(base + halves, 512u); ++h) {
            if (BITSET_TEST(seen_half, h))
               BITSET_SET(dirty_half, h);
            BITSET_SET(seen_half, h);
            if (!ok)
               BITSET_SET(dirty_half, h);
         }
         if (ok)
            BITSET_SET(valid_word, base);
      }
   }

   for (unsigned base = 0; base + 1 < 512; ++base) {
      if (BITSET_TEST(valid_word, base) &&
          (BITSET_TEST(dirty_half, base) || BITSET_TEST(dirty_half, base + 1)))
         BITSET_CLEAR(valid_word, base);
   }

   nir_no_progress(pre);
   if (BITSET_IS_EMPTY(valid_word)) {
      nir_no_progress(main);
      return false;
   }

   nir_builder b = nir_builder_create(main);
   bool progress = rewrite_preamble_flag_ifs_in_list(&b, &main->body, valid_word);
   nir_progress(progress, main, nir_metadata_control_flow);
   return progress;
}

/*
 * A constant read of a buffer under non-uniform control flow would serve the
 * constant program as well as any other, but hoisting it makes the read happen
 * for fragments that never take the branch. Without soft faults that needs
 * care: a binding may be smaller than the block, as long as the branch that
 * reads past it never runs, and reading past the end of the allocation faults.
 *
 * The descriptor says how much is bound, so read the zero page instead when the
 * load starts past it. That costs nothing on a path that really runs,
 * and it is added only to the loads that do move: a load left in the main
 * program stays under its branch, as it was.
 */
static nir_intrinsic_instr *
speculative_descriptor(const nir_intrinsic_instr *load, unsigned *start_out)
{
   if ((load->intrinsic != nir_intrinsic_load_agx &&
        load->intrinsic != nir_intrinsic_load_constant_agx) ||
       !(nir_intrinsic_access(load) & ACCESS_CAN_REORDER) ||
       (nir_intrinsic_access(load) &
        (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC)) ||
       !nir_src_is_const(load->src[1]) || load->def.bit_size != 32 ||
       nir_intrinsic_format(load) != PIPE_FORMAT_R32_UINT)
      return NULL;

   const unsigned field = nir_intrinsic_base(load);
   if (field & (AGX_NIR_MEMORY_PACKED_COUNT_MASK | AGX_NIR_MEMORY_UNPACK_W8_WORD))
      return NULL;

   const bool byte_idx = (field & AGX_NIR_MEMORY_INDEX_BYTES) != 0;
   const unsigned shift =
      field & ~(AGX_NIR_MEMORY_INDEX_BYTES | AGX_NIR_MEMORY_PACKED_COUNT_MASK |
                AGX_NIR_MEMORY_UNPACK_W8_WORD | AGX_NIR_MEMORY_BYTE_OFFSET_MASK);
   if (byte_idx ? shift != 0u : shift > 3u)
      return NULL;

   nir_alu_instr *pack = nir_def_as_alu_or_null(load->src[0].ssa);
   if (!pack || pack->op != nir_op_pack_64_2x32_split ||
       pack->src[0].src.ssa != pack->src[1].src.ssa ||
       pack->src[0].swizzle[0] != 0 || pack->src[1].swizzle[0] != 1)
      return NULL;

   nir_intrinsic_instr *desc = nir_def_as_intrinsic_or_null(pack->src[0].src.ssa);
   if (!desc || desc->intrinsic != nir_intrinsic_load_constant_agx ||
       desc->def.num_components != 4 ||
       !(nir_intrinsic_access(desc) & ACCESS_BUFFER_DESCRIPTOR_AGX))
      return NULL;

   int64_t index;
   if (nir_intrinsic_sign_extend(load)) {
      index = nir_src_as_int(load->src[1]);
      if (index < -(1 << 20) || index > (1 << 20))
         return NULL;
   } else {
      const uint64_t uindex = nir_src_as_uint(load->src[1]);
      if (uindex > (1u << 20))
         return NULL;
      index = (int64_t)uindex;
   }

   const int64_t byte_off =
      (int16_t)(field >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
   const unsigned scale = byte_idx ? 0u : (2u + shift);
   const int64_t start_B = (index * (INT64_C(1) << scale)) + byte_off;
   const uint64_t size_B = (uint64_t)load->def.num_components * 4u;
   if (start_B < 0 || (uint64_t)start_B + size_B > AGX_ZERO_PAGE_SIZE)
      return NULL;

   *start_out = (unsigned)start_B;
   return desc;
}

static bool
def_references_desc_bound(const nir_def *def, const nir_intrinsic_instr *desc,
                          unsigned depth)
{
   if (depth > 3)
      return false;

   const nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   const unsigned nsrcs = nir_op_infos[alu->op].num_inputs;
   for (unsigned i = 0; i < nsrcs; ++i) {
      const nir_def *src = alu->src[i].src.ssa;
      if (src == &desc->def && alu->src[i].swizzle[0] == 2)
         return true;
      if (def_references_desc_bound(src, desc, depth + 1))
         return true;
   }
   return false;
}

static bool
def_feeds_bounds_check(const nir_def *def, const nir_intrinsic_instr *desc,
                       unsigned depth)
{
   if (depth > 4)
      return false;

   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         continue;
      nir_instr *instr = nir_src_use_instr(use);
      if (instr->type == nir_instr_type_phi) {
         if (def_feeds_bounds_check(&nir_instr_as_phi(instr)->def, desc,
                                    depth + 1))
            return true;
         continue;
      }
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_bounds_agx || alu->op == nir_op_bounds_lt_agx)
         return true;
      if (alu->op == nir_op_bcsel &&
          def_references_desc_bound(alu->src[0].src.ssa, desc, 0))
         return true;
      if (alu->op == nir_op_mov || alu->op == nir_op_vec2 ||
          alu->op == nir_op_vec3 || alu->op == nir_op_vec4 ||
          alu->op == nir_op_ushr || alu->op == nir_op_iand ||
          alu->op == nir_op_u2u8 || alu->op == nir_op_u2u16 ||
          alu->op == nir_op_i2i8 || alu->op == nir_op_i2i16 ||
          alu->op == nir_op_unpack_32_2x16_split_x ||
          alu->op == nir_op_unpack_32_2x16_split_y) {
         if (def_feeds_bounds_check(&alu->def, desc, depth + 1))
            return true;
      }
   }
   return false;
}

struct spec_promote_ctx {
   const nir_opt_preamble_options *options;
   BITSET_WORD *can_move;
   unsigned alloc;
   unsigned nonuniform_cf_nesting;
   bool soft_fault;
   struct set *promoted;
   bool progress;
};

static bool
spec_src_can_move_cb(nir_src *src, void *state)
{
   const struct spec_promote_ctx *ctx = state;
   return src->ssa->index < ctx->alloc &&
          BITSET_TEST(ctx->can_move, src->ssa->index);
}

static bool
spec_can_move_srcs(nir_instr *instr, struct spec_promote_ctx *ctx)
{
   return nir_foreach_src(instr, spec_src_can_move_cb, ctx);
}

static bool
spec_can_move_intrinsic(nir_intrinsic_instr *instr,
                        struct spec_promote_ctx *ctx)
{
   switch (instr->intrinsic) {
   case nir_intrinsic_load_work_dim:
   case nir_intrinsic_load_num_workgroups:
   case nir_intrinsic_load_ray_launch_size:
   case nir_intrinsic_load_is_indexed_draw:
   case nir_intrinsic_load_viewport_scale:
   case nir_intrinsic_load_user_clip_plane:
   case nir_intrinsic_load_viewport_x_scale:
   case nir_intrinsic_load_viewport_y_scale:
   case nir_intrinsic_load_viewport_z_scale:
   case nir_intrinsic_load_viewport_offset:
   case nir_intrinsic_load_viewport_x_offset:
   case nir_intrinsic_load_viewport_y_offset:
   case nir_intrinsic_load_viewport_z_offset:
   case nir_intrinsic_load_blend_const_color_a_float:
   case nir_intrinsic_load_blend_const_color_b_float:
   case nir_intrinsic_load_blend_const_color_g_float:
   case nir_intrinsic_load_blend_const_color_r_float:
   case nir_intrinsic_load_blend_const_color_rgba:
   case nir_intrinsic_load_blend_const_color_aaaa8888_unorm:
   case nir_intrinsic_load_blend_const_color_rgba8888_unorm:
   case nir_intrinsic_load_line_width:
   case nir_intrinsic_load_aa_line_width:
   case nir_intrinsic_load_vbo_base_agx:
      return true;

   case nir_intrinsic_load_base_instance:
   case nir_intrinsic_load_base_vertex:
   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_draw_id:
      return ctx->options->drawid_uniform;

   case nir_intrinsic_load_subgroup_size:
   case nir_intrinsic_load_num_subgroups:
      return ctx->options->subgroup_size_uniform;

   case nir_intrinsic_load_workgroup_size:
      return ctx->options->load_workgroup_size_allowed;

   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ubo_vec4:
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_get_ubo_size:
   case nir_intrinsic_get_ssbo_size:
   case nir_intrinsic_ballot_bitfield_extract:
   case nir_intrinsic_ballot_find_lsb:
   case nir_intrinsic_ballot_find_msb:
   case nir_intrinsic_ballot_bit_count_reduce:
   case nir_intrinsic_load_deref:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_uniform:
   case nir_intrinsic_load_preamble:
   case nir_intrinsic_load_constant:
   case nir_intrinsic_load_sample_pos_from_id:
   case nir_intrinsic_load_kernel_input:
   case nir_intrinsic_image_levels:
   case nir_intrinsic_image_deref_levels:
   case nir_intrinsic_bindless_image_levels:
   case nir_intrinsic_image_heap_levels:
   case nir_intrinsic_image_samples:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_bindless_image_samples:
   case nir_intrinsic_image_heap_samples:
   case nir_intrinsic_image_size:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_bindless_image_size:
   case nir_intrinsic_image_heap_size:
   case nir_intrinsic_vulkan_resource_index:
   case nir_intrinsic_vulkan_resource_reindex:
   case nir_intrinsic_load_vulkan_descriptor:
   case nir_intrinsic_load_ssbo_address:
   case nir_intrinsic_load_constant_agx:
   case nir_intrinsic_bindless_image_agx:
   case nir_intrinsic_bindless_sampler_agx:
      return spec_can_move_srcs(&instr->instr, ctx);

   case nir_intrinsic_image_load:
   case nir_intrinsic_image_samples_identical:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_image_heap_load:
      if (ctx->options->no_textures)
         return false;
      FALLTHROUGH;
   case nir_intrinsic_load_global_bounded:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_global_offset:
   case nir_intrinsic_load_agx:
      return (nir_intrinsic_access(instr) & ACCESS_CAN_REORDER) &&
             spec_can_move_srcs(&instr->instr, ctx);

   default:
      return false;
   }
}

static bool
spec_can_move_instr(nir_instr *instr, struct spec_promote_ctx *ctx)
{
   if (ctx->nonuniform_cf_nesting > 0 && instr->type != nir_instr_type_phi &&
       !nir_instr_can_speculate(instr))
      return false;

   switch (instr->type) {
   case nir_instr_type_tex: {
      if (ctx->options->no_textures)
         return false;
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      if (nir_tex_instr_has_implicit_derivative(tex) &&
          tex->op != nir_texop_tex)
         return false;
      return spec_can_move_srcs(instr, ctx);
   }
   case nir_instr_type_alu:
      return spec_can_move_srcs(instr, ctx);
   case nir_instr_type_intrinsic:
      return spec_can_move_intrinsic(nir_instr_as_intrinsic(instr), ctx);
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_deref: {
      nir_deref_instr *deref = nir_instr_as_deref(instr);
      if (deref->deref_type == nir_deref_type_var)
         return deref->modes == nir_var_uniform ||
                deref->modes == nir_var_mem_ubo;
      return spec_can_move_srcs(instr, ctx);
   }
   case nir_instr_type_phi: {
      nir_cf_node *prev_node = nir_cf_node_prev(&instr->block->cf_node);
      if (!prev_node || prev_node->type != nir_cf_node_if)
         return false;
      nir_if *nif = nir_cf_node_as_if(prev_node);
      if (!spec_src_can_move_cb(&nif->condition, ctx))
         return false;
      return spec_can_move_srcs(instr, ctx);
   }
   default:
      return false;
   }
}

static bool
spec_instr_may_abort_loop_header(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_jump:
   case nir_instr_type_call:
   case nir_instr_type_cmat_call:
      return true;
   case nir_instr_type_intrinsic:
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
      case nir_intrinsic_terminate:
      case nir_intrinsic_terminate_if:
      case nir_intrinsic_demote:
      case nir_intrinsic_demote_if:
         return true;
      default:
         return false;
      }
   default:
      return false;
   }
}

static void
spec_promote_instr(nir_instr *instr, struct spec_promote_ctx *ctx)
{
   nir_def *def = nir_instr_def(instr);
   if (!def || def->index >= ctx->alloc)
      return;

   if (ctx->nonuniform_cf_nesting > 0 &&
       instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
      unsigned start;
      nir_intrinsic_instr *desc = speculative_descriptor(load, &start);
      if (desc &&
          (ctx->soft_fault || !def_feeds_bounds_check(&load->def, desc, 0)) &&
          !(nir_intrinsic_access(load) & ACCESS_CAN_SPECULATE) &&
          spec_can_move_srcs(instr, ctx)) {
         nir_intrinsic_set_access(
            load, nir_intrinsic_access(load) | ACCESS_CAN_SPECULATE);
         _mesa_set_add(ctx->promoted, load);
         BITSET_SET(ctx->can_move, def->index);
         ctx->progress = true;
         return;
      }
   }

   if (spec_can_move_instr(instr, ctx))
      BITSET_SET(ctx->can_move, def->index);
}

static void
spec_promote_cf_list(struct exec_list *list, struct spec_promote_ctx *ctx);

static void
spec_promote_loop(nir_loop *loop, struct spec_promote_ctx *ctx)
{
   nir_block *first = nir_loop_first_block(loop);
   bool bumped = false;

   nir_foreach_instr(instr, first) {
      if (!bumped && spec_instr_may_abort_loop_header(instr)) {
         ctx->nonuniform_cf_nesting++;
         bumped = true;
      }
      spec_promote_instr(instr, ctx);
   }

   for (nir_cf_node *node = nir_cf_node_next(&first->cf_node); node != NULL;
        node = nir_cf_node_next(node)) {
      if (!bumped && node->type == nir_cf_node_loop) {
         spec_promote_loop(nir_cf_node_as_loop(node), ctx);
         ctx->nonuniform_cf_nesting++;
         bumped = true;
         continue;
      }
      if (!bumped) {
         ctx->nonuniform_cf_nesting++;
         bumped = true;
      }
      if (node->type == nir_cf_node_block) {
         nir_foreach_instr(instr, nir_cf_node_as_block(node))
            spec_promote_instr(instr, ctx);
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         const bool uniform = spec_src_can_move_cb(&nif->condition, ctx);
         if (!uniform)
            ctx->nonuniform_cf_nesting++;
         spec_promote_cf_list(&nif->then_list, ctx);
         spec_promote_cf_list(&nif->else_list, ctx);
         if (!uniform)
            ctx->nonuniform_cf_nesting--;
      } else if (node->type == nir_cf_node_loop) {
         spec_promote_loop(nir_cf_node_as_loop(node), ctx);
      }
   }

   if (!exec_list_is_empty(&loop->continue_list)) {
      if (!bumped) {
         ctx->nonuniform_cf_nesting++;
         bumped = true;
      }
      spec_promote_cf_list(&loop->continue_list, ctx);
   }

   if (bumped)
      ctx->nonuniform_cf_nesting--;
}

static void
spec_promote_cf_list(struct exec_list *list, struct spec_promote_ctx *ctx)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         nir_foreach_instr(instr, nir_cf_node_as_block(node))
            spec_promote_instr(instr, ctx);
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         const bool uniform = spec_src_can_move_cb(&nif->condition, ctx);
         if (!uniform)
            ctx->nonuniform_cf_nesting++;
         spec_promote_cf_list(&nif->then_list, ctx);
         spec_promote_cf_list(&nif->else_list, ctx);
         if (!uniform)
            ctx->nonuniform_cf_nesting--;
         break;
      }
      case nir_cf_node_loop:
         spec_promote_loop(nir_cf_node_as_loop(node), ctx);
         break;
      default:
         break;
      }
   }
}

/* Mark bounds-guardable speculative buffer-descriptor loads inside non-uniform
 * control flow (matching nir_opt_preamble's nonuniform_cf_nesting) as
 * ACCESS_CAN_SPECULATE so trial preamble allocation, post-preamble pressure
 * feedback, and value sharing see them alongside non-speculative candidates
 * even when the uniform budget is saturated.
 *
 * Loads enclosed solely by movable uniform ifs (or an unconditional loop
 * header under uniform CF) already move into the preamble via uniform-if
 * reconstruction with zero speculation; leaving them unpromoted avoids
 * collapsing reconstructed uniform ifs and adding spurious AGX_ZERO_PAGE_ADDRESS
 * guards.
 */
static bool
promote_all_speculative_loads(nir_shader *nir,
                              const nir_opt_preamble_options *options,
                              bool soft_fault, struct set *promoted)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl || impl->ssa_alloc == 0)
      return false;

   BITSET_WORD *can_move = BITSET_CALLOC(impl->ssa_alloc);
   if (!can_move)
      return false;

   struct spec_promote_ctx ctx = {
      .options = options,
      .can_move = can_move,
      .alloc = impl->ssa_alloc,
      .nonuniform_cf_nesting = 0,
      .soft_fault = soft_fault,
      .promoted = promoted,
      .progress = false,
   };

   spec_promote_cf_list(&impl->body, &ctx);
   free(can_move);
   return ctx.progress;
}

struct feeds_preamble_ctx {
   BITSET_WORD *feeds;
   unsigned alloc;
};

static bool
mark_src_feeds_preamble_cb(nir_src *src, void *state)
{
   struct feeds_preamble_ctx *ctx = state;
   if (src->ssa->index < ctx->alloc)
      BITSET_SET(ctx->feeds, src->ssa->index);
   return true;
}

static bool
mark_feeds_preamble_cf_list(struct exec_list *list,
                            const BITSET_WORD *stayed_in_main,
                            struct feeds_preamble_ctx *ctx)
{
   bool any_reconstructed = false;

   foreach_list_typed_reverse(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr_reverse(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (!def || def->index >= ctx->alloc)
               continue;
            if (!BITSET_TEST(stayed_in_main, def->index))
               BITSET_SET(ctx->feeds, def->index);
            if (!BITSET_TEST(ctx->feeds, def->index))
               continue;

            nir_foreach_src(instr, mark_src_feeds_preamble_cb, ctx);
            if (instr->type == nir_instr_type_phi) {
               nir_cf_node *prev = nir_cf_node_prev(&block->cf_node);
               if (prev && prev->type == nir_cf_node_if) {
                  nir_if *nif = nir_cf_node_as_if(prev);
                  if (nif->condition.ssa->index < ctx->alloc)
                     BITSET_SET(ctx->feeds, nif->condition.ssa->index);
               }
            } else if (!nir_instr_can_speculate(instr)) {
               any_reconstructed = true;
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         bool child_reconstructed = false;
         child_reconstructed |=
            mark_feeds_preamble_cf_list(&nif->else_list, stayed_in_main, ctx);
         child_reconstructed |=
            mark_feeds_preamble_cf_list(&nif->then_list, stayed_in_main, ctx);
         if (child_reconstructed && nif->condition.ssa->index < ctx->alloc)
            BITSET_SET(ctx->feeds, nif->condition.ssa->index);
         any_reconstructed |= child_reconstructed;
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         any_reconstructed |=
            mark_feeds_preamble_cf_list(&loop->continue_list, stayed_in_main,
                                        ctx);
         any_reconstructed |=
            mark_feeds_preamble_cf_list(&loop->body, stayed_in_main, ctx);
         break;
      }
      default:
         break;
      }
   }

   return any_reconstructed;
}

/* Strip ACCESS_CAN_SPECULATE from any promoted speculative load that stayed in
 * main during the trial pass unless BOTH (a) it feeds a hoisted preamble
 * expression and (b) its descriptor base pointer was already exported during
 * the trial pass. Restoring ACCESS_CAN_SPECULATE when the base pointer stayed
 * in main exposes the base pointer as a staying main() consumer so the pointer
 * is exported cleanly rather than rebuilt from the descriptor, while preserving
 * speculation on dual-use staying loads whose base pointer is already exported
 * and whose uniform consumers were hoisted into the preamble.
 */
static bool
prune_stayed_speculative_loads(nir_shader *nir, struct set *promoted,
                               const BITSET_WORD *stayed_in_main,
                               unsigned stayed_alloc)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   const unsigned alloc = impl ? MIN2(impl->ssa_alloc, stayed_alloc) : 0u;
   BITSET_WORD *feeds_preamble = alloc > 0 ? BITSET_CALLOC(alloc) : NULL;
   if (feeds_preamble) {
      struct feeds_preamble_ctx fctx = {
         .feeds = feeds_preamble,
         .alloc = alloc,
      };
      mark_feeds_preamble_cf_list(&impl->body, stayed_in_main, &fctx);
   }

   set_foreach(promoted, entry) {
      nir_intrinsic_instr *load = (nir_intrinsic_instr *)entry->key;
      const unsigned idx = load->def.index;
      if (idx >= stayed_alloc || !BITSET_TEST(stayed_in_main, idx))
         continue;

      const unsigned addr_idx = load->src[0].ssa->index;
      const bool base_exported =
         addr_idx < stayed_alloc && !BITSET_TEST(stayed_in_main, addr_idx);
      const bool keep_for_preamble =
         base_exported && feeds_preamble && idx < alloc &&
         BITSET_TEST(feeds_preamble, idx);
      if (!keep_for_preamble) {
         nir_intrinsic_set_access(
            load, nir_intrinsic_access(load) & ~ACCESS_CAN_SPECULATE);
         _mesa_set_remove(promoted, entry);
      }
   }

   free(feeds_preamble);
   return promoted->entries > 0;
}

static unsigned
analyze_preamble_trial(nir_shader *nir,
                       const nir_opt_preamble_options *options,
                       const unsigned *sizes, unsigned sat_threshold,
                       BITSET_WORD **stayed_in_main_out,
                       unsigned *stayed_alloc_out)
{
   unsigned used[nir_preamble_num_classes];
   memcpy(used, sizes, sizeof(used));

   nir_shader *clone = nir_shader_clone(NULL, nir);
   nir_function_impl *orig_impl = nir_shader_get_entrypoint(nir);
   nir_function_impl *clone_impl = nir_shader_get_entrypoint(clone);

   unsigned *clone_to_orig = NULL;
   const unsigned orig_alloc = orig_impl ? orig_impl->ssa_alloc : 0u;
   const unsigned clone_orig_alloc = clone_impl ? clone_impl->ssa_alloc : 0u;

   if (stayed_in_main_out && orig_impl && clone_impl && orig_alloc > 0 &&
       clone_orig_alloc > 0) {
      clone_to_orig = malloc(clone_orig_alloc * sizeof(*clone_to_orig));
      if (clone_to_orig) {
         for (unsigned i = 0; i < clone_orig_alloc; ++i)
            clone_to_orig[i] = UINT_MAX;

         /* Walk orig_impl and clone_impl in lockstep before nir_opt_preamble()
          * mutates clone so every surviving clone def maps back to its exact
          * SSA index in nir. */
         nir_block *ob = nir_start_block(orig_impl);
         nir_block *cb = nir_start_block(clone_impl);
         while (ob && cb) {
            nir_instr *oi = nir_block_first_instr(ob);
            nir_instr *ci = nir_block_first_instr(cb);
            while (oi && ci) {
               nir_def *od = nir_instr_def(oi);
               nir_def *cd = nir_instr_def(ci);
               if (od && cd && cd->index < clone_orig_alloc &&
                   od->index < orig_alloc)
                  clone_to_orig[cd->index] = od->index;
               oi = nir_instr_next(oi);
               ci = nir_instr_next(ci);
            }
            ob = nir_block_cf_tree_next(ob);
            cb = nir_block_cf_tree_next(cb);
         }
      }
   }

   nir_opt_preamble(clone, options, used);

   const unsigned total =
      options->preamble_storage_size[nir_preamble_class_general];
   const unsigned free_halves =
      used[nir_preamble_class_general] < total
         ? total - used[nir_preamble_class_general]
         : 0u;

   if (stayed_in_main_out) {
      *stayed_in_main_out = NULL;
      if (stayed_alloc_out)
         *stayed_alloc_out = 0u;
      if (clone_to_orig && free_halves <= sat_threshold) {
         const unsigned words = BITSET_WORDS(orig_alloc);
         BITSET_WORD *stayed = calloc(words, sizeof(BITSET_WORD));
         if (stayed) {
            nir_foreach_block(block, clone_impl) {
               nir_foreach_instr(instr, block) {
                  nir_def *def = nir_instr_def(instr);
                  if (!def || def->index >= clone_orig_alloc)
                     continue;
                  const unsigned oidx = clone_to_orig[def->index];
                  if (oidx < orig_alloc)
                     BITSET_SET(stayed, oidx);
               }
            }
            *stayed_in_main_out = stayed;
            if (stayed_alloc_out)
               *stayed_alloc_out = orig_alloc;
         }
      }
   }

   free(clone_to_orig);
   ralloc_free(clone);
   return free_halves;
}

/* What stayed in the main program must not be flattened past its branch now.
 * Only clear ACCESS_CAN_SPECULATE from loads that allow_speculative_load()
 * temporarily promoted, leaving pre-existing speculatable loads intact. */
static bool
disallow_speculative_load(nir_builder *b, nir_intrinsic_instr *load, void *data)
{
   struct set *promoted = data;
   if ((load->intrinsic != nir_intrinsic_load_agx &&
        load->intrinsic != nir_intrinsic_load_constant_agx) ||
       !_mesa_set_search(promoted, load))
      return false;

   nir_intrinsic_set_access(
      load, nir_intrinsic_access(load) & ~ACCESS_CAN_SPECULATE);
   return true;
}

static bool
guard_speculative_load(nir_builder *b, nir_intrinsic_instr *load, void *data)
{
   const bool soft_fault = *(const bool *)data;
   unsigned start;
   nir_intrinsic_instr *desc = speculative_descriptor(load, &start);
   if (!desc || !(nir_intrinsic_access(load) & ACCESS_CAN_SPECULATE))
      return false;
   if (!soft_fault && def_feeds_bounds_check(&load->def, desc, 0))
      return false;

   /* The range may end inside the load. CSE merges reads that the shader makes
    * on different paths, of which it may take only the one that is in range,
    * and widened robust loads zero each word past the end with a bounds_agx of
    * its own. So test only the first byte: every word in range is then read
    * from the buffer, while null descriptors (bound == 0) and loads wholly out
    * of range go to AGX_ZERO_PAGE_ADDRESS.
    *
    * If the first byte is in range, the load ends at most 15 bytes past the
    * range. Past the end of the allocation those bytes soft fault or, without
    * soft faults, read the zeroes mapped behind it (agx_va::guard_bound). */
   b->cursor = nir_before_instr(&load->instr);
   nir_def *bound = nir_channel(b, &desc->def, 2);
   nir_def *in_bounds = nir_ugt_imm(b, bound, start);
   nir_src_rewrite(&load->src[0],
                   nir_bcsel(b, in_bounds, load->src[0].ssa,
                             nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS)));
   return true;
}

/* A G17P constant program writes uniforms a word at a time, from an aligned
 * register pair. A half exported from the top of a pair, or into the top of a
 * word, cannot be packed, and that refusal costs the shader its whole constant
 * program. So export every half result as a word with zeroes on top, in the
 * slot def_size_agx3() reserved; the main program still reads the low half.
 */
static bool
widen_half_exports(nir_shader *nir)
{
   nir_function_impl *pre = nir_shader_get_preamble(nir);
   bool progress = false;

   nir_foreach_block(block, pre) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_preamble ||
             nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
            continue;
         nir_def *value = intr->src[0].ssa;
         if (value->num_components != 1 || value->bit_size > 16)
            continue;
         nir_builder b = nir_builder_at(nir_before_instr(instr));
         nir_src_rewrite(&intr->src[0],
                         value->bit_size == 1
                            ? nir_bcsel(&b, value, nir_imm_int(&b, 1),
                                        nir_imm_int(&b, 0))
                            : nir_u2u32(&b, value));
         progress = true;
      }
   }

   nir_foreach_function_impl(impl, nir)
      nir_progress(impl == pre && progress, impl, nir_metadata_control_flow);
   return progress;
}

/* On AGX3C, def_size_agx3() already reserves 2 halves (32 bits) for a 1-bit
 * preamble export, and uniform_imm_compare (`if_icmp u, #0`) reads an aligned
 * 32-bit uniform in place. Widen 1-bit scalar exports used as branch conditions
 * to clean 32-bit 0/1 words and rewrite their reads to `word != 0` so branches
 * stay in the uniform file without per-branch copies. */
static bool
widen_agx3c_branch_flag_exports(nir_shader *nir)
{
   nir_function_impl *main = nir_shader_get_entrypoint(nir);
   if (!main->preamble)
      return false;
   nir_function_impl *pre = nir_shader_get_preamble(nir);

   BITSET_DECLARE(branch_flag, 512);
   BITSET_DECLARE(other, 512);
   BITSET_ZERO(branch_flag);
   BITSET_ZERO(other);

   nir_foreach_block(block, main) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_preamble ||
             nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
            continue;
         const unsigned base = nir_intrinsic_base(intr);
         const unsigned halves =
            MAX2(intr->def.bit_size, 16) * intr->def.num_components / 16;
         if (base + halves > 512)
            return false;
         if (intr->def.bit_size == 1 && intr->def.num_components == 1 &&
             !(base & 1) && base + 2 <= 512) {
            nir_foreach_use_including_if(use, &intr->def) {
               if (nir_src_is_if(use)) {
                  BITSET_SET(branch_flag, base);
                  break;
               }
            }
         } else {
            BITSET_SET_RANGE(other, base, base + halves - 1);
         }
      }
   }

   if (BITSET_IS_EMPTY(branch_flag))
      return false;

   nir_foreach_block(block, pre) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_preamble ||
             nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
            continue;
         const unsigned base = nir_intrinsic_base(intr);
         nir_def *val = intr->src[0].ssa;
         const unsigned halves =
            MAX2(val->bit_size, 16) * val->num_components / 16;
         if (base + halves > 512)
            return false;
         if (val->bit_size != 1 || val->num_components != 1)
            BITSET_SET_RANGE(other, base, base + halves - 1);
      }
   }

   for (unsigned base = 0; base < 512; base += 2) {
      if (BITSET_TEST(branch_flag, base) &&
          (BITSET_TEST(other, base) || BITSET_TEST(other, base + 1)))
         BITSET_CLEAR(branch_flag, base);
   }
   if (BITSET_IS_EMPTY(branch_flag))
      return false;

   BITSET_DECLARE(widened, 512);
   BITSET_ZERO(widened);
   nir_foreach_block(block, pre) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_preamble ||
             nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
            continue;
         const unsigned base = nir_intrinsic_base(intr);
         if (!BITSET_TEST(branch_flag, base))
            continue;
         nir_def *val = intr->src[0].ssa;
         if (val->bit_size != 1 || val->num_components != 1)
            continue;
         nir_builder b = nir_builder_at(nir_before_instr(instr));
         nir_src_rewrite(&intr->src[0],
                         nir_bcsel(&b, val, nir_imm_int(&b, 1),
                                   nir_imm_int(&b, 0)));
         BITSET_SET(widened, base);
      }
   }
   if (BITSET_IS_EMPTY(widened))
      return false;

   nir_foreach_block(block, main) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_preamble ||
             nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
            continue;
         const unsigned base = nir_intrinsic_base(intr);
         if (!BITSET_TEST(widened, base))
            continue;
         nir_builder b = nir_builder_at(nir_after_instr(instr));
         intr->def.bit_size = 32;
         nir_def *cmp = nir_ine_imm(&b, &intr->def, 0);
         nir_def_rewrite_uses_after(&intr->def, cmp);
      }
   }

   nir_foreach_function_impl(impl, nir)
      nir_progress(impl == pre || impl == main, impl,
                   nir_metadata_control_flow);
   return true;
}

struct agx3b_const_reserve_entry {
   uint32_t value;
   uint16_t outside_uses;
   bool in_loop;
};

struct agx3b_const_reserve_state {
   struct agx3b_const_reserve_entry entries[64];
   unsigned count;
};

static bool
agx3b_alu_op_promotes_const32(nir_op op, bool *is_float_out)
{
   switch (op) {
   case nir_op_fadd:
   case nir_op_fmul:
   case nir_op_ffma:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_flt:
   case nir_op_fge:
   case nir_op_feq:
   case nir_op_fneu:
      *is_float_out = true;
      return true;
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_imul:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_ilt:
   case nir_op_ige:
   case nir_op_ult:
   case nir_op_uge:
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_bcsel:
      *is_float_out = false;
      return true;
   default:
      return false;
   }
}

static bool
agx3b_const32_is_inlineable(uint32_t val, bool is_float)
{
   if (is_float)
      return val == 0x00000000u || val == 0x80000000u ||
             val == 0x3f800000u || val == 0xbf800000u;

   return val <= 0xffu || val >= 0xffffff00u;
}

static void
agx3b_record_const32(struct agx3b_const_reserve_state *st, uint32_t val,
                     bool in_loop)
{
   for (unsigned i = 0; i < st->count; ++i) {
      if (st->entries[i].value == val) {
         st->entries[i].in_loop |= in_loop;
         if (!in_loop && st->entries[i].outside_uses < 4)
            st->entries[i].outside_uses++;
         return;
      }
   }

   if (st->count < ARRAY_SIZE(st->entries)) {
      st->entries[st->count++] = (struct agx3b_const_reserve_entry){
         .value = val,
         .outside_uses = in_loop ? 0 : 1,
         .in_loop = in_loop,
      };
   }
}

static void
agx3b_scan_cf_list_hot_consts(struct exec_list *cf_list, unsigned loop_depth,
                              struct agx3b_const_reserve_state *st)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            bool is_float = false;
            if (!agx3b_alu_op_promotes_const32(alu->op, &is_float))
               continue;

            const unsigned num_srcs = nir_op_infos[alu->op].num_inputs;
            bool has_non_const = false;
            for (unsigned s = 0; s < num_srcs; ++s) {
               if (!nir_src_is_const(alu->src[s].src)) {
                  has_non_const = true;
                  break;
               }
            }
            if (!has_non_const)
               continue;

            for (unsigned s = 0; s < num_srcs; ++s) {
               if (alu->op == nir_op_bcsel && s == 0)
                  continue;
               if (nir_src_bit_size(alu->src[s].src) != 32 ||
                   !nir_src_is_const(alu->src[s].src))
                  continue;
               const uint32_t val = nir_alu_src_as_uint(alu->src[s]);
               if (agx3b_const32_is_inlineable(val, is_float))
                  continue;
               agx3b_record_const32(st, val, loop_depth > 0);
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         agx3b_scan_cf_list_hot_consts(&nif->then_list, loop_depth, st);
         agx3b_scan_cf_list_hot_consts(&nif->else_list, loop_depth, st);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         agx3b_scan_cf_list_hot_consts(&loop->body, loop_depth + 1, st);
         break;
      }
      default:
         break;
      }
   }
}

/* Reserve up to 24 uniform halves in saturated AGX3B preambles when main has
 * >= 4 distinct non-inlineable 32-bit constants used inside loops (or >= 4
 * times outside loops) that agx_opt_promote_constants() can fold directly into
 * uniform-capable ALU ops. */
static unsigned
agx3b_promoted_constant_reserve(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return 0;

   struct agx3b_const_reserve_state st = {0};
   agx3b_scan_cf_list_hot_consts(&impl->body, 0, &st);

   unsigned hot_consts = 0;
   for (unsigned i = 0; i < st.count; ++i) {
      if (st.entries[i].in_loop || st.entries[i].outside_uses >= 4)
         hot_consts++;
   }

   if (hot_consts < 4)
      return 0;

   return MIN2(24u, 2u * hot_consts);
}

/* Give the bounds of is_reduced_bound() the uniforms that nir_opt_preamble()
 * left free. It has exported the full bound, or the bound is not uniform.
 *
 * Each reduced bound is computed next to the store of the full one, so it is
 * defined wherever that is. Equal values in both arms of an if share a slot
 * that each arm stores: leave the bounds that read such a slot alone.
 */
static void
export_reduced_bounds(nir_shader *nir, unsigned *used, unsigned limit)
{
   nir_function_impl *preamble = nir_shader_get_preamble(nir);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_intrinsic_instr *stores[AGX_NUM_UNIFORMS] = {NULL};
   BITSET_DECLARE(stored, AGX_NUM_UNIFORMS) = {0};
   bool progress = false;

   nir_foreach_block(block, preamble) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
         if (store->intrinsic != nir_intrinsic_store_preamble ||
             nir_intrinsic_preamble_class(store) != nir_preamble_class_general)
            continue;

         const unsigned base = nir_intrinsic_base(store);
         assert(base < AGX_NUM_UNIFORMS);
         stores[base] = BITSET_TEST(stored, base) ? NULL : store;
         BITSET_SET(stored, base);
      }
   }

   struct reduced_bound_entry {
      unsigned full_base;
      unsigned comp;
      uint32_t sub_imm;
      unsigned reduced_base;
   } exported[AGX_NUM_UNIFORMS / 2];
   unsigned num_exported = 0;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (!is_reduced_bound(instr))
            continue;

         nir_alu_instr *alu = nir_instr_as_alu(instr);
         nir_scalar bound =
            nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0);
         nir_intrinsic_instr *load = nir_def_as_intrinsic_or_null(bound.def);
         if (!load || load->intrinsic != nir_intrinsic_load_preamble ||
             nir_intrinsic_preamble_class(load) != nir_preamble_class_general)
            continue;

         const unsigned full_base = nir_intrinsic_base(load);
         assert(full_base < AGX_NUM_UNIFORMS);
         nir_intrinsic_instr *store = stores[full_base];
         if (!store || store->src[0].ssa->bit_size != load->def.bit_size ||
             store->src[0].ssa->num_components != load->def.num_components)
            continue;

         const uint32_t sub_imm = nir_alu_src_as_uint(alu->src[1]);
         unsigned reduced_base = AGX_NUM_UNIFORMS;
         for (unsigned i = 0; i < num_exported; ++i) {
            if (exported[i].full_base == full_base &&
                exported[i].comp == bound.comp &&
                exported[i].sub_imm == sub_imm) {
               reduced_base = exported[i].reduced_base;
               break;
            }
         }

         if (reduced_base == AGX_NUM_UNIFORMS) {
            const unsigned base = ALIGN_POT(*used, 2);
            if (base + 2 > limit)
               continue;

            nir_builder b = nir_builder_at(nir_after_instr(&store->instr));
            nir_def *reduced =
               nir_usub_sat(&b, nir_channel(&b, store->src[0].ssa, bound.comp),
                            nir_imm_int(&b, sub_imm));
            nir_store_preamble(&b, reduced, .base = base,
                               .preamble_class = nir_preamble_class_general);
            *used = base + 2;
            reduced_base = base;
            assert(num_exported < ARRAY_SIZE(exported));
            exported[num_exported++] = (struct reduced_bound_entry){
               .full_base = full_base,
               .comp = bound.comp,
               .sub_imm = sub_imm,
               .reduced_base = base,
            };
         }

         nir_builder b = nir_builder_at(nir_before_instr(instr));
         nir_def_replace(
            &alu->def,
            nir_load_preamble(&b, 1, 32, .base = reduced_base,
                              .preamble_class = nir_preamble_class_general));
         progress = true;
      }
   }

   nir_progress(progress, preamble, nir_metadata_control_flow);
   nir_progress(progress, impl, nir_metadata_control_flow);
}

static bool
preamble_conds_equal_or_inverse(nir_src a, nir_src b, bool *inverse)
{
   *inverse = false;
   if (nir_srcs_equal(a, b))
      return true;

   nir_alu_instr *alu = nir_src_as_alu(a);
   if (alu && alu->op == nir_op_inot) {
      *inverse = nir_srcs_equal(alu->src[0].src, b);
      return *inverse;
   }
   alu = nir_src_as_alu(b);
   if (alu && alu->op == nir_op_inot) {
      *inverse = nir_srcs_equal(alu->src[0].src, a);
      return *inverse;
   }
   return false;
}

static bool
preamble_slot_bitset_add(BITSET_WORD *bits, const nir_intrinsic_instr *intr,
                         bool is_store)
{
   if (nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
      return false;
   const unsigned base = nir_intrinsic_base(intr);
   const nir_def *v = is_store ? intr->src[0].ssa : &intr->def;
   const unsigned size = MAX2(v->bit_size, 16) * v->num_components / 16;
   if (base >= AGX_NUM_UNIFORMS || size > AGX_NUM_UNIFORMS - base)
      return false;
   if (size)
      BITSET_SET_RANGE(bits, base, base + size - 1);
   return true;
}

static bool
preamble_slot_bitset_overlaps(const BITSET_WORD *bits,
                              const nir_intrinsic_instr *intr, bool is_store)
{
   if (nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
      return true;
   const unsigned base = nir_intrinsic_base(intr);
   const nir_def *v = is_store ? intr->src[0].ssa : &intr->def;
   const unsigned size = MAX2(v->bit_size, 16) * v->num_components / 16;
   if (base >= AGX_NUM_UNIFORMS || size > AGX_NUM_UNIFORMS - base)
      return true;
   for (unsigned h = base; h < base + size; h++) {
      if (BITSET_TEST(bits, h))
         return true;
   }
   return false;
}

static bool
preamble_cf_node_collect_between(nir_cf_node *node,
                                 BITSET_WORD *written_slots,
                                 BITSET_WORD *read_slots)
{
   switch (node->type) {
   case nir_cf_node_block: {
      nir_block *block = nir_cf_node_as_block(node);
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_jump ||
             instr->type == nir_instr_type_call)
            return false;
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_preamble) {
            if (!preamble_slot_bitset_add(written_slots, intr, true))
               return false;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_load_preamble) {
            if (!preamble_slot_bitset_add(read_slots, intr, false))
               return false;
            continue;
         }
         if (!(nir_intrinsic_infos[intr->intrinsic].flags &
               NIR_INTRINSIC_CAN_ELIMINATE))
            return false;
         if (nir_intrinsic_has_access(intr) &&
             (nir_intrinsic_access(intr) &
              (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC)))
            return false;
      }
      return true;
   }
   case nir_cf_node_if: {
      nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(nir_cf_node, child, node, &nif->then_list) {
         if (!preamble_cf_node_collect_between(child, written_slots, read_slots))
            return false;
      }
      foreach_list_typed(nir_cf_node, child, node, &nif->else_list) {
         if (!preamble_cf_node_collect_between(child, written_slots, read_slots))
            return false;
      }
      return true;
   }
   default:
      return false;
   }
}

struct preamble_if_hoist_ctx {
   nir_block *before_a;
   unsigned first_b_idx;
   unsigned last_b_idx;
   const BITSET_WORD *written_between;
   const BITSET_WORD *read_between;
   bool ok;
};

static bool
preamble_src_valid_for_hoist(nir_src *src, void *state)
{
   struct preamble_if_hoist_ctx *ctx = state;
   nir_block *def_blk = nir_def_block(src->ssa);
   if (def_blk->index >= ctx->first_b_idx && def_blk->index <= ctx->last_b_idx)
      return true;
   if (nir_block_dominates(def_blk, ctx->before_a))
      return true;
   ctx->ok = false;
   return false;
}

static bool
preamble_if_can_hoist_into(nir_if *if_b, nir_block *before_a,
                           const BITSET_WORD *written_between,
                           const BITSET_WORD *read_between)
{
   if (nir_block_ends_in_jump(nir_if_last_then_block(if_b)) ||
       nir_block_ends_in_jump(nir_if_last_else_block(if_b)))
      return false;

   struct preamble_if_hoist_ctx ctx = {
      .before_a = before_a,
      .first_b_idx = nir_if_first_then_block(if_b)->index,
      .last_b_idx = nir_if_last_else_block(if_b)->index,
      .written_between = written_between,
      .read_between = read_between,
      .ok = true,
   };

   nir_foreach_block_in_cf_node(block, &if_b->cf_node) {
      if (block->cf_node.parent->type == nir_cf_node_loop)
         return false;
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_jump ||
             instr->type == nir_instr_type_call)
            return false;
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_preamble) {
               if (preamble_slot_bitset_overlaps(written_between, intr, true) ||
                   preamble_slot_bitset_overlaps(read_between, intr, true))
                  return false;
            } else if (intr->intrinsic == nir_intrinsic_load_preamble) {
               if (preamble_slot_bitset_overlaps(written_between, intr, false))
                  return false;
            } else {
               if (!(nir_intrinsic_infos[intr->intrinsic].flags &
                     NIR_INTRINSIC_CAN_ELIMINATE))
                  return false;
               if (nir_intrinsic_has_access(intr) &&
                   (nir_intrinsic_access(intr) &
                    (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC)))
                  return false;
            }
         }
         if (!nir_foreach_src(instr, preamble_src_valid_for_hoist, &ctx))
            return false;
      }
      nir_if *nested = nir_block_get_following_if(block);
      if (nested &&
          !preamble_src_valid_for_hoist(&nested->condition, &ctx))
         return false;
   }

   nir_block *after_b = nir_cf_node_as_block(nir_cf_node_next(&if_b->cf_node));
   nir_foreach_phi(phi, after_b) {
      if (!nir_foreach_src(&phi->instr, preamble_src_valid_for_hoist, &ctx))
         return false;
   }

   return ctx.ok;
}

static void
preamble_merge_if_branch(nir_if *dest_if, nir_if *src_if, bool dest_then,
                         bool src_then)
{
   nir_block *dest_blk = dest_then ? nir_if_last_then_block(dest_if)
                                   : nir_if_last_else_block(dest_if);
   struct exec_list *list = src_then ? &src_if->then_list : &src_if->else_list;
   nir_cf_list cf_list;
   nir_cf_extract(&cf_list, nir_before_cf_list(list), nir_after_cf_list(list));
   nir_cf_reinsert(&cf_list, nir_after_block(dest_blk));
}

/* Merge independent sibling if-statements in @preamble that test the same
 * condition (or its logical inverse), even when separated by store_preamble
 * exports or unrelated uniform blocks. Subsequent CSE then deduplicates
 * descriptor fetches, range guards, and buffer loads across merged arms. */
static bool
merge_preamble_same_cond_ifs_list(nir_function_impl *pre,
                                  struct exec_list *cf_list)
{
   bool progress = false;

   for (nir_cf_node *node = exec_node_data(nir_cf_node,
                                           exec_list_get_head(cf_list), node);
        !exec_node_is_tail_sentinel(&node->node);) {
      nir_cf_node *next_node =
         exec_node_data(nir_cf_node, exec_node_get_next(&node->node), node);
      if (node->type != nir_cf_node_if) {
         node = next_node;
         continue;
      }

      nir_if *if_a = nir_cf_node_as_if(node);
      if (!nir_block_ends_in_jump(nir_if_last_then_block(if_a)) &&
          !nir_block_ends_in_jump(nir_if_last_else_block(if_a))) {
         nir_metadata_require(pre,
                              nir_metadata_block_index | nir_metadata_dominance);
         nir_block *before_a =
            nir_cf_node_as_block(nir_cf_node_prev(&if_a->cf_node));
         nir_block *after_a =
            nir_cf_node_as_block(nir_cf_node_next(&if_a->cf_node));

         BITSET_DECLARE(written_between, AGX_NUM_UNIFORMS);
         BITSET_DECLARE(read_between, AGX_NUM_UNIFORMS);
         BITSET_ZERO(written_between);
         BITSET_ZERO(read_between);

         bool between_ok = true;
         for (nir_cf_node *scan = nir_cf_node_next(&if_a->cf_node);
              between_ok && scan != NULL;) {
            nir_cf_node *scan_next = nir_cf_node_next(scan);
            if (scan->type == nir_cf_node_if) {
               nir_if *if_b = nir_cf_node_as_if(scan);
               bool inverse = false;
               if (preamble_conds_equal_or_inverse(if_a->condition,
                                                   if_b->condition, &inverse) &&
                   preamble_if_can_hoist_into(if_b, before_a, written_between,
                                              read_between)) {
                  preamble_merge_if_branch(if_a, if_b, true, !inverse);
                  preamble_merge_if_branch(if_a, if_b, false, inverse);

                  nir_block *new_then = nir_if_last_then_block(if_a);
                  nir_block *new_else = nir_if_last_else_block(if_a);
                  nir_block *old_then = nir_if_last_then_block(if_b);
                  nir_block *old_else = nir_if_last_else_block(if_b);
                  if (inverse)
                     SWAP(new_then, new_else);

                  nir_block *after_b =
                     nir_cf_node_as_block(nir_cf_node_next(&if_b->cf_node));
                  nir_foreach_phi_safe(phi, after_b) {
                     nir_foreach_phi_src(src, phi) {
                        if (src->pred == old_then)
                           src->pred = new_then;
                        else if (src->pred == old_else)
                           src->pred = new_else;
                     }
                     exec_node_remove(&phi->instr.node);
                     exec_list_push_head(&after_a->instr_list,
                                         &phi->instr.node);
                     phi->instr.block = after_a;
                  }

                  nir_cf_node_remove(&if_b->cf_node);
                  nir_progress(true, pre, nir_metadata_none);
                  nir_metadata_require(
                     pre, nir_metadata_block_index | nir_metadata_dominance);
                  progress = true;
                  /* Re-fetch after_a since nir_cf_node_remove merged the
                   * blocks flanking if_b, and re-scan cleanly from after_a. */
                  after_a =
                     nir_cf_node_as_block(nir_cf_node_next(&if_a->cf_node));
                  BITSET_ZERO(written_between);
                  BITSET_ZERO(read_between);
                  scan = nir_cf_node_next(&if_a->cf_node);
                  continue;
               }
            }
            between_ok = preamble_cf_node_collect_between(
               scan, written_between, read_between);
            scan = scan_next;
         }
      }

      progress |= merge_preamble_same_cond_ifs_list(pre, &if_a->then_list);
      progress |= merge_preamble_same_cond_ifs_list(pre, &if_a->else_list);
      node = nir_cf_node_next(&if_a->cf_node);
      if (!node)
         break;
   }

   return progress;
}

static bool
preamble_src_in_start(nir_src *src, void *state)
{
   nir_block *start = state;
   return nir_def_block(src->ssa) == start;
}

static bool
preamble_alu_is_addr_op(nir_op op)
{
   switch (op) {
   case nir_op_mov:
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ishl:
   case nir_op_ushr:
   case nir_op_ubfe:
   case nir_op_umin:
   case nir_op_umax:
   case nir_op_pack_64_2x32_split:
   case nir_op_pack_64_2x32:
      return true;
   default:
      return false;
   }
}

/* Hoist load_const, undef, and unconditional top-level speculatable constant
 * loads / address ALU in @preamble to the start block so shared root constants
 * and descriptor offsets defined in intervening blocks never prevent merging
 * sibling if-statements with the same condition. */
static bool
hoist_preamble_constants(nir_function_impl *pre)
{
   nir_block *start = nir_start_block(pre);
   bool progress = false;
   nir_foreach_block(block, pre) {
      if (block == start)
         continue;
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_load_const &&
             instr->type != nir_instr_type_undef)
            continue;
         nir_instr_move(nir_before_block_after_phis(start), instr);
         progress = true;
      }
   }

   /* Walk unconditional top-level blocks in pre->body and hoist speculatable
    * constant loads and integer address ALU whose sources already live in
    * start. Stop at any control-flow jump or non-preamble side effect. */
   bool top_safe = !nir_block_ends_in_jump(start);
   foreach_list_typed(nir_cf_node, node, node, &pre->body) {
      if (!top_safe)
         break;
      if (node->type != nir_cf_node_block) {
         BITSET_DECLARE(w, AGX_NUM_UNIFORMS);
         BITSET_DECLARE(r, AGX_NUM_UNIFORMS);
         BITSET_ZERO(w);
         BITSET_ZERO(r);
         if (!preamble_cf_node_collect_between(node, w, r))
            top_safe = false;
         continue;
      }
      nir_block *block = nir_cf_node_as_block(node);
      if (block == start)
         continue;
      nir_foreach_instr_safe(instr, block) {
         if (instr->type == nir_instr_type_jump ||
             instr->type == nir_instr_type_call) {
            top_safe = false;
            break;
         }
         bool hoist = false;
         if (instr->type == nir_instr_type_alu) {
            hoist = preamble_alu_is_addr_op(nir_instr_as_alu(instr)->op);
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_constant_agx ||
                intr->intrinsic == nir_intrinsic_load_global_constant) {
               const enum gl_access_qualifier access =
                  nir_intrinsic_access(intr);
               hoist = (access & ACCESS_CAN_SPECULATE) &&
                       !(access &
                         (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC));
            } else if (intr->intrinsic != nir_intrinsic_store_preamble &&
                       intr->intrinsic != nir_intrinsic_load_preamble &&
                       !(nir_intrinsic_infos[intr->intrinsic].flags &
                         NIR_INTRINSIC_CAN_ELIMINATE)) {
               top_safe = false;
               break;
            }
         }
         if (hoist && nir_foreach_src(instr, preamble_src_in_start, start)) {
            nir_instr_move(nir_after_block_before_jump(start), instr);
            progress = true;
         }
      }
   }

   if (progress)
      nir_progress(true, pre, nir_metadata_control_flow);
   return progress;
}

static bool
preamble_load_can_subvector_cse(const nir_intrinsic_instr *intr)
{
   if (intr->intrinsic != nir_intrinsic_load_agx &&
       intr->intrinsic != nir_intrinsic_load_constant_agx &&
       intr->intrinsic != nir_intrinsic_load_global &&
       intr->intrinsic != nir_intrinsic_load_global_constant)
      return false;
   if (!nir_intrinsic_has_access(intr))
      return false;
   const enum gl_access_qualifier access = nir_intrinsic_access(intr);
   if (access & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC))
      return false;
   if (intr->intrinsic == nir_intrinsic_load_agx ||
       intr->intrinsic == nir_intrinsic_load_global) {
      if ((access & (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER)) !=
          (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER))
         return false;
   }
   return true;
}

static bool
preamble_loads_match_addr(const nir_intrinsic_instr *a,
                          const nir_intrinsic_instr *b)
{
   if (a->intrinsic != b->intrinsic || a->def.bit_size != b->def.bit_size)
      return false;
   const unsigned num_srcs = nir_intrinsic_infos[a->intrinsic].num_srcs;
   for (unsigned s = 0; s < num_srcs; s++) {
      if (a->src[s].ssa != b->src[s].ssa)
         return false;
   }
   if (a->intrinsic == nir_intrinsic_load_agx ||
       a->intrinsic == nir_intrinsic_load_constant_agx) {
      if (nir_intrinsic_base(a) != nir_intrinsic_base(b) ||
          nir_intrinsic_format(a) != nir_intrinsic_format(b) ||
          nir_intrinsic_sign_extend(a) != nir_intrinsic_sign_extend(b))
         return false;
   }
   return true;
}

/* When merging sibling same-condition if-blocks in @preamble brings a narrower
 * readonly load (e.g. 3x3 normal matrix vec3) and a wider load at the exact
 * same address (e.g. 4x4 world matrix vec4) into the same block, reuse the
 * wider load via nir_trim_vector so CSE can deduplicate both loads and their
 * downstream bounds_agx checks. */
static bool
cse_preamble_subvector_loads(nir_function_impl *pre)
{
   bool progress = false;
   nir_foreach_block(block, pre) {
      /* Bail on any block containing memory stores/atomics/barriers/calls. */
      bool has_side_effects = false;
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_call) {
            has_side_effects = true;
            break;
         }
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_preamble ||
                intr->intrinsic == nir_intrinsic_load_preamble)
               continue;
            if (!(nir_intrinsic_infos[intr->intrinsic].flags &
                  NIR_INTRINSIC_CAN_ELIMINATE)) {
               has_side_effects = true;
               break;
            }
            if (nir_intrinsic_has_access(intr) &&
                (nir_intrinsic_access(intr) &
                 (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC))) {
               has_side_effects = true;
               break;
            }
         }
      }
      if (has_side_effects)
         continue;

      struct util_dynarray loads;
      util_dynarray_init(&loads, NULL);
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (preamble_load_can_subvector_cse(intr))
            util_dynarray_append(&loads, intr);
      }
      const unsigned n =
         util_dynarray_num_elements(&loads, nir_intrinsic_instr *);
      nir_intrinsic_instr **arr = loads.data;
      bool dead[128] = {false};
      const unsigned lim = MIN2(n, (unsigned)ARRAY_SIZE(dead));
      for (unsigned i = 0; i < lim; i++) {
         if (dead[i])
            continue;
         /* Find the widest matching load in the block. */
         unsigned widest = i;
         for (unsigned j = i + 1; j < lim; j++) {
            if (!dead[j] && preamble_loads_match_addr(arr[i], arr[j]) &&
                arr[j]->num_components > arr[widest]->num_components) {
               widest = j;
            }
         }
         if (widest != i) {
            /* All sources of arr[widest] equal arr[i]'s sources, so moving
             * arr[widest] before arr[i] preserves SSA dominance. */
            nir_instr_move(nir_before_instr(&arr[i]->instr),
                           &arr[widest]->instr);
         }
         for (unsigned j = i; j < lim; j++) {
            if (j == widest || dead[j] ||
                !preamble_loads_match_addr(arr[widest], arr[j]))
               continue;
            if (arr[j]->num_components < arr[widest]->num_components) {
               nir_builder b =
                  nir_builder_at(nir_after_instr(&arr[widest]->instr));
               nir_def *trimmed =
                  nir_trim_vector(&b, &arr[widest]->def, arr[j]->num_components);
               nir_def_replace(&arr[j]->def, trimmed);
               dead[j] = true;
               progress = true;
            }
         }
      }
      util_dynarray_fini(&loads);
   }
   if (progress)
      nir_progress(true, pre, nir_metadata_control_flow);
   return progress;
}

/* After merging sibling same-condition if-blocks and CSEing their loads,
 * multiple top-level store_preamble exports can write the exact same SSA value
 * to distinct uniform slots (e.g. a 3x3 normal matrix and 4x4 world matrix
 * sharing rows). Redirect main's load_preamble users to the first slot and
 * drop the redundant store_preamble. */
static bool
dedup_preamble_stores(nir_shader *nir)
{
   nir_function_impl *pre = nir_shader_get_preamble(nir);
   nir_function_impl *main_impl = nir_shader_get_entrypoint(nir);
   if (!pre || !main_impl)
      return false;

   uint16_t write_count[AGX_NUM_UNIFORMS] = {0};
   BITSET_DECLARE(pre_read, AGX_NUM_UNIFORMS);
   BITSET_ZERO(pre_read);

   nir_foreach_block(block, pre) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_preamble &&
             nir_intrinsic_preamble_class(intr) == nir_preamble_class_general) {
            const unsigned base = nir_intrinsic_base(intr);
            const nir_def *v = intr->src[0].ssa;
            const unsigned sz = MAX2(v->bit_size, 16) * v->num_components / 16;
            if (base < AGX_NUM_UNIFORMS && sz <= AGX_NUM_UNIFORMS - base) {
               for (unsigned h = base; h < base + sz; h++)
                  if (write_count[h] < UINT16_MAX)
                     write_count[h]++;
            }
         } else if (intr->intrinsic == nir_intrinsic_load_preamble &&
                    nir_intrinsic_preamble_class(intr) ==
                       nir_preamble_class_general) {
            preamble_slot_bitset_add(pre_read, intr, false);
         }
      }
   }

   /* Collect unconditional top-level general store_preamble instructions whose
    * slot range is written exactly once and never read inside @preamble. */
   struct util_dynarray top_stores;
   util_dynarray_init(&top_stores, NULL);
   bool top_ok = true;
   foreach_list_typed(nir_cf_node, node, node, &pre->body) {
      if (!top_ok)
         break;
      if (node->type != nir_cf_node_block) {
         BITSET_DECLARE(w, AGX_NUM_UNIFORMS);
         BITSET_DECLARE(r, AGX_NUM_UNIFORMS);
         BITSET_ZERO(w);
         BITSET_ZERO(r);
         if (!preamble_cf_node_collect_between(node, w, r))
            top_ok = false;
         continue;
      }
      nir_block *block = nir_cf_node_as_block(node);
      if (nir_block_ends_in_jump(block)) {
         top_ok = false;
         break;
      }
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_preamble ||
             nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
            continue;
         const unsigned base = nir_intrinsic_base(intr);
         const nir_def *v = intr->src[0].ssa;
         const unsigned sz = MAX2(v->bit_size, 16) * v->num_components / 16;
         if (!sz || base >= AGX_NUM_UNIFORMS || sz > AGX_NUM_UNIFORMS - base)
            continue;
         bool unique_slot = true;
         for (unsigned h = base; h < base + sz; h++) {
            if (write_count[h] != 1 || BITSET_TEST(pre_read, h)) {
               unique_slot = false;
               break;
            }
         }
         if (unique_slot)
            util_dynarray_append(&top_stores, intr);
      }
   }

   const unsigned n =
      util_dynarray_num_elements(&top_stores, nir_intrinsic_instr *);
   nir_intrinsic_instr **arr = top_stores.data;

   /* Map each unique store's halfword range back to its store index and verify
    * main only reads each candidate duplicate with exact matching base/type. */
   int16_t slot_owner[AGX_NUM_UNIFORMS];
   memset(slot_owner, -1, sizeof(slot_owner));
   for (unsigned i = 0; i < n; i++) {
      const unsigned base = nir_intrinsic_base(arr[i]);
      const nir_def *v = arr[i]->src[0].ssa;
      const unsigned sz = MAX2(v->bit_size, 16) * v->num_components / 16;
      for (unsigned h = base; h < base + sz; h++)
         slot_owner[h] = (int16_t)i;
   }

   bool *exact_main = rzalloc_array(NULL, bool, n);
   for (unsigned i = 0; i < n; i++)
      exact_main[i] = true;

   nir_foreach_block(block, main_impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_bindless_image_agx ||
             intr->intrinsic == nir_intrinsic_bindless_sampler_agx) {
            const unsigned base = nir_intrinsic_desc_set(intr);
            for (unsigned h = base; h < MIN2(base + 4u, AGX_NUM_UNIFORMS); h++) {
               if (slot_owner[h] >= 0)
                  exact_main[slot_owner[h]] = false;
            }
            continue;
         }
         if (intr->intrinsic != nir_intrinsic_load_preamble ||
             nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
            continue;
         const unsigned base = nir_intrinsic_base(intr);
         const unsigned sz =
            MAX2(intr->def.bit_size, 16) * intr->def.num_components / 16;
         if (base >= AGX_NUM_UNIFORMS || sz > AGX_NUM_UNIFORMS - base)
            continue;
         for (unsigned h = base; h < base + sz; h++) {
            int16_t owner = slot_owner[h];
            if (owner < 0)
               continue;
            nir_intrinsic_instr *st = arr[owner];
            const nir_def *sv = st->src[0].ssa;
            if (nir_intrinsic_base(st) != base ||
                sv->bit_size != intr->def.bit_size ||
                sv->num_components != intr->def.num_components) {
               exact_main[owner] = false;
            }
         }
      }
   }

   int16_t remap_base[AGX_NUM_UNIFORMS];
   memset(remap_base, -1, sizeof(remap_base));
   struct hash_table *first_by_ssa = _mesa_pointer_hash_table_create(NULL);
   bool progress = false;

   for (unsigned i = 0; i < n; i++) {
      if (!exact_main[i])
         continue;
      nir_intrinsic_instr *st = arr[i];
      nir_def *val = st->src[0].ssa;
      struct hash_entry *e = _mesa_hash_table_search(first_by_ssa, val);
      if (!e) {
         _mesa_hash_table_insert(first_by_ssa, val, st);
         continue;
      }
      nir_intrinsic_instr *orig = e->data;
      remap_base[nir_intrinsic_base(st)] = (int16_t)nir_intrinsic_base(orig);
      nir_instr_remove(&st->instr);
      progress = true;
   }

   if (progress) {
      nir_foreach_block(block, main_impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_preamble ||
                nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
               continue;
            const unsigned base = nir_intrinsic_base(intr);
            if (base < AGX_NUM_UNIFORMS && remap_base[base] >= 0)
               nir_intrinsic_set_base(intr, (unsigned)remap_base[base]);
         }
      }
      nir_progress(true, pre, nir_metadata_control_flow);
      nir_progress(true, main_impl, nir_metadata_control_flow);
   }

   _mesa_hash_table_destroy(first_by_ssa, NULL);
   ralloc_free(exact_main);
   util_dynarray_fini(&top_stores);
   return progress;
}

static bool
agx_nir_merge_preamble_same_cond_ifs(nir_shader *nir)
{
   nir_function_impl *pre = nir_shader_get_preamble(nir);
   if (!pre)
      return false;

   bool any = false;
   for (unsigned iter = 0; iter < 4; iter++) {
      hoist_preamble_constants(pre);
      bool merged = merge_preamble_same_cond_ifs_list(pre, &pre->body);
      bool sub_cse = cse_preamble_subvector_loads(pre);
      if (!merged && !sub_cse)
         break;
      any = true;
      nir_opt_cse(nir);
      nir_opt_dce_impl(pre);
   }
   if (dedup_preamble_stores(nir)) {
      any = true;
      nir_opt_cse(nir);
      nir_opt_dce_impl(pre);
   }
   return any;
}

/* Helpers for saturated 1-bit uniform boolean bit-packing and peak-pressure
 * aware preamble selection. */
static bool
top_level_intrinsic_can_move(const nir_intrinsic_instr *intr,
                             bool require_speculate)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_constant_agx:
   case nir_intrinsic_load_global_constant: {
      const enum gl_access_qualifier access = nir_intrinsic_access(intr);
      if (access & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC))
         return false;
      return !require_speculate || (access & ACCESS_CAN_SPECULATE) != 0;
   }
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ubo_vec4:
      if (nir_intrinsic_has_access(intr)) {
         const enum gl_access_qualifier access = nir_intrinsic_access(intr);
         if (access & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC))
            return false;
         return !require_speculate || (access & ACCESS_CAN_SPECULATE) != 0;
      }
      return !require_speculate;
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_preamble:
   case nir_intrinsic_load_vbo_base_agx:
   case nir_intrinsic_load_base_instance:
   case nir_intrinsic_load_base_vertex:
   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_draw_id:
   case nir_intrinsic_load_subgroup_size:
   case nir_intrinsic_load_num_subgroups:
   case nir_intrinsic_load_work_dim:
   case nir_intrinsic_load_num_workgroups:
   case nir_intrinsic_load_is_indexed_draw:
   case nir_intrinsic_load_viewport_scale:
   case nir_intrinsic_load_viewport_offset:
   case nir_intrinsic_load_blend_const_color_r_float:
   case nir_intrinsic_load_blend_const_color_g_float:
   case nir_intrinsic_load_blend_const_color_b_float:
   case nir_intrinsic_load_blend_const_color_a_float:
   case nir_intrinsic_load_blend_const_color_rgba:
      return true;
   case nir_intrinsic_load_agx:
      if (!is_readonly_reorderable_load_agx(intr))
         return false;
      return !require_speculate ||
             (nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE) != 0;
   default:
      return false;
   }
}

struct top_move_check_ctx {
   const uint8_t *can_move;
   unsigned alloc;
};

static bool
top_src_can_move_cb(nir_src *src, void *state)
{
   const struct top_move_check_ctx *ctx = state;
   return src->ssa->index < ctx->alloc && ctx->can_move[src->ssa->index] == 2u;
}

static void
assign_cf_top_pos(struct exec_list *list, unsigned top_pos, unsigned *blk_pos)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         blk_pos[nir_cf_node_as_block(node)->index] = top_pos;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         assign_cf_top_pos(&nif->then_list, top_pos, blk_pos);
         assign_cf_top_pos(&nif->else_list, top_pos, blk_pos);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         assign_cf_top_pos(&loop->body, top_pos, blk_pos);
         assign_cf_top_pos(&loop->continue_list, top_pos, blk_pos);
      }
   }
}

struct packable_bool_cand {
   nir_instr *instr;
   nir_def *def;
   unsigned def_top_pos;
   unsigned def_ord;
   unsigned min_use_top_pos;
   unsigned min_use_ord;
   bool packed;
};

static bool
pos_lt(unsigned a_top, unsigned a_ord, unsigned b_top, unsigned b_ord)
{
   return a_top < b_top || (a_top == b_top && a_ord < b_ord);
}

static bool
is_rewritable_bool_use(const nir_src *use, const uint8_t *can_move,
                       unsigned orig_alloc)
{
   if (nir_src_is_if(use))
      return true;
   nir_instr *parent = nir_src_use_instr(use);
   nir_def *pdef = nir_instr_def(parent);
   if (!pdef)
      return true;
   if (pdef->index >= orig_alloc)
      return false;
   return can_move[pdef->index] != 2u;
}

struct mark_non_start_src_ctx {
   const nir_block *start;
   BITSET_WORD *bits;
   unsigned alloc;
};

static bool
mark_non_start_src_cb(nir_src *src, void *state)
{
   struct mark_non_start_src_ctx *ctx = state;
   nir_def *s = src->ssa;
   if (s->index < ctx->alloc && nir_def_block(s) != ctx->start)
      BITSET_SET(ctx->bits, s->index);
   return true;
}

struct any_blocked_src_ctx {
   const BITSET_WORD *blocked;
   unsigned alloc;
   bool hit;
};

static bool
any_blocked_src_cb(nir_src *src, void *state)
{
   struct any_blocked_src_ctx *ctx = state;
   if (src->ssa->index < ctx->alloc &&
       BITSET_TEST(ctx->blocked, src->ssa->index)) {
      ctx->hit = true;
      return false;
   }
   return true;
}

/* When the uniform file saturates, each exported 1-bit uniform boolean
 * consumes 2 uniform halves (32 bits with alignment). Pack batches of >= 4
 * independent, pure, top-level 1-bit uniform booleans into a single 32-bit
 * bitmask word before nir_opt_preamble() and rewrite their non-movable uses
 * to single-bit tests `ine(iand(word, 1u << k), 0u)`. Combined with
 * reclaim_bitmask_flags, nir_opt_preamble() exports the 32-bit word once
 * (2 halves instead of 2*K halves) and keeps the 1-cycle bit tests at each
 * use site with zero cross-block GPR live range. */
static bool
pack_saturated_preamble_bools(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return false;

   nir_metadata_require(impl, nir_metadata_block_index |
                                 nir_metadata_dominance);

   const unsigned orig_alloc = impl->ssa_alloc;
   if (orig_alloc == 0 || impl->num_blocks == 0)
      return false;

   nir_block *start = nir_start_block(impl);
   unsigned *blk_top_pos = calloc(impl->num_blocks, sizeof(*blk_top_pos));
   uint8_t *can_move = calloc(orig_alloc, sizeof(*can_move));
   uint8_t *can_hoist = calloc(orig_alloc, sizeof(*can_hoist));
   unsigned *def_ord = calloc(orig_alloc, sizeof(*def_ord));
   if (!blk_top_pos || !can_move || !can_hoist || !def_ord) {
      free(blk_top_pos);
      free(can_move);
      free(can_hoist);
      free(def_ord);
      return false;
   }

   unsigned top_idx = 0;
   bool seen_top_jump = false;
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_block) {
         nir_block *block = nir_cf_node_as_block(node);
         blk_top_pos[block->index] = top_idx;
         if (!seen_top_jump) {
            unsigned ord = 1;
            struct top_move_check_ctx mctx = {
               .can_move = can_move,
               .alloc = orig_alloc,
            };
            struct top_move_check_ctx hctx = {
               .can_move = can_hoist,
               .alloc = orig_alloc,
            };
            nir_foreach_instr(instr, block) {
               nir_def *def = nir_instr_def(instr);
               if (!def || def->index >= orig_alloc)
                  continue;
               def_ord[def->index] = ord++;
               bool movable = false;
               bool hoistable = false;
               switch (instr->type) {
               case nir_instr_type_load_const:
               case nir_instr_type_undef:
                  movable = true;
                  hoistable = true;
                  break;
               case nir_instr_type_alu:
                  movable = !def->divergent &&
                            nir_foreach_src(instr, top_src_can_move_cb, &mctx);
                  hoistable =
                     movable &&
                     (block == start ||
                      nir_foreach_src(instr, top_src_can_move_cb, &hctx));
                  break;
               case nir_instr_type_intrinsic: {
                  const nir_intrinsic_instr *intr =
                     nir_instr_as_intrinsic(instr);
                  movable =
                     !def->divergent &&
                     top_level_intrinsic_can_move(intr, false) &&
                     nir_foreach_src(instr, top_src_can_move_cb, &mctx);
                  hoistable =
                     movable &&
                     (block == start ||
                      (top_level_intrinsic_can_move(intr, true) &&
                       nir_foreach_src(instr, top_src_can_move_cb, &hctx)));
                  break;
               }
               default:
                  break;
               }
               can_move[def->index] = movable ? 2u : 1u;
               can_hoist[def->index] = hoistable ? 2u : 1u;
            }
            if (nir_block_ends_in_jump(block))
               seen_top_jump = true;
         }
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         assign_cf_top_pos(&nif->then_list, top_idx, blk_top_pos);
         assign_cf_top_pos(&nif->else_list, top_idx, blk_top_pos);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         assign_cf_top_pos(&loop->body, top_idx, blk_top_pos);
         assign_cf_top_pos(&loop->continue_list, top_idx, blk_top_pos);
      }
      top_idx++;
   }

   struct util_dynarray cands;
   util_dynarray_init(&cands, NULL);

   seen_top_jump = false;
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type != nir_cf_node_block)
         continue;
      if (seen_top_jump)
         break;
      nir_block *block = nir_cf_node_as_block(node);
      const unsigned btop = blk_top_pos[block->index];
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         nir_def *def = &alu->def;
         if (def->bit_size != 1 || def->num_components != 1 || def->divergent ||
             def->index >= orig_alloc || can_move[def->index] != 2u)
            continue;
         /* Do not re-pack flags already extracted from a bitmask word. */
         if (is_reclaimed_bitmask_cmp(alu))
            continue;
         if (alu->op == nir_op_inot) {
            const nir_instr *src_i = nir_def_instr(alu->src[0].src.ssa);
            if (src_i->type == nir_instr_type_alu &&
                is_reclaimed_bitmask_cmp(nir_instr_as_alu(src_i)))
               continue;
         }

         unsigned min_top = UINT_MAX;
         unsigned min_ord = UINT_MAX;
         bool has_use = false;
         bool skip = false;

         nir_foreach_use_including_if(use, def) {
            if (!is_rewritable_bool_use(use, can_move, orig_alloc))
               continue;

            nir_block *ublk = src_use_block(use);
            if (enclosing_loop(ublk) != NULL) {
               skip = true;
               break;
            }
            if (!nir_src_is_if(use) &&
                nir_src_use_instr(use)->type == nir_instr_type_phi) {
               skip = true;
               break;
            }

            unsigned utop;
            unsigned uord;
            if (nir_src_is_if(use)) {
               nir_if *nif = nir_src_use_if(use);
               if (nif->cf_node.parent == &impl->cf_node) {
                  utop = blk_top_pos[ublk->index] + 1u;
                  uord = 0u;
               } else {
                  utop = blk_top_pos[ublk->index];
                  uord = 0u;
               }
            } else {
               utop = blk_top_pos[ublk->index];
               nir_instr *ui = nir_src_use_instr(use);
               if (ublk->cf_node.parent == &impl->cf_node) {
                  nir_def *udef = nir_instr_def(ui);
                  /* A non-def top-level instruction (e.g. terminate_if/store)
                   * may appear anywhere in ublk; conservatively treat it as
                   * ord=0 so we never insert a pack after it in the same block. */
                  uord = (udef && udef->index < orig_alloc)
                            ? def_ord[udef->index]
                            : 0u;
               } else {
                  uord = 0u;
               }
            }

            if (pos_lt(utop, uord, min_top, min_ord)) {
               min_top = utop;
               min_ord = uord;
            }
            has_use = true;
         }

         if (skip || !has_use ||
             !pos_lt(btop, def_ord[def->index], min_top, min_ord))
            continue;

         struct packable_bool_cand c = {
            .instr = instr,
            .def = def,
            .def_top_pos = btop,
            .def_ord = def_ord[def->index],
            .min_use_top_pos = min_top,
            .min_use_ord = min_ord,
            .packed = false,
         };
         util_dynarray_append(&cands, c);
      }
      if (nir_block_ends_in_jump(block))
         seen_top_jump = true;
   }

   bool progress = false;
   const unsigned n =
      util_dynarray_num_elements(&cands, struct packable_bool_cand);
   struct packable_bool_cand *arr = cands.data;

   /* Pass 1: Pack cross-block top-level booleans whose rewritable uses all
    * occur after the start block (`min_use_top_pos >= 1`) and whose pure,
    * speculatable non-start dependency cones have no external uses (so
    * hoisting them to the end of start_block never extends any live range in
    * main). This merges feature-flag compares defined right before sequential
    * top-level ifs into shared 32-bit uniform words. */
   if (n >= 4u && !nir_block_ends_in_jump(start)) {
      const unsigned words = BITSET_WORDS(orig_alloc);
      BITSET_WORD *cand_set = calloc(words, sizeof(BITSET_WORD));
      BITSET_WORD *want = calloc(words, sizeof(BITSET_WORD));
      BITSET_WORD *blocked = calloc(words, sizeof(BITSET_WORD));
      unsigned *hoist_idx = calloc(n, sizeof(*hoist_idx));
      if (cand_set && want && blocked && hoist_idx) {
         unsigned nh = 0;
         for (unsigned k = 0; k < n; ++k) {
            if (arr[k].min_use_top_pos >= 1u &&
                can_hoist[arr[k].def->index] == 2u) {
               hoist_idx[nh++] = k;
            }
         }

         bool clean = false;
         for (unsigned iter = 0; iter < 8u && nh >= 4u; ++iter) {
            const unsigned packable_nh =
               (nh / 32u) * 32u + ((nh % 32u) >= 4u ? (nh % 32u) : 0u);
            if (packable_nh < 4u)
               break;

            memset(cand_set, 0, words * sizeof(BITSET_WORD));
            memset(want, 0, words * sizeof(BITSET_WORD));
            memset(blocked, 0, words * sizeof(BITSET_WORD));
            for (unsigned m = 0; m < packable_nh; ++m) {
               const unsigned di = arr[hoist_idx[m]].def->index;
               BITSET_SET(cand_set, di);
               if (arr[hoist_idx[m]].instr->block != start)
                  BITSET_SET(want, di);
            }

            /* Reverse pass over top-level blocks after start: verify that
             * every hoisted non-constant instruction has all of its uses
             * inside the hoisted cone (or rewritable candidate uses). */
            foreach_list_typed_reverse(nir_cf_node, node, node, &impl->body) {
               if (node->type != nir_cf_node_block)
                  continue;
               nir_block *block = nir_cf_node_as_block(node);
               if (block == start)
                  break;
               nir_foreach_instr_reverse(instr, block) {
                  nir_def *def = nir_instr_def(instr);
                  if (!def || def->index >= orig_alloc ||
                      !BITSET_TEST(want, def->index))
                     continue;

                  bool ext_use = false;
                  if (instr->type != nir_instr_type_load_const &&
                      instr->type != nir_instr_type_undef) {
                     const bool is_cand = BITSET_TEST(cand_set, def->index);
                     nir_foreach_use_including_if(use, def) {
                        if (is_cand &&
                            is_rewritable_bool_use(use, can_move, orig_alloc))
                           continue;
                        if (nir_src_is_if(use)) {
                           ext_use = true;
                           break;
                        }
                        nir_def *udef = nir_instr_def(nir_src_use_instr(use));
                        if (!udef || udef->index >= orig_alloc ||
                            !BITSET_TEST(want, udef->index)) {
                           ext_use = true;
                           break;
                        }
                     }
                  }

                  if (ext_use) {
                     BITSET_CLEAR(want, def->index);
                     BITSET_SET(blocked, def->index);
                  } else {
                     struct mark_non_start_src_ctx sctx = {
                        .start = start,
                        .bits = want,
                        .alloc = orig_alloc,
                     };
                     nir_foreach_src(instr, mark_non_start_src_cb, &sctx);
                  }
               }
            }

            /* Forward pass: propagate blocked sources to dependent defs. */
            foreach_list_typed(nir_cf_node, node, node, &impl->body) {
               if (node->type != nir_cf_node_block)
                  continue;
               nir_block *block = nir_cf_node_as_block(node);
               if (block == start)
                  continue;
               nir_foreach_instr(instr, block) {
                  nir_def *def = nir_instr_def(instr);
                  if (!def || def->index >= orig_alloc)
                     continue;
                  if (BITSET_TEST(blocked, def->index))
                     continue;
                  struct any_blocked_src_ctx bctx = {
                     .blocked = blocked,
                     .alloc = orig_alloc,
                     .hit = false,
                  };
                  nir_foreach_src(instr, any_blocked_src_cb, &bctx);
                  if (bctx.hit)
                     BITSET_SET(blocked, def->index);
               }
            }

            unsigned new_nh = 0;
            bool shrunk = false;
            for (unsigned m = 0; m < packable_nh; ++m) {
               const unsigned idx = hoist_idx[m];
               if (BITSET_TEST(blocked, arr[idx].def->index)) {
                  shrunk = true;
               } else {
                  hoist_idx[new_nh++] = idx;
               }
            }
            for (unsigned m = packable_nh; m < nh; ++m)
               hoist_idx[new_nh++] = hoist_idx[m];
            nh = new_nh;
            if (!shrunk) {
               clean = true;
               break;
            }
         }

         const unsigned final_nh =
            clean ? ((nh / 32u) * 32u + ((nh % 32u) >= 4u ? (nh % 32u) : 0u))
                  : 0u;
         if (final_nh >= 4u) {
            /* Hoist the exact non-start dependency cone of the packed chunks
             * to nir_after_block_before_jump(start) in forward program order. */
            memset(want, 0, words * sizeof(BITSET_WORD));
            for (unsigned m = 0; m < final_nh; ++m) {
               const struct packable_bool_cand *c = &arr[hoist_idx[m]];
               if (c->instr->block != start)
                  BITSET_SET(want, c->def->index);
            }
            foreach_list_typed_reverse(nir_cf_node, node, node, &impl->body) {
               if (node->type != nir_cf_node_block)
                  continue;
               nir_block *block = nir_cf_node_as_block(node);
               if (block == start)
                  break;
               nir_foreach_instr_reverse(instr, block) {
                  nir_def *def = nir_instr_def(instr);
                  if (!def || def->index >= orig_alloc ||
                      !BITSET_TEST(want, def->index))
                     continue;
                  struct mark_non_start_src_ctx sctx = {
                     .start = start,
                     .bits = want,
                     .alloc = orig_alloc,
                  };
                  nir_foreach_src(instr, mark_non_start_src_cb, &sctx);
               }
            }
            foreach_list_typed(nir_cf_node, node, node, &impl->body) {
               if (node->type != nir_cf_node_block)
                  continue;
               nir_block *block = nir_cf_node_as_block(node);
               if (block == start)
                  continue;
               nir_foreach_instr_safe(instr, block) {
                  nir_def *def = nir_instr_def(instr);
                  if (!def || def->index >= orig_alloc ||
                      !BITSET_TEST(want, def->index))
                     continue;
                  nir_instr_move(nir_after_block_before_jump(start), instr);
               }
            }

            for (unsigned base = 0; base < final_nh; base += 32u) {
               const unsigned batch = MIN2(32u, final_nh - base);
               if (batch < 4u)
                  break;
               nir_builder b =
                  nir_builder_at(nir_after_block_before_jump(start));
               nir_def *word = NULL;
               for (unsigned k = 0; k < batch; ++k) {
                  nir_def *bit =
                     nir_bcsel(&b, arr[hoist_idx[base + k]].def,
                               nir_imm_int(&b, 1u << k), nir_imm_int(&b, 0));
                  word = k == 0 ? bit : nir_ior(&b, word, bit);
               }
               for (unsigned k = 0; k < batch; ++k) {
                  struct packable_bool_cand *c = &arr[hoist_idx[base + k]];
                  nir_foreach_use_including_if_safe(use, c->def) {
                     if (!is_rewritable_bool_use(use, can_move, orig_alloc))
                        continue;
                     nir_block *ublk = src_use_block(use);
                     assert(nir_block_dominates(start, ublk));
                     (void)ublk;
                     if (nir_src_is_if(use)) {
                        b.cursor =
                           nir_before_cf_node(&nir_src_use_if(use)->cf_node);
                     } else {
                        b.cursor = nir_before_instr(nir_src_use_instr(use));
                     }
                     nir_def *unpacked =
                        nir_ine_imm(&b, nir_iand_imm(&b, word, 1u << k), 0);
                     nir_src_rewrite(use, unpacked);
                  }
                  c->packed = true;
               }
               progress = true;
            }
         }
      }
      free(cand_set);
      free(want);
      free(blocked);
      free(hoist_idx);
   }

   /* Pass 2: In-place batch packing for any remaining candidates (e.g., bools
    * used directly inside start_block or depending on multi-use non-start
    * loads). */
   unsigned i = 0;
   while (i < n) {
      if (arr[i].packed) {
         i++;
         continue;
      }
      unsigned min_top = arr[i].min_use_top_pos;
      unsigned min_ord = arr[i].min_use_ord;
      unsigned batch_idx[32];
      unsigned batch = 0;
      batch_idx[batch++] = i;
      unsigned j = i + 1;
      while (j < n && batch < 32u) {
         if (arr[j].packed) {
            j++;
            continue;
         }
         if (!pos_lt(arr[j].def_top_pos, arr[j].def_ord, min_top, min_ord))
            break;
         if (pos_lt(arr[j].min_use_top_pos, arr[j].min_use_ord, min_top,
                    min_ord)) {
            min_top = arr[j].min_use_top_pos;
            min_ord = arr[j].min_use_ord;
         }
         batch_idx[batch++] = j;
         j++;
      }

      if (batch >= 4u) {
         nir_instr *anchor = arr[batch_idx[batch - 1]].instr;
         nir_block *pack_blk = anchor->block;
         nir_builder b = nir_builder_at(nir_after_instr(anchor));
         nir_def *word = NULL;
         for (unsigned k = 0; k < batch; ++k) {
            nir_def *bit =
               nir_bcsel(&b, arr[batch_idx[k]].def, nir_imm_int(&b, 1u << k),
                         nir_imm_int(&b, 0));
            word = k == 0 ? bit : nir_ior(&b, word, bit);
         }

         for (unsigned k = 0; k < batch; ++k) {
            nir_foreach_use_including_if_safe(use, arr[batch_idx[k]].def) {
               if (!is_rewritable_bool_use(use, can_move, orig_alloc))
                  continue;
               nir_block *ublk = src_use_block(use);
               assert(nir_block_dominates(pack_blk, ublk));
               (void)pack_blk;
               (void)ublk;
               if (nir_src_is_if(use)) {
                  b.cursor = nir_before_cf_node(&nir_src_use_if(use)->cf_node);
               } else {
                  b.cursor = nir_before_instr(nir_src_use_instr(use));
               }
               nir_def *unpacked =
                  nir_ine_imm(&b, nir_iand_imm(&b, word, 1u << k), 0);
               nir_src_rewrite(use, unpacked);
            }
            arr[batch_idx[k]].packed = true;
         }
         progress = true;
      }
      i = j;
   }

   util_dynarray_fini(&cands);
   free(blk_top_pos);
   free(can_move);
   free(can_hoist);
   free(def_ord);

   if (progress) {
      nir_progress(true, impl, nir_metadata_control_flow);
      nir_divergence_analysis(nir);
      nir_metadata_require(impl, nir_metadata_block_index);
   }
   return progress;
}

struct live_pressure_add_ctx {
   BITSET_WORD *live;
   BITSET_WORD *live_conv;
   const uint8_t *def_halves;
   const uint8_t *def_kind;
   unsigned alloc;
   unsigned cur_div;
   unsigned cur_conv;
   unsigned added_conv[16];
   unsigned num_added_conv;
};

static bool
live_pressure_add_src_cb(nir_src *src, void *state)
{
   struct live_pressure_add_ctx *ctx = state;
   const unsigned idx = src->ssa->index;
   if (idx < ctx->alloc && ctx->def_kind[idx] != 0u &&
       !BITSET_TEST(ctx->live, idx)) {
      BITSET_SET(ctx->live, idx);
      const unsigned h = ctx->def_halves[idx];
      if (ctx->def_kind[idx] == 2u) {
         ctx->cur_div += h;
      } else {
         ctx->cur_conv += h;
         if (ctx->live_conv)
            BITSET_SET(ctx->live_conv, idx);
         if (ctx->num_added_conv < ARRAY_SIZE(ctx->added_conv))
            ctx->added_conv[ctx->num_added_conv++] = idx;
      }
   }
   return true;
}

static inline bool
is_mixed_pressure_point(unsigned cur_div, unsigned cur_conv)
{
   return cur_div >= 32u && cur_conv >= 16u;
}

static void
or_bitset(BITSET_WORD *dst, const BITSET_WORD *src, unsigned words)
{
   for (unsigned w = 0; w < words; ++w)
      dst[w] |= src[w];
}

/* Compute exact two-tier post-preamble live-set register-pressure sets over
 * main() in O(N), using `stayed_in_main` from the trial nir_opt_preamble() run
 * so already-promoted convergent defs contribute 0 GPR halves to `cur_conv`
 * while still remaining tracked in `live_conv` (protecting peak-live promoted
 * defs against eviction). Only activate when the post-preamble shader has
 * genuine mixed divergent + unpromoted convergent register pressure
 * (cur_div >= 32h, cur_conv >= 16h, total >= 136h): low-pressure shaders,
 * pure-uniform shaders, and purely divergent peaks with tiny remaining
 * convergent live sets are left untouched. */
static void
compute_hot_pressure_defs(nir_shader *nir, const BITSET_WORD *stayed_in_main,
                          unsigned stayed_alloc,
                          struct preamble_weight_ctx *wctx,
                          BITSET_WORD **mid_out, BITSET_WORD **peak_out)
{
   *mid_out = NULL;
   *peak_out = NULL;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return;

   nir_metadata_require(impl, nir_metadata_live_defs |
                                 nir_metadata_block_index);
   const unsigned alloc = impl->ssa_alloc;
   if (alloc == 0 || impl->num_blocks == 0)
      return;

   uint8_t *def_halves = calloc(alloc, sizeof(*def_halves));
   uint8_t *def_kind = calloc(alloc, sizeof(*def_kind));
   uint16_t *block_peak = calloc(impl->num_blocks, sizeof(*block_peak));
   const unsigned words = BITSET_WORDS(alloc);
   BITSET_WORD *live = calloc(words, sizeof(BITSET_WORD));
   BITSET_WORD *live_conv = calloc(words, sizeof(BITSET_WORD));
   if (!def_halves || !def_kind || !block_peak || !live || !live_conv) {
      free(def_halves);
      free(def_kind);
      free(block_peak);
      free(live);
      free(live_conv);
      return;
   }

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def || def->index >= alloc)
            continue;
         if (instr->type == nir_instr_type_load_const ||
             instr->type == nir_instr_type_undef)
            continue;
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_preamble)
            continue;
         if (!def->divergent && instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if ((alu->op == nir_op_fneg || alu->op == nir_op_fabs ||
                 alu->op == nir_op_f2f32) &&
                all_uses_float(&alu->def))
               continue;
         }
         const uint8_t halves =
            def->bit_size == 1
               ? 1u
               : (uint8_t)MIN2((def->bit_size * def->num_components + 15u) / 16u,
                               32u);
         if (def->divergent) {
            def_kind[def->index] = 2u;
            def_halves[def->index] = halves;
         } else {
            def_kind[def->index] = 1u;
            const bool stayed = !stayed_in_main || def->index >= stayed_alloc ||
                                BITSET_TEST(stayed_in_main, def->index);
            def_halves[def->index] = stayed ? halves : 0u;
         }
      }
   }

   unsigned global_peak = 0;
   nir_foreach_block(block, impl) {
      memset(live, 0, words * sizeof(BITSET_WORD));
      unsigned cur_div = 0;
      unsigned cur_conv = 0;
      U_SPARSE_BITSET_FOREACH_SET(&block->live_out, i) {
         if (i < alloc && def_kind[i] != 0u) {
            BITSET_SET(live, i);
            if (def_kind[i] == 2u)
               cur_div += def_halves[i];
            else
               cur_conv += def_halves[i];
         }
      }
      nir_if *nif = nir_block_get_following_if(block);
      if (nif) {
         const unsigned ci = nif->condition.ssa->index;
         if (ci < alloc && def_kind[ci] != 0u && !BITSET_TEST(live, ci)) {
            BITSET_SET(live, ci);
            if (def_kind[ci] == 2u)
               cur_div += def_halves[ci];
            else
               cur_conv += def_halves[ci];
         }
      }
      unsigned bpeak =
         is_mixed_pressure_point(cur_div, cur_conv) ? (cur_div + cur_conv) : 0u;
      nir_foreach_instr_reverse(instr, block) {
         if (instr->type == nir_instr_type_phi)
            break;
         nir_def *def = nir_instr_def(instr);
         if (def && def->index < alloc && BITSET_TEST(live, def->index)) {
            BITSET_CLEAR(live, def->index);
            if (def_kind[def->index] == 2u)
               cur_div -= def_halves[def->index];
            else
               cur_conv -= def_halves[def->index];
         }
         if (def && stayed_in_main && def->index < stayed_alloc &&
             !BITSET_TEST(stayed_in_main, def->index))
            continue;
         struct live_pressure_add_ctx actx = {
            .live = live,
            .live_conv = NULL,
            .def_halves = def_halves,
            .def_kind = def_kind,
            .alloc = alloc,
            .cur_div = cur_div,
            .cur_conv = cur_conv,
         };
         nir_foreach_src(instr, live_pressure_add_src_cb, &actx);
         cur_div = actx.cur_div;
         cur_conv = actx.cur_conv;
         if (is_mixed_pressure_point(cur_div, cur_conv)) {
            const unsigned cur = cur_div + cur_conv;
            if (cur > bpeak)
               bpeak = cur;
         }
      }
      block_peak[block->index] = (uint16_t)MIN2(bpeak, UINT16_MAX);
      if (bpeak > global_peak)
         global_peak = bpeak;
   }

   if (global_peak < 136u) {
      free(def_halves);
      free(def_kind);
      free(block_peak);
      free(live);
      free(live_conv);
      return;
   }

   const unsigned thresh_peak = MAX2(136u, (global_peak * 7u) / 8u);
   const unsigned thresh_mid = MIN2(MAX2(128u, (global_peak * 3u) / 4u), 152u);

   BITSET_WORD *mid = calloc(words, sizeof(BITSET_WORD));
   BITSET_WORD *peak = calloc(words, sizeof(BITSET_WORD));
   if (!mid || !peak) {
      free(mid);
      free(peak);
      free(def_halves);
      free(def_kind);
      free(block_peak);
      free(live);
      free(live_conv);
      return;
   }

   nir_foreach_block(block, impl) {
      if (block_peak[block->index] < thresh_mid)
         continue;

      memset(live, 0, words * sizeof(BITSET_WORD));
      memset(live_conv, 0, words * sizeof(BITSET_WORD));
      unsigned cur_div = 0;
      unsigned cur_conv = 0;
      U_SPARSE_BITSET_FOREACH_SET(&block->live_out, i) {
         if (i < alloc && def_kind[i] != 0u) {
            BITSET_SET(live, i);
            if (def_kind[i] == 2u) {
               cur_div += def_halves[i];
            } else {
               BITSET_SET(live_conv, i);
               cur_conv += def_halves[i];
            }
         }
      }
      nir_if *nif = nir_block_get_following_if(block);
      if (nif) {
         const unsigned ci = nif->condition.ssa->index;
         if (ci < alloc && def_kind[ci] != 0u && !BITSET_TEST(live, ci)) {
            BITSET_SET(live, ci);
            if (def_kind[ci] == 2u) {
               cur_div += def_halves[ci];
            } else {
               BITSET_SET(live_conv, ci);
               cur_conv += def_halves[ci];
            }
         }
      }
      const bool init_mixed = is_mixed_pressure_point(cur_div, cur_conv);
      bool in_mid = init_mixed && (cur_div + cur_conv) >= thresh_mid;
      bool in_peak = init_mixed && (cur_div + cur_conv) >= thresh_peak;
      if (in_mid)
         or_bitset(mid, live_conv, words);
      if (in_peak)
         or_bitset(peak, live_conv, words);

      nir_foreach_instr_reverse(instr, block) {
         if (instr->type == nir_instr_type_phi)
            break;
         nir_def *def = nir_instr_def(instr);
         if (def && def->index < alloc && BITSET_TEST(live, def->index)) {
            BITSET_CLEAR(live, def->index);
            if (def_kind[def->index] == 2u) {
               cur_div -= def_halves[def->index];
            } else {
               BITSET_CLEAR(live_conv, def->index);
               cur_conv -= def_halves[def->index];
            }
         }
         if (def && stayed_in_main && def->index < stayed_alloc &&
             !BITSET_TEST(stayed_in_main, def->index))
            continue;
         struct live_pressure_add_ctx actx = {
            .live = live,
            .live_conv = live_conv,
            .def_halves = def_halves,
            .def_kind = def_kind,
            .alloc = alloc,
            .cur_div = cur_div,
            .cur_conv = cur_conv,
         };
         nir_foreach_src(instr, live_pressure_add_src_cb, &actx);
         cur_div = actx.cur_div;
         cur_conv = actx.cur_conv;

         const bool prev_mid = in_mid;
         const bool prev_peak = in_peak;
         const bool mixed = is_mixed_pressure_point(cur_div, cur_conv);
         const unsigned cur = cur_div + cur_conv;
         in_mid = mixed && cur >= thresh_mid;
         in_peak = mixed && cur >= thresh_peak;

         if (in_mid) {
            if (!prev_mid || actx.num_added_conv == ARRAY_SIZE(actx.added_conv)) {
               or_bitset(mid, live_conv, words);
            } else {
               for (unsigned k = 0; k < actx.num_added_conv; ++k)
                  BITSET_SET(mid, actx.added_conv[k]);
            }
         }
         if (in_peak) {
            if (!prev_peak ||
                actx.num_added_conv == ARRAY_SIZE(actx.added_conv)) {
               or_bitset(peak, live_conv, words);
            } else {
               for (unsigned k = 0; k < actx.num_added_conv; ++k)
                  BITSET_SET(peak, actx.added_conv[k]);
            }
         }
      }
   }

   free(def_halves);
   free(def_kind);
   free(block_peak);
   free(live);
   free(live_conv);

   wctx->hot_pressure_impl = impl;
   wctx->hot_pressure_mid = mid;
   wctx->hot_pressure_peak = peak;
   wctx->hot_pressure_alloc = alloc;
   *mid_out = mid;
   *peak_out = peak;
}

bool
agx_nir_opt_preamble_capped_ex(nir_shader *nir, unsigned *sizes, bool g17p,
                               bool agx3c, bool agx3d, bool soft_fault,
                               unsigned max_general_uniforms,
                               const nir_opt_peephole_select_options *flatten,
                               bool *exceeded_480_out)
{
   bool progress = false;
   bool exceeded_480 = false;
   nir_opt_preamble_options options = preamble_options;
   /* Native M5 compiler specimens leave texture operations in main even
    * for uniform coordinates. Keep their dependent expressions there too;
    * invariant ALU and buffer loads remain eligible for the CProg. */
   options.no_textures = agx3c;
   const bool agx3c_non_g18g = agx3c && !agx3d;
   if (g17p) {
      options.def_size = def_size_agx3;
      /* The G17P uniform fabs cost is not an M5 witness; keep the
       * generic instruction cost there. */
      options.instr_cost_cb = agx3c ? instr_cost_agx3c : instr_cost_g17p;
      options.rewrite_cost_cb = agx3c_non_g18g
                                   ? rewrite_cost_agx3c
                                   : (agx3c ? rewrite_cost_agx3d
                                            : rewrite_cost_g17p);
   }
   /* Reserve four halfwords below the usual 480 for fog constants.
    * Preserve any tighter limit supplied by the caller. */
   const bool fog = g17p && nir->info.stage == MESA_SHADER_COMPUTE &&
                    agx_shader_profile(nir)->kind == AGX_PROFILE_FOG;
   if (fog) {
      options.instr_cost_cb = fog_uniform_cost;
      if (!max_general_uniforms || max_general_uniforms > 476)
         max_general_uniforms = 476;
   }
   /* The AGX3B encoding: the uniform file the preamble fills is the
    * encoding's. */
   const bool agx3b = g17p && !agx3c;
   struct set *branches = NULL;
   struct preamble_weight_ctx weight_ctx = {.loop_branch_cost = 2.0f};
   const bool allow_speculative_stage =
      nir->info.stage == MESA_SHADER_FRAGMENT ||
      nir->info.stage == MESA_SHADER_COMPUTE ||
      nir->info.stage == MESA_SHADER_VERTEX ||
      nir->info.stage == MESA_SHADER_MESH;
   BITSET_WORD *hot_pressure_mid = NULL;
   BITSET_WORD *hot_pressure_peak = NULL;

   if (agx3b) {
      nir_divergence_analysis(nir);
      nir_metadata_require(nir_shader_get_entrypoint(nir),
                           nir_metadata_block_index);
      options.avoid_instr_cb = agx3b_avoid_instr;
      /* On AGX3B, fragment shaders default to 500 general uniform halves when
       * no explicit cap is provided (and 504 on compute/vertex). When main
       * has >= 4 distinct hot loop / repeated 32-bit constants that
       * agx_opt_promote_constants() can fold directly into ALU operands,
       * reserve up to 24 halves below the stage's constant-promotion ceiling
       * (500 for fragment, reserving the 12-half spill/blend tail; 512 for
       * compute/vertex) so saturated preambles do not starve hot constants. */
      options.preamble_storage_size[nir_preamble_class_general] =
         nir->info.stage == MESA_SHADER_FRAGMENT
            ? AGX3B_FRAGMENT_PREAMBLE_LIMIT
            : 504;
      if (max_general_uniforms)
         options.preamble_storage_size[nir_preamble_class_general] =
            MIN2(options.preamble_storage_size[nir_preamble_class_general],
                 max_general_uniforms);
      const unsigned const_reserve = agx3b_promoted_constant_reserve(nir);
      if (const_reserve) {
         const unsigned promote_limit =
            nir->info.stage == MESA_SHADER_FRAGMENT
               ? AGX3B_FRAGMENT_PREAMBLE_LIMIT
               : AGX_NUM_UNIFORMS;
         if (promote_limit > const_reserve) {
            options.preamble_storage_size[nir_preamble_class_general] =
               MIN2(options.preamble_storage_size[nir_preamble_class_general],
                    promote_limit - const_reserve);
         }
      }
      const unsigned eff_limit =
         options.preamble_storage_size[nir_preamble_class_general];
      branches = surviving_branches(nir, &options, sizes, flatten,
                                    eff_limit > 480u ? &exceeded_480 : NULL);
      weight_ctx.branches = branches;
      find_dominant_early_out_guards(nir, &weight_ctx);
      weight_ctx.min_weight = min_execution_weight(nir);
      weight_ctx.loop_branch_cost = agx_profile_loop_branch_cost(nir);
      options.cb_data = &weight_ctx;
   } else if (agx3c) {
      /* Match AGX3B general uniform capacity (500 halves for fragment,
       * reserving the trailing 12 halves below 512 for the fragment epilog
       * tail; 504 halves for compute/vertex) while preserving any caller
       * cap (including the 476-half fog reserve) and reserving room below
       * each stage's uniform ceiling for hot promoted constants. */
      const bool agx3c_expanded_stage =
         nir->info.stage == MESA_SHADER_COMPUTE ||
         nir->info.stage == MESA_SHADER_VERTEX;
      const bool agx3c_const_reserve_stage =
         agx3c_expanded_stage || nir->info.stage == MESA_SHADER_FRAGMENT;
      if (agx3c_expanded_stage)
         options.preamble_storage_size[nir_preamble_class_general] = 504;
      else if (nir->info.stage == MESA_SHADER_FRAGMENT)
         options.preamble_storage_size[nir_preamble_class_general] =
            AGX3B_FRAGMENT_PREAMBLE_LIMIT;
      if (max_general_uniforms)
         options.preamble_storage_size[nir_preamble_class_general] =
            MIN2(options.preamble_storage_size[nir_preamble_class_general],
                 max_general_uniforms);
      if (agx3c_const_reserve_stage) {
         const unsigned const_reserve = agx3b_promoted_constant_reserve(nir);
         const unsigned promote_limit =
            nir->info.stage == MESA_SHADER_FRAGMENT
               ? AGX3B_FRAGMENT_PREAMBLE_LIMIT
               : AGX_NUM_UNIFORMS;
         if (const_reserve && promote_limit > const_reserve) {
            options.preamble_storage_size[nir_preamble_class_general] =
               MIN2(options.preamble_storage_size[nir_preamble_class_general],
                    promote_limit - const_reserve);
         }
      }
      const unsigned eff_limit =
         options.preamble_storage_size[nir_preamble_class_general];
      nir_divergence_analysis(nir);
      options.avoid_instr_cb =
         agx3c_non_g18g ? agx3c_avoid_zero_hi_pack : agx3d_avoid_zero_hi_pack;
      if (agx3c_non_g18g) {
         nir_metadata_require(nir_shader_get_entrypoint(nir),
                              nir_metadata_block_index);
         branches = surviving_branches(nir, &options, sizes, flatten,
                                       eff_limit > 480u ? &exceeded_480 : NULL);
         weight_ctx.branches = branches;
         find_dominant_early_out_guards(nir, &weight_ctx);
         weight_ctx.min_weight = min_execution_weight(nir);
         weight_ctx.loop_branch_cost = agx_profile_loop_branch_cost(nir);
         options.cb_data = &weight_ctx;
      }
   }

   const unsigned eff_limit =
      options.preamble_storage_size[nir_preamble_class_general];
   bool speculative = false;
   struct set *promoted_speculative = NULL;
   /* AGX_ZERO_PAGE_ADDRESS is bound in every VM (agx_device.c), including
    * AGX3C (G17S/M5), so bounds-guarded speculative buffer-descriptor reads
    * in vertex, fragment, compute and mesh shaders can compete directly in
    * preamble allocation across all generations. Promote after
    * surviving_branches() so branch-survival analysis reflects staying loads. */
   if (allow_speculative_stage) {
      promoted_speculative = _mesa_pointer_set_create(NULL);
      speculative = promote_all_speculative_loads(
         nir, &options, soft_fault, promoted_speculative);
      if (!speculative) {
         _mesa_set_destroy(promoted_speculative, NULL);
         promoted_speculative = NULL;
      }
   }
   if (agx3b || agx3c_non_g18g) {
      const unsigned sat_threshold = 16u;
      const unsigned collect_threshold =
         speculative ? UINT_MAX : sat_threshold - 1u;
      /* Re-budgeting saturated preambles around pre-scheduling NIR live peaks
       * targets fragment and compute shaders with long divergent shading
       * bodies; vertex shaders have flat transform/varying-export live sets
       * that collapse under vertex scheduling and suffer when peak ALU evicts
       * constant-buffer vector loads. */
      const bool use_hot_pressure =
         nir->info.stage == MESA_SHADER_FRAGMENT ||
         nir->info.stage == MESA_SHADER_COMPUTE;
      const bool need_stayed = use_hot_pressure || speculative;
      BITSET_WORD *stayed_in_main = NULL;
      unsigned stayed_alloc = 0;
      unsigned cached_free_halves = analyze_preamble_trial(
         nir, &options, sizes, collect_threshold,
         need_stayed ? &stayed_in_main : NULL,
         need_stayed ? &stayed_alloc : NULL);
      if (eff_limit > 480u &&
          cached_free_halves < sat_threshold + (eff_limit - 480u))
         exceeded_480 = true;
      bool saturated = cached_free_halves < sat_threshold;
      if (saturated) {
         bool compacted = false;
         if (count_reclaimable_bitmask_flags(nir) >= 6u) {
            weight_ctx.reclaim_bitmask_flags = true;
            compacted = true;
         }
         if (pack_saturated_preamble_bools(nir)) {
            weight_ctx.reclaim_bitmask_flags = true;
            compacted = true;
         }
         if (compacted) {
            free(stayed_in_main);
            stayed_in_main = NULL;
            stayed_alloc = 0;
            cached_free_halves = analyze_preamble_trial(
               nir, &options, sizes, collect_threshold,
               need_stayed ? &stayed_in_main : NULL,
               need_stayed ? &stayed_alloc : NULL);
            if (eff_limit > 480u &&
                cached_free_halves < sat_threshold + (eff_limit - 480u))
               exceeded_480 = true;
            saturated = cached_free_halves < sat_threshold;
         }
         if (saturated && use_hot_pressure && stayed_in_main) {
            compute_hot_pressure_defs(nir, stayed_in_main, stayed_alloc,
                                      &weight_ctx, &hot_pressure_mid,
                                      &hot_pressure_peak);
            if (speculative && (hot_pressure_mid || hot_pressure_peak)) {
               free(stayed_in_main);
               stayed_in_main = NULL;
               stayed_alloc = 0;
               analyze_preamble_trial(nir, &options, sizes, UINT_MAX,
                                      &stayed_in_main, &stayed_alloc);
            }
         }
      }
      if (speculative && stayed_in_main) {
         speculative = prune_stayed_speculative_loads(
            nir, promoted_speculative, stayed_in_main, stayed_alloc);
      }
      free(stayed_in_main);
   } else if (speculative) {
      BITSET_WORD *stayed_in_main = NULL;
      unsigned stayed_alloc = 0;
      const unsigned free_halves = analyze_preamble_trial(
         nir, &options, sizes, UINT_MAX, &stayed_in_main, &stayed_alloc);
      if (eff_limit > 480u && free_halves < (eff_limit - 480u))
         exceeded_480 = true;
      if (stayed_in_main) {
         speculative = prune_stayed_speculative_loads(
            nir, promoted_speculative, stayed_in_main, stayed_alloc);
      }
      free(stayed_in_main);
   }

   NIR_PASS(progress, nir, nir_opt_preamble, &options, sizes);

   if (speculative) {
      nir_function_intrinsics_pass(nir_shader_get_entrypoint(nir),
                                   disallow_speculative_load, nir_metadata_all,
                                   promoted_speculative);
      if (progress) {
         nir_function_intrinsics_pass(nir_shader_get_preamble(nir),
                                      guard_speculative_load,
                                      nir_metadata_control_flow, &soft_fault);
      }
   }
   _mesa_set_destroy(promoted_speculative, NULL);

   if (progress) {
      agx_nir_merge_preamble_same_cond_ifs(nir);
      export_reduced_bounds(
         nir, &sizes[nir_preamble_class_general],
         options.preamble_storage_size[nir_preamble_class_general]);
   }
   if (eff_limit > 480u && sizes[nir_preamble_class_general] > 480u)
      exceeded_480 = true;
   if (exceeded_480_out)
      *exceeded_480_out = exceeded_480;

   if (progress && g17p)
      NIR_PASS(_, nir, agx_nir_export_select_flags_as_halves, false);
   if (progress && agx3c_non_g18g)
      NIR_PASS(_, nir, widen_agx3c_branch_flag_exports);
   if (progress && g17p && !agx3c)
      NIR_PASS(_, nir, widen_half_exports);

   struct preamble_image heap[512];
   memset(heap, ~0, sizeof(heap));

   if (progress) {
      nir_function_intrinsics_pass(nir_shader_get_preamble(nir),
                                   lower_store_preamble,
                                   nir_metadata_control_flow, heap);
   }

   NIR_PASS(progress, nir, nir_shader_intrinsics_pass, lower_preamble,
            nir_metadata_control_flow, heap);

   _mesa_set_destroy(branches, NULL);
   free(hot_pressure_mid);
   free(hot_pressure_peak);
   return progress;
}

bool
agx_nir_opt_preamble_capped(nir_shader *nir, unsigned *sizes, bool g17p,
                            bool agx3c, bool agx3d, bool soft_fault,
                            unsigned max_general_uniforms,
                            const nir_opt_peephole_select_options *flatten)
{
   return agx_nir_opt_preamble_capped_ex(nir, sizes, g17p, agx3c, agx3d,
                                         soft_fault, max_general_uniforms,
                                         flatten, NULL);
}

bool
agx_nir_opt_preamble_ex(nir_shader *nir, unsigned *sizes, bool g17p,
                        bool agx3c, bool agx3d,
                        const nir_opt_peephole_select_options *flatten)
{
   return agx_nir_opt_preamble_capped(nir, sizes, g17p, agx3c, agx3d, false, 0,
                                      flatten);
}

bool
agx_nir_opt_preamble(nir_shader *nir, unsigned *sizes, bool g17p,
                     bool agx3c,
                     const nir_opt_peephole_select_options *flatten)
{
   return agx_nir_opt_preamble_capped(nir, sizes, g17p, agx3c, false, false, 0,
                                      flatten);
}

/* General preamble exports are read through load_preamble, or implicitly as
 * the base of a bindless image/sampler token. Image/sampler-class exports use
 * separate native state and are deliberately left alone.
 */
/*
 * Cancel double sign flips across the preamble boundary: if the constant
 * program stores `fneg(x)` into a general scalar uniform slot and every read
 * of that slot only negates (or takes `fabs` of) it, store `x` directly and
 * drop the main-program `fneg`s. Sign-bit negation is exact in IEEE-754 for
 * all bit patterns including signed zeros, infinities, and NaNs.
 */
bool
agx_nir_cancel_preamble_fneg(nir_shader *nir, unsigned reserved)
{
   if (!nir_shader_get_entrypoint(nir)->preamble)
      return false;

   nir_function_impl *pre = nir_shader_get_preamble(nir);
   if (exec_list_length(&pre->body) != 1)
      return false;

   nir_intrinsic_instr *stores[512] = {NULL};
   uint8_t store_count[512] = {0};
   nir_block *pre_block = nir_start_block(pre);

   nir_foreach_instr(instr, pre_block) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_store_preamble ||
          nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
         continue;

      const unsigned base = nir_intrinsic_base(intr);
      const nir_def *val = intr->src[0].ssa;
      const unsigned size = MAX2(val->bit_size, 16) * val->num_components / 16;
      if (base >= ARRAY_SIZE(stores) || size > ARRAY_SIZE(stores) - base)
         return false;
      for (unsigned h = 0; h < size; ++h) {
         if (store_count[base + h] < UINT8_MAX)
            store_count[base + h]++;
         stores[base + h] = intr;
      }
   }

   bool candidate[512] = {false};
   bool any_candidate = false;
   nir_foreach_instr(instr, pre_block) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_store_preamble ||
          nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
         continue;

      const unsigned base = nir_intrinsic_base(intr);
      nir_def *val = intr->src[0].ssa;
      if (base < reserved || val->num_components != 1 ||
          (val->bit_size != 16 && val->bit_size != 32))
         continue;

      const unsigned size = val->bit_size / 16;
      if (base + size > ARRAY_SIZE(stores))
         continue;

      bool unique = true;
      for (unsigned h = 0; h < size; ++h) {
         if (store_count[base + h] != 1)
            unique = false;
      }
      if (!unique)
         continue;

      nir_instr *val_instr = nir_def_instr(val);
      if (val_instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *fneg = nir_instr_as_alu(val_instr);
      if (fneg->op != nir_op_fneg || fneg->src[0].src.ssa->num_components != 1 ||
          fneg->src[0].src.ssa->bit_size != val->bit_size ||
          fneg->src[0].swizzle[0] != 0)
         continue;

      candidate[base] = true;
      any_candidate = true;
   }

   if (!any_candidate)
      return false;

   unsigned fneg_uses[512] = {0};
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_bindless_image_agx ||
                intr->intrinsic == nir_intrinsic_bindless_sampler_agx) {
               const unsigned base = nir_intrinsic_desc_set(intr);
               for (unsigned h = 0; h < 4 && base + h < ARRAY_SIZE(stores); ++h) {
                  if (stores[base + h])
                     candidate[nir_intrinsic_base(stores[base + h])] = false;
               }
               continue;
            }
            if (intr->intrinsic != nir_intrinsic_load_preamble ||
                nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
               continue;

            const unsigned base = nir_intrinsic_base(intr);
            const unsigned size =
               MAX2(intr->def.bit_size, 16) * intr->def.num_components / 16;
            if (base >= ARRAY_SIZE(stores) || size > ARRAY_SIZE(stores) - base)
               return false;

            nir_intrinsic_instr *st = stores[base];
            bool exact_match = st != NULL && nir_intrinsic_base(st) == base &&
                               intr->def.num_components == 1 &&
                               intr->def.bit_size == st->src[0].ssa->bit_size &&
                               size == st->src[0].ssa->bit_size / 16;

            if (!exact_match) {
               for (unsigned h = 0; h < size; ++h) {
                  if (stores[base + h])
                     candidate[nir_intrinsic_base(stores[base + h])] = false;
               }
               continue;
            }

            if (!candidate[base])
               continue;

            if (impl == pre) {
               candidate[base] = false;
               continue;
            }

            nir_foreach_use_including_if(use, &intr->def) {
               if (nir_src_is_if(use) ||
                   nir_src_use_instr(use)->type != nir_instr_type_alu) {
                  candidate[base] = false;
                  break;
               }
               nir_alu_instr *use_alu = nir_instr_as_alu(nir_src_use_instr(use));
               if ((use_alu->op != nir_op_fneg && use_alu->op != nir_op_fabs) ||
                   use_alu->def.num_components != 1 ||
                   use_alu->def.bit_size != intr->def.bit_size ||
                   use_alu->src[0].swizzle[0] != 0) {
                  candidate[base] = false;
                  break;
               }
               if (use_alu->op == nir_op_fneg)
                  fneg_uses[base]++;
            }
         }
      }
   }

   bool progress = false;
   for (unsigned base = reserved; base < ARRAY_SIZE(stores); ++base) {
      if (!candidate[base] || !fneg_uses[base])
         continue;
      nir_intrinsic_instr *st = stores[base];
      nir_alu_instr *pre_fneg = nir_instr_as_alu(nir_def_instr(st->src[0].ssa));
      nir_src_rewrite(&st->src[0], pre_fneg->src[0].src.ssa);
      progress = true;
   }

   if (!progress)
      return false;

   nir_progress(true, pre, nir_metadata_control_flow);

   nir_foreach_function_impl(impl, nir) {
      if (impl == pre)
         continue;

      bool impl_progress = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *use_alu = nir_instr_as_alu(instr);
            if (use_alu->op != nir_op_fneg)
               continue;
            nir_instr *src_instr = nir_def_instr(use_alu->src[0].src.ssa);
            if (src_instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(src_instr);
            if (intr->intrinsic != nir_intrinsic_load_preamble ||
                nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
               continue;

            const unsigned base = nir_intrinsic_base(intr);
            if (base < reserved || base >= ARRAY_SIZE(stores) ||
                !candidate[base] || !fneg_uses[base])
               continue;

            nir_def_rewrite_uses(&use_alu->def, &intr->def);
            nir_instr_remove(&use_alu->instr);
            impl_progress = true;
         }
      }

      if (impl_progress)
         nir_progress(true, impl, nir_metadata_control_flow);
      else
         nir_no_progress(impl);
   }

   return true;
}

bool
agx_nir_remove_unused_preamble_exports(nir_shader *nir, unsigned reserved)
{
   if (!nir_shader_get_entrypoint(nir)->preamble)
      return false;

   bool read[512] = {false};
   for (unsigned h = 0; h < MIN2(reserved, ARRAY_SIZE(read)); h++)
      read[h] = true;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            unsigned base, size;
            if (intr->intrinsic == nir_intrinsic_load_preamble &&
                nir_intrinsic_preamble_class(intr) == nir_preamble_class_general) {
               base = nir_intrinsic_base(intr);
               size = MAX2(intr->def.bit_size, 16) * intr->def.num_components / 16;
            } else if (intr->intrinsic == nir_intrinsic_bindless_image_agx ||
                       intr->intrinsic == nir_intrinsic_bindless_sampler_agx) {
               base = nir_intrinsic_desc_set(intr);
               size = 4;
            } else {
               continue;
            }
            if (base >= ARRAY_SIZE(read) || size > ARRAY_SIZE(read) - base)
               return false;
            for (unsigned h = 0; h < size; h++)
               read[base + h] = true;
         }
      }
   }

   bool progress = false;
   nir_function_impl *impl = nir_shader_get_preamble(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_preamble ||
             nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
            continue;
         unsigned base = nir_intrinsic_base(intr);
         nir_def *value = intr->src[0].ssa;
         unsigned size = MAX2(value->bit_size, 16) * value->num_components / 16;
         if (base >= ARRAY_SIZE(read) || size > ARRAY_SIZE(read) - base)
            continue;
         bool live = false;
         for (unsigned h = 0; h < size; h++)
            live |= read[base + h];
         if (!live) {
            nir_instr_remove(instr);
            progress = true;
         }
      }
   }
   nir_foreach_function_impl(other, nir) {
      nir_progress(other == impl && progress, other, nir_metadata_control_flow);
   }
   return progress;
}

/* Native CProgs export a whole uniform word. When its two live halves are
 * assigned in different control-flow blocks, defer only that pair's exports
 * until the preamble finishes. Locals lowered to SSA preserve each path's
 * last assignment, with undef on paths which never write a half. The pack
 * preserves the defined neighbor even on such a path; do not initialize the
 * unwritten half or change any main-program load or uniform allocation.
 */
bool
agx_nir_coalesce_preamble_half_exports(nir_shader *nir, unsigned reserved,
                                     unsigned allocated)
{
   if (!nir_shader_get_entrypoint(nir)->preamble)
      return false;
   nir_function_impl *impl = nir_shader_get_preamble(nir);

   if (reserved >= allocated || allocated > 512)
      return false;

   bool written[512] = {false};
   bool blocked[256] = {false};
   nir_block *first_block[256] = {NULL};
   bool cross_block[256] = {false};
   for (unsigned h = 0; h < MIN2(reserved, ARRAY_SIZE(written)); h++)
      blocked[h / 2] = true;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_jump) {
            nir_jump_type type = nir_instr_as_jump(instr)->type;
            if (type != nir_jump_break && type != nir_jump_continue)
               return false;
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         unsigned base, size;
         if (intr->intrinsic == nir_intrinsic_store_preamble) {
            if (nir_intrinsic_preamble_class(intr) !=
                nir_preamble_class_general)
               continue;
            nir_def *value = intr->src[0].ssa;
            base = nir_intrinsic_base(intr);
            size = MAX2(value->bit_size, 16) * value->num_components / 16;
            if (base >= ARRAY_SIZE(written) ||
                size > ARRAY_SIZE(written) - base)
               return false;
            if (value->num_components == 1 &&
                (value->bit_size == 1 || value->bit_size == 16)) {
               written[base] = true;
               if (first_block[base / 2] && first_block[base / 2] != block)
                  cross_block[base / 2] = true;
               else
                  first_block[base / 2] = block;
               continue;
            }
         } else if (intr->intrinsic == nir_intrinsic_load_preamble &&
                    nir_intrinsic_preamble_class(intr) ==
                       nir_preamble_class_general) {
            base = nir_intrinsic_base(intr);
            size = MAX2(intr->def.bit_size, 16) * intr->def.num_components / 16;
         } else if (intr->intrinsic == nir_intrinsic_bindless_image_agx ||
                    intr->intrinsic == nir_intrinsic_bindless_sampler_agx) {
            base = nir_intrinsic_desc_set(intr);
            size = 4;
         } else {
            /* Do not move exports through an unaccounted-for side effect. */
            if (!(nir_intrinsic_infos[intr->intrinsic].flags &
                  NIR_INTRINSIC_CAN_ELIMINATE))
               return false;
            continue;
         }
         if (base >= ARRAY_SIZE(written) || size > ARRAY_SIZE(written) - base)
            return false;
         for (unsigned h = 0; h < size; h++)
            blocked[(base + h) / 2] = true;
      }
   }

   nir_variable *halves[512] = {NULL};
   bool progress = false;
   for (unsigned base = 0; base < ARRAY_SIZE(written); base += 2) {
      if (base < reserved || base + 1 >= allocated || blocked[base / 2] ||
          !cross_block[base / 2] || !written[base] || !written[base + 1])
         continue;
      for (unsigned h = 0; h < 2; h++)
         halves[base + h] = nir_local_variable_create(
            impl, glsl_uint16_t_type(), "preamble_half");
      progress = true;
   }
   if (!progress)
      return false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_preamble ||
             nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
            continue;
         unsigned base = nir_intrinsic_base(intr);
         if (!halves[base])
            continue;
         nir_builder b = nir_builder_at(nir_before_instr(instr));
         nir_def *value = intr->src[0].ssa;
         /* AGX represents scalar NIR booleans as the half values 0 or 1. */
         if (value->bit_size == 1)
            value = nir_bcsel(&b, value, nir_imm_intN_t(&b, 1, 16),
                              nir_imm_intN_t(&b, 0, 16));
         nir_store_var(&b, halves[base], value, 1);
         nir_instr_remove(instr);
      }
   }
   nir_builder b = nir_builder_at(nir_after_impl(impl));
   for (unsigned base = 0; base < ARRAY_SIZE(halves); base += 2) {
      if (!halves[base])
         continue;
      nir_def *pair =
         nir_pack_32_2x16_split(&b, nir_load_var(&b, halves[base]),
                                nir_load_var(&b, halves[base + 1]));
      nir_store_preamble(&b, pair, .base = base,
                         .preamble_class = nir_preamble_class_general);
   }
   nir_progress(true, impl, nir_metadata_control_flow);
   nir_lower_vars_to_ssa(nir);
   return true;
}


static unsigned
if_depth(const nir_instr *instr)
{
   unsigned depth = 0;
   for (nir_cf_node *n = instr->block->cf_node.parent; n; n = n->parent)
      depth += n->type == nir_cf_node_if;
   return depth;
}

/* If this 64-bit value is a sample's texture or sampler handle, or with
 * load_bases a load's base address, the least if-nesting depth of those uses;
 * otherwise UINT_MAX.
 */
static unsigned
sample_handle_depth(const nir_def *def, bool load_bases, bool store_bases)
{
   unsigned depth = UINT_MAX;
   if (def->bit_size != 64 || def->num_components != 1)
      return depth;

   nir_foreach_use(use, def) {
      nir_instr *parent = nir_src_use_instr(use);
      if (parent->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(parent);
         if (load_bases && use == &intr->src[0] &&
             (intr->intrinsic == nir_intrinsic_load_constant_agx ||
              intr->intrinsic == nir_intrinsic_load_agx))
            depth = MIN2(depth, if_depth(parent));
         if (store_bases &&
             ((use == &intr->src[1] &&
               intr->intrinsic == nir_intrinsic_store_agx) ||
              (use == &intr->src[0] &&
               (intr->intrinsic == nir_intrinsic_global_atomic_agx ||
                intr->intrinsic == nir_intrinsic_global_atomic_swap_agx))))
            depth = MIN2(depth, if_depth(parent));
         continue;
      }
      if (parent->type != nir_instr_type_tex)
         continue;
      nir_tex_instr *tex = nir_instr_as_tex(parent);
      const unsigned s = (nir_tex_src *)use - tex->src;
      switch (tex->src[s].src_type) {
      case nir_tex_src_texture_offset:
      case nir_tex_src_texture_handle:
      case nir_tex_src_sampler_offset:
      case nir_tex_src_sampler_handle:
         depth = MIN2(depth, if_depth(parent));
         break;
      default:
         break;
      }
   }
   return depth;
}

/* How much a value the main program reads from a uniform would gain from
 * being in the low uniform file as a flag: as a branch condition the
 * uniform/immediate compare reads it in place there (with `branches`), and
 * as a select condition the uniform compare-select does (with `selects`).
 * Either form compares against a small constant, so a compare of the value
 * against one folds into it too. Uses in a loop count for every iteration
 * they stand for.
 */
static unsigned
flag_use_weight(const nir_def *def, bool branches, bool selects,
                bool reg_cmp_flags, bool through_compare)
{
   unsigned weight = 0;
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use)) {
         if (branches) {
            nir_if *nif = nir_src_use_if(use);
            weight += in_loop(nir_cf_node_as_block(
                         nir_cf_node_prev(&nif->cf_node))) ? 8 : 1;
         }
         continue;
      }

      nir_instr *parent = nir_src_use_instr(use);
      if (parent->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(parent);
      if (reg_cmp_flags && alu->op == nir_op_mov && through_compare &&
          alu->def.num_components == 1 && alu->def.bit_size <= 32) {
         weight +=
            flag_use_weight(&alu->def, branches, selects, reg_cmp_flags, true);
         continue;
      }
      if (alu->op == nir_op_bcsel) {
         if (selects && use == &alu->src[0].src)
            weight += in_loop(parent->block) ? 8 : 1;
         continue;
      }
      if (!through_compare || nir_op_infos[alu->op].num_inputs != 2 ||
          alu->def.bit_size != 1)
         continue;

      const unsigned other = use == &alu->src[0].src ? 1 : 0;
      if (!nir_src_is_const(alu->src[other].src)) {
         /* AGX3C native reg/uniform CF compare (`if_icmp r32, u32`) reads
          * aligned 32-bit low uniforms without a copy. */
         if (reg_cmp_flags && branches && def->bit_size == 32 &&
             alu->src[other].src.ssa->bit_size == 32 &&
             (alu->op == nir_op_ieq || alu->op == nir_op_ine ||
              alu->op == nir_op_ilt || alu->op == nir_op_ige ||
              alu->op == nir_op_ult || alu->op == nir_op_uge))
            weight += flag_use_weight(&alu->def, branches, false,
                                      reg_cmp_flags, false);
         continue;
      }
      const nir_alu_type type = nir_alu_type_get_base_type(
         nir_op_infos[alu->op].input_types[other]);
      const uint64_t bits = nir_src_comp_as_uint(
         alu->src[other].src, alu->src[other].swizzle[0]);
      const bool small =
         type == nir_type_float ? (bits << 1) == 0
                                : (type == nir_type_int ||
                                   type == nir_type_uint) && bits <= 255;
      if (small)
         weight +=
            flag_use_weight(&alu->def, branches, selects, reg_cmp_flags, false);
   }
   return weight;
}

/* Highest uniform half a flag may occupy for the forms above. */
#define AGX3_FLAG_LOW_FILE_END 256

struct preamble_slot {
   uint16_t base, size, align, pad_size;
   bool handle;
   unsigned depth; /* least if-depth of a sample using it as a handle */
   unsigned flag;  /* flag_use_weight() of its reads */
   uint16_t new_base;
};

static int
find_slot(struct preamble_slot *slots, unsigned n, unsigned half)
{
   for (unsigned i = 0; i < n; ++i) {
      if (half >= slots[i].base && half < slots[i].base + slots[i].size)
         return i;
   }
   return -1;
}

/*
 * nir_opt_preamble lays general exports out by benefit, so bindless texture
 * and sampler handles of a shader with many exports can land above the range
 * a sample reads directly, and each sample then copies its handles into
 * registers first. With load_bases, G17P device loads count too: they read
 * their base from the same range, and a base above it costs two copies per
 * load. Move every export that is used as a handle to the bottom of the general
 * range [reserved, exports_end), keeping the others in order behind them.
 * Uniforms from exports_end to the allocated size, if any, are copied in by the
 * launch and stay where they are. Updates the allocated size when alignment
 * grows the layout, or shrinks a saturated layout (allocated >= file_limit) to
 * reclaim holes when no launch-copied uniforms sit above exports_end.
 */
bool
agx_nir_place_preamble_handles_low(nir_shader *nir, unsigned reserved,
                                   unsigned exports_end,
                                   unsigned *allocated_inout,
                                   unsigned max_allocated, bool load_bases,
                                   bool store_bases, bool branch_flags,
                                   bool select_flags, bool reg_cmp_flags)
{
   const unsigned allocated = *allocated_inout;
   if (!nir_shader_get_entrypoint(nir)->preamble || allocated > 512 ||
       exports_end > allocated)
      return false;
   const unsigned file_limit = MIN2(max_allocated, 512u);
   const unsigned limit = exports_end < allocated ? exports_end : file_limit;

   struct preamble_slot slots[512];
   /* Index by half, including interior reads of vector exports. The
    * storage is bounded by the uniform file, independent of shader size.
    */
   int16_t owner[AGX_NUM_UNIFORMS];
   memset(owner, -1, sizeof(owner));
   bool any_high_handle = false, any_high_flag = false;

   /* Every general export is one slot, sized and aligned like its value. */
   nir_function_impl *preamble = nir_shader_get_preamble(nir);
   nir_foreach_block(block, preamble) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_preamble ||
             nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
            continue;
         const nir_def *value = intr->src[0].ssa;
         const unsigned base = nir_intrinsic_base(intr);
         const unsigned align = MAX2(value->bit_size, 16) / 16;
         const unsigned size = align * value->num_components;
         /* A lone half is written as a 32-bit copy whose other half must be
          * padding (agx3_pack_binary), so it keeps its pair to itself. */
         const unsigned slot_align = MAX2(align, 2);
         const unsigned slot_size = ALIGN_POT(size, 2);
         if (base < reserved || base >= exports_end || size > exports_end - base)
            return false;

         const int s = owner[base];
         if (s >= 0) {
            /* The same slot written again (one value per branch). */
            if (slots[s].base != base || slots[s].size != size)
               return false;
            continue;
         }
         for (unsigned h = base; h < base + size; ++h) {
            if (owner[h] >= 0)
               return false;
            owner[h] = base;
         }
         slots[base] = (struct preamble_slot){
            .base = base, .size = size, .align = slot_align,
            .pad_size = slot_size, .depth = UINT_MAX};
      }
   }

   /* Every read must fall inside one slot; handles are four aligned halves. */
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            unsigned base, size;
            unsigned depth = UINT_MAX, flag = 0;
            if (intr->intrinsic == nir_intrinsic_load_preamble &&
                nir_intrinsic_preamble_class(intr) ==
                   nir_preamble_class_general) {
               base = nir_intrinsic_base(intr);
               size = MAX2(intr->def.bit_size, 16) * intr->def.num_components / 16;
               depth = sample_handle_depth(&intr->def, load_bases, store_bases);
               if ((reg_cmp_flags || intr->def.num_components == 1) &&
                   intr->def.bit_size <= 32 &&
                   (branch_flags || select_flags))
                  flag = flag_use_weight(&intr->def, branch_flags,
                                         select_flags, reg_cmp_flags, true);
            } else if (intr->intrinsic == nir_intrinsic_bindless_image_agx ||
                       intr->intrinsic == nir_intrinsic_bindless_sampler_agx) {
               base = nir_intrinsic_desc_set(intr);
               size = 4;
               depth = if_depth(&intr->instr);
            } else {
               continue;
            }
            if (base < reserved || base >= exports_end)
               continue;
            const int s = owner[base];
            if (s < 0 || base + size > slots[s].base + slots[s].size)
               return false;
            if (depth != UINT_MAX) {
               if (base != slots[s].base || slots[s].size != 4)
                  return false;
               slots[s].handle = true;
               slots[s].align = 4;
               slots[s].depth = MIN2(slots[s].depth, depth);
               any_high_handle |= base > AGX3_SMP_HANDLE_MAX_HALF;
            }
            if (flag) {
               slots[s].flag += flag;
               any_high_flag |= slots[s].base + slots[s].pad_size >
                                AGX3_FLAG_LOW_FILE_END;
            }
         }
      }
   }

   if (!any_high_handle && !any_high_flag)
      return false;

   /* Compact in ascending base order to preserve the original benefit
    * order. Each destination index is at or below the source base.
    */
   unsigned n = 0;
   for (unsigned base = reserved; base < exports_end; ++base) {
      if (owner[base] != (int)base)
         continue;
      slots[n] = slots[base];
      for (unsigned h = base; h < base + slots[n].size; ++h)
         owner[h] = n;
      n++;
   }

   /* Handles first (least conditional first), then flags (most used first),
    * then 2-aligned non-priority slots in original benefit order (keeping hot
    * 32-bit operands in the low uniform file), and finally 4-aligned
    * non-priority slots (such as 64-bit load bases that read across u0..u508).
    * Grouping 4-aligned slots together eliminates interleaved alignment padding
    * that would otherwise grow saturated preambles past limit. */
   unsigned max_depth = 0;
   for (unsigned i = 0; i < n; ++i) {
      if (slots[i].handle)
         max_depth = MAX2(max_depth, slots[i].depth);
   }

   uint16_t handles[512], flags[512], rest4[512], rest2[512];
   unsigned n_handles = 0, n_flags = 0, n_rest4 = 0, n_rest2 = 0;
   for (unsigned depth = 0; depth <= max_depth; ++depth) {
      for (unsigned i = 0; i < n; ++i) {
         if (slots[i].handle && slots[i].depth == depth)
            handles[n_handles++] = i;
      }
   }
   for (unsigned i = 0; i < n; ++i) {
      if (slots[i].handle || !slots[i].flag)
         continue;
      unsigned at = n_flags++;
      while (at > 0 && slots[flags[at - 1]].flag < slots[i].flag) {
         flags[at] = flags[at - 1];
         --at;
      }
      flags[at] = i;
   }
   for (unsigned i = 0; i < n; ++i) {
      if (slots[i].handle || slots[i].flag)
         continue;
      if (slots[i].align >= 4)
         rest4[n_rest4++] = i;
      else
         rest2[n_rest2++] = i;
   }

   bool used[512] = {false};
   uint16_t order[512];
   unsigned placed = 0;
   unsigned cur = ALIGN_POT(reserved, 2);

   /* If reserved ends at 2 mod 4 and handles exist, pull one odd-pair slot
    * ahead of handles to avoid a 2-half alignment gap. */
   if ((cur & 2) && n_handles > 0) {
      int pick = -1;
      for (unsigned i = 0; i < n_flags; ++i) {
         if (slots[flags[i]].align == 2 && (slots[flags[i]].pad_size & 2)) {
            pick = flags[i];
            break;
         }
      }
      if (pick < 0) {
         for (unsigned i = 0; i < n_rest2; ++i) {
            if (slots[rest2[i]].pad_size & 2) {
               pick = rest2[i];
               break;
            }
         }
      }
      if (pick >= 0) {
         used[pick] = true;
         order[placed++] = pick;
         cur += slots[pick].pad_size;
      }
   }

   for (unsigned i = 0; i < n_handles; ++i) {
      const uint16_t idx = handles[i];
      used[idx] = true;
      order[placed++] = idx;
      cur = ALIGN_POT(cur, slots[idx].align) + slots[idx].pad_size;
   }

   int last_odd_flag_pos = -1;
   for (unsigned i = 0; i < n_flags; ++i) {
      const uint16_t idx = flags[i];
      if (used[idx])
         continue;
      if (slots[idx].align >= 4 && (cur & 2)) {
         for (unsigned j = 0; j < n_rest2; ++j) {
            const uint16_t ridx = rest2[j];
            if (!used[ridx] && (slots[ridx].pad_size & 2)) {
               used[ridx] = true;
               order[placed++] = ridx;
               cur += slots[ridx].pad_size;
               break;
            }
         }
      }
      if (slots[idx].align >= 4)
         last_odd_flag_pos = -1;
      else if (slots[idx].pad_size & 2)
         last_odd_flag_pos = (int)placed;
      used[idx] = true;
      order[placed++] = idx;
      cur = ALIGN_POT(cur, slots[idx].align) + slots[idx].pad_size;
   }

   int last_odd_rest2_pos = -1;
   for (unsigned i = 0; i < n_rest2; ++i) {
      const uint16_t idx = rest2[i];
      if (used[idx])
         continue;
      if (slots[idx].pad_size & 2)
         last_odd_rest2_pos = (int)placed;
      used[idx] = true;
      order[placed++] = idx;
      cur += slots[idx].pad_size;
   }

   /* If rest4 would start at 2 mod 4, defer the single lowest-priority
    * odd-pair rest2 slot (or flag, only if needed to avoid overflow) until
    * after rest4 so rest4 starts 4-half aligned with zero padding. */
   int deferred_slot = -1;
   if (n_rest4 > 0 && (cur & 2)) {
      if (last_odd_rest2_pos >= 0) {
         deferred_slot = order[last_odd_rest2_pos];
         for (unsigned p = (unsigned)last_odd_rest2_pos; p + 1 < placed; ++p)
            order[p] = order[p + 1];
         placed--;
         cur -= slots[deferred_slot].pad_size;
      } else if (last_odd_flag_pos >= 0) {
         unsigned rest4_sum = 0;
         for (unsigned i = 0; i < n_rest4; ++i)
            rest4_sum += slots[rest4[i]].pad_size;
         if (ALIGN_POT(cur, 4) + rest4_sum > limit) {
            deferred_slot = order[last_odd_flag_pos];
            for (unsigned p = (unsigned)last_odd_flag_pos; p + 1 < placed; ++p)
               order[p] = order[p + 1];
            placed--;
            cur -= slots[deferred_slot].pad_size;
         }
      }
   }

   for (unsigned i = 0; i < n_rest4; ++i) {
      const uint16_t idx = rest4[i];
      used[idx] = true;
      order[placed++] = idx;
      cur = ALIGN_POT(cur, slots[idx].align) + slots[idx].pad_size;
   }
   if (deferred_slot >= 0) {
      order[placed++] = (uint16_t)deferred_slot;
      cur += slots[deferred_slot].pad_size;
   }
   assert(placed == n);

   unsigned next = reserved;
   for (unsigned k = 0; k < n; ++k) {
      struct preamble_slot *slot = &slots[order[k]];
      next = ALIGN_POT(next, slot->align);
      slot->new_base = next;
      next += slot->pad_size;
   }
   if (next > limit) {
      /* Even zero-waste repacking exceeded limit (for example, uncoalesced
       * 1-half slots whose rounded pad_size exceeds exports_end). Fall back
       * to zero-growth in-place swaps of high handles/flags with low
       * same-size non-priority slots. */
      for (unsigned i = 0; i < n; ++i)
         slots[i].new_base = slots[i].base;
      bool swapped_any = false;
      bool swapped[512] = {false};
      for (unsigned i = 0; i < n_handles; ++i) {
         const uint16_t hi = handles[i];
         if (slots[hi].base <= AGX3_SMP_HANDLE_MAX_HALF)
            continue;
         for (unsigned j = 0; j < n; ++j) {
            if (swapped[j] || slots[j].handle || slots[j].flag)
               continue;
            if (slots[j].base <= AGX3_SMP_HANDLE_MAX_HALF &&
                slots[j].size == slots[hi].size &&
                slots[j].pad_size == slots[hi].pad_size &&
                (slots[j].base % slots[hi].align) == 0 &&
                (slots[hi].base % slots[j].align) == 0) {
               const uint16_t tmp = slots[hi].new_base;
               slots[hi].new_base = slots[j].new_base;
               slots[j].new_base = tmp;
               swapped[j] = true;
               swapped_any = true;
               break;
            }
         }
      }
      for (unsigned i = 0; i < n_flags; ++i) {
         const uint16_t fi = flags[i];
         if (slots[fi].base + slots[fi].pad_size <= AGX3_FLAG_LOW_FILE_END)
            continue;
         for (unsigned j = 0; j < n; ++j) {
            if (swapped[j] || slots[j].handle || slots[j].flag)
               continue;
            if (slots[j].base + slots[fi].pad_size <= AGX3_FLAG_LOW_FILE_END &&
                slots[j].size == slots[fi].size &&
                slots[j].pad_size == slots[fi].pad_size &&
                (slots[j].base % slots[fi].align) == 0 &&
                (slots[fi].base % slots[j].align) == 0) {
               const uint16_t tmp = slots[fi].new_base;
               slots[fi].new_base = slots[j].new_base;
               slots[j].new_base = tmp;
               swapped[j] = true;
               swapped_any = true;
               break;
            }
         }
      }
      if (!swapped_any)
         return false;
   } else if (exports_end == allocated && allocated >= file_limit) {
      /* When the preamble saturated the uniform file (zero rodata headroom),
       * reclaim any holes left by dead/coalesced exports so constant promotion
       * is not starved. When allocated < file_limit, preserve the preamble
       * allocator's rodata reserve instead of expanding high-uniform constant
       * promotion past the budgeted tail. */
      *allocated_inout = next;
   } else {
      *allocated_inout = MAX2(allocated, next);
   }

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            const bool general =
               (intr->intrinsic == nir_intrinsic_load_preamble ||
                intr->intrinsic == nir_intrinsic_store_preamble) &&
               nir_intrinsic_preamble_class(intr) == nir_preamble_class_general;
            if (general) {
               const unsigned base = nir_intrinsic_base(intr);
               if (base < reserved || base >= exports_end)
                  continue;
               const struct preamble_slot *s = &slots[owner[base]];
               nir_intrinsic_set_base(intr, s->new_base + (base - s->base));
            } else if (intr->intrinsic == nir_intrinsic_bindless_image_agx ||
                       intr->intrinsic == nir_intrinsic_bindless_sampler_agx) {
               const unsigned base = nir_intrinsic_desc_set(intr);
               if (base < reserved || base >= exports_end)
                  continue;
               nir_intrinsic_set_desc_set(intr, slots[owner[base]].new_base);
            }
         }
      }
      nir_progress(true, impl, nir_metadata_all);
   }

   return true;
}

static void
agx2_cf_depths(const nir_instr *instr, unsigned *loop_depth_out,
               unsigned *if_depth_out)
{
   unsigned loop_depth = 0;
   unsigned if_depth = 0;
   for (nir_cf_node *node = &instr->block->cf_node; node; node = node->parent) {
      if (node->type == nir_cf_node_loop)
         loop_depth++;
      else if (node->type == nir_cf_node_if)
         if_depth++;
   }
   *loop_depth_out = loop_depth;
   *if_depth_out = if_depth;
}

static bool
agx2_is_mem_base(const nir_def *def, unsigned *best_loop_depth,
                 unsigned *best_if_depth)
{
   if (def->bit_size != 64 || def->num_components != 1)
      return false;

   bool found = false;
   unsigned max_loop = 0;
   unsigned min_if = UINT_MAX;

   nir_foreach_use(use, def) {
      nir_instr *parent = nir_src_use_instr(use);
      if (parent->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(parent);
      bool match = false;
      switch (intr->intrinsic) {
      case nir_intrinsic_load_agx:
      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_global_atomic_agx:
      case nir_intrinsic_global_atomic_swap_agx:
         match = (use == &intr->src[0]);
         break;
      case nir_intrinsic_store_agx:
         match = (use == &intr->src[1]);
         break;
      default:
         break;
      }
      if (!match)
         continue;

      unsigned ld = 0, id = 0;
      agx2_cf_depths(parent, &ld, &id);
      if (!found || ld > max_loop || (ld == max_loop && id < min_if)) {
         max_loop = ld;
         min_if = id;
      }
      found = true;
   }

   if (found) {
      *best_loop_depth = max_loop;
      *best_if_depth = min_if;
   }
   return found;
}

struct agx2_preamble_slot {
   uint16_t base, size, align;
   bool is_base;
   unsigned loop_depth;
   unsigned if_depth;
   uint16_t new_base;
};

static int
agx2_find_preamble_slot(const struct agx2_preamble_slot *slots, unsigned n,
                        unsigned half)
{
   for (unsigned i = 0; i < n; ++i) {
      if (half >= slots[i].base && half < slots[i].base + slots[i].size)
         return (int)i;
   }
   return -1;
}

/*
 * AGX2 memory instructions accept uniform base addresses only in the low half
 * of the uniform file (< 256 halfwords). Repack general preamble exports in
 * [reserved, exports_end) so 64-bit memory base pointers come first
 * (inner-loop bases first, then least conditional), followed by remaining
 * exports sorted by descending alignment for zero padding growth.
 */
bool
agx_nir_place_preamble_bases_low(nir_shader *nir, unsigned reserved,
                                 unsigned exports_end,
                                 unsigned *allocated_inout)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE)
      return false;

   const unsigned allocated = *allocated_inout;
   if (!nir_shader_get_entrypoint(nir)->preamble || allocated > 512 ||
       exports_end > allocated)
      return false;

   struct agx2_preamble_slot slots[512];
   unsigned n = 0;
   bool any_high_base = false;

   nir_function_impl *preamble = nir_shader_get_preamble(nir);
   nir_foreach_block(block, preamble) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_preamble ||
             nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
            continue;

         const nir_def *value = intr->src[0].ssa;
         const unsigned base = nir_intrinsic_base(intr);
         const unsigned align = MAX2(value->bit_size, 16) / 16;
         const unsigned size = align * value->num_components;
         if (base < reserved || base + size > exports_end)
            return false;

         const int s = agx2_find_preamble_slot(slots, n, base);
         if (s >= 0) {
            if (slots[s].base != base || slots[s].size != size)
               return false;
            continue;
         }
         if (agx2_find_preamble_slot(slots, n, base + size - 1) >= 0)
            return false;
         if (n >= ARRAY_SIZE(slots))
            return false;

         slots[n++] = (struct agx2_preamble_slot){
            .base = base,
            .size = size,
            .align = align,
            .is_base = false,
            .loop_depth = 0,
            .if_depth = UINT_MAX,
         };
      }
   }

   if (n == 0)
      return false;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_preamble ||
                nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
               continue;

            const unsigned base = nir_intrinsic_base(intr);
            const unsigned size =
               MAX2(intr->def.bit_size, 16) * intr->def.num_components / 16;
            if (base < reserved || base >= exports_end)
               continue;

            const int s = agx2_find_preamble_slot(slots, n, base);
            if (s < 0 || base + size > slots[s].base + slots[s].size)
               return false;

            unsigned ld = 0, id = UINT_MAX;
            if (agx2_is_mem_base(&intr->def, &ld, &id)) {
               if (base != slots[s].base || slots[s].size != 4)
                  return false;
               if (!slots[s].is_base || ld > slots[s].loop_depth ||
                   (ld == slots[s].loop_depth && id < slots[s].if_depth)) {
                  slots[s].loop_depth = ld;
                  slots[s].if_depth = id;
               }
               slots[s].is_base = true;
               slots[s].align = MAX2(slots[s].align, 4);
               any_high_base |= base >= 256;
            }
         }
      }
   }

   if (!any_high_base)
      return false;

   uint16_t order[512];
   for (unsigned i = 0; i < n; ++i)
      order[i] = i;

   for (unsigned i = 1; i < n; ++i) {
      uint16_t key = order[i];
      const struct agx2_preamble_slot *sk = &slots[key];
      unsigned j = i;
      while (j > 0) {
         const struct agx2_preamble_slot *sp = &slots[order[j - 1]];
         bool key_before = false;
         if (sk->is_base != sp->is_base) {
            key_before = sk->is_base;
         } else if (sk->is_base) {
            if (sk->loop_depth != sp->loop_depth)
               key_before = sk->loop_depth > sp->loop_depth;
            else if (sk->if_depth != sp->if_depth)
               key_before = sk->if_depth < sp->if_depth;
            else
               key_before = sk->base < sp->base;
         } else {
            if (sk->align != sp->align)
               key_before = sk->align > sp->align;
            else
               key_before = sk->base < sp->base;
         }
         if (!key_before)
            break;
         order[j] = order[j - 1];
         j--;
      }
      order[j] = key;
   }

   unsigned next = reserved;
   for (unsigned i = 0; i < n; ++i) {
      struct agx2_preamble_slot *s = &slots[order[i]];
      next = ALIGN_POT(next, s->align);
      s->new_base = next;
      next += s->size;
   }

   if (next > 512)
      return false;
   *allocated_inout = MAX2(allocated, next);

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if ((intr->intrinsic != nir_intrinsic_load_preamble &&
                 intr->intrinsic != nir_intrinsic_store_preamble) ||
                nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
               continue;

            const unsigned base = nir_intrinsic_base(intr);
            if (base < reserved || base >= exports_end)
               continue;
            const struct agx2_preamble_slot *s =
               &slots[agx2_find_preamble_slot(slots, n, base)];
            nir_intrinsic_set_base(intr, s->new_base + (base - s->base));
         }
      }
      nir_progress(true, impl, nir_metadata_all);
   }

   return true;
}

/* Shrink any AGX3C 64-bit `pack_64_2x32_split(lo32, 0)` preamble export placed
 * at or above AGX3_FLAG_LOW_FILE_END (256) down to a 32-bit export and compact
 * the high-file exports, since AGX3C SMP cannot read uniform handles above 252.
 */
bool
agx_nir_shrink_high_zero_hi_preamble_exports(nir_shader *nir, unsigned reserved,
                                             unsigned exports_end,
                                             unsigned *allocated_inout)
{
   bool progress = false;

   const unsigned allocated = *allocated_inout;
   const unsigned high_start = MAX2(reserved, (unsigned)AGX3_FLAG_LOW_FILE_END);
   if (!nir_shader_get_entrypoint(nir)->preamble || allocated > 512 ||
       exports_end > allocated || high_start >= exports_end)
      return progress;

   nir_function_impl *pre = nir_shader_get_preamble(nir);
   nir_function_impl *main = nir_shader_get_entrypoint(nir);

   /* Map every single-write 64-bit zero-hi store_preamble at base >= high_start. */
   nir_intrinsic_instr *zero_store[512] = {NULL};
   uint8_t writes[512] = {0};
   bool bad_slot[512] = {false};

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_preamble ||
                nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
               continue;
            const unsigned base = nir_intrinsic_base(intr);
            const nir_def *v = intr->src[0].ssa;
            const unsigned size = MAX2(v->bit_size, 16) * v->num_components / 16;
            if (base >= 512 || size > 512 - base)
               return progress;
            for (unsigned h = base; h < base + size; ++h)
               writes[h] = impl == pre ? MIN2(writes[h] + 1, 2) : 2;
            if (impl == pre && base >= high_start && base + 4 <= exports_end &&
                v->bit_size == 64 && v->num_components == 1) {
               nir_alu_instr *alu = nir_def_as_alu_or_null(v);
               if (alu && agx3c_is_zero_hi_pack64(alu))
                  zero_store[base] = intr;
            }
         }
      }
   }

   /* Track the full 4-half extent [base, base + 4) of each single-write
    * candidate so partial or differently-shaped overlapping reads are caught. */
   int16_t cand_owner[512];
   for (unsigned h = 0; h < 512; ++h)
      cand_owner[h] = -1;

   bool any_candidate = false;
   for (unsigned base = high_start; base + 4 <= exports_end; ++base) {
      if (!zero_store[base])
         continue;
      if (writes[base] != 1 || writes[base + 1] != 1 ||
          writes[base + 2] != 1 || writes[base + 3] != 1) {
         zero_store[base] = NULL;
         continue;
      }
      for (unsigned off = 0; off < 4; ++off)
         cand_owner[base + off] = (int16_t)base;
      any_candidate = true;
   }

   if (!any_candidate)
      return progress;

   /* Reject any candidate with an overlapping read outside main (the only
    * function whose loads are rewritten), at a non-base offset, with a
    * non-scalar-64-bit shape, or referenced by bindless_image_agx /
    * bindless_sampler_agx. */
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_preamble &&
                nir_intrinsic_preamble_class(intr) == nir_preamble_class_general) {
               const unsigned base = nir_intrinsic_base(intr);
               const unsigned size =
                  MAX2(intr->def.bit_size, 16) * intr->def.num_components / 16;
               const unsigned end =
                  base < 512 ? base + MIN2(512u - base, size) : 512u;
               for (unsigned h = base; h < end; ++h) {
                  const int16_t owner = cand_owner[h];
                  if (owner < 0)
                     continue;
                  if (impl != main || base != (unsigned)owner ||
                      intr->def.num_components != 1 ||
                      intr->def.bit_size != 64) {
                     bad_slot[owner] = true;
                  }
               }
            } else if (intr->intrinsic == nir_intrinsic_bindless_image_agx ||
                       intr->intrinsic == nir_intrinsic_bindless_sampler_agx) {
               const unsigned base = nir_intrinsic_desc_set(intr);
               const unsigned end =
                  base < 512 ? base + MIN2(512u - base, 4u) : 512u;
               for (unsigned h = base; h < end; ++h) {
                  if (cand_owner[h] >= 0)
                     bad_slot[cand_owner[h]] = true;
               }
            }
         }
      }
   }

   bool any_shrunk = false;
   bool shrunk_base[512] = {false};
   for (unsigned base = high_start; base + 4 <= exports_end; ++base) {
      if (!zero_store[base] || bad_slot[base])
         continue;
      nir_intrinsic_instr *st = zero_store[base];
      nir_alu_instr *alu = nir_def_as_alu(st->src[0].ssa);
      nir_builder b = nir_builder_at(nir_before_instr(&st->instr));
      nir_def *lo = nir_mov_alu(&b, alu->src[0], 1);
      nir_src_rewrite(&st->src[0], lo);
      shrunk_base[base] = true;
      any_shrunk = true;
   }

   if (!any_shrunk)
      return progress;

   /* Rewrite main loads of shrunk bases to 32-bit load + pack_64_2x32_split(lo, 0). */
   nir_foreach_block(block, main) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_preamble ||
             nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
            continue;
         const unsigned base = nir_intrinsic_base(intr);
         if (base >= 512 || !shrunk_base[base])
            continue;
         assert(intr->def.num_components == 1 && intr->def.bit_size == 64);
         nir_builder b = nir_builder_at(nir_after_instr(instr));
         nir_def *lo = nir_load_preamble(&b, 1, 32, .base = base,
                                         .preamble_class = nir_preamble_class_general);
         nir_def *packed = nir_pack_64_2x32_split(&b, lo, nir_imm_int(&b, 0));
         nir_def_rewrite_uses(&intr->def, packed);
         nir_instr_remove(instr);
      }
   }

   /* Compact slots in [high_start, exports_end) to reclaim the freed 2-half
    * holes when exports_end == allocated (no trailing DMA). */
   if (exports_end == allocated) {
      struct preamble_slot slots[512];
      unsigned n = 0;
      bool can_compact = true;
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_store_preamble ||
                   nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
                  continue;
               const unsigned base = nir_intrinsic_base(intr);
               const nir_def *v = intr->src[0].ssa;
               const unsigned align = MAX2(v->bit_size, 16) / 16;
               const unsigned size = align * v->num_components;
               if (base + size <= high_start || base >= exports_end)
                  continue;
               if (impl != pre || base < high_start || base + size > exports_end) {
                  can_compact = false;
                  continue;
               }
               const unsigned slot_align = MAX2(align, 2);
               const unsigned slot_size = ALIGN_POT(size, 2);
               const int s = find_slot(slots, n, base);
               if (s >= 0) {
                  if (slots[s].base != base || slots[s].size != size)
                     can_compact = false;
                  continue;
               }
               for (unsigned h = base; h < base + size; ++h) {
                  if (find_slot(slots, n, h) >= 0)
                     can_compact = false;
               }
               if (n >= ARRAY_SIZE(slots)) {
                  can_compact = false;
                  continue;
               }
               slots[n++] = (struct preamble_slot){
                  .base = base, .size = size, .align = slot_align,
                  .pad_size = slot_size,
               };
            }
         }
      }
      if (can_compact && n > 0) {
         /* Ensure every read overlapping [high_start, exports_end) falls inside
          * a single slot before relocating any high-file slot. */
         nir_foreach_function_impl(impl, nir) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  unsigned base, size;
                  bool is_bindless = false;
                  if (intr->intrinsic == nir_intrinsic_load_preamble &&
                      nir_intrinsic_preamble_class(intr) ==
                         nir_preamble_class_general) {
                     base = nir_intrinsic_base(intr);
                     size = MAX2(intr->def.bit_size, 16) *
                            intr->def.num_components / 16;
                  } else if (intr->intrinsic == nir_intrinsic_bindless_image_agx ||
                             intr->intrinsic == nir_intrinsic_bindless_sampler_agx) {
                     base = nir_intrinsic_desc_set(intr);
                     size = 4;
                     is_bindless = true;
                  } else {
                     continue;
                  }
                  if (base >= exports_end ||
                      (base < high_start && size <= high_start - base))
                     continue;
                  if (base < high_start || size > exports_end - base) {
                     can_compact = false;
                     continue;
                  }
                  const int s = find_slot(slots, n, base);
                  if (s < 0 || base + size > slots[s].base + slots[s].size) {
                     can_compact = false;
                     continue;
                  }
                  if (is_bindless) {
                     if (base != slots[s].base || slots[s].size != 4)
                        can_compact = false;
                     else
                        slots[s].align = MAX2(slots[s].align, 4);
                  }
               }
            }
         }
      }
      if (can_compact && n > 0) {
         /* Sort by descending alignment so 4-half slots stay compact. */
         for (unsigned i = 1; i < n; ++i) {
            struct preamble_slot tmp = slots[i];
            unsigned j = i;
            while (j > 0 && slots[j - 1].align < tmp.align) {
               slots[j] = slots[j - 1];
               --j;
            }
            slots[j] = tmp;
         }
         unsigned next = high_start;
         for (unsigned i = 0; i < n; ++i) {
            next = ALIGN_POT(next, slots[i].align);
            slots[i].new_base = next;
            next += slots[i].pad_size;
         }
         if (next < exports_end) {
            nir_foreach_function_impl(impl, nir) {
               nir_foreach_block(block, impl) {
                  nir_foreach_instr(instr, block) {
                     if (instr->type != nir_instr_type_intrinsic)
                        continue;
                     nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                     if ((intr->intrinsic == nir_intrinsic_load_preamble ||
                          intr->intrinsic == nir_intrinsic_store_preamble) &&
                         nir_intrinsic_preamble_class(intr) ==
                            nir_preamble_class_general) {
                        const unsigned base = nir_intrinsic_base(intr);
                        if (base < high_start || base >= exports_end)
                           continue;
                        const int s = find_slot(slots, n, base);
                        assert(s >= 0);
                        nir_intrinsic_set_base(
                           intr, slots[s].new_base + (base - slots[s].base));
                     } else if (intr->intrinsic == nir_intrinsic_bindless_image_agx ||
                                intr->intrinsic == nir_intrinsic_bindless_sampler_agx) {
                        const unsigned base = nir_intrinsic_desc_set(intr);
                        if (base < high_start || base >= exports_end)
                           continue;
                        const int s = find_slot(slots, n, base);
                        assert(s >= 0);
                        nir_intrinsic_set_desc_set(intr, slots[s].new_base);
                     }
                  }
               }
            }
            *allocated_inout = next;
         }
      }
   }

   nir_foreach_function_impl(impl, nir)
      nir_progress(true, impl, nir_metadata_control_flow);
   return true;
}
