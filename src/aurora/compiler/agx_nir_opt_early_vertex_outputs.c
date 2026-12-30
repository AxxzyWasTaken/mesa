/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Split phi-merged vertex output stores (store_uvs_agx) across trailing
 * structured if/else control flow and hoist each pushed store along its arm's
 * unconditional spine to its producer. This lets AGX3 early vertex output
 * writeout free varying GPRs before subsequent conditional work, loops, and
 * texture fetches while preserving balanced per-path output coverage.
 */

#include <string.h>

#include "agx_compiler.h"
#include "agx_nir.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/bitset.h"
#include "util/ralloc.h"

#define MAX_SPLIT_DEPTH 4u
#define MAX_POST_PHI_CONE 6u

static bool
instr_is_vary_hazard(nir_instr *instr, bool allow_before_tex)
{
   switch (instr->type) {
   case nir_instr_type_jump:
      return true;
   case nir_instr_type_tex:
      return !allow_before_tex;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (nir_intrinsic_writes_external_memory(intr))
         return true;
      switch (intr->intrinsic) {
      case nir_intrinsic_store_agx:
      case nir_intrinsic_global_atomic_agx:
      case nir_intrinsic_global_atomic_swap_agx:
      case nir_intrinsic_image_store:
      case nir_intrinsic_bindless_image_store:
      case nir_intrinsic_image_atomic:
      case nir_intrinsic_bindless_image_atomic:
      case nir_intrinsic_image_atomic_swap:
      case nir_intrinsic_bindless_image_atomic_swap:
      case nir_intrinsic_store_zs_agx:
      case nir_intrinsic_sample_mask_agx:
      case nir_intrinsic_demote:
      case nir_intrinsic_demote_if:
      case nir_intrinsic_terminate:
      case nir_intrinsic_terminate_if:
      case nir_intrinsic_barrier:
         return true;
      case nir_intrinsic_image_load:
      case nir_intrinsic_bindless_image_load:
      case nir_intrinsic_image_samples_identical:
      case nir_intrinsic_bindless_image_samples_identical:
      case nir_intrinsic_image_size:
      case nir_intrinsic_bindless_image_size:
      case nir_intrinsic_bindless_image_texel_address:
      case nir_intrinsic_image_texel_address:
         return !allow_before_tex;
      default:
         if (!allow_before_tex && !nir_intrinsic_can_reorder(intr)) {
            /* On AGX3B (g17p_vertex_output_count), once writeout starts only
             * pure producers, vertex/instance ID reads, and forward diamonds
             * are admitted; keep stores after any non-reorderable op other
             * than store_uvs_agx and vertex/instance ID loads. */
            switch (intr->intrinsic) {
            case nir_intrinsic_store_uvs_agx:
            case nir_intrinsic_load_vertex_id:
            case nir_intrinsic_load_vertex_id_zero_base:
            case nir_intrinsic_load_instance_id:
            case nir_intrinsic_load_preamble:
            case nir_intrinsic_load_constant_agx:
            case nir_intrinsic_load_agx:
            case nir_intrinsic_load_global:
            case nir_intrinsic_load_global_constant:
               return false;
            default:
               return true;
            }
         }
         return false;
      }
   }
   default:
      return false;
   }
}

static bool
is_const_uvs_store(const nir_instr *instr, unsigned *slot_out)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_store_uvs_agx)
      return false;
   if (!nir_src_is_const(intr->src[1]))
      return false;
   const uint64_t slot = nir_src_as_uint(intr->src[1]);
   if (slot >= AGX3_MAX_VERTEX_OUTPUTS)
      return false;
   if (intr->src[0].ssa->num_components != 1 ||
       intr->src[0].ssa->bit_size != 32)
      return false;
   if (slot_out)
      *slot_out = (unsigned)slot;
   return true;
}

static bool
shader_uvs_preconditions_ok(const nir_shader *shader,
                            const nir_function_impl *impl,
                            bool allow_before_tex)
{
   if (!shader || shader->info.stage != MESA_SHADER_VERTEX || !impl)
      return false;

   /* Both callers require at least two dead phis in the final merge.
    * Check the shape before walking every output and both arms.
    */
   nir_block *last_blk = nir_impl_last_block((nir_function_impl *)impl);
   nir_cf_node *prev = nir_cf_node_prev(&last_blk->cf_node);
   if (!prev || prev->type != nir_cf_node_if)
      return false;

   nir_phi_instr *phi = nir_first_phi_in_block(last_blk);
   if (!phi || !nir_next_phi(phi))
      return false;

   BITSET_DECLARE(seen_slots, AGX3_MAX_VERTEX_OUTPUTS) = {0};
   unsigned store_count = 0;

   nir_foreach_block(block, (nir_function_impl *)impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_uvs_agx)
            continue;
         unsigned slot = 0;
         if (block != last_blk || !is_const_uvs_store(instr, &slot) ||
             BITSET_TEST(seen_slots, slot))
            return false;
         BITSET_SET(seen_slots, slot);
         store_count++;
      }
   }

   if (store_count < 2u)
      return false;

   /* Do not split across the trailing if if the exit block itself contains a
    * writeout hazard (or on AGX3B, a texture/side-effect op). */
   nir_foreach_instr(instr, last_blk) {
      if (instr_is_vary_hazard(instr, allow_before_tex))
         return false;
   }

   return true;
}

struct post_phi_cone {
   nir_alu_instr *alu[MAX_POST_PHI_CONE];
   unsigned nr_alu;
   nir_phi_instr *phis[MAX_POST_PHI_CONE * 4u];
   unsigned nr_phis;
};

static bool
collect_post_phi_cone(nir_def *root, nir_block *merge_blk, nir_block *before_if,
                      struct post_phi_cone *cone)
{
   cone->nr_alu = 0;
   cone->nr_phis = 0;

   nir_instr *root_instr = nir_def_instr(root);
   if (root_instr->block != merge_blk)
      return false;

   if (root_instr->type == nir_instr_type_phi) {
      cone->phis[cone->nr_phis++] = nir_instr_as_phi(root_instr);
      return true;
   }

   if (root_instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *work[MAX_POST_PHI_CONE];
   unsigned work_len = 0;
   work[work_len++] = nir_instr_as_alu(root_instr);

   while (work_len > 0) {
      nir_alu_instr *alu = work[--work_len];

      bool already = false;
      for (unsigned i = 0; i < cone->nr_alu; ++i) {
         if (cone->alu[i] == alu) {
            already = true;
            break;
         }
      }
      if (already)
         continue;

      if (cone->nr_alu >= MAX_POST_PHI_CONE || alu->def.num_components != 1)
         return false;

      cone->alu[cone->nr_alu++] = alu;

      const unsigned nr_srcs = nir_op_infos[alu->op].num_inputs;
      for (unsigned s = 0; s < nr_srcs; ++s) {
         nir_def *src_def = alu->src[s].src.ssa;
         nir_instr *si = nir_def_instr(src_def);
         if (si->type == nir_instr_type_load_const)
            continue;
         if (si->block == merge_blk) {
            if (si->type == nir_instr_type_phi) {
               nir_phi_instr *phi = nir_instr_as_phi(si);
               bool seen_phi = false;
               for (unsigned p = 0; p < cone->nr_phis; ++p) {
                  if (cone->phis[p] == phi) {
                     seen_phi = true;
                     break;
                  }
               }
               if (!seen_phi) {
                  if (cone->nr_phis >= ARRAY_SIZE(cone->phis))
                     return false;
                  cone->phis[cone->nr_phis++] = phi;
               }
            } else if (si->type == nir_instr_type_alu) {
               if (work_len >= MAX_POST_PHI_CONE)
                  return false;
               work[work_len++] = nir_instr_as_alu(si);
            } else {
               return false;
            }
         } else if (before_if && nir_block_dominates(si->block, before_if)) {
            continue;
         } else {
            return false;
         }
      }
   }

   if (cone->nr_phis == 0)
      return false;

   /* Sort ALU instructions in merge_blk program order so cloning preserves SSA
    * dominance. */
   for (unsigned a = 0; a < cone->nr_alu; ++a) {
      for (unsigned b = a + 1; b < cone->nr_alu; ++b) {
         if (cone->alu[b]->instr.index < cone->alu[a]->instr.index) {
            nir_alu_instr *tmp = cone->alu[a];
            cone->alu[a] = cone->alu[b];
            cone->alu[b] = tmp;
         }
      }
   }
   return true;
}

static nir_def *
phi_src_for_block(nir_phi_instr *phi, nir_block *pred)
{
   nir_foreach_phi_src(src, phi) {
      if (src->pred == pred)
         return src->src.ssa;
   }
   return NULL;
}

static nir_def *
clone_or_resolve_def(nir_builder *b, nir_def *orig, nir_block *merge_blk,
                     nir_block *arm_pred, const struct post_phi_cone *cone,
                     nir_def *const *mapped_alu)
{
   for (unsigned i = 0; i < cone->nr_alu; ++i) {
      if (&cone->alu[i]->def == orig)
         return mapped_alu[i];
   }

   nir_instr *oi = nir_def_instr(orig);
   if (oi->type == nir_instr_type_phi && oi->block == merge_blk) {
      nir_def *val = phi_src_for_block(nir_instr_as_phi(oi), arm_pred);
      assert(val);
      nir_instr *vi = nir_def_instr(val);
      if (vi->type == nir_instr_type_load_const) {
         const nir_load_const_instr *lc = nir_instr_as_load_const(vi);
         return nir_build_imm(b, lc->def.num_components, lc->def.bit_size,
                              lc->value);
      }
      return val;
   }

   if (oi->type == nir_instr_type_load_const) {
      const nir_load_const_instr *lc = nir_instr_as_load_const(oi);
      return nir_build_imm(b, lc->def.num_components, lc->def.bit_size,
                           lc->value);
   }

   return orig;
}

static void
emit_split_store_in_arm(nir_shader *shader, nir_block *arm_last_blk,
                        nir_block *merge_blk, unsigned slot,
                        nir_def *orig_root, const struct post_phi_cone *cone)
{
   nir_builder b = nir_builder_at(nir_after_block(arm_last_blk));
   nir_def *mapped[MAX_POST_PHI_CONE] = {NULL};

   for (unsigned i = 0; i < cone->nr_alu; ++i) {
      nir_alu_instr *src_alu = cone->alu[i];
      nir_alu_instr *dst_alu = nir_alu_instr_create(shader, src_alu->op);
      dst_alu->no_signed_wrap = src_alu->no_signed_wrap;
      dst_alu->no_unsigned_wrap = src_alu->no_unsigned_wrap;
      dst_alu->fp_math_ctrl = src_alu->fp_math_ctrl;
      nir_def_init(&dst_alu->instr, &dst_alu->def,
                   src_alu->def.num_components, src_alu->def.bit_size);
      const unsigned nr_srcs = nir_op_infos[src_alu->op].num_inputs;
      for (unsigned s = 0; s < nr_srcs; ++s) {
         nir_def *resolved =
            clone_or_resolve_def(&b, src_alu->src[s].src.ssa, merge_blk,
                                 arm_last_blk, cone, mapped);
         dst_alu->src[s].src = nir_src_for_ssa(resolved);
         memcpy(dst_alu->src[s].swizzle, src_alu->src[s].swizzle,
                sizeof(dst_alu->src[s].swizzle));
      }
      nir_builder_instr_insert(&b, &dst_alu->instr);
      mapped[i] = &dst_alu->def;
   }

   nir_def *val =
      clone_or_resolve_def(&b, orig_root, merge_blk, arm_last_blk, cone, mapped);
   nir_store_uvs_agx(&b, val, nir_imm_intN_t(&b, slot, 16));
}

struct split_cand {
   nir_intrinsic_instr *store;
   unsigned slot;
   struct post_phi_cone cone;
};

static bool
instr_used_only_by_marked(const nir_def *def, const BITSET_WORD *killed_instrs,
                          unsigned max_instr_idx)
{
   if (list_is_empty(&def->uses))
      return false;

   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;
      const nir_instr *user = nir_src_use_instr(use);
      if (user->index >= max_instr_idx || !BITSET_TEST(killed_instrs, user->index))
         return false;
   }
   return true;
}

/* Scan a nested CF node (if or loop) inside an arm for writeout hazards or
 * non-local jumps (return/halt). Loop-internal break/continue are normal loop
 * control flow and do not escape the arm. */
static bool
cf_node_scan_arm_hazards(nir_cf_node *node, bool allow_before_tex,
                         bool in_loop, bool *has_hazard, bool *has_escape_jump)
{
   switch (node->type) {
   case nir_cf_node_block: {
      nir_block *blk = nir_cf_node_as_block(node);
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_jump) {
            const nir_jump_type jt = nir_instr_as_jump(instr)->type;
            if (!in_loop || (jt != nir_jump_break && jt != nir_jump_continue)) {
               *has_escape_jump = true;
               return false;
            }
            continue;
         }
         if (instr_is_vary_hazard(instr, allow_before_tex))
            *has_hazard = true;
      }
      return true;
   }
   case nir_cf_node_if: {
      nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(nir_cf_node, child, node, &nif->then_list) {
         if (!cf_node_scan_arm_hazards(child, allow_before_tex, in_loop,
                                       has_hazard, has_escape_jump))
            return false;
      }
      foreach_list_typed(nir_cf_node, child, node, &nif->else_list) {
         if (!cf_node_scan_arm_hazards(child, allow_before_tex, in_loop,
                                       has_hazard, has_escape_jump))
            return false;
      }
      return true;
   }
   case nir_cf_node_loop: {
      if (!allow_before_tex)
         *has_hazard = true;
      nir_loop *loop = nir_cf_node_as_loop(node);
      foreach_list_typed(nir_cf_node, child, node, &loop->body) {
         if (!cf_node_scan_arm_hazards(child, allow_before_tex, true,
                                       has_hazard, has_escape_jump))
            return false;
      }
      return true;
   }
   default:
      *has_escape_jump = true;
      return false;
   }
}

/* Hoist store_uvs_agx instructions sitting in the last block of arm_list along
 * the arm's unconditional spine (direct nir_block children of arm_list) so each
 * varying dies right after its producer instead of staying live across inner
 * diamonds, loops, and texture reads inside the arm. */
static bool
hoist_arm_spine_vertex_stores(nir_function_impl *impl, struct exec_list *arm_list,
                              bool allow_before_tex)
{
   if (exec_list_is_empty(arm_list))
      return false;
   nir_cf_node *last_node =
      exec_node_data(nir_cf_node, exec_list_get_tail(arm_list), node);
   if (!last_node || last_node->type != nir_cf_node_block)
      return false;

   nir_block *last_blk = nir_cf_node_as_block(last_node);
   bool has_store = false;
   nir_foreach_instr(instr, last_blk) {
      if (is_const_uvs_store(instr, NULL)) {
         has_store = true;
         break;
      }
   }
   if (!has_store)
      return false;

   unsigned num_spine = 0;
   foreach_list_typed(nir_cf_node, node, node, arm_list) {
      if (node->type == nir_cf_node_block)
         num_spine++;
   }
   /* Only hoist across inner CF nodes to earlier spine blocks; intra-block
    * placement inside last_blk is handled by the AGX scheduler without
    * introducing mid-block ST_VARY scheduling barriers. */
   if (num_spine <= 1)
      return false;

   nir_index_blocks(impl);
   nir_index_instrs(impl);

   nir_block **spine_blocks = calloc(num_spine, sizeof(*spine_blocks));
   int *spine_ord_of_blk = malloc(impl->num_blocks * sizeof(*spine_ord_of_blk));
   if (!spine_blocks || !spine_ord_of_blk) {
      free(spine_blocks);
      free(spine_ord_of_blk);
      return false;
   }

   for (unsigned i = 0; i < impl->num_blocks; ++i)
      spine_ord_of_blk[i] = -1;

   unsigned s_idx = 0;
   unsigned min_safe_spine_ord = 0;
   bool has_escape_jump = false;

   foreach_list_typed(nir_cf_node, node, node, arm_list) {
      if (node->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(node);
         spine_blocks[s_idx] = blk;
         spine_ord_of_blk[blk->index] = (int)s_idx;
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_jump) {
               has_escape_jump = true;
               break;
            }
            if (instr_is_vary_hazard(instr, allow_before_tex))
               min_safe_spine_ord = s_idx;
         }
         s_idx++;
      } else {
         bool sub_hazard = false;
         cf_node_scan_arm_hazards(node, allow_before_tex, false, &sub_hazard,
                                  &has_escape_jump);
         if (sub_hazard)
            min_safe_spine_ord = s_idx;
      }
      if (has_escape_jump)
         break;
   }

   if (has_escape_jump || min_safe_spine_ord >= num_spine - 1u) {
      free(spine_blocks);
      free(spine_ord_of_blk);
      return false;
   }

   nir_block *first_spine_blk = spine_blocks[0];
   bool progress = false;

   nir_foreach_instr_safe(instr, last_blk) {
      unsigned slot = 0;
      if (!is_const_uvs_store(instr, &slot))
         continue;

      nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
      nir_def *val = store->src[0].ssa;
      nir_instr *def_i = nir_def_instr(val);
      if (def_i->type == nir_instr_type_load_const)
         continue;

      /* Check if val is a small single-use pure scalar ALU cone in last_blk
       * whose external leaves live in earlier spine blocks (e.g. post-phi
       * fabs/fneg/1.0-x/bcsel pushed into last_blk). */
      nir_alu_instr *cone_alu[MAX_POST_PHI_CONE];
      unsigned cone_len = 0;
      bool move_cone = false;
      unsigned d_ord = 0;

      if (def_i->block == last_blk && def_i->type == nir_instr_type_alu &&
          list_is_singular(&val->uses)) {
         nir_alu_instr *work[MAX_POST_PHI_CONE];
         unsigned work_len = 0;
         work[work_len++] = nir_instr_as_alu(def_i);
         bool cone_ok = true;
         bool has_non_const_leaf = false;
         unsigned best_ord = 0;

         while (work_len > 0 && cone_ok) {
            nir_alu_instr *alu = work[--work_len];
            bool dup = false;
            for (unsigned ci = 0; ci < cone_len; ++ci) {
               if (cone_alu[ci] == alu) {
                  dup = true;
                  break;
               }
            }
            if (dup)
               continue;
            if (cone_len >= MAX_POST_PHI_CONE || alu->def.num_components != 1) {
               cone_ok = false;
               break;
            }
            cone_alu[cone_len++] = alu;

            const unsigned nr_srcs = nir_op_infos[alu->op].num_inputs;
            for (unsigned s = 0; s < nr_srcs; ++s) {
               nir_def *sd = alu->src[s].src.ssa;
               nir_instr *si = nir_def_instr(sd);
               if (si->type == nir_instr_type_load_const)
                  continue;
               if (si->block == last_blk) {
                  if (si->type == nir_instr_type_alu &&
                      list_is_singular(&sd->uses) &&
                      work_len < MAX_POST_PHI_CONE) {
                     work[work_len++] = nir_instr_as_alu(si);
                  } else {
                     /* Leaf stays in last_blk: cannot hoist across CF. */
                     cone_ok = false;
                     break;
                  }
               } else if (spine_ord_of_blk[si->block->index] >= 0) {
                  const unsigned so = (unsigned)spine_ord_of_blk[si->block->index];
                  has_non_const_leaf = true;
                  if (so > best_ord)
                     best_ord = so;
               } else if (nir_block_dominates(si->block, first_spine_blk)) {
                  has_non_const_leaf = true;
               } else {
                  cone_ok = false;
                  break;
               }
            }
         }

         if (cone_ok && cone_len > 0 && has_non_const_leaf &&
             best_ord < num_spine - 1u) {
            /* Sort cone in original program order. */
            for (unsigned a = 0; a < cone_len; ++a) {
               for (unsigned b = a + 1; b < cone_len; ++b) {
                  if (cone_alu[b]->instr.index < cone_alu[a]->instr.index) {
                     nir_alu_instr *tmp = cone_alu[a];
                     cone_alu[a] = cone_alu[b];
                     cone_alu[b] = tmp;
                  }
               }
            }
            move_cone = true;
            d_ord = best_ord;
         }
      }

      if (!move_cone) {
         if (spine_ord_of_blk[def_i->block->index] >= 0) {
            d_ord = (unsigned)spine_ord_of_blk[def_i->block->index];
         } else if (nir_block_dominates(def_i->block, first_spine_blk)) {
            d_ord = 0;
         } else {
            continue;
         }
      }

      const unsigned t_ord = MAX2(d_ord, min_safe_spine_ord);
      if (t_ord >= num_spine - 1u)
         continue;

      /* Place hoisted varying writeout at the end of target_blk (before the
       * following inner CF node) so loads and ALU inside target_blk remain
       * free to overlap across the block. */
      nir_block *target_blk = spine_blocks[t_ord];
      nir_builder b = nir_builder_at(nir_after_block(target_blk));

      if (move_cone) {
         for (unsigned ci = 0; ci < cone_len; ++ci) {
            nir_alu_instr *alu = cone_alu[ci];
            const unsigned nr_srcs = nir_op_infos[alu->op].num_inputs;
            for (unsigned s = 0; s < nr_srcs; ++s) {
               nir_instr *si = nir_def_instr(alu->src[s].src.ssa);
               if (si->type == nir_instr_type_load_const &&
                   !nir_block_dominates(si->block, target_blk)) {
                  const nir_load_const_instr *lc = nir_instr_as_load_const(si);
                  nir_def *c = nir_build_imm(&b, lc->def.num_components,
                                             lc->def.bit_size, lc->value);
                  nir_src_rewrite(&alu->src[s].src, c);
               }
            }
            nir_instr_remove(&alu->instr);
            nir_builder_instr_insert(&b, &alu->instr);
         }
      }

      nir_def *slot_imm = nir_imm_intN_t(&b, slot, 16);
      nir_src_rewrite(&store->src[1], slot_imm);
      nir_instr_remove(&store->instr);
      nir_builder_instr_insert(&b, &store->instr);
      progress = true;
   }

   free(spine_blocks);
   free(spine_ord_of_blk);
   return progress;
}

/* Analyze and optionally split phi-trapped store_uvs_agx instructions in
 * merge_blk across the immediately preceding nir_if. When dry_run is true,
 * returns true iff splitting would free at least min_freed_phis phis. */
static bool
split_phi_stores_at_merge(nir_shader *shader, nir_function_impl *impl,
                          nir_block *merge_blk, bool allow_before_tex,
                          unsigned depth, unsigned min_freed_phis, bool dry_run)
{
   if (depth >= MAX_SPLIT_DEPTH)
      return false;

   nir_cf_node *prev_node = nir_cf_node_prev(&merge_blk->cf_node);
   if (!prev_node || prev_node->type != nir_cf_node_if)
      return false;

   nir_if *nif = nir_cf_node_as_if(prev_node);
   nir_block *then_last = nir_if_last_then_block(nif);
   nir_block *else_last = nir_if_last_else_block(nif);
   if (nir_block_ends_in_jump(then_last) || nir_block_ends_in_jump(else_last))
      return false;

   nir_cf_node *before_node = nir_cf_node_prev(&nif->cf_node);
   if (!before_node || before_node->type != nir_cf_node_block)
      return false;
   nir_block *before_if = nir_cf_node_as_block(before_node);

   /* Verify no hazard in merge_blk before or after stores. */
   nir_foreach_instr(instr, merge_blk) {
      if (instr_is_vary_hazard(instr, allow_before_tex))
         return false;
   }

   /* Ensure then_list has no non-local escape jump (return/halt). */
   foreach_list_typed(nir_cf_node, child, node, &nif->then_list) {
      bool sub_hazard = false, sub_jump = false;
      cf_node_scan_arm_hazards(child, allow_before_tex, false, &sub_hazard,
                               &sub_jump);
      if (sub_jump)
         return false;
   }

   /* Because else_list follows then_list in linear program order, ensure
    * else_list has no writeout hazard (or on AGX3B, no texture/loop/sidefx
    * op) that would follow stores emitted in then_list. */
   foreach_list_typed(nir_cf_node, child, node, &nif->else_list) {
      bool sub_hazard = false, sub_jump = false;
      cf_node_scan_arm_hazards(child, allow_before_tex, false, &sub_hazard,
                               &sub_jump);
      if (sub_hazard || sub_jump)
         return false;
   }

   /* On AGX3B (!allow_before_tex), pushing stores into nif requires that
    * nothing in merge_blk after the if conflicts with AGX3B writeout. We
    * already verified merge_blk has no hazards above. */
   nir_metadata_require(impl, nir_metadata_dominance | nir_metadata_block_index);
   unsigned max_instr_idx = nir_index_instrs(impl);

   struct split_cand *cands = NULL;
   unsigned nr_cands = 0, cap_cands = 0;

   nir_foreach_instr(instr, merge_blk) {
      unsigned slot = 0;
      if (!is_const_uvs_store(instr, &slot))
         continue;
      nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
      struct post_phi_cone cone;
      if (!collect_post_phi_cone(store->src[0].ssa, merge_blk, before_if, &cone))
         continue;

      /* Verify every referenced merge-block phi has valid incoming defs from
       * both arms of nif. */
      bool srcs_ok = true;
      for (unsigned p = 0; p < cone.nr_phis; ++p) {
         if (!phi_src_for_block(cone.phis[p], then_last) ||
             !phi_src_for_block(cone.phis[p], else_last)) {
            srcs_ok = false;
            break;
         }
      }
      if (!srcs_ok)
         continue;

      if (nr_cands == cap_cands) {
         const unsigned next_cap = cap_cands ? cap_cands * 2u : 32u;
         struct split_cand *next = realloc(cands, next_cap * sizeof(*next));
         if (!next) {
            free(cands);
            return false;
         }
         cands = next;
         cap_cands = next_cap;
      }
      cands[nr_cands++] = (struct split_cand){
         .store = store,
         .slot = slot,
         .cone = cone,
      };
   }

   if (nr_cands == 0) {
      free(cands);
      return false;
   }

   /* Determine which merge_blk instructions and phis become completely dead
    * when all candidate stores are split. Walk merge_blk bottom-up so multi-use
    * intermediate ALU ops and multi-use phis (e.g. a phi feeding two UVS slots)
    * are marked accurately. */
   BITSET_WORD *killed = calloc(BITSET_WORDS(max_instr_idx + 1u), sizeof(*killed));
   if (!killed) {
      free(cands);
      return false;
   }

   for (unsigned i = 0; i < nr_cands; ++i)
      BITSET_SET(killed, cands[i].store->instr.index);

   nir_foreach_instr_reverse(instr, merge_blk) {
      if (instr->type == nir_instr_type_alu) {
         const nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (instr_used_only_by_marked(&alu->def, killed, max_instr_idx))
            BITSET_SET(killed, instr->index);
      } else if (instr->type == nir_instr_type_phi) {
         const nir_phi_instr *phi = nir_instr_as_phi(instr);
         if (instr_used_only_by_marked(&phi->def, killed, max_instr_idx))
            BITSET_SET(killed, instr->index);
      }
   }

   unsigned freed_phis = 0;
   nir_foreach_phi(phi, merge_blk) {
      if (BITSET_TEST(killed, phi->instr.index))
         freed_phis++;
   }

   if (freed_phis < min_freed_phis) {
      free(killed);
      free(cands);
      return false;
   }

   if (dry_run) {
      free(killed);
      free(cands);
      return true;
   }

   /* Emit split stores into both arms for every candidate whose cone frees at
    * least one phi in merge_blk. */
   bool split_any = false;
   for (unsigned i = 0; i < nr_cands; ++i) {
      bool frees_any = false;
      for (unsigned p = 0; p < cands[i].cone.nr_phis; ++p) {
         if (BITSET_TEST(killed, cands[i].cone.phis[p]->instr.index)) {
            frees_any = true;
            break;
         }
      }
      if (!frees_any)
         continue;

      emit_split_store_in_arm(shader, then_last, merge_blk, cands[i].slot,
                              cands[i].store->src[0].ssa, &cands[i].cone);
      emit_split_store_in_arm(shader, else_last, merge_blk, cands[i].slot,
                              cands[i].store->src[0].ssa, &cands[i].cone);
      nir_instr_remove(&cands[i].store->instr);
      split_any = true;
   }

   /* Immediately clean up dead post-phi ALU ops and dead phis in merge_blk so
    * recursive splits see clean use lists on inner phis. */
   nir_foreach_instr_reverse_safe(instr, merge_blk) {
      if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (list_is_empty(&alu->def.uses))
            nir_instr_remove(instr);
      } else if (instr->type == nir_instr_type_phi) {
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         if (list_is_empty(&phi->def.uses))
            nir_instr_remove(instr);
      }
   }

   free(killed);
   free(cands);

   if (!split_any)
      return false;

   /* Recursively split across nested trailing ifs inside both arms, then hoist
    * each arm's remaining stores along that arm's unconditional spine. */
   split_phi_stores_at_merge(shader, impl, then_last, allow_before_tex,
                             depth + 1u, 1u, false);
   split_phi_stores_at_merge(shader, impl, else_last, allow_before_tex,
                             depth + 1u, 1u, false);

   hoist_arm_spine_vertex_stores(impl, &nif->then_list, allow_before_tex);
   hoist_arm_spine_vertex_stores(impl, &nif->else_list, allow_before_tex);

   return true;
}

bool
agx_nir_has_phi_vertex_outputs(nir_shader *shader, bool allow_before_tex)
{
   if (!shader || shader->info.stage != MESA_SHADER_VERTEX)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!shader_uvs_preconditions_ok(shader, impl, allow_before_tex))
      return false;

   nir_block *last_blk = nir_impl_last_block(impl);
   return split_phi_stores_at_merge(shader, impl, last_blk, allow_before_tex,
                                    0u, 2u, true);
}

/* Return true when every non-constant store_uvs_agx in the trailing merge
 * block is fed by a merge-block phi (so unsplit cross-block hoisting cannot
 * lift any varying out of it) and the merge block itself only holds phis,
 * constants, pure ALU, undefs, and UVS stores. In that case, splitting first
 * avoids running redundant unsplit early-output trials. */
bool
agx_nir_all_vertex_outputs_phi_trapped(nir_shader *shader,
                                       bool allow_before_tex)
{
   if (!agx_nir_has_phi_vertex_outputs(shader, allow_before_tex))
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_block *last_blk = nir_impl_last_block(impl);
   nir_cf_node *prev_node = nir_cf_node_prev(&last_blk->cf_node);
   if (!prev_node || prev_node->type != nir_cf_node_if)
      return false;
   nir_cf_node *before_node = nir_cf_node_prev(prev_node);
   if (!before_node || before_node->type != nir_cf_node_block)
      return false;
   nir_block *before_if = nir_cf_node_as_block(before_node);

   nir_metadata_require(impl, nir_metadata_dominance | nir_metadata_block_index);
   nir_index_instrs(impl);

   unsigned non_const_stores = 0;

   nir_foreach_instr(instr, last_blk) {
      switch (instr->type) {
      case nir_instr_type_phi:
      case nir_instr_type_load_const:
      case nir_instr_type_alu:
      case nir_instr_type_undef:
         break;
      case nir_instr_type_intrinsic: {
         unsigned slot = 0;
         if (!is_const_uvs_store(instr, &slot))
            return false;
         nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
         nir_instr *def_i = nir_def_instr(store->src[0].ssa);
         if (def_i->type == nir_instr_type_load_const)
            break;
         struct post_phi_cone cone;
         if (!collect_post_phi_cone(store->src[0].ssa, last_blk, before_if,
                                    &cone))
            return false;
         non_const_stores++;
         break;
      }
      default:
         return false;
      }
   }

   return non_const_stores > 0;
}

bool
agx_nir_opt_split_phi_vertex_outputs(nir_shader *shader, bool allow_before_tex)
{
   if (!shader || shader->info.stage != MESA_SHADER_VERTEX)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!shader_uvs_preconditions_ok(shader, impl, allow_before_tex))
      return false;

   nir_block *last_blk = nir_impl_last_block(impl);
   const bool progress =
      split_phi_stores_at_merge(shader, impl, last_blk, allow_before_tex, 0u,
                                2u, false);
   if (!progress)
      return false;

   nir_progress(true, impl, nir_metadata_control_flow);
   nir_opt_constant_folding(shader);
   nir_opt_dce(shader);
   return true;
}
