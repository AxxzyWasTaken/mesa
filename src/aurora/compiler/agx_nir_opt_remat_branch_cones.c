/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/bitset.h"
#include "util/sparse_bitset.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "agx_nir.h"

/*
 * Rematerialize narrow-root pure-ALU cones into dominated conditional branches.
 *
 * Shaders with multi-tap filters or shadow cascade blending frequently compute
 * many derived pure-ALU values (for example, rotated Vogel/Poisson-disk sample
 * offsets (dx_k, dy_k)) in a dominating block and reuse all of them inside a
 * subsequent conditional branch (such as a cascade-blend edge block). Because
 * each value is used both before the branch and inside it, ordinary sinking
 * cannot move them, so all K derived values remain simultaneously live across
 * the dominating block and into the branch.
 *
 * When those K values are cheap single-cycle pure-ALU cones over a strictly
 * smaller set of shared roots (halves(roots) + margin <= halves(values)),
 * cloning the deduplicated cones into the conditional branch right before their
 * first use kills the K live ranges immediately after their pre-branch uses,
 * shrinks live-in register pressure on both sides, and executes zero extra
 * instructions on lanes that do not take the branch.
 */

#define MAX_CONE_DEPTH     5
#define MAX_PER_CAND_OPS   10
#define MAX_BRANCH_OPS     128
#define MIN_NET_SAVED_HALF 6
#define MAX_OPS_PER_HALF   5

static inline unsigned
def_halves(const nir_def *def)
{
   return MAX2(1u, (unsigned)def->num_components *
                      DIV_ROUND_UP((unsigned)def->bit_size, 16u));
}

static bool
is_remat_cheap_alu(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_mov:
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
   case nir_op_fadd:
   case nir_op_fsub:
   case nir_op_fmul:
   case nir_op_ffma:
   case nir_op_fneg:
   case nir_op_fabs:
   case nir_op_fsat:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_fmin_agx:
   case nir_op_fmax_agx:
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_imul:
   case nir_op_ineg:
   case nir_op_iabs:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_inot:
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr:
   case nir_op_f2f16:
   case nir_op_f2f32:
   case nir_op_i2i16:
   case nir_op_i2i32:
   case nir_op_u2u16:
   case nir_op_u2u32:
   case nir_op_pack_32_2x16_split:
   case nir_op_unpack_32_2x16_split_x:
   case nir_op_unpack_32_2x16_split_y:
      return true;
   default:
      return false;
   }
}

static void
record_block_loops(struct exec_list *cf_list, nir_loop *cur_loop,
                   nir_loop **block_loop)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *b = nir_cf_node_as_block(node);
         block_loop[b->index] = cur_loop;
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         record_block_loops(&nif->then_list, cur_loop, block_loop);
         record_block_loops(&nif->else_list, cur_loop, block_loop);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         record_block_loops(&loop->body, loop, block_loop);
         record_block_loops(&loop->continue_list, loop, block_loop);
         break;
      }
      default:
         break;
      }
   }
}

static bool
src_in_branch_range(const nir_src *src, unsigned lo, unsigned hi)
{
   if (nir_src_is_if(src)) {
      nir_if *use_if = nir_src_use_if(src);
      nir_block *prev = nir_cf_node_as_block(nir_cf_node_prev(&use_if->cf_node));
      return prev->index >= lo && prev->index <= hi;
   }

   nir_instr *parent = nir_src_use_instr(src);
   if (parent->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(parent);
      nir_foreach_phi_src(ps, phi) {
         if (&ps->src == src)
            return ps->pred->index >= lo && ps->pred->index <= hi;
      }
      return false;
   }

   return parent->block->index >= lo && parent->block->index <= hi;
}

static unsigned
src_use_block_index(const nir_src *src)
{
   if (nir_src_is_if(src)) {
      nir_if *use_if = nir_src_use_if(src);
      return nir_cf_node_as_block(nir_cf_node_prev(&use_if->cf_node))->index;
   }

   nir_instr *parent = nir_src_use_instr(src);
   if (parent->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(parent);
      nir_foreach_phi_src(ps, phi) {
         if (&ps->src == src)
            return ps->pred->index;
      }
   }
   return parent->block->index;
}

struct cand_cone {
   nir_def *root;
   bool active;
   unsigned ops[MAX_PER_CAND_OPS];
   unsigned nr_ops;
   unsigned leaves[MAX_PER_CAND_OPS * 3];
   unsigned nr_leaves;
};

static bool
add_unique_u32(unsigned *arr, unsigned *nr, unsigned cap, unsigned val)
{
   for (unsigned i = 0; i < *nr; ++i) {
      if (arr[i] == val)
         return true;
   }
   if (*nr >= cap)
      return false;
   arr[(*nr)++] = val;
   return true;
}

struct remat_ctx {
   nir_shader *shader;
   nir_function_impl *impl;
   nir_loop **block_loop;
   nir_def **def_by_index;
   uint32_t *use_count;
   uint32_t *instr_order;
   unsigned ssa_alloc;
};

static bool
expand_cone_dfs(struct remat_ctx *rctx, nir_def *def, unsigned depth,
                nir_loop *branch_loop, unsigned lo,
                const BITSET_WORD *cand_set, const BITSET_WORD *free_leaves,
                struct cand_cone *cone)
{
   const unsigned idx = def->index;
   for (unsigned i = 0; i < cone->nr_ops; ++i) {
      if (cone->ops[i] == idx)
         return true;
   }
   if (cone->nr_ops >= MAX_PER_CAND_OPS)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(def));
   const unsigned nr_srcs = nir_op_infos[alu->op].num_inputs;
   for (unsigned s = 0; s < nr_srcs; ++s) {
      nir_def *u = alu->src[s].src.ssa;
      nir_instr *ui = nir_def_instr(u);

      if (ui->type == nir_instr_type_load_const ||
          ui->type == nir_instr_type_undef)
         continue;
      if (!u->divergent)
         continue;
      if (BITSET_TEST(free_leaves, u->index))
         continue;

      const bool can_expand =
         depth + 1 < MAX_CONE_DEPTH &&
         is_remat_cheap_alu(ui) &&
         rctx->block_loop[ui->block->index] == branch_loop &&
         ui->block->index < lo &&
         (BITSET_TEST(cand_set, u->index) || rctx->use_count[u->index] <= 2u);

      if (can_expand) {
         if (!expand_cone_dfs(rctx, u, depth + 1, branch_loop, lo,
                              cand_set, free_leaves, cone))
            return false;
      } else {
         if (!add_unique_u32(cone->leaves, &cone->nr_leaves,
                             ARRAY_SIZE(cone->leaves), u->index))
            return false;
      }
   }

   return add_unique_u32(cone->ops, &cone->nr_ops, ARRAY_SIZE(cone->ops), idx);
}

static bool
process_if_side(struct remat_ctx *rctx, nir_if *nif, bool is_then)
{
   nir_block *entry =
      is_then ? nir_if_first_then_block(nif) : nir_if_first_else_block(nif);
   nir_block *last =
      is_then ? nir_if_last_then_block(nif) : nir_if_last_else_block(nif);
   nir_block *other_entry =
      is_then ? nir_if_first_else_block(nif) : nir_if_first_then_block(nif);
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));

   const unsigned lo = entry->index;
   const unsigned hi = last->index;
   if (lo == hi && exec_list_is_empty(&entry->instr_list))
      return false;

   nir_loop *branch_loop = rctx->block_loop[lo];
   const unsigned words = BITSET_WORDS(rctx->ssa_alloc);
   void *memctx = ralloc_context(NULL);
   BITSET_WORD *cand_set = rzalloc_array(memctx, BITSET_WORD, words);
   BITSET_WORD *free_leaves = rzalloc_array(memctx, BITSET_WORD, words);

   struct util_dynarray cand_defs = UTIL_DYNARRAY_INIT;

   /* First pass over live-ins of entry: partition into remat candidates vs
    * values that will remain live-in to entry regardless (free leaves). */
   unsigned idx;
   U_SPARSE_BITSET_FOREACH_SET(&entry->live_in, idx) {
      if (idx >= rctx->ssa_alloc)
         continue;
      nir_def *v = rctx->def_by_index[idx];
      if (!v || !v->divergent)
         continue;

      const bool stays_live =
         u_sparse_bitset_test(&after->live_in, idx) ||
         u_sparse_bitset_test(&other_entry->live_in, idx) ||
         nif->condition.ssa == v ||
         nir_def_instr(v)->block->index >= lo ||
         rctx->block_loop[nir_def_instr(v)->block->index] != branch_loop ||
         !is_remat_cheap_alu(nir_def_instr(v));

      if (stays_live) {
         BITSET_SET(free_leaves, idx);
         continue;
      }

      unsigned in_uses = 0;
      unsigned out_uses = 0;
      bool bad_use = false;
      nir_foreach_use_including_if(src, v) {
         if (src_in_branch_range(src, lo, hi)) {
            in_uses++;
         } else {
            out_uses++;
            /* Every outside use must be strictly before the if (otherwise v
             * remains live across the if even after rewriting in-branch uses). */
            if (nir_src_is_if(src) && nir_src_use_if(src) == nif) {
               bad_use = true;
               break;
            }
            if (src_use_block_index(src) >= lo) {
               bad_use = true;
               break;
            }
         }
      }

      if (bad_use || in_uses == 0 || out_uses == 0) {
         BITSET_SET(free_leaves, idx);
         continue;
      }

      BITSET_SET(cand_set, idx);
      util_dynarray_append(&cand_defs, v);
   }

   const unsigned nr_cands =
      util_dynarray_num_elements(&cand_defs, nir_def *);
   if (nr_cands < 2) {
      util_dynarray_fini(&cand_defs);
      ralloc_free(memctx);
      return false;
   }

   struct cand_cone *cones = rzalloc_array(memctx, struct cand_cone, nr_cands);
   unsigned nr_valid = 0;
   for (unsigned i = 0; i < nr_cands; ++i) {
      nir_def *v = *util_dynarray_element(&cand_defs, nir_def *, i);
      struct cand_cone c = {.root = v, .active = true};
      if (expand_cone_dfs(rctx, v, 0, branch_loop, lo, cand_set, free_leaves,
                          &c)) {
         cones[nr_valid++] = c;
      } else {
         /* Not rematerializable: stays live-in to entry. */
         BITSET_CLEAR(cand_set, v->index);
         BITSET_SET(free_leaves, v->index);
      }
   }
   util_dynarray_fini(&cand_defs);

   if (nr_valid < 2) {
      ralloc_free(memctx);
      return false;
   }

   /* Iteratively prune active candidates whose unique non-free leaves cost
    * at least as many halves as the candidate saves. */
   uint32_t *leaf_ref = rzalloc_array(memctx, uint32_t, rctx->ssa_alloc);
   for (unsigned i = 0; i < nr_valid; ++i) {
      for (unsigned l = 0; l < cones[i].nr_leaves; ++l)
         leaf_ref[cones[i].leaves[l]]++;
   }

   bool pruned;
   do {
      pruned = false;
      for (unsigned i = 0; i < nr_valid; ++i) {
         if (!cones[i].active)
            continue;
         unsigned unique_leaf_h = 0;
         for (unsigned l = 0; l < cones[i].nr_leaves; ++l) {
            unsigned li = cones[i].leaves[l];
            if (BITSET_TEST(free_leaves, li))
               continue;
            if (leaf_ref[li] == 1)
               unique_leaf_h += def_halves(rctx->def_by_index[li]);
         }
         if (unique_leaf_h >= def_halves(cones[i].root)) {
            cones[i].active = false;
            for (unsigned l = 0; l < cones[i].nr_leaves; ++l)
               leaf_ref[cones[i].leaves[l]]--;
            pruned = true;
         }
      }
   } while (pruned);

   /* Compute collective saved halves, added leaf halves, and deduplicated ops. */
   BITSET_WORD *chosen_ops = rzalloc_array(memctx, BITSET_WORD, words);
   BITSET_WORD *chosen_leaves = rzalloc_array(memctx, BITSET_WORD, words);
   unsigned saved_halves = 0;
   unsigned added_halves = 0;
   unsigned nr_ops = 0;
   unsigned nr_active = 0;

   for (unsigned i = 0; i < nr_valid; ++i) {
      if (!cones[i].active)
         continue;
      nr_active++;
      saved_halves += def_halves(cones[i].root);
      for (unsigned k = 0; k < cones[i].nr_ops; ++k) {
         unsigned oi = cones[i].ops[k];
         if (!BITSET_TEST(chosen_ops, oi)) {
            BITSET_SET(chosen_ops, oi);
            nr_ops++;
         }
      }
      for (unsigned l = 0; l < cones[i].nr_leaves; ++l) {
         unsigned li = cones[i].leaves[l];
         if (BITSET_TEST(free_leaves, li) || BITSET_TEST(chosen_ops, li))
            continue;
         if (!BITSET_TEST(chosen_leaves, li)) {
            BITSET_SET(chosen_leaves, li);
            added_halves += def_halves(rctx->def_by_index[li]);
         }
      }
   }

   /* Re-verify added_halves in case an earlier leaf turned out to be in
    * chosen_ops of a later candidate. */
   added_halves = 0;
   BITSET_FOREACH_SET(idx, chosen_leaves, rctx->ssa_alloc) {
      if (!BITSET_TEST(chosen_ops, idx))
         added_halves += def_halves(rctx->def_by_index[idx]);
   }

   if (nr_active < 2 || nr_ops == 0 || nr_ops > MAX_BRANCH_OPS ||
       saved_halves < added_halves + MIN_NET_SAVED_HALF ||
       nr_ops > (saved_halves - added_halves) * MAX_OPS_PER_HALF) {
      ralloc_free(memctx);
      return false;
   }

   /* Collect chosen_ops sorted in original program order (topological order). */
   unsigned *sorted_ops = ralloc_array(memctx, unsigned, nr_ops);
   unsigned pos = 0;
   BITSET_FOREACH_SET(idx, chosen_ops, rctx->ssa_alloc)
      sorted_ops[pos++] = idx;

   /* Insertion sort by rctx->instr_order (nr_ops <= 128). */
   for (unsigned i = 1; i < nr_ops; ++i) {
      unsigned key_op = sorted_ops[i];
      uint32_t key_ord = rctx->instr_order[key_op];
      unsigned j = i;
      while (j > 0 && rctx->instr_order[sorted_ops[j - 1]] > key_ord) {
         sorted_ops[j] = sorted_ops[j - 1];
         j--;
      }
      sorted_ops[j] = key_op;
   }

   /* Index instructions inside entry so we can place each cloned cone right
    * before its earliest use in entry (keeping cloned temps ultra-short-lived). */
   unsigned entry_len = 0;
   nir_foreach_instr(instr, entry)
      entry_len++;
   nir_instr **entry_instrs =
      entry_len ? ralloc_array(memctx, nir_instr *, entry_len) : NULL;
   unsigned ei = 0;
   nir_foreach_instr(instr, entry)
      entry_instrs[ei++] = instr;

   /* anchor_pos[ssa_idx]: 0 means top of entry (before first non-phi),
    * k > 0 means before entry_instrs[k - 1]. UINT32_MAX means unset. */
   uint32_t *anchor_pos = ralloc_array(memctx, uint32_t, rctx->ssa_alloc);
   for (unsigned i = 0; i < nr_ops; ++i)
      anchor_pos[sorted_ops[i]] = UINT32_MAX;

   for (unsigned i = 0; i < nr_valid; ++i) {
      if (!cones[i].active)
         continue;
      nir_def *v = cones[i].root;
      uint32_t earliest = UINT32_MAX;
      nir_foreach_use_including_if(src, v) {
         if (!src_in_branch_range(src, lo, hi))
            continue;
         if (nir_src_is_if(src)) {
            earliest = 0;
            break;
         }
         nir_instr *parent = nir_src_use_instr(src);
         if (parent->block != entry || parent->type == nir_instr_type_phi) {
            earliest = 0;
            break;
         }
         for (unsigned k = 0; k < entry_len; ++k) {
            if (entry_instrs[k] == parent) {
               earliest = MIN2(earliest, k + 1u);
               break;
            }
         }
      }
      if (earliest == UINT32_MAX)
         earliest = 0;
      anchor_pos[v->index] = MIN2(anchor_pos[v->index], earliest);
   }

   /* Propagate earliest anchor backward through cloned_ops in reverse topo order. */
   for (int i = (int)nr_ops - 1; i >= 0; --i) {
      unsigned oi = sorted_ops[i];
      uint32_t cur = anchor_pos[oi];
      if (cur == UINT32_MAX)
         cur = 0;
      anchor_pos[oi] = cur;
      nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(rctx->def_by_index[oi]));
      const unsigned nr_srcs = nir_op_infos[alu->op].num_inputs;
      for (unsigned s = 0; s < nr_srcs; ++s) {
         unsigned si = alu->src[s].src.ssa->index;
         if (BITSET_TEST(chosen_ops, si))
            anchor_pos[si] = MIN2(anchor_pos[si], cur);
      }
   }

   nir_instr *first_non_phi = NULL;
   nir_foreach_instr(instr, entry) {
      if (instr->type != nir_instr_type_phi) {
         first_non_phi = instr;
         break;
      }
   }

   /* Clone ops in forward topological order and insert at their anchors. */
   nir_def **cloned_def = rzalloc_array(memctx, nir_def *, rctx->ssa_alloc);
   for (unsigned i = 0; i < nr_ops; ++i) {
      unsigned oi = sorted_ops[i];
      nir_instr *orig = nir_def_instr(rctx->def_by_index[oi]);
      nir_instr *clone = nir_instr_clone(rctx->shader, orig);
      nir_alu_instr *calu = nir_instr_as_alu(clone);
      calu->def.divergent = nir_instr_as_alu(orig)->def.divergent;
      const unsigned nr_srcs = nir_op_infos[calu->op].num_inputs;
      for (unsigned s = 0; s < nr_srcs; ++s) {
         unsigned si = calu->src[s].src.ssa->index;
         if (cloned_def[si])
            calu->src[s].src = nir_src_for_ssa(cloned_def[si]);
      }

      nir_cursor cursor;
      if (anchor_pos[oi] == 0) {
         cursor = first_non_phi ? nir_before_instr(first_non_phi)
                                : nir_after_block_before_jump(entry);
      } else {
         cursor = nir_before_instr(entry_instrs[anchor_pos[oi] - 1u]);
      }
      nir_instr_insert(cursor, clone);
      cloned_def[oi] = &calu->def;
   }

   /* Rewrite all in-branch uses of every active candidate root. */
   for (unsigned i = 0; i < nr_valid; ++i) {
      if (!cones[i].active)
         continue;
      nir_def *v = cones[i].root;
      nir_def *rep = cloned_def[v->index];
      assert(rep != NULL);
      nir_foreach_use_including_if_safe(src, v) {
         if (src_in_branch_range(src, lo, hi))
            nir_src_rewrite(src, rep);
      }
   }

   ralloc_free(memctx);
   return true;
}

static bool
walk_cf_list(struct remat_ctx *rctx, struct exec_list *cf_list)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         /* Process inner ifs first? Process outer first so rewritten uses stay
          * cleanly mapped to live_defs; stop after first mutation per impl or
          * re-run loop cleanly. */
         if (process_if_side(rctx, nif, true))
            return true;
         if (process_if_side(rctx, nif, false))
            return true;
         if (walk_cf_list(rctx, &nif->then_list))
            return true;
         if (walk_cf_list(rctx, &nif->else_list))
            return true;
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (walk_cf_list(rctx, &loop->body))
            return true;
         if (walk_cf_list(rctx, &loop->continue_list))
            return true;
         break;
      }
      default:
         break;
      }
   }
   return progress;
}

bool
agx_nir_opt_remat_branch_cones(nir_shader *shader)
{
   bool any_progress = false;

   nir_foreach_function_with_impl(func, impl, shader) {
      if (func->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_block_index);
      if (impl->num_blocks < 4) {
         nir_no_progress(impl);
         continue;
      }

      bool impl_progress = false;
      /* Bounded fixed-point over conditional branches so live_defs stay exact
       * after each branch rewrite. */
      for (unsigned iter = 0; iter < 16; ++iter) {
         nir_metadata_require(impl, nir_metadata_live_defs |
                                       nir_metadata_dominance |
                                       nir_metadata_block_index |
                                       (shader->options ? nir_metadata_divergence
                                                        : nir_metadata_none));

         void *memctx = ralloc_context(NULL);
         struct remat_ctx rctx = {
            .shader = shader,
            .impl = impl,
            .block_loop = rzalloc_array(memctx, nir_loop *, impl->num_blocks),
            .def_by_index = rzalloc_array(memctx, nir_def *, impl->ssa_alloc),
            .use_count = rzalloc_array(memctx, uint32_t, impl->ssa_alloc),
            .instr_order = rzalloc_array(memctx, uint32_t, impl->ssa_alloc),
            .ssa_alloc = impl->ssa_alloc,
         };

         record_block_loops(&impl->body, NULL, rctx.block_loop);

         uint32_t order = 1;
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               nir_def *def = nir_instr_def(instr);
               if (def) {
                  rctx.def_by_index[def->index] = def;
                  rctx.instr_order[def->index] = order++;
                  unsigned cnt = 0;
                  nir_foreach_use_including_if(src, def)
                     cnt++;
                  rctx.use_count[def->index] = cnt;
               }
            }
         }

         const bool changed = walk_cf_list(&rctx, &impl->body);
         ralloc_free(memctx);

         if (!changed)
            break;

         impl_progress = true;
         nir_progress(true, impl, nir_metadata_control_flow);
      }

      if (impl_progress) {
         any_progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   return any_progress;
}
