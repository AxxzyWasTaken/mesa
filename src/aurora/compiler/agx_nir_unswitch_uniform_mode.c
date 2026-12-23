/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"

/*
 * A shader often supports two modes and picks one with a constant buffer flag
 * that is the same for the whole dispatch, for example an orthographic or a
 * perspective camera:
 *
 *    pos = ortho ? row * z + (a + b) : (row + a + b) * z;
 *
 * Written as a select, both sides are computed for every position. Written as
 * a branch, every use splits the program into blocks, and AGX3 waits for the
 * loads of a block before leaving it. When a mode is tested often enough,
 * test it once and keep a copy of the remaining code for each side. Only one
 * copy runs, and it keeps the expressions of the original shader, rounding
 * included.
 *
 * Runs after preamble formation, so a mode is a comparison of preamble values,
 * and before multiply-add fusion, which sees the uses that are left.
 */

/* A copy pays for itself in the instruction cache only when it saves real
 * work: FP32 operations (they share one pipe) of the cheaper mode, or
 * branches between the loads.
 */
#define MIN_FP32_SAVED     24
#define MIN_BRANCHES       4
#define MAX_CANDIDATES     16
#define MAX_SPLITS         2
#define MAX_INSTRS         9000

struct mode_cost {
   unsigned fp32;
   unsigned total;
};

static bool
is_mode(const nir_alu_instr *alu)
{
   if (alu->def.num_components != 1 || alu->def.bit_size != 1 ||
       !nir_alu_instr_is_comparison(alu))
      return false;

   bool preamble = false;
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
      nir_def *def = alu->src[i].src.ssa;
      nir_intrinsic_instr *intr = nir_def_as_intrinsic_or_null(def);
      if (intr && intr->intrinsic == nir_intrinsic_load_preamble)
         preamble = true;
      else if (!nir_src_is_const(nir_src_for_ssa(def)))
         return false;
   }
   return preamble;
}

/* Value of a boolean when `mode` has the value `value`, or -1 if unknown. */
static int
known_value(const nir_def *def, const nir_def *mode, bool value)
{
   if (def == mode)
      return value;
   nir_alu_instr *alu = nir_def_as_alu_or_null(def);
   if (alu && alu->op == nir_op_inot && alu->src[0].src.ssa == mode)
      return !value;
   return -1;
}

static bool
block_is_dead(nir_block *block, const nir_def *mode, bool value)
{
   for (nir_cf_node *node = &block->cf_node; node->parent;
        node = node->parent) {
      if (node->parent->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(node->parent);
      int known = known_value(nif->condition.ssa, mode, value);
      if (known < 0)
         continue;
      bool in_then = false;
      foreach_list_typed(nir_cf_node, child, node, &nif->then_list)
         in_then |= child == node;
      if (in_then != (bool)known)
         return true;
   }
   return false;
}

struct live_state {
   BITSET_WORD *live;
   struct util_dynarray worklist;
};

static bool
mark_src(nir_src *src, void *data)
{
   struct live_state *s = data;
   if (!BITSET_TEST(s->live, src->ssa->index)) {
      BITSET_SET(s->live, src->ssa->index);
      util_dynarray_append(&s->worklist, nir_def_instr(src->ssa));
   }
   return true;
}

/* Count the instructions that run when `mode` is `value`. With `fold`, a
 * select on the mode needs only the source it picks.
 */
static struct mode_cost
count_live(nir_function_impl *impl, const nir_def *mode, bool value, bool fold,
           BITSET_WORD *live, const BITSET_WORD *dead_blocks)
{
   struct live_state s = {.live = live};
   memset(live, 0, BITSET_BYTES(impl->ssa_alloc));
   s.worklist = UTIL_DYNARRAY_INIT;

   nir_foreach_block(block, impl) {
      if (BITSET_TEST(dead_blocks, block->index))
         continue;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (!(nir_intrinsic_infos[intr->intrinsic].flags &
               NIR_INTRINSIC_CAN_ELIMINATE))
            nir_foreach_src(instr, mark_src, &s);
      }
      nir_if *nif = nir_block_get_following_if(block);
      if (nif && !(fold && known_value(nif->condition.ssa, mode, value) >= 0))
         mark_src(&nif->condition, &s);
   }

   struct mode_cost cost = {0};
   while (util_dynarray_num_elements(&s.worklist, nir_instr *)) {
      nir_instr *instr = util_dynarray_pop(&s.worklist, nir_instr *);
      if (instr->type == nir_instr_type_phi) {
         nir_foreach_phi_src(src, nir_instr_as_phi(instr)) {
            if (!BITSET_TEST(dead_blocks, src->pred->index))
               mark_src(&src->src, &s);
         }
         continue;
      }

      nir_alu_instr *alu =
         instr->type == nir_instr_type_alu ? nir_instr_as_alu(instr) : NULL;
      if (fold && alu && alu->op == nir_op_bcsel) {
         int known = known_value(alu->src[0].src.ssa, mode, value);
         if (known >= 0) {
            mark_src(&alu->src[known ? 1 : 2].src, &s);
            continue;
         }
      }

      if (instr->type != nir_instr_type_load_const)
         cost.total++;
      if (alu && alu->def.bit_size == 32 &&
          (alu->op == nir_op_fadd || alu->op == nir_op_fmul ||
           alu->op == nir_op_ffma))
         cost.fp32++;
      nir_foreach_src(instr, mark_src, &s);
   }

   util_dynarray_fini(&s.worklist);
   return cost;
}

static nir_block *
use_block(nir_src *src)
{
   if (nir_src_is_if(src))
      return nir_cf_node_as_block(
         nir_cf_node_prev(&nir_src_use_if(src)->cf_node));
   return nir_src_use_instr(src)->block;
}

struct region {
   nir_cursor begin;
   unsigned first, last;
};

static bool
def_is_contained(nir_def *def, void *data)
{
   const struct region *r = data;
   nir_foreach_use_including_if(src, def) {
      unsigned index = use_block(src)->index;
      if (index < r->first || index > r->last)
         return false;
   }
   return true;
}

/* Find the innermost tail of a control flow list, outside all loops, that
 * holds every use of the mode and defines nothing that is used after it.
 */
static bool
find_region(nir_function_impl *impl, nir_def *mode, struct region *r)
{
   unsigned first = UINT_MAX, last = 0;
   nir_block *first_block = NULL;
   nir_foreach_use_including_if(src, mode) {
      nir_block *block = use_block(src);
      if (block->index < first) {
         first = block->index;
         first_block = block;
      }
      last = MAX2(last, block->index);
   }
   if (!first_block)
      return false;

   for (nir_cf_node *node = &first_block->cf_node;
        node->type != nir_cf_node_function; node = node->parent) {
      bool in_loop = false;
      for (nir_cf_node *p = node->parent; p; p = p->parent)
         in_loop |= p->type == nir_cf_node_loop;
      if (in_loop)
         continue;

      /* Take the block in front of a nested node along: it computes what the
       * node uses.
       */
      nir_block *begin = node->type == nir_cf_node_block
                            ? nir_cf_node_as_block(node)
                            : nir_cf_node_as_block(nir_cf_node_prev(node));
      nir_cf_node *end = node;
      while (nir_cf_node_next(end))
         end = nir_cf_node_next(end);

      r->begin = nir_after_phis(begin);
      r->first = begin->index;
      r->last = nir_cf_node_as_block(end)->index;
      if (last > r->last)
         continue;

      bool contained = true;
      nir_foreach_block(block, impl) {
         if (block->index < r->first || block->index > r->last)
            continue;
         nir_foreach_instr(instr, block) {
            if (block == begin && instr->type == nir_instr_type_phi)
               continue;
            if (instr->type == nir_instr_type_jump) {
               nir_jump_type type = nir_instr_as_jump(instr)->type;
               contained &= type == nir_jump_break || type == nir_jump_continue;
            }
            nir_def *def = nir_instr_def(instr);
            contained &= !def || def_is_contained(def, r);
         }
      }
      if (contained)
         return true;
   }
   return false;
}

static void
specialize(nir_builder *b, struct exec_list *list, nir_def *mode, bool value)
{
   nir_block *first = nir_cf_node_as_block(
      exec_node_data(nir_cf_node, exec_list_get_head(list), node));
   nir_block *last = nir_cf_node_as_block(
      exec_node_data(nir_cf_node, exec_list_get_tail(list), node));

   b->cursor = nir_before_cf_list(list);
   nir_def *imm = nir_imm_bool(b, value);
   nir_foreach_use_including_if_safe(src, mode) {
      unsigned index = use_block(src)->index;
      if (index >= first->index && index <= last->index)
         nir_src_rewrite(src, imm);
   }
}

static bool
fold_known_select(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_bcsel || alu->def.num_components != 1 ||
       !nir_src_is_const(alu->src[0].src))
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   const nir_alu_src *src = &alu->src[
      nir_src_comp_as_bool(alu->src[0].src, alu->src[0].swizzle[0]) ? 1 : 2];
   nir_def_replace(&alu->def, nir_channel(b, src->src.ssa, src->swizzle[0]));
   return true;
}

static bool
unswitch_one(nir_function_impl *impl)
{
   nir_metadata_require(impl, nir_metadata_block_index);
   nir_index_ssa_defs(impl);

   unsigned instrs = 0, nr = 0;
   nir_def *modes[MAX_CANDIDATES];
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         instrs++;
         if (instr->type != nir_instr_type_alu || nr == MAX_CANDIDATES ||
             !is_mode(nir_instr_as_alu(instr)))
            continue;
         modes[nr++] = nir_instr_def(instr);
      }
   }
   if (!nr || instrs * 2 > MAX_INSTRS)
      return false;

   BITSET_WORD *live = BITSET_CALLOC(impl->ssa_alloc);
   BITSET_WORD *dead = BITSET_CALLOC(impl->num_blocks);
   nir_def *best = NULL;
   struct region best_region;
   unsigned best_score = 0;
   for (unsigned m = 0; live && dead && m < nr; ++m) {
      unsigned selects = 0, branches = 0, saved = UINT_MAX;
      nir_foreach_use_including_if(src, modes[m]) {
         if (nir_src_is_if(src))
            branches++;
         else
            selects++;
      }
      if (selects < 4 && branches < MIN_BRANCHES)
         continue;

      for (unsigned value = 0; value < 2; ++value) {
         nir_foreach_block(block, impl) {
            if (block_is_dead(block, modes[m], value))
               BITSET_SET(dead, block->index);
            else
               BITSET_CLEAR(dead, block->index);
         }
         struct mode_cost before =
            count_live(impl, modes[m], value, false, live, dead);
         struct mode_cost after =
            count_live(impl, modes[m], value, true, live, dead);
         saved = MIN2(saved, before.fp32 - MIN2(before.fp32, after.fp32));
      }

      unsigned score = saved + branches * (MIN_FP32_SAVED / MIN_BRANCHES);
      struct region r;
      if (score >= MIN_FP32_SAVED && score > best_score &&
          find_region(impl, modes[m], &r)) {
         best = modes[m];
         best_region = r;
         best_score = score;
      }
   }
   free(live);
   free(dead);
   if (!best)
      return false;

   /* The comparison may be inside the region. Repeat it in front. */
   nir_builder b = nir_builder_at(best_region.begin);
   nir_alu_instr *cmp = nir_def_as_alu(best);
   nir_alu_instr *copy =
      nir_instr_as_alu(nir_instr_clone(b.shader, &cmp->instr));
   for (unsigned i = 0; i < nir_op_infos[cmp->op].num_inputs; ++i) {
      nir_instr *src =
         nir_instr_clone(b.shader, nir_def_instr(cmp->src[i].src.ssa));
      nir_builder_instr_insert(&b, src);
      copy->src[i].src = nir_src_for_ssa(nir_instr_def(src));
   }
   nir_builder_instr_insert(&b, &copy->instr);

   nir_if *nif = nir_push_if(&b, &copy->def);
   nir_pop_if(&b, nif);

   nir_cf_node *tail = &nif->cf_node;
   while (nir_cf_node_next(tail))
      tail = nir_cf_node_next(tail);

   nir_cf_list list, clone;
   nir_cf_extract(&list, nir_after_cf_node(&nif->cf_node),
                  nir_after_block(nir_cf_node_as_block(tail)));
   struct hash_table *map = _mesa_pointer_hash_table_create(NULL);
   nir_cf_list_clone(&clone, &list, &nif->cf_node, map);
   struct hash_entry *he = _mesa_hash_table_search(map, best);
   nir_def *best_clone = he ? he->data : best;
   _mesa_hash_table_destroy(map, NULL);
   nir_cf_reinsert(&list, nir_before_cf_list(&nif->then_list));
   nir_cf_reinsert(&clone, nir_before_cf_list(&nif->else_list));

   nir_progress(true, impl, nir_metadata_none);
   nir_metadata_require(impl, nir_metadata_block_index);
   specialize(&b, &nif->then_list, best, true);
   specialize(&b, &nif->else_list, best_clone, false);
   return true;
}

bool
agx_nir_unswitch_uniform_mode(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   unsigned splits = 0;

   while (splits < MAX_SPLITS && unswitch_one(impl)) {
      ++splits;
      bool progress;
      do {
         progress = false;
         NIR_PASS(progress, nir, nir_opt_constant_folding);
         NIR_PASS(progress, nir, nir_shader_alu_pass, fold_known_select,
                  nir_metadata_control_flow, NULL);
         NIR_PASS(progress, nir, nir_opt_dead_cf);
      } while (progress);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
   }

   if (!splits)
      return nir_no_progress(impl);
   return true;
}
