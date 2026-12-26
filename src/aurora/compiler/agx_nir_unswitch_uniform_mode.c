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
 * work: ALU/SFU operations of the cheaper mode, or branches between loads.
 *
 * SFU transcendentals (flog2/fexp2/frcp/frsq/fsqrt/trig/fpow) share a
 * narrower pipe than FP32/FP16 ALU on Apple Silicon, so weight each SFU op at
 * 4x an FP32 op. FP16 fadd/fmul/ffma runs at 1x-2x the FP32 rate across
 * M4-M6, so count it at half an FP32 op.
 *
 * One-sided feature or camera toggles (such as an SDR/HDR gamma toggle or an
 * orthographic/perspective culling formula where one arm is a passthrough or
 * constant) have zero math savings on the heavier arm, while still folding
 * away all selects on that arm. Allow asymmetric splits when the cheaper arm
 * eliminates substantial SFU+math work without duplicating oversized shaders.
 */
#define MIN_FP32_SAVED      24
#define MIN_BRANCHES        4
#define SFU_WEIGHT          4
#define MIN_ASYM_SFU_SAVED  2
#define MIN_ASYM_MATH_SAVED 40
#define MAX_ASYM_INSTRS     3000
#define MAX_CANDIDATES      16
#define MAX_SPLITS          2
#define MAX_INSTRS          9000

struct mode_cost {
   unsigned fp32;
   unsigned fp16;
   unsigned sfu;
};

static bool
op_is_sfu(nir_op op)
{
   switch (op) {
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fsqrt:
   case nir_op_fexp2:
   case nir_op_flog2:
   case nir_op_fsin:
   case nir_op_fcos:
   case nir_op_fsin_agx:
   case nir_op_fsinc_agx3:
   case nir_op_fpow:
      return true;
   default:
      return false;
   }
}

static bool
is_mode_instr(const nir_instr *instr)
{
   /* On M5/M6 (where agx_nir_export_select_flags_as_halves does not run) or
    * when a preamble-computed flag has non-select uses, the dispatch-uniform
    * mode arrives directly as a 1-bit load_preamble.
    */
   if (instr->type == nir_instr_type_intrinsic) {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      return intr->intrinsic == nir_intrinsic_load_preamble &&
             intr->def.num_components == 1 && intr->def.bit_size == 1;
   }
   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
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

static void
count_mode_uses(nir_def *def, unsigned *selects, unsigned *others,
                unsigned *branches, bool recurse_inot)
{
   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src)) {
         (*branches)++;
         continue;
      }
      nir_instr *use = nir_src_use_instr(src);
      if (use->type != nir_instr_type_alu) {
         (*others)++;
         continue;
      }
      nir_alu_instr *alu = nir_instr_as_alu(use);
      if (recurse_inot && alu->op == nir_op_inot &&
          alu->def.num_components == 1 && alu->def.bit_size == 1) {
         count_mode_uses(&alu->def, selects, others, branches, false);
      } else if (alu->op == nir_op_bcsel && src == &alu->src[0].src) {
         (*selects)++;
      } else {
         (*others)++;
      }
   }
}

static bool
preamble_loads_equal(const nir_intrinsic_instr *a, const nir_intrinsic_instr *b)
{
   return a->intrinsic == nir_intrinsic_load_preamble &&
          b->intrinsic == nir_intrinsic_load_preamble &&
          a->def.num_components == b->def.num_components &&
          a->def.bit_size == b->def.bit_size &&
          nir_intrinsic_base(a) == nir_intrinsic_base(b) &&
          nir_intrinsic_preamble_class(a) == nir_intrinsic_preamble_class(b);
}

static bool
mode_alu_srcs_equal(const nir_alu_src *a, const nir_alu_src *b)
{
   if (a->src.ssa->bit_size != b->src.ssa->bit_size)
      return false;
   const unsigned swz_a = a->swizzle[0];
   const unsigned swz_b = b->swizzle[0];
   if (nir_src_is_const(a->src) && nir_src_is_const(b->src)) {
      return nir_src_comp_as_uint(a->src, swz_a) ==
             nir_src_comp_as_uint(b->src, swz_b);
   }
   const nir_intrinsic_instr *ia = nir_def_as_intrinsic_or_null(a->src.ssa);
   const nir_intrinsic_instr *ib = nir_def_as_intrinsic_or_null(b->src.ssa);
   return ia && ib && swz_a == swz_b && preamble_loads_equal(ia, ib);
}

static bool
mode_defs_equal(const nir_def *a, const nir_def *b)
{
   if (a == b)
      return true;
   const nir_instr *ia = nir_def_instr(a);
   const nir_instr *ib = nir_def_instr(b);
   if (ia->type != ib->type || !is_mode_instr(ia) || !is_mode_instr(ib))
      return false;

   if (ia->type == nir_instr_type_intrinsic) {
      return preamble_loads_equal(nir_instr_as_intrinsic(ia),
                                  nir_instr_as_intrinsic(ib));
   }

   const nir_alu_instr *aa = nir_instr_as_alu(ia);
   const nir_alu_instr *ab = nir_instr_as_alu(ib);
   if (aa->op != ab->op)
      return false;

   const unsigned n = nir_op_infos[aa->op].num_inputs;
   bool direct = true;
   for (unsigned i = 0; i < n; ++i) {
      if (!mode_alu_srcs_equal(&aa->src[i], &ab->src[i])) {
         direct = false;
         break;
      }
   }
   if (direct)
      return true;

   if (n == 2 && (nir_op_infos[aa->op].algebraic_properties &
                  NIR_OP_IS_2SRC_COMMUTATIVE)) {
      return mode_alu_srcs_equal(&aa->src[0], &ab->src[1]) &&
             mode_alu_srcs_equal(&aa->src[1], &ab->src[0]);
   }
   return false;
}

/* Value of a boolean when `mode` has the value `value`, or -1 if unknown.
 * Keep scoring restricted to the chosen `mode` def so equivalent duplicates
 * outside find_region() cannot inflate split scores with unrealised savings.
 */
static int
known_value(const nir_def *def, const nir_def *mode, bool value)
{
   if (def == mode)
      return value;
   nir_alu_instr *alu = nir_def_as_alu_or_null(def);
   if (alu && alu->op == nir_op_inot && alu->def.num_components == 1 &&
       alu->def.bit_size == 1 && alu->src[0].src.ssa == mode)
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

      if (alu) {
         if (op_is_sfu(alu->op)) {
            cost.sfu++;
         } else if (alu->op == nir_op_fadd || alu->op == nir_op_fmul ||
                    alu->op == nir_op_ffma) {
            if (alu->def.bit_size == 32)
               cost.fp32++;
            else if (alu->def.bit_size == 16)
               cost.fp16++;
         }
      }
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

static void
collect_use_bounds(nir_def *def, unsigned *first, nir_block **first_block,
                   unsigned *last, bool recurse_inot)
{
   nir_foreach_use_including_if(src, def) {
      if (recurse_inot && !nir_src_is_if(src)) {
         nir_instr *use = nir_src_use_instr(src);
         if (use->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(use);
            if (alu->op == nir_op_inot && alu->def.num_components == 1 &&
                alu->def.bit_size == 1) {
               collect_use_bounds(&alu->def, first, first_block, last, false);
               continue;
            }
         }
      }
      nir_block *block = use_block(src);
      if (block->index < *first) {
         *first = block->index;
         *first_block = block;
      }
      *last = MAX2(*last, block->index);
   }
}

/* Find the innermost tail of a control flow list, outside all loops, that
 * holds every use of the mode and defines nothing that is used after it.
 */
static bool
find_region(nir_function_impl *impl, nir_def *mode, struct region *r)
{
   unsigned first = UINT_MAX, last = 0;
   nir_block *first_block = NULL;
   collect_use_bounds(mode, &first, &first_block, &last, true);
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

      /* Keep leading workgroup/memory barriers outside the duplicated arms:
       * barriers define no SSA values and cannot be simplified by mode
       * specialization.
       */
      nir_cursor begin_cursor = nir_after_phis(begin);
      nir_foreach_instr(instr, begin) {
         if (instr->type == nir_instr_type_phi)
            continue;
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_barrier) {
            begin_cursor = nir_after_instr(instr);
            continue;
         }
         break;
      }

      r->begin = begin_cursor;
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
rewrite_uses_in_range(nir_builder *b, nir_def *def, unsigned first_idx,
                      unsigned last_idx, bool value)
{
   nir_def *imm = NULL;
   nir_foreach_use_including_if_safe(src, def) {
      unsigned index = use_block(src)->index;
      if (index >= first_idx && index <= last_idx) {
         if (!imm)
            imm = nir_imm_bool(b, value);
         nir_src_rewrite(src, imm);
      }
   }
}

static void
specialize_def(nir_builder *b, nir_def *def, unsigned first_idx,
               unsigned last_idx, bool value)
{
   rewrite_uses_in_range(b, def, first_idx, last_idx, value);

   /* If an inot(def) was defined before the split region, specialize its uses
    * inside this arm as well. inot(def) inside the arm will fold via constant
    * folding once its mode source is rewritten above.
    */
   nir_foreach_use_safe(src, def) {
      nir_instr *use = nir_src_use_instr(src);
      if (use->block->index >= first_idx && use->block->index <= last_idx)
         continue;
      if (use->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(use);
      if (alu->op == nir_op_inot && alu->def.num_components == 1 &&
          alu->def.bit_size == 1)
         rewrite_uses_in_range(b, &alu->def, first_idx, last_idx, !value);
   }
}

static void
specialize(nir_function_impl *impl, nir_builder *b, struct exec_list *list,
           nir_def *mode, bool value)
{
   nir_block *first = nir_cf_node_as_block(
      exec_node_data(nir_cf_node, exec_list_get_head(list), node));
   nir_block *last = nir_cf_node_as_block(
      exec_node_data(nir_cf_node, exec_list_get_tail(list), node));

   b->cursor = nir_before_cf_list(list);

   /* Rewrite `mode` and any duplicate equivalent preamble load/comparison
    * defs (before or inside the arm) whose uses lie within this arm.
    */
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (def && mode_defs_equal(def, mode))
            specialize_def(b, def, first->index, last->index, value);
      }
   }
}

static nir_def *
clone_mode(nir_builder *b, nir_def *best)
{
   nir_instr *orig = nir_def_instr(best);
   if (orig->type == nir_instr_type_intrinsic) {
      nir_instr *copy = nir_instr_clone(b->shader, orig);
      nir_builder_instr_insert(b, copy);
      return nir_instr_def(copy);
   }

   nir_alu_instr *cmp = nir_instr_as_alu(orig);
   nir_alu_instr *copy =
      nir_instr_as_alu(nir_instr_clone(b->shader, &cmp->instr));
   for (unsigned i = 0; i < nir_op_infos[cmp->op].num_inputs; ++i) {
      nir_instr *src =
         nir_instr_clone(b->shader, nir_def_instr(cmp->src[i].src.ssa));
      nir_builder_instr_insert(b, src);
      copy->src[i].src = nir_src_for_ssa(nir_instr_def(src));
   }
   nir_builder_instr_insert(b, &copy->instr);
   return &copy->def;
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
unswitch_one(nir_function_impl *impl, bool allow_asym, bool *used_asym)
{
   nir_metadata_require(impl, nir_metadata_block_index);
   nir_index_ssa_defs(impl);

   unsigned instrs = 0, nr = 0;
   nir_def *modes[MAX_CANDIDATES];
   unsigned mode_branches[MAX_CANDIDATES];
   bool mode_asym[MAX_CANDIDATES];
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         instrs++;
         if (nr == MAX_CANDIDATES || !is_mode_instr(instr))
            continue;
         nir_def *def = nir_instr_def(instr);
         unsigned selects = 0, others = 0, branches = 0, direct = 0;
         nir_foreach_use(src, def)
            direct++;
         count_mode_uses(def, &selects, &others, &branches, true);
         if (MAX2(direct, selects + others) < 4 && branches < MIN_BRANCHES)
            continue;
         modes[nr] = def;
         mode_branches[nr] = branches;
         mode_asym[nr] = selects >= 4 || branches >= MIN_BRANCHES;
         nr++;
      }
   }
   if (!nr || instrs * 2 > MAX_INSTRS)
      return false;

   BITSET_WORD *live = BITSET_CALLOC(impl->ssa_alloc);
   BITSET_WORD *dead = BITSET_CALLOC(impl->num_blocks);
   nir_def *best = NULL;
   struct region best_region;
   unsigned best_score = 0;
   bool best_is_asym = false;
   for (unsigned m = 0; live && dead && m < nr; ++m) {
      unsigned branches = mode_branches[m];
      unsigned min_math = UINT_MAX;
      unsigned max_math = 0;
      unsigned max_sfu = 0;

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
         unsigned s_fp32 = before.fp32 - MIN2(before.fp32, after.fp32);
         unsigned s_fp16 = before.fp16 - MIN2(before.fp16, after.fp16);
         unsigned s_sfu = before.sfu - MIN2(before.sfu, after.sfu);
         unsigned s_math = s_fp32 + (s_fp16 / 2) + s_sfu * SFU_WEIGHT;
         min_math = MIN2(min_math, s_math);
         max_math = MAX2(max_math, s_math);
         max_sfu = MAX2(max_sfu, s_sfu);
      }

      unsigned branch_bonus = branches * (MIN_FP32_SAVED / MIN_BRANCHES);
      unsigned sym_score = min_math + branch_bonus;
      bool sym_qualifies = sym_score >= MIN_FP32_SAVED;
      unsigned asym_score =
         (allow_asym && mode_asym[m] && instrs <= MAX_ASYM_INSTRS &&
          max_sfu >= MIN_ASYM_SFU_SAVED && max_math >= MIN_ASYM_MATH_SAVED)
            ? (max_math / 2 + branch_bonus)
            : 0;
      bool qualifies = sym_qualifies || asym_score > 0;
      unsigned score = sym_qualifies ? sym_score : asym_score;
      bool better = !best || (sym_qualifies && best_is_asym) ||
                    (sym_qualifies == !best_is_asym && score > best_score);
      struct region r;
      if (qualifies && better && find_region(impl, modes[m], &r)) {
         best = modes[m];
         best_region = r;
         best_score = score;
         best_is_asym = !sym_qualifies;
      }
   }
   free(live);
   free(dead);
   if (!best)
      return false;

   *used_asym = best_is_asym;

   /* The mode computation may be inside the region. Repeat it in front. */
   nir_builder b = nir_builder_at(best_region.begin);
   nir_def *cond = clone_mode(&b, best);

   nir_if *nif = nir_push_if(&b, cond);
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
   specialize(impl, &b, &nif->then_list, best, true);
   specialize(impl, &b, &nif->else_list, best_clone, false);
   return true;
}

bool
agx_nir_unswitch_uniform_mode(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   unsigned splits = 0;
   bool allow_asym = true;
   bool used_asym = false;

   while (splits < MAX_SPLITS && unswitch_one(impl, allow_asym, &used_asym)) {
      ++splits;
      if (used_asym)
         allow_asym = false;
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
