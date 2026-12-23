/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Load a structure after the branch that chooses where it comes from.
 *
 * A shader that can read one structure from either of two buffers loads every
 * field on both sides of a branch and merges the fields in phis:
 *
 *    if (c) { a0 = load(p, 80); b0 = load(p, 96); ... }
 *    else   { a1 = load(q, 0);  b1 = load(q, 16); ... }
 *    a = phi(a0, a1); b = phi(b0, b1); ...
 *
 * All the fields then stay in registers until their last use, usually across
 * the most expensive part of the shader, though most have one use. A renderer
 * that reads a light this way at the top of its light loop holds some 90
 * halves of light parameters across every texture sample in the loop.
 *
 * Both sides lay the structure out alike, so the two addresses of each field
 * differ by the same constant. Merge the address instead of the fields, and
 * load each field where it is used:
 *
 *    if (c) { s0 = p + 80; }
 *    else   { s1 = q; }
 *    s = phi(s0, s1);
 *    ... a = load(s, 0) ... b = load(s, 16) ...
 *
 * An invocation only gets to a moved load through the side that made its
 * address, where it loaded the same location before, so the moved load is no
 * more speculative than the original. Nothing can write what a reorderable
 * load reads, so it also returns the same value.
 */

#include "compiler/nir/nir_builder.h"
#include "util/format/u_format.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"
#include "nir.h"

/* Where one side of a branch loads one word from. */
struct loaded_word {
   nir_intrinsic_instr *load;
   nir_alu_instr *conversion; /* between the load and the phi, or NULL */
   nir_def *base;
   nir_def *index; /* NULL if constant, and then part of the offset */
   unsigned shift;
   bool sign_extend;
   int64_t offset_B;
};

struct phi_word {
   nir_phi_instr *phi;
   struct loaded_word side[2];
   nir_block *target;
   bool done;
};

static bool
match_loaded_word(nir_def *def, const nir_block *merge,
                  struct loaded_word *word)
{
   nir_scalar s = nir_scalar_resolved(def, 0);
   *word = (struct loaded_word){0};

   if (nir_scalar_is_alu(s)) {
      switch (nir_scalar_alu_op(s)) {
      case nir_op_f2f16:
      case nir_op_i2i16:
      case nir_op_u2u16:
         break;
      default:
         return false;
      }
      word->conversion = nir_def_as_alu(s.def);
      s = nir_scalar_chase_alu_src(s, 0);
      s = nir_scalar_chase_movs(s);
   }

   if (!nir_scalar_is_intrinsic(s))
      return false;

   nir_intrinsic_instr *load = nir_def_as_intrinsic(s.def);
   if (load->intrinsic != nir_intrinsic_load_agx &&
       load->intrinsic != nir_intrinsic_load_constant_agx)
      return false;

   const enum gl_access_qualifier access = nir_intrinsic_access(load);
   if (!(access & ACCESS_CAN_REORDER) ||
       (access & (ACCESS_VOLATILE | ACCESS_COHERENT)))
      return false;

   const enum pipe_format format = nir_intrinsic_format(load);
   if (!(format == PIPE_FORMAT_R32_UINT && load->def.bit_size == 32) &&
       !(format == PIPE_FORMAT_R16_UINT && load->def.bit_size == 16))
      return false;

   /* A load from before the branch is not one that the branch chose. */
   if (nir_block_dominates(load->instr.block, (nir_block *)merge))
      return false;

   const unsigned flags =
      nir_intrinsic_base(load) & ~AGX_NIR_MEMORY_BYTE_OFFSET_MASK;
   const bool index_bytes = flags == AGX_NIR_MEMORY_INDEX_BYTES;
   if (!index_bytes && flags > 3)
      return false;

   const unsigned size_B = load->def.bit_size / 8;
   word->load = load;
   word->base = load->src[0].ssa;
   word->offset_B = (int16_t)((unsigned)nir_intrinsic_base(load) >>
                              AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT) +
                    (int)(s.comp * size_B);

   const unsigned shift = index_bytes ? 0 : flags + util_logbase2(size_B);
   const bool sign_extend = nir_intrinsic_sign_extend(load);
   if (nir_src_is_const(load->src[1])) {
      const int64_t index = sign_extend
                               ? nir_src_as_int(load->src[1])
                               : (int64_t)nir_src_as_uint(load->src[1]);
      word->offset_B += index * (1 << shift);
   } else {
      word->index = load->src[1].ssa;
      word->shift = shift;
      word->sign_extend = sign_extend;
   }
   return true;
}

static bool
same_conversion(const struct phi_word *word)
{
   const nir_alu_instr *a = word->side[0].conversion;
   const nir_alu_instr *b = word->side[1].conversion;

   if (!a || !b)
      return a == b;
   return a->op == b->op && a->fp_math_ctrl == b->fp_math_ctrl;
}

/* Whether one address phi serves both words. */
static bool
same_structure(const struct phi_word *a, const struct phi_word *b)
{
   for (unsigned i = 0; i < 2; ++i) {
      if (a->side[i].base != b->side[i].base ||
          a->side[i].index != b->side[i].index ||
          a->side[i].shift != b->side[i].shift ||
          a->side[i].sign_extend != b->side[i].sign_extend)
         return false;
   }
   return a->side[0].offset_B - a->side[1].offset_B ==
          b->side[0].offset_B - b->side[1].offset_B;
}

static nir_loop *
innermost_loop(nir_block *block)
{
   for (nir_cf_node *node = block->cf_node.parent; node; node = node->parent) {
      if (node->type == nir_cf_node_loop)
         return nir_cf_node_as_loop(node);
   }
   return NULL;
}

/* The last block in the loop of the merge block that dominates all uses. */
static nir_block *
sink_target(nir_def *def, nir_block *merge)
{
   nir_block *lca = NULL;
   nir_foreach_use_including_if(use, def)
      lca =
         nir_dominance_lca(lca, nir_cursor_current_block(nir_before_src(use)));

   while (innermost_loop(lca) != innermost_loop(merge))
      lca = lca->imm_dom;
   return lca;
}

static void
split_64(nir_builder *b, nir_def *def, nir_def **lo, nir_def **hi)
{
   nir_scalar s = nir_scalar_resolved(def, 0);
   if (nir_scalar_is_alu(s) &&
       nir_scalar_alu_op(s) == nir_op_pack_64_2x32_split) {
      nir_scalar x = nir_scalar_chase_alu_src(s, 0);
      nir_scalar y = nir_scalar_chase_alu_src(s, 1);
      *lo = nir_channel(b, x.def, x.comp);
      *hi = nir_channel(b, y.def, y.comp);
   } else {
      *lo = nir_unpack_64_2x32_split_x(b, def);
      *hi = nir_unpack_64_2x32_split_y(b, def);
   }
}

/* Add in 32-bit steps: 64-bit arithmetic has been lowered by now. */
static void
add_64(nir_builder *b, nir_def **lo, nir_def **hi, nir_def *addend_lo,
       nir_def *addend_hi)
{
   *lo = nir_iadd(b, *lo, addend_lo);
   nir_def *carry = nir_bcsel(b, nir_ult(b, *lo, addend_lo), nir_imm_int(b, 1),
                              nir_imm_int(b, 0));
   *hi = nir_iadd(b, *hi, carry);
   if (addend_hi)
      *hi = nir_iadd(b, *hi, addend_hi);
}

/* base + (extend(index) << shift) + offset_B, at the end of one side. */
static nir_def *
build_address(nir_builder *b, nir_block *pred, const struct loaded_word *word,
              int64_t offset_B)
{
   nir_instr *last = nir_block_last_instr(pred);
   b->cursor = nir_after_block(pred);

   nir_def *lo, *hi;
   split_64(b, word->base, &lo, &hi);

   if (word->index) {
      nir_def *index_hi = NULL;
      if (word->sign_extend)
         index_hi = nir_ishr_imm(b, word->index, 32 - MAX2(word->shift, 1));
      else if (word->shift)
         index_hi = nir_ushr_imm(b, word->index, 32 - word->shift);
      add_64(b, &lo, &hi, nir_ishl_imm(b, word->index, word->shift), index_hi);
   }
   if (offset_B) {
      const uint32_t offset_hi = (uint64_t)offset_B >> 32;
      add_64(b, &lo, &hi, nir_imm_int(b, offset_B),
             offset_hi ? nir_imm_int(b, offset_hi) : NULL);
   }
   nir_def *addr = nir_pack_64_2x32_split(b, lo, hi);

   const bool divergent =
      word->base->divergent || (word->index && word->index->divergent);
   for (nir_instr *instr = last ? nir_instr_next(last)
                                : nir_block_first_instr(pred);
        instr; instr = nir_instr_next(instr)) {
      nir_def *def = nir_instr_def(instr);
      def->divergent = divergent && instr->type != nir_instr_type_load_const;
   }
   return addr;
}

/* The cursor before the first use of one of `count` words in `block`. */
static nir_cursor
before_first_use(struct phi_word *const *words, unsigned count,
                 nir_block *block)
{
   nir_instr *first = NULL;
   for (unsigned i = 0; i < count; ++i) {
      nir_foreach_use(use, &words[i]->phi->def) {
         nir_instr *instr = nir_src_use_instr(use);
         if (instr->block == block && instr->type != nir_instr_type_phi &&
             (!first || instr->index < first->index))
            first = instr;
      }
   }
   return first ? nir_before_instr(first) : nir_after_block_before_jump(block);
}

/* Replace `count` words, at most four consecutive locations, with one load. */
static void
load_words(nir_builder *b, nir_def *addr, struct phi_word *const *words,
           unsigned count, unsigned ref, int64_t origin_B)
{
   const struct loaded_word *first = &words[0]->side[ref];
   const struct loaded_word *last = &words[count - 1]->side[ref];
   const unsigned bit_size = first->load->def.bit_size;
   const unsigned size_B = bit_size / 8;

   enum gl_access_qualifier access = ~0;
   bool constant = true;
   for (unsigned i = 0; i < count; ++i) {
      for (unsigned s = 0; s < 2; ++s) {
         nir_intrinsic_instr *load = words[i]->side[s].load;
         access &= nir_intrinsic_access(load);
         constant &= load->intrinsic == nir_intrinsic_load_constant_agx;
      }
   }

   b->cursor = before_first_use(words, count, words[0]->target);
   nir_def *index = nir_imm_int(b, 0);
   const unsigned num_components =
      (last->offset_B - first->offset_B) / (int)size_B + 1;
   assert((last->offset_B - first->offset_B) % (int)size_B == 0);
   const unsigned base = (unsigned)(uint16_t)(first->offset_B - origin_B)
                         << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT;
   const enum pipe_format format = nir_intrinsic_format(first->load);
   nir_def *load =
      constant ? nir_load_constant_agx(b, num_components, bit_size, addr, index,
                                       .access = access, .base = base,
                                       .format = format)
               : nir_load_agx(b, num_components, bit_size, addr, index,
                              .access = access, .base = base, .format = format);
   load->divergent = addr->divergent;

   for (unsigned i = 0; i < count; ++i) {
      nir_def *word = load;
      if (num_components > 1) {
         assert((words[i]->side[ref].offset_B - first->offset_B) % (int)size_B ==
                0);
         word = nir_channel(
            b, load,
            (words[i]->side[ref].offset_B - first->offset_B) / (int)size_B);
         word->divergent = load->divergent;
      }

      const nir_alu_instr *conversion = words[i]->side[0].conversion;
      if (conversion) {
         b->fp_math_ctrl = conversion->fp_math_ctrl;
         word = nir_build_alu1(b, conversion->op, word);
         word->divergent = load->divergent;
         b->fp_math_ctrl = nir_fp_fast_math;
      }

      nir_def_rewrite_uses(&words[i]->phi->def, word);
   }
}

static int
compare_words(const void *a_, const void *b_)
{
   const struct phi_word *a = *(struct phi_word *const *)a_;
   const struct phi_word *b = *(struct phi_word *const *)b_;

   if (a->target != b->target)
      return a->target->index < b->target->index ? -1 : 1;
   if (a->side[1].load->def.bit_size != b->side[1].load->def.bit_size)
      return a->side[1].load->def.bit_size < b->side[1].load->def.bit_size ? -1
                                                                           : 1;
   return (a->side[1].offset_B > b->side[1].offset_B) -
          (a->side[1].offset_B < b->side[1].offset_B);
}

static bool
offsets_fit(struct phi_word *const *words, unsigned count, unsigned side)
{
   for (unsigned i = 0; i < count; ++i) {
      const int64_t offset_B = words[i]->side[side].offset_B;
      if (offset_B < INT16_MIN || offset_B > INT16_MAX)
         return false;
   }
   return true;
}

/*
 * The moved loads use the offsets that the words have on side `ref`, relative
 * to `origin_B`. Prefer the lower offsets of the two sides as they are, so that
 * only the other side has to adjust its address.
 */
static bool
choose_offsets(struct phi_word *const *words, unsigned count, unsigned *ref,
               int64_t *origin_B)
{
   *ref = words[0]->side[0].offset_B < words[0]->side[1].offset_B ? 0 : 1;
   *origin_B = 0;
   if (offsets_fit(words, count, *ref))
      return true;

   if (offsets_fit(words, count, !*ref)) {
      *ref = !*ref;
      return true;
   }

   int64_t max_B = INT64_MIN;
   *origin_B = INT64_MAX;
   for (unsigned i = 0; i < count; ++i) {
      *origin_B = MIN2(*origin_B, words[i]->side[*ref].offset_B);
      max_B = MAX2(max_B, words[i]->side[*ref].offset_B);
   }
   return max_B - *origin_B <= INT16_MAX;
}

static bool
def_only_feeds_group(nir_def *def, struct phi_word *const *group,
                     unsigned count, unsigned depth)
{
   if (depth > 8)
      return false;

   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;

      nir_instr *parent = nir_src_use_instr(use);
      if (parent->type == nir_instr_type_phi) {
         nir_phi_instr *phi = nir_instr_as_phi(parent);
         bool in_group = false;
         for (unsigned i = 0; i < count; ++i) {
            if (group[i]->phi == phi) {
               in_group = true;
               break;
            }
         }
         if (!in_group)
            return false;
      } else if (parent->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(parent);
         switch (alu->op) {
         case nir_op_mov:
         case nir_op_vec2:
         case nir_op_vec3:
         case nir_op_vec4:
         case nir_op_f2f16:
         case nir_op_i2i16:
         case nir_op_u2u16:
            break;
         default:
            return false;
         }
         if (!def_only_feeds_group(&alu->def, group, count, depth + 1))
            return false;
      } else {
         return false;
      }
   }
   return true;
}

static bool
opt_merge(nir_builder *b, nir_if *nif, struct util_dynarray *words,
          struct util_dynarray *group)
{
   nir_block *merge = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
   nir_block *preds[2] = {nir_if_last_then_block(nif),
                          nir_if_last_else_block(nif)};

   if (nir_block_is_unreachable(merge) ||
       util_dynarray_num_elements(&merge->predecessors, nir_block *) != 2 ||
       nir_block_ends_in_jump(preds[0]) || nir_block_ends_in_jump(preds[1]))
      return false;

   util_dynarray_clear(words);
   nir_foreach_phi(phi, merge) {
      struct phi_word word = {.phi = phi};
      if (phi->def.num_components != 1 || nir_def_is_unused(&phi->def))
         continue;

      bool matches = true;
      for (unsigned i = 0; i < 2 && matches; ++i) {
         matches = match_loaded_word(
            nir_phi_get_src_from_block(phi, preds[i])->src.ssa, merge,
            &word.side[i]);
      }
      if (!matches || !same_conversion(&word) ||
          word.side[0].load->def.bit_size != word.side[1].load->def.bit_size)
         continue;

      word.target = sink_target(&phi->def, merge);
      util_dynarray_append(words, word);
   }

   bool progress = false;
   util_dynarray_foreach(words, struct phi_word, leader) {
      if (leader->done)
         continue;

      /* Fields whose uses start in the merge block gain nothing by themselves,
       * but once all fields have moved, neither side has to load any. */
      util_dynarray_clear(group);
      util_dynarray_foreach(words, struct phi_word, word) {
         if (word->done || !same_structure(leader, word))
            continue;
         word->done = true;
         util_dynarray_append(group, word);
      }

      /* Drop any word whose original load has surviving uses outside the
       * rewritten phis, so DCE removes every replaced load instead of
       * duplicating it dynamically on the branch. */
      struct phi_word **sorted = util_dynarray_begin(group);
      unsigned count = util_dynarray_num_elements(group, struct phi_word *);
      bool pruned = true;
      while (pruned && count > 0) {
         pruned = false;
         unsigned kept = 0;
         for (unsigned i = 0; i < count; ++i) {
            if (def_only_feeds_group(&sorted[i]->side[0].load->def, sorted,
                                     count, 0) &&
                def_only_feeds_group(&sorted[i]->side[1].load->def, sorted,
                                     count, 0)) {
               sorted[kept++] = sorted[i];
            } else {
               pruned = true;
            }
         }
         count = kept;
      }

      unsigned moved_halves = 0;
      for (unsigned i = 0; i < count; ++i) {
         if (sorted[i]->target != merge)
            moved_halves += sorted[i]->phi->def.bit_size / 16;
      }

      /* The address takes four halves. */
      if (moved_halves <= 4)
         continue;

      unsigned ref;
      int64_t origin_B;
      if (!choose_offsets(sorted, count, &ref, &origin_B))
         continue;

      nir_def *addr[2];
      for (unsigned i = 0; i < 2; ++i) {
         addr[i] = build_address(
            b, preds[i], &sorted[0]->side[i],
            origin_B + sorted[0]->side[i].offset_B -
               sorted[0]->side[ref].offset_B);
      }

      b->cursor = nir_before_block(merge);
      nir_phi_instr *phi = nir_phi_instr_create(b->shader);
      nir_phi_instr_add_src(phi, preds[0], addr[0]);
      nir_phi_instr_add_src(phi, preds[1], addr[1]);
      nir_def_init(&phi->instr, &phi->def, 1, 64);
      phi->def.divergent = nif->condition.ssa->divergent ||
                           addr[0]->divergent || addr[1]->divergent;
      nir_builder_instr_insert(b, &phi->instr);

      qsort(sorted, count, sizeof(*sorted), compare_words);

      for (unsigned i = 0, end; i < count; i = end) {
         const struct loaded_word *first = &sorted[i]->side[1];
         const int size_B = first->load->def.bit_size / 8;
         for (end = i + 1; end < count; ++end) {
            const struct loaded_word *prev = &sorted[end - 1]->side[1];
            const struct loaded_word *next = &sorted[end]->side[1];
            if (sorted[end]->target != sorted[i]->target ||
                next->load->def.bit_size != first->load->def.bit_size ||
                (next->offset_B - first->offset_B) % size_B != 0 ||
                next->offset_B - prev->offset_B > size_B ||
                next->offset_B - first->offset_B >= 4 * size_B)
               break;
         }
         load_words(b, &phi->def, &sorted[i], end - i, ref, origin_B);
      }
      progress = true;
   }
   return progress;
}

static bool
is_candidate_load_src(nir_def *def, unsigned *bit_size)
{
   nir_scalar s = nir_scalar_resolved(def, 0);
   if (nir_scalar_is_alu(s)) {
      switch (nir_scalar_alu_op(s)) {
      case nir_op_f2f16:
      case nir_op_i2i16:
      case nir_op_u2u16:
         s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
         break;
      default:
         return false;
      }
   }

   if (!nir_scalar_is_intrinsic(s))
      return false;

   nir_intrinsic_instr *load = nir_def_as_intrinsic(s.def);
   if (load->intrinsic != nir_intrinsic_load_agx &&
       load->intrinsic != nir_intrinsic_load_constant_agx)
      return false;

   const enum gl_access_qualifier access = nir_intrinsic_access(load);
   if (!(access & ACCESS_CAN_REORDER) ||
       (access & (ACCESS_VOLATILE | ACCESS_COHERENT)))
      return false;

   const enum pipe_format format = nir_intrinsic_format(load);
   if (!(format == PIPE_FORMAT_R32_UINT && load->def.bit_size == 32) &&
       !(format == PIPE_FORMAT_R16_UINT && load->def.bit_size == 16))
      return false;

   *bit_size = load->def.bit_size;
   return true;
}

/* Cheap pre-scan so the trial loop does not clone shaders with no matching
 * merge phis. */
bool
agx_nir_has_phi_load_candidate(nir_shader *shader)
{
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_cf_node *node = nir_cf_node_prev(&block->cf_node);
         if (!node || node->type != nir_cf_node_if)
            continue;

         nir_if *nif = nir_cf_node_as_if(node);
         nir_block *preds[2] = {nir_if_last_then_block(nif),
                                nir_if_last_else_block(nif)};
         if (util_dynarray_num_elements(&block->predecessors, nir_block *) !=
                2 ||
             nir_block_ends_in_jump(preds[0]) ||
             nir_block_ends_in_jump(preds[1]))
            continue;

         unsigned halves = 0;
         nir_foreach_phi(phi, block) {
            if (phi->def.num_components != 1 || nir_def_is_unused(&phi->def))
               continue;

            nir_phi_src *s0 = nir_phi_get_src_from_block(phi, preds[0]);
            nir_phi_src *s1 = nir_phi_get_src_from_block(phi, preds[1]);
            if (!s0 || !s1)
               continue;

            unsigned bs[2];
            if (is_candidate_load_src(s0->src.ssa, &bs[0]) &&
                is_candidate_load_src(s1->src.ssa, &bs[1]) &&
                bs[0] == bs[1]) {
               halves += phi->def.bit_size / 16;
               if (halves > 4)
                  return true;
            }
         }
      }
   }
   return false;
}

bool
agx_nir_opt_phi_loads(nir_shader *shader)
{
   bool progress = false;
   struct util_dynarray words = UTIL_DYNARRAY_INIT;
   struct util_dynarray group = UTIL_DYNARRAY_INIT;

   nir_foreach_function_impl(impl, shader) {
      bool impl_progress = false;
      nir_builder b = nir_builder_create(impl);
      nir_metadata_require(impl, nir_metadata_control_flow);
      nir_index_instrs(impl);

      nir_foreach_block(block, impl) {
         nir_cf_node *node = nir_cf_node_prev(&block->cf_node);
         if (node && node->type == nir_cf_node_if &&
             opt_merge(&b, nir_cf_node_as_if(node), &words, &group)) {
            nir_index_instrs(impl);
            impl_progress = true;
         }
      }
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   util_dynarray_fini(&words);
   util_dynarray_fini(&group);
   return progress;
}
