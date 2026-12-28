/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Vectorize bounded 32-bit buffer reads whose offsets the shader clamps itself.
 *
 * Shaders that address a buffer through an aligned-down descriptor add the
 * remaining shift back and clamp each word's offset so that the addition cannot
 * wrap:
 *
 *    word[i] = bounded_load(base, (umin(x + c[i], M) & ~3) + shift + k[i], size)
 *
 * The clamp hides that the words of one record are adjacent, so each keeps its
 * own offset, comparison, address select and load. Read a group of such words
 * under one exact guard instead:
 *
 *    X = x + min(c), d[i] = c[i] - min(c), e[i] = d[i] + k[i]
 *
 *    X < umin(M -sat max(d), size -sat shift -sat (max(e) + 3))
 *
 * If it holds, no x + c[i] wraps or reaches the clamp, every word lies wholly
 * inside the buffer, and word[i] is at base + shift + (X & ~3) + e[i] in 64-bit
 * arithmetic, so the group takes a few unchecked vector loads. Otherwise the
 * original bounded loads run. The limit only depends on the descriptor and
 * usually ends up in the preamble.
 */

#include "compiler/nir/nir_builder.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"

/* Fewer words do not pay for the guard and its second copy. */
#define MIN_WORDS 4
#define MAX_WORDS 16

/* Bytes one guard covers. */
#define MAX_SPAN_B 256

/* The words of a group become live together at its first read. */
#define MAX_DISTANCE 48

struct clamped_word {
   nir_intrinsic_instr *load;

   /* Offset: (umin(x + c, limit) & ~3) + shift + k. */
   nir_scalar x, limit, shift;
   uint32_t c, k;

   /* Whether the words are aligned down before the shift is added, after it,
    * or not at all.
    */
   enum { ALIGN_NONE, ALIGN_INNER, ALIGN_OUTER } align;
};

static bool
is_op(nir_scalar s, nir_op op)
{
   return s.def->bit_size == 32 && nir_scalar_is_alu(s) &&
          nir_scalar_alu_op(s) == op;
}

/* Split s into *x op constant. */
static bool
split_const(nir_scalar s, nir_op op, nir_scalar *x, uint32_t *k)
{
   if (!is_op(s, op))
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar c = nir_scalar_chase_alu_src(s, i);

      if (nir_scalar_is_const(c)) {
         *x = nir_scalar_chase_alu_src(s, 1 - i);
         *k = nir_scalar_as_uint(c);
         return !nir_scalar_is_const(*x);
      }
   }

   return false;
}

static nir_scalar
peel_constant(nir_scalar s, uint32_t *k)
{
   nir_scalar x;
   uint32_t c;

   while (split_const(s, nir_op_iadd, &x, &c)) {
      *k += c;
      s = x;
   }

   return s;
}

/* Match umin(x + c, limit) & ~3, or the same without the mask. */
static bool
match_clamp(nir_scalar s, struct clamped_word *w)
{
   nir_scalar x;
   uint32_t mask;

   if (w->align == ALIGN_NONE && split_const(s, nir_op_iand, &x, &mask) &&
       mask == ~3u) {
      w->align = ALIGN_INNER;
      s = x;
   }

   if (!is_op(s, nir_op_umin))
      return false;

   nir_scalar a = nir_scalar_chase_alu_src(s, 0);
   nir_scalar b = nir_scalar_chase_alu_src(s, 1);

   /* The limit is a constant minus the shift, or only a constant. Requiring
    * one tells the index from the limit; any limit would be correct.
    */
   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar limit = i ? a : b, rest = {NULL, 0};
      uint32_t k;

      if (nir_scalar_is_const(limit) ||
          split_const(limit, nir_op_iadd, &rest, &k) ||
          (is_op(limit, nir_op_isub) &&
           nir_scalar_is_const(nir_scalar_chase_alu_src(limit, 0)))) {
         nir_scalar index = i ? b : a;

         /* An offset index looks like a limit too, so look for the shift. */
         if (!nir_scalar_is_const(limit)) {
            nir_scalar neg = is_op(limit, nir_op_isub)
                                ? nir_scalar_chase_alu_src(limit, 1)
                                : rest;

            if (is_op(limit, nir_op_iadd)) {
               if (!is_op(neg, nir_op_ineg))
                  continue;
               neg = nir_scalar_chase_alu_src(neg, 0);
            }

            if (!w->shift.def || !nir_scalar_equal(neg, w->shift))
               continue;
         }

         w->limit = limit;
         w->c = 0;
         w->x = peel_constant(index, &w->c);
         return !nir_scalar_is_const(w->x);
      }
   }

   return false;
}

static bool
match_word(nir_intrinsic_instr *load, struct clamped_word *w)
{
   *w = (struct clamped_word){.load = load};

   nir_scalar s =
      peel_constant(nir_scalar_resolved(load->src[1].ssa, 0), &w->k);

   nir_scalar x;
   uint32_t mask;
   if (split_const(s, nir_op_iand, &x, &mask) && mask == ~3u &&
       is_op(x, nir_op_iadd)) {
      w->align = ALIGN_OUTER;
      s = x;
   }

   if (is_op(s, nir_op_iadd)) {
      const unsigned align = w->align;

      for (unsigned i = 0; i < 2; ++i) {
         uint32_t k = w->k;
         nir_scalar clamp = nir_scalar_chase_alu_src(s, i);

         /* A constant below the outer mask need not be a multiple of four. */
         if (align != ALIGN_OUTER)
            clamp = peel_constant(clamp, &k);

         w->align = align;
         w->shift = nir_scalar_chase_alu_src(s, 1 - i);

         if (match_clamp(clamp, w)) {
            w->k = k;
            return true;
         }
      }

      return false;
   }

   return w->align != ALIGN_OUTER && match_clamp(s, w);
}

static bool
same_scalar(nir_scalar a, nir_scalar b)
{
   return a.def == b.def && (!a.def || a.comp == b.comp);
}

static bool
same_limit(nir_scalar a, nir_scalar b)
{
   if (nir_scalar_is_const(a) && nir_scalar_is_const(b))
      return nir_scalar_as_uint(a) == nir_scalar_as_uint(b);

   return same_scalar(a, b);
}

static bool
same_record(const struct clamped_word *a, const struct clamped_word *b)
{
   return a->load->intrinsic == b->load->intrinsic &&
          a->load->src[0].ssa == b->load->src[0].ssa &&
          a->load->src[2].ssa == b->load->src[2].ssa &&
          nir_intrinsic_access(a->load) == nir_intrinsic_access(b->load) &&
          a->align == b->align && same_scalar(a->x, b->x) &&
          same_limit(a->limit, b->limit) && same_scalar(a->shift, b->shift) &&
          !((a->c ^ b->c) & 3);
}

/* Whether the preamble can compute def. */
static bool
is_uniform(nir_def *def, unsigned depth)
{
   nir_instr *instr = nir_def_instr(def);

   if (instr->type == nir_instr_type_load_const)
      return true;

   if (!depth)
      return false;

   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);

      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         if (!is_uniform(alu->src[i].src.ssa, depth - 1))
            return false;
      }

      return true;
   }

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_root_agx:
   case nir_intrinsic_load_descriptor_set_agx:
      return true;
   case nir_intrinsic_load_global_constant:
      return is_uniform(intr->src[0].ssa, depth - 1);
   case nir_intrinsic_load_global_constant_offset:
      return is_uniform(intr->src[0].ssa, depth - 1) &&
             is_uniform(intr->src[1].ssa, depth - 1);
   default:
      return false;
   }
}

static bool
is_disjoint_plain_store(const nir_intrinsic_instr *intr)
{
   if (nir_intrinsic_has_access(intr) &&
       (nir_intrinsic_access(intr) &
        (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC)))
      return false;

   switch (intr->intrinsic) {
   case nir_intrinsic_store_shared:
   case nir_intrinsic_store_scratch:
   case nir_intrinsic_store_output:
   case nir_intrinsic_store_per_vertex_output:
   case nir_intrinsic_export_agx:
   case nir_intrinsic_store_uvs_agx:
   case nir_intrinsic_store_preamble:
      return true;
   case nir_intrinsic_store_deref: {
      const nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
      return deref &&
             nir_deref_mode_must_be(deref, nir_var_mem_shared |
                                              nir_var_function_temp |
                                              nir_var_shader_out);
   }
   default:
      return false;
   }
}

static bool
is_plain_global_or_image_store(const nir_intrinsic_instr *intr)
{
   if (nir_intrinsic_has_access(intr) &&
       (nir_intrinsic_access(intr) &
        (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC)))
      return false;

   switch (intr->intrinsic) {
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_store_global:
   case nir_intrinsic_store_global_bounded:
   case nir_intrinsic_store_global_offset:
   case nir_intrinsic_store_agx:
   case nir_intrinsic_image_store:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_heap_store:
      return true;
   case nir_intrinsic_store_deref: {
      const nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
      return deref &&
             nir_deref_mode_must_be(deref, nir_var_mem_ssbo |
                                              nir_var_mem_global);
   }
   default:
      return false;
   }
}

/* Whether a read at `last` may move up to `first` in its block. */
static bool
can_hoist(nir_intrinsic_instr *load, nir_instr *first, nir_instr *last)
{
   const bool is_const =
      load->intrinsic == nir_intrinsic_load_global_constant_bounded;
   const enum gl_access_qualifier acc = nir_intrinsic_access(load);
   const bool non_aliased_ro =
      is_const ||
      ((acc & (ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE | ACCESS_RESTRICT)) ==
          (ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE | ACCESS_RESTRICT) &&
       !(acc & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC)));

   for (nir_instr *I = first; I != last; I = nir_instr_next(I)) {
      if (I->type == nir_instr_type_call ||
          I->type == nir_instr_type_cmat_call ||
          I->type == nir_instr_type_jump)
         return false;

      if (I->type != nir_instr_type_intrinsic)
         continue;

      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(I);
      switch (intr->intrinsic) {
      case nir_intrinsic_terminate:
      case nir_intrinsic_terminate_if:
      case nir_intrinsic_demote:
      case nir_intrinsic_demote_if:
      case nir_intrinsic_demote_samples:
         return false;
      case nir_intrinsic_barrier:
         if (!is_const)
            return false;
         continue;
      default:
         break;
      }

      if (nir_intrinsic_has_access(intr) &&
          (nir_intrinsic_access(intr) &
           (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC))) {
         if (!is_const)
            return false;
         continue;
      }

      /* Another plain read does not order this one. */
      if (nir_intrinsic_infos[intr->intrinsic].flags &
          NIR_INTRINSIC_CAN_ELIMINATE)
         continue;

      if (is_disjoint_plain_store(intr))
         continue;

      if (non_aliased_ro && is_plain_global_or_image_store(intr))
         continue;

      return false;
   }

   return true;
}

/* Instructions between two reads that are not address arithmetic. */
static unsigned
distance(nir_instr *first, nir_instr *last)
{
   unsigned n = 0;

   for (nir_instr *I = nir_instr_next(first); I != last && n <= MAX_DISTANCE;
        I = nir_instr_next(I)) {
      if (I->type == nir_instr_type_load_const)
         continue;

      if (I->type == nir_instr_type_alu) {
         const nir_op op = nir_instr_as_alu(I)->op;

         if (op == nir_op_iadd || op == nir_op_umin || op == nir_op_iand ||
             op == nir_op_mov)
            continue;
      } else if (I->type == nir_instr_type_intrinsic) {
         const nir_intrinsic_op op = nir_instr_as_intrinsic(I)->intrinsic;

         if (op == nir_intrinsic_load_global_bounded ||
             op == nir_intrinsic_load_global_constant_bounded)
            continue;
      }

      ++n;
   }

   return n;
}

struct word_group {
   unsigned n;

   /* The words in program order, and their indices sorted by e. */
   struct clamped_word words[MAX_WORDS];
   uint8_t order[MAX_WORDS];
   uint32_t d[MAX_WORDS], e[MAX_WORDS];

   uint32_t c_min, d_max, e_max;
};

/* Lay the group out relative to its lowest word. Constants may be negative. */
static bool
layout_group(struct word_group *g)
{
   g->c_min = g->words[0].c;
   for (unsigned i = 1; i < g->n; ++i) {
      if ((int32_t)(g->words[i].c - g->c_min) < 0)
         g->c_min = g->words[i].c;
   }

   g->d_max = g->e_max = 0;
   for (unsigned i = 0; i < g->n; ++i) {
      const struct clamped_word *w = &g->words[i];

      g->d[i] = w->c - g->c_min;
      if (g->d[i] >= MAX_SPAN_B || w->k >= MAX_SPAN_B || (w->k & 3))
         return false;

      g->e[i] = g->d[i] + w->k;
      if (g->e[i] > MAX_SPAN_B - 4)
         return false;

      g->d_max = MAX2(g->d_max, g->d[i]);
      g->e_max = MAX2(g->e_max, g->e[i]);

      unsigned at = i;
      for (; at > 0 && g->e[g->order[at - 1]] > g->e[i]; --at)
         g->order[at] = g->order[at - 1];
      g->order[at] = i;
   }

   return true;
}

/* Number of sorted words from `at` on that one vector load covers. */
static unsigned
window(const struct word_group *g, unsigned at, unsigned *comps)
{
   const uint32_t start = g->e[g->order[at]];
   unsigned count = 1;

   while (at + count < g->n && g->e[g->order[at + count]] - start <= 12)
      ++count;

   *comps = (g->e[g->order[at + count - 1]] - start) / 4 + 1;
   return count;
}

static bool
is_profitable(const struct word_group *g)
{
   if (g->n < MIN_WORDS)
      return false;

   unsigned loads = 0, comps;
   for (unsigned at = 0; at < g->n; at += window(g, at, &comps))
      ++loads;

   return loads * 2 <= g->n;
}

/* Clear untrusted 32-bit no-wrap flags and demote 32-bit amul to wrapping
 * imul on an offset expression whose wrapped 32-bit value is checked by the
 * fast-path guard, so backend address lowering on the ACCESS_IN_BOUNDS loads
 * never widens a wrapping shift, multiply or add past 32 bits.
 */
static void
clear_checked_nowrap_rec(nir_scalar s, unsigned depth, struct set *visited)
{
   if (!s.def)
      return;

   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32 || _mesa_set_search(visited, s.def))
      return;
   _mesa_set_add(visited, s.def);

   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_phi) {
      if (depth > 0) {
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         nir_foreach_phi_src(src, phi) {
            for (unsigned c = 0; c < s.def->num_components; ++c) {
               clear_checked_nowrap_rec(nir_get_scalar(src->src.ssa, c),
                                        depth - 1, visited);
            }
         }
      }
      return;
   }

   if (instr->type != nir_instr_type_alu)
      return;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op == nir_op_amul)
      alu->op = nir_op_imul;
   alu->no_unsigned_wrap = false;
   alu->no_signed_wrap = false;

   if (depth == 0)
      return;

   const nir_op_info *info = &nir_op_infos[alu->op];
   for (unsigned i = 0; i < info->num_inputs; ++i) {
      const nir_alu_type base_type =
         nir_alu_type_get_base_type(info->input_types[i]);
      if (base_type == nir_type_float || base_type == nir_type_bool)
         continue;

      const unsigned comps = nir_ssa_alu_instr_src_components(alu, i);
      for (unsigned c = 0; c < comps; ++c) {
         clear_checked_nowrap_rec(
            nir_get_scalar(alu->src[i].src.ssa, alu->src[i].swizzle[c]),
            depth - 1, visited);
      }
   }
}

static void
clear_checked_nowrap(nir_scalar s)
{
   struct set *visited = _mesa_pointer_set_create(NULL);
   clear_checked_nowrap_rec(s, 16, visited);
   _mesa_set_destroy(visited, NULL);
}

static nir_def *
load_words(nir_builder *b, const nir_intrinsic_instr *like, unsigned comps,
           nir_def *addr)
{
   enum gl_access_qualifier access =
      (nir_intrinsic_access(like) & ~ACCESS_CAN_SPECULATE) | ACCESS_IN_BOUNDS;

   if (like->intrinsic == nir_intrinsic_load_global_constant_bounded) {
      return nir_load_global_constant(
         b, comps, 32, addr, .align_mul = 4,
         .access = access | ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
   }

   return nir_load_global(b, comps, 32, addr, .align_mul = 4, .access = access);
}

static void
version_group(nir_shader *shader, struct word_group *g)
{
   nir_intrinsic_instr *first = g->words[0].load;
   nir_def *base = first->src[0].ssa;
   nir_def *size = first->src[2].ssa;

   /* An earlier group may have replaced the word this one is indexed by. */
   struct clamped_word first_word, *w0 = &first_word;
   ASSERTED bool matched = match_word(first, w0);
   assert(matched);

   nir_builder b_ = nir_builder_at(nir_before_instr(&first->instr));
   nir_builder *b = &b_;

   nir_def *limit = nir_mov_scalar(b, w0->limit);
   nir_def *shift = w0->shift.def ? nir_mov_scalar(b, w0->shift) : NULL;
   nir_def *x = nir_iadd_imm(b, nir_mov_scalar(b, w0->x), g->c_min);

   clear_checked_nowrap(w0->x);
   if (w0->shift.def)
      clear_checked_nowrap(w0->shift);

   nir_def *room = shift ? nir_usub_sat(b, size, shift) : size;
   nir_def *end = nir_umin(b, nir_usub_sat(b, limit, nir_imm_int(b, g->d_max)),
                           nir_usub_sat(b, room, nir_imm_int(b, g->e_max + 3)));

   nir_def *fast[MAX_WORDS], *slow[MAX_WORDS];
   nir_if *nif = nir_push_if(b, nir_ult(b, x, end));
   {
      nir_def *start = x;
      if (w0->align == ALIGN_OUTER)
         start = nir_iadd(b, start, shift);
      if (w0->align != ALIGN_NONE)
         start = nir_iand_imm(b, start, ~3u);

      nir_def *origin = base;
      if (shift && w0->align != ALIGN_OUTER) {
         if (is_uniform(base, 8) && is_uniform(shift, 8))
            origin = nir_iadd(b, base, nir_u2u64(b, shift));
         else
            start = nir_iadd(b, start, shift);
      }

      nir_def *addr = nir_iadd(b, origin, nir_u2u64(b, start));

      for (unsigned at = 0, count, comps; at < g->n; at += count) {
         count = window(g, at, &comps);

         const uint32_t lowest = g->e[g->order[at]];
         nir_def *v =
            load_words(b, first, comps, nir_iadd_imm(b, addr, lowest));

         for (unsigned i = at; i < at + count; ++i) {
            const unsigned word = g->order[i];
            fast[word] = nir_channel(b, v, (g->e[word] - lowest) / 4);
         }
      }
   }
   nir_push_else(b, nif);
   {
      for (unsigned i = 0; i < g->n; ++i) {
         const struct clamped_word *w = &g->words[i];
         nir_def *o = nir_umin(b, nir_iadd_imm(b, x, g->d[i]), limit);

         if (w->align == ALIGN_INNER)
            o = nir_iand_imm(b, o, ~3u);
         if (shift)
            o = nir_iadd(b, o, shift);
         if (w->align == ALIGN_OUTER)
            o = nir_iand_imm(b, o, ~3u);

         nir_intrinsic_instr *copy =
            nir_instr_as_intrinsic(nir_instr_clone(shader, &w->load->instr));
         copy->src[1] = nir_src_for_ssa(nir_iadd_imm(b, o, w->k));
         nir_builder_instr_insert(b, &copy->instr);
         slow[i] = &copy->def;
      }
   }
   nir_pop_if(b, nif);

   nir_def *phis[MAX_WORDS];
   for (unsigned i = 0; i < g->n; ++i)
      phis[i] = nir_if_phi(b, fast[i], slow[i]);
   for (unsigned i = 0; i < g->n; ++i)
      nir_def_replace(&g->words[i].load->def, phis[i]);
}

static bool
is_word_load(nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

   return (intr->intrinsic == nir_intrinsic_load_global_bounded ||
           intr->intrinsic == nir_intrinsic_load_global_constant_bounded) &&
          intr->num_components == 1 && intr->def.bit_size == 32 &&
          intr->src[1].ssa->bit_size == 32 &&
          intr->src[2].ssa->bit_size == 32 && nir_intrinsic_align(intr) >= 4 &&
          !(nir_intrinsic_access(intr) &
            (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC));
}

/* Collect the block's groups, each headed by its first word in the block. */
static void
group_block(nir_block *block, struct util_dynarray *groups)
{
   util_dynarray_clear(groups);

   nir_foreach_instr(instr, block) {
      struct clamped_word w;

      if (!is_word_load(instr) ||
          !match_word(nir_instr_as_intrinsic(instr), &w))
         continue;

      bool placed = false;
      util_dynarray_foreach_reverse(groups, struct word_group, g) {
         if (!same_record(&g->words[0], &w))
            continue;

         nir_instr *first = &g->words[0].load->instr;
         if (g->n < MAX_WORDS && distance(first, instr) <= MAX_DISTANCE &&
             can_hoist(w.load, first, instr)) {
            g->words[g->n++] = w;
            placed = layout_group(g);

            if (!placed) {
               --g->n;
               ASSERTED bool ok = layout_group(g);
               assert(ok);
            }
         }

         /* Only the latest group of a record can still take words. */
         break;
      }

      if (!placed) {
         struct word_group g = {.n = 1, .words = {w}};
         if (layout_group(&g))
            util_dynarray_append(groups, g);
      }
   }
}

bool
agx_nir_opt_clamped_words(nir_shader *shader)
{
   bool progress = false;
   struct util_dynarray groups, blocks;
   util_dynarray_init(&groups, NULL);
   util_dynarray_init(&blocks, NULL);

   nir_foreach_function_impl(impl, shader) {
      bool impl_progress = false;
      util_dynarray_clear(&blocks);

      nir_foreach_block(block, impl)
         util_dynarray_append(&blocks, block);

      util_dynarray_foreach(&blocks, nir_block *, block) {
         group_block(*block, &groups);

         /* Groups are in program order of their first words. Splitting the
          * block there leaves everything the later groups use above them.
          */
         util_dynarray_foreach(&groups, struct word_group, g) {
            if (is_profitable(g)) {
               version_group(shader, g);
               impl_progress = true;
            }
         }
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_none);
   }

   util_dynarray_fini(&blocks);
   util_dynarray_fini(&groups);
   return progress;
}
