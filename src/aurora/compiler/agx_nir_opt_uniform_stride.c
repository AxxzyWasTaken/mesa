/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Rows of a 2D array read at (row + c, col + d) (an unrolled loop's rows,
 * a 2D stencil's neighbours, a bilinear fetch, a GEMM tile's rows) address
 * (x + c) * stride + (y + d) with iadd(imul(iadd(x, #c), s), y [+ #d]) after
 * agx_nir_lower_address, which later fuses into an add and a multiply-add per
 * row. When the stride s is uniform, rewrite the group as
 *
 *    (x * s + y) + (c * s + d)
 *
 * The base (x * s + y) is computed once per group (or reused directly when
 * row c == 0 already exists), and (c * s + d) is uniform and moves into the
 * preamble (with c == 1, d == 0 reusing s directly), so every tap costs one
 * add. Exact: both sides are the same 32-bit modular sum. Run before the
 * preamble is formed.
 *
 * When loads carry a constant element scale `<< sh` (1 <= sh <= 4) that
 * agx_nir_lower_address could not fold into the load (e.g. r8_uint byte
 * addressing without a proven overflow bound), also distribute `<< sh` across
 * grouped strided taps in the same block (bit-exact modulo 2^32):
 *   ((base + c * s + d) << sh) -> (base << sh) + c * (s << sh) + (d << sh)
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"

#define MAX_BLOCK_ROWS 128
#define MAX_IMPL_ROWS 256
#define MAX_BLOCK_SHIFTS 128

struct row {
   nir_alu_instr *add;    /* iadd(imul(x [+ #c], s), y_base [+ #d]) */
   nir_def *mul;          /* imul result def */
   nir_loop *loop;        /* innermost enclosing loop (NULL if top-level) */
   nir_scalar x, s;
   nir_scalar y_raw;      /* original y operand of add */
   nir_scalar y_base;     /* y0 if y_raw == iadd(y0, #d), else y_raw */
   uint32_t c;            /* row offset (0 for bare x * s) */
   uint32_t d;            /* col offset (0 if y_raw is not iadd(y0, #d)) */
};

static nir_loop *
enclosing_loop(nir_block *block)
{
   for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         return nir_cf_node_as_loop(n);
   }
   return NULL;
}

static bool
instr_strictly_dominates(const nir_instr *a, const nir_instr *b)
{
   if (a == b)
      return false;
   if (a->block == b->block)
      return a->index < b->index;
   return nir_block_dominates(a->block, b->block);
}

static unsigned
count_def_uses(nir_def *def)
{
   unsigned count = 0;
   nir_foreach_use_including_if(use, def) {
      (void)use;
      ++count;
   }
   return count;
}

static bool
match_add_const(nir_scalar val, nir_scalar *base_out, uint32_t *c_out)
{
   if (!nir_scalar_is_alu(val) || nir_scalar_alu_op(val) != nir_op_iadd ||
       val.def->bit_size != 32 || val.def->num_components != 1)
      return false;

   for (unsigned k = 0; k < 2; ++k) {
      nir_scalar cc = nir_scalar_chase_alu_src(val, k);
      nir_scalar xx = nir_scalar_chase_alu_src(val, 1 - k);
      if (nir_scalar_is_const(cc) && nir_scalar_as_uint(cc) != 0) {
         *base_out = xx;
         *c_out = (uint32_t)nir_scalar_as_uint(cc);
         return true;
      }
   }
   return false;
}

/* Match imul(iadd(x, #c), s) or imul(x, s) with s uniform and x divergent. */
static bool
match_row_mul(nir_scalar mul, nir_scalar *x, nir_scalar *stride, uint32_t *c,
              nir_def **mul_out)
{
   if (!nir_scalar_is_alu(mul) || nir_scalar_alu_op(mul) != nir_op_imul ||
       mul.def->bit_size != 32 || mul.def->num_components != 1)
      return false;
   nir_alu_instr *mul_alu = nir_def_as_alu(mul.def);

   /* Prefer shifted form imul(iadd(x, #c), s) over bare imul(x, s). */
   for (unsigned m = 0; m < 2; ++m) {
      nir_scalar sum = nir_scalar_chase_alu_src(mul, m);
      nir_scalar s = nir_scalar_chase_alu_src(mul, 1 - m);
      if (nir_src_is_divergent(&mul_alu->src[1 - m].src))
         continue;
      nir_scalar xx;
      uint32_t cc = 0;
      if (match_add_const(sum, &xx, &cc) && xx.def->divergent) {
         *x = xx;
         *stride = s;
         *c = cc;
         *mul_out = mul.def;
         return true;
      }
   }

   for (unsigned m = 0; m < 2; ++m) {
      nir_scalar xx = nir_scalar_chase_alu_src(mul, m);
      nir_scalar s = nir_scalar_chase_alu_src(mul, 1 - m);
      if (!nir_src_is_divergent(&mul_alu->src[1 - m].src) &&
          nir_src_is_divergent(&mul_alu->src[m].src)) {
         *x = xx;
         *stride = s;
         *c = 0;
         *mul_out = mul.def;
         return true;
      }
   }

   return false;
}

/* The row this add is, from the IR as it is now. */
static bool
match_add(nir_alu_instr *alu, struct row *r)
{
   if (alu->op != nir_op_iadd || alu->def.bit_size != 32 ||
       alu->def.num_components != 1)
      return false;
   nir_scalar def = nir_get_scalar(&alu->def, 0);
   for (unsigned m = 0; m < 2; ++m) {
      if (match_row_mul(nir_scalar_chase_alu_src(def, m), &r->x, &r->s, &r->c,
                        &r->mul)) {
         nir_scalar y_raw = nir_scalar_chase_alu_src(def, 1 - m);
         if (y_raw.def == r->mul)
            continue;
         r->add = alu;
         r->y_raw = y_raw;
         if (!match_add_const(y_raw, &r->y_base, &r->d)) {
            r->y_base = y_raw;
            r->d = 0;
         }
         return true;
      }
   }
   return false;
}

static bool
same_scalar(nir_scalar a, nir_scalar b)
{
   return a.def == b.def && a.comp == b.comp;
}

/* Rows/taps of one array in one block: iadd(imul(x [+ #c], s), y [+ #d]) with
 * the same (x, s, y). Rewrites when at least 1 shifted imul dies alongside an
 * existing base row (c == 0, d == 0) or at least 2 shifted imuls die together. */
static bool
opt_block(nir_builder *b, nir_block *block, struct util_dynarray *rows)
{
   util_dynarray_clear(rows);
   nir_foreach_instr(instr, block) {
      struct row r;
      /* Bounded per block: grouping below is quadratic. */
      if (instr->type == nir_instr_type_alu &&
          util_dynarray_num_elements(rows, struct row) < MAX_BLOCK_ROWS &&
          match_add(nir_instr_as_alu(instr), &r))
         util_dynarray_append(rows, r);
   }

   const unsigned n = util_dynarray_num_elements(rows, struct row);
   if (n < 2)
      return false;
   struct row *r = rows->data;
   bool progress = false;
   for (unsigned i = 0; i < n; ++i) {
      if (!r[i].add)
         continue;
      /* A rewritten group replaced its rows' results, which a later row may
       * use as its x or y: read every remaining row from the IR again. */
      for (unsigned j = i; j < n; ++j) {
         if (r[j].add && !match_add(r[j].add, &r[j]))
            r[j].add = NULL;
      }
      if (!r[i].add)
         continue;

      bool cand[MAX_BLOCK_ROWS] = {false};
      bool all_same_d = true;
      for (unsigned j = i; j < n; ++j) {
         if (r[j].add && same_scalar(r[i].x, r[j].x) &&
             same_scalar(r[i].s, r[j].s) &&
             same_scalar(r[i].y_base, r[j].y_base)) {
            cand[j] = true;
            if (r[j].d != r[i].d)
               all_same_d = false;
         }
      }

      /* Include a shifted row (c != 0) only when every use of its imul is
       * inside this group so the imul actually becomes dead. */
      bool in_group[MAX_BLOCK_ROWS] = {false};
      int existing_base_idx = -1;
      unsigned eliminated_muls = 0;
      for (unsigned j = i; j < n; ++j) {
         if (!cand[j])
            continue;
         if (r[j].c == 0) {
            in_group[j] = true;
            const uint32_t eff_d = all_same_d ? 0u : r[j].d;
            if (eff_d == 0 && existing_base_idx < 0)
               existing_base_idx = (int)j;
            continue;
         }

         unsigned mul_uses_in_group = 0;
         bool first_for_mul = true;
         for (unsigned k = i; k < n; ++k) {
            if (!cand[k] || r[k].mul != r[j].mul)
               continue;
            if (k < j)
               first_for_mul = false;
            ++mul_uses_in_group;
         }
         if (mul_uses_in_group == count_def_uses(r[j].mul)) {
            in_group[j] = true;
            if (first_for_mul)
               ++eliminated_muls;
         }
      }

      const unsigned min_muls = existing_base_idx >= 0 ? 1u : 2u;
      if (eliminated_muls < min_muls)
         continue;

      unsigned first_idx = n;
      for (unsigned j = i; j < n; ++j) {
         if (in_group[j]) {
            first_idx = j;
            break;
         }
      }
      assert(first_idx < n);

      nir_scalar base_y = all_same_d ? r[i].y_raw : r[i].y_base;
      nir_def *base;
      if (existing_base_idx == (int)first_idx) {
         base = &r[first_idx].add->def;
      } else {
         b->cursor = nir_before_instr(&r[first_idx].add->instr);
         nir_def *s_def = nir_mov_scalar(b, r[i].s);
         s_def->divergent = false;
         nir_def *x_def = nir_mov_scalar(b, r[i].x);
         x_def->divergent = true;
         nir_def *mul_base = nir_imul(b, x_def, s_def);
         mul_base->divergent = true;
         base = nir_iadd(b, mul_base, nir_mov_scalar(b, base_y));
         base->divergent = true;
      }

      for (unsigned j = n; j-- > i;) {
         if (!in_group[j])
            continue;
         if ((int)j == existing_base_idx && existing_base_idx == (int)first_idx) {
            r[j].add = NULL;
            continue;
         }

         const uint32_t c = r[j].c;
         const uint32_t d = all_same_d ? 0u : r[j].d;
         b->cursor = nir_before_instr(&r[j].add->instr);

         nir_def *rep;
         if (c == 0 && d == 0) {
            rep = base;
         } else if (c == 0) {
            rep = nir_iadd_imm(b, base, d);
            rep->divergent = true;
         } else {
            nir_def *s_def = nir_mov_scalar(b, r[i].s);
            s_def->divergent = false;
            nir_def *off =
               c == 1u ? s_def : nir_imul(b, nir_imm_int(b, c), s_def);
            off->divergent = false;
            if (d != 0) {
               off = nir_iadd_imm(b, off, d);
               off->divergent = false;
            }
            rep = nir_iadd(b, base, off);
            rep->divergent = true;
         }

         nir_def_replace(&r[j].add->def, rep);
         r[j].add = NULL;
      }
      progress = true;
   }
   return progress;
}

static bool
scalar_is_i32_imul(nir_scalar s)
{
   return nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_imul &&
          s.def->bit_size == 32 && s.def->num_components == 1;
}

static bool
match_const_shl(nir_alu_instr *alu, nir_scalar *val_out, uint32_t *sh_out)
{
   if (alu->op != nir_op_ishl || alu->def.bit_size != 32 ||
       alu->def.num_components != 1)
      return false;
   nir_scalar def = nir_get_scalar(&alu->def, 0);
   nir_scalar sh = nir_scalar_chase_alu_src(def, 1);
   if (!nir_scalar_is_const(sh))
      return false;
   uint32_t k = (uint32_t)nir_scalar_as_uint(sh);
   if (k < 1u || k > 4u)
      return false;
   *val_out = nir_scalar_chase_alu_src(def, 0);
   *sh_out = k;
   return true;
}

static bool
impl_has_uniform_stride_candidate(nir_function_impl *impl)
{
   unsigned mul_adds = 0;
   unsigned const_shls = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->def.bit_size != 32 || alu->def.num_components != 1)
            continue;
         if (alu->op == nir_op_iadd) {
            nir_scalar def = nir_get_scalar(&alu->def, 0);
            if (scalar_is_i32_imul(nir_scalar_chase_alu_src(def, 0)) ||
                scalar_is_i32_imul(nir_scalar_chase_alu_src(def, 1))) {
               if (++mul_adds >= 2)
                  return true;
            }
         } else if (alu->op == nir_op_ishl) {
            nir_scalar val;
            uint32_t sh;
            if (match_const_shl(alu, &val, &sh) && ++const_shls >= 2)
               return true;
         }
      }
   }
   return false;
}

/* Match a uniform 32-bit offset of the form `c * s + d` (with optional `s`,
 * `c == 0` when purely constant `d`). Returns false if not uniform or not
 * representable as an affine function of at most one uniform stride `s`. */
static bool
match_uniform_stride_off(nir_scalar off, nir_scalar *s_out, bool *has_s_out,
                         uint32_t *c_out, uint32_t *d_out, unsigned depth)
{
   if (depth > 4 || off.def->bit_size != 32 || off.def->divergent)
      return false;

   if (nir_scalar_is_const(off)) {
      *has_s_out = false;
      *c_out = 0;
      *d_out = (uint32_t)nir_scalar_as_uint(off);
      return true;
   }

   if (nir_scalar_is_alu(off)) {
      nir_op op = nir_scalar_alu_op(off);
      if (op == nir_op_iadd) {
         for (unsigned k = 0; k < 2; ++k) {
            nir_scalar cc = nir_scalar_chase_alu_src(off, k);
            nir_scalar other = nir_scalar_chase_alu_src(off, 1 - k);
            if (nir_scalar_is_const(cc)) {
               if (!match_uniform_stride_off(other, s_out, has_s_out, c_out,
                                             d_out, depth + 1))
                  return false;
               *d_out += (uint32_t)nir_scalar_as_uint(cc);
               return true;
            }
         }
      } else if (op == nir_op_isub) {
         nir_scalar a = nir_scalar_chase_alu_src(off, 0);
         nir_scalar b = nir_scalar_chase_alu_src(off, 1);
         if (nir_scalar_is_const(b)) {
            if (!match_uniform_stride_off(a, s_out, has_s_out, c_out, d_out,
                                          depth + 1))
               return false;
            *d_out -= (uint32_t)nir_scalar_as_uint(b);
            return true;
         }
      } else if (op == nir_op_ineg) {
         if (!match_uniform_stride_off(nir_scalar_chase_alu_src(off, 0), s_out,
                                       has_s_out, c_out, d_out, depth + 1))
            return false;
         *c_out = -*c_out;
         *d_out = -*d_out;
         return true;
      } else if (op == nir_op_imul) {
         for (unsigned k = 0; k < 2; ++k) {
            nir_scalar cc = nir_scalar_chase_alu_src(off, k);
            nir_scalar ss = nir_scalar_chase_alu_src(off, 1 - k);
            if (nir_scalar_is_const(cc)) {
               uint32_t cv = (uint32_t)nir_scalar_as_uint(cc);
               if (cv == 0) {
                  *has_s_out = false;
                  *c_out = 0;
                  *d_out = 0;
                  return true;
               }
               *s_out = ss;
               *has_s_out = true;
               *c_out = cv;
               *d_out = 0;
               return true;
            }
         }
      } else if (op == nir_op_ishl) {
         nir_scalar ss = nir_scalar_chase_alu_src(off, 0);
         nir_scalar cc = nir_scalar_chase_alu_src(off, 1);
         if (nir_scalar_is_const(cc)) {
            uint32_t sh = (uint32_t)nir_scalar_as_uint(cc);
            if (sh >= 1u && sh <= 30u) {
               *s_out = ss;
               *has_s_out = true;
               *c_out = 1u << sh;
               *d_out = 0;
               return true;
            }
         }
      }
   }

   *s_out = off;
   *has_s_out = true;
   *c_out = 1u;
   *d_out = 0;
   return true;
}

struct shifted_base_tap {
   nir_alu_instr *shl;
   nir_def *add_def; /* NULL for bare ishl(base, #sh) */
   nir_scalar base;
   nir_scalar s;
   bool has_s;
   uint32_t c;
   uint32_t d;
   uint32_t sh;
};

static bool
instr_same_block_after(const nir_instr *first, const nir_instr *second)
{
   assert(first->block == second->block);
   for (nir_instr *cur = nir_instr_next((nir_instr *)first); cur;
        cur = nir_instr_next(cur)) {
      if (cur == second)
         return true;
   }
   return false;
}

/* True if every use of `def` is directly a 32-bit scalar `ishl(def, #sh)`
 * dominated by `first_shl` (either `first_shl` itself, a later instruction in
 * the same block, or an instruction in a strictly dominated block). */
static bool
all_uses_are_dominated_const_shl(nir_function_impl *impl, nir_def *def,
                                 nir_alu_instr *first_shl, uint32_t sh)
{
   if (def->num_components != 1 || def->bit_size != 32 ||
       first_shl->op != nir_op_ishl || first_shl->def.num_components != 1 ||
       first_shl->def.bit_size != 32 || first_shl->src[0].src.ssa != def ||
       first_shl->src[0].swizzle[0] != 0)
      return false;

   bool saw_first = false;
   bool have_dom = false;
   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src))
         return false;
      nir_instr *use = nir_src_use_instr(src);
      if (use->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *alu = nir_instr_as_alu(use);
      if (alu->op != nir_op_ishl || alu->def.bit_size != 32 ||
          alu->def.num_components != 1 || src != &alu->src[0].src ||
          alu->src[0].swizzle[0] != 0)
         return false;
      nir_scalar sh_s =
         nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1);
      if (!nir_scalar_is_const(sh_s) ||
          (uint32_t)nir_scalar_as_uint(sh_s) != sh)
         return false;
      if (alu == first_shl) {
         saw_first = true;
         continue;
      }
      if (alu->instr.block == first_shl->instr.block) {
         if (!instr_same_block_after(&first_shl->instr, &alu->instr))
            return false;
      } else {
         if (!have_dom) {
            nir_metadata_require(impl, nir_metadata_dominance);
            have_dom = true;
         }
         if (!nir_block_dominates(first_shl->instr.block, alu->instr.block))
            return false;
      }
   }
   return saw_first;
}

static bool
match_shifted_base_tap(nir_function_impl *impl, nir_alu_instr *alu,
                       struct shifted_base_tap *t)
{
   nir_scalar val;
   uint32_t sh;
   if (!match_const_shl(alu, &val, &sh))
      return false;

   t->shl = alu;
   t->sh = sh;

   if (nir_scalar_is_alu(val) && val.def->num_components == 1 &&
       all_uses_are_dominated_const_shl(impl, val.def, alu, sh)) {
      nir_op op = nir_scalar_alu_op(val);
      if (op == nir_op_iadd) {
         for (unsigned k = 0; k < 2; ++k) {
            nir_scalar base = nir_scalar_chase_alu_src(val, k);
            nir_scalar off = nir_scalar_chase_alu_src(val, 1 - k);
            if (!base.def->divergent || off.def->divergent)
               continue;
            if (match_uniform_stride_off(off, &t->s, &t->has_s, &t->c, &t->d,
                                         0)) {
               t->add_def = val.def;
               t->base = base;
               return true;
            }
         }
      } else if (op == nir_op_isub) {
         nir_scalar base = nir_scalar_chase_alu_src(val, 0);
         nir_scalar off = nir_scalar_chase_alu_src(val, 1);
         if (base.def->divergent && !off.def->divergent &&
             match_uniform_stride_off(off, &t->s, &t->has_s, &t->c, &t->d, 0)) {
            t->add_def = val.def;
            t->base = base;
            t->c = -t->c;
            t->d = -t->d;
            return true;
         }
      }
   }

   if (val.def->divergent) {
      t->add_def = NULL;
      t->base = val;
      t->has_s = false;
      t->c = 0;
      t->d = 0;
      return true;
   }

   return false;
}

static bool
is_small_neg_non_pow2(uint32_t c)
{
   int32_t sc = (int32_t)c;
   if (sc > -3 || sc < -255)
      return false;
   uint32_t k = (uint32_t)(-sc);
   return (k & (k - 1u)) != 0;
}

/* Case A: distribute `<< sh` across grouped taps sharing `(base, sh)` and a
 * uniform affine offset `c * s + d`:
 *   ((base + c * s + d) << sh) -> (base << sh) + c * (s << sh) + (d << sh) */
static bool
opt_shift_strided_base_block(nir_builder *b, nir_function_impl *impl,
                             nir_block *block)
{
   struct shifted_base_tap taps[MAX_BLOCK_SHIFTS];
   unsigned n = 0;

   nir_foreach_instr(instr, block) {
      if (instr->type == nir_instr_type_alu && n < MAX_BLOCK_SHIFTS &&
          match_shifted_base_tap(impl, nir_instr_as_alu(instr), &taps[n]))
         ++n;
   }
   if (n < 2)
      return false;

   bool progress = false;
   bool need_refresh = false;
   for (unsigned i = 0; i < n; ++i) {
      if (!taps[i].shl)
         continue;
      if (need_refresh) {
         /* A rewritten group replaced its shifts' results, which a remaining
          * tap may use as its base, stride, or shifted sum: re-match every
          * remaining tap from the live IR. */
         for (unsigned j = 0; j < n; ++j) {
            if (taps[j].shl &&
                !match_shifted_base_tap(impl, taps[j].shl, &taps[j]))
               taps[j].shl = NULL;
         }
         need_refresh = false;
      }
      if (!taps[i].shl || !taps[i].add_def)
         continue;

      bool in_group[MAX_BLOCK_SHIFTS] = {false};
      bool group_has_s = taps[i].has_s;
      nir_scalar group_s = taps[i].s;
      unsigned group_count = 0;
      int bare_idx = -1;
      unsigned first_idx = n;
      unsigned first_s_idx = n;
      unsigned neg_non_pow2_count = 0;

      for (unsigned j = 0; j < n; ++j) {
         if (!taps[j].shl)
            continue;
         if (taps[j].sh != taps[i].sh ||
             !same_scalar(taps[j].base, taps[i].base))
            continue;
         if (taps[j].has_s) {
            if (!group_has_s) {
               group_has_s = true;
               group_s = taps[j].s;
            } else if (!same_scalar(taps[j].s, group_s)) {
               continue;
            }
            if (j < first_s_idx)
               first_s_idx = j;
         }
         in_group[j] = true;
         ++group_count;
         if (j < first_idx)
            first_idx = j;
         if (!taps[j].add_def && bare_idx < 0)
            bare_idx = (int)j;
         if (taps[j].has_s && is_small_neg_non_pow2(taps[j].c))
            ++neg_non_pow2_count;
      }

      const unsigned new_shifts =
         (bare_idx == (int)first_idx ? 0u : 1u) + (group_has_s ? 1u : 0u);
      if (group_count < 2 || group_count <= new_shifts)
         continue;

      const uint32_t sh = taps[i].sh;
      nir_def *base_s;
      if (bare_idx == (int)first_idx) {
         base_s = &taps[first_idx].shl->def;
      } else {
         b->cursor = nir_before_instr(&taps[first_idx].shl->instr);
         nir_def *base_def = nir_mov_scalar(b, taps[i].base);
         base_def->divergent = true;
         base_s = nir_ishl_imm(b, base_def, sh);
         base_s->divergent = true;
      }

      nir_def *s_s = NULL;
      nir_def *neg_s_s = NULL;
      if (group_has_s) {
         assert(first_s_idx < n);
         b->cursor = nir_before_instr(&taps[first_s_idx].shl->instr);
         nir_def *s_def = nir_mov_scalar(b, group_s);
         s_def->divergent = false;
         s_s = nir_ishl_imm(b, s_def, sh);
         s_s->divergent = false;
         if (neg_non_pow2_count >= 2) {
            neg_s_s = nir_ineg(b, s_s);
            neg_s_s->divergent = false;
         }
      }

      for (unsigned j = 0; j < n; ++j) {
         if (!in_group[j] || !taps[j].shl)
            continue;
         if ((int)j == bare_idx && bare_idx == (int)first_idx) {
            taps[j].shl = NULL;
            continue;
         }

         b->cursor = nir_before_instr(&taps[j].shl->instr);
         const uint32_t c = taps[j].has_s ? taps[j].c : 0u;
         const uint32_t d_s = taps[j].d << sh;
         nir_def *rep;

         if (c == 0 && d_s == 0) {
            rep = base_s;
         } else if (c == 0) {
            rep = nir_iadd_imm(b, base_s, d_s);
            rep->divergent = true;
         } else if (c == 1u && d_s == 0) {
            rep = nir_iadd(b, base_s, s_s);
            rep->divergent = true;
         } else if (c == UINT32_MAX && d_s == 0) {
            rep = nir_isub(b, base_s, s_s);
            rep->divergent = true;
         } else {
            nir_def *off;
            if (neg_s_s && is_small_neg_non_pow2(c)) {
               uint32_t k = (uint32_t)(-(int32_t)c);
               off = nir_imul(b, nir_imm_int(b, k), neg_s_s);
            } else if (c == 1u) {
               off = s_s;
            } else {
               off = nir_imul(b, nir_imm_int(b, c), s_s);
            }
            off->divergent = false;
            if (d_s != 0) {
               off = nir_iadd_imm(b, off, d_s);
               off->divergent = false;
            }
            rep = nir_iadd(b, base_s, off);
            rep->divergent = true;
         }

         nir_def *add_def = taps[j].add_def;
         if (add_def) {
            /* Replace every dominated ishl(add_def, #sh) use so add_def dies. */
            nir_foreach_use_safe(use_src, add_def) {
               assert(!nir_src_is_if(use_src));
               nir_instr *use_instr = nir_src_use_instr(use_src);
               assert(use_instr->type == nir_instr_type_alu);
               nir_alu_instr *use_alu = nir_instr_as_alu(use_instr);
               assert(use_alu->op == nir_op_ishl &&
                      use_src == &use_alu->src[0].src &&
                      use_alu->def.num_components == 1);
               for (unsigned k = 0; k < n; ++k) {
                  if (taps[k].shl == use_alu)
                     taps[k].shl = NULL;
               }
               nir_def_replace(&use_alu->def, rep);
            }
            if (nir_def_is_unused(add_def))
               nir_instr_remove(nir_def_instr(add_def));
            assert(taps[j].shl == NULL);
         } else {
            nir_def_replace(&taps[j].shl->def, rep);
            taps[j].shl = NULL;
         }
      }

      progress = true;
      need_refresh = true;
   }
   return progress;
}

/* Cross-block reuse of an already-computed base row `base = x * s + y`
 * (c == 0, d == 0) across dominated blocks at the same loop nesting level.
 * Never synthesizes a new base multiply; rewrites dominated shifted taps
 * (c != 0) whose imul's uses are all covered by the dominated group, plus
 * dominated c == 0, d != 0 taps when doing so eliminates at least one imul or
 * drops every other use of the base imul. */
static bool
opt_dominating_base_groups(nir_builder *b, nir_function_impl *impl,
                           struct util_dynarray *rows)
{
   util_dynarray_clear(rows);
   nir_foreach_block(block, impl) {
      nir_loop *loop = enclosing_loop(block);
      nir_foreach_instr(instr, block) {
         struct row r;
         if (instr->type == nir_instr_type_alu &&
             util_dynarray_num_elements(rows, struct row) < MAX_IMPL_ROWS &&
             match_add(nir_instr_as_alu(instr), &r)) {
            r.loop = loop;
            util_dynarray_append(rows, r);
         }
      }
   }

   const unsigned n = util_dynarray_num_elements(rows, struct row);
   if (n < 2)
      return false;

   nir_metadata_require(impl, nir_metadata_dominance | nir_metadata_instr_index);

   struct row *r = rows->data;
   bool progress = false;

   for (unsigned i = 0; i < n; ++i) {
      if (!r[i].add)
         continue;
      if (!match_add(r[i].add, &r[i])) {
         r[i].add = NULL;
         continue;
      }
      if (r[i].c != 0 || r[i].d != 0)
         continue;

      /* Refresh remaining rows in case an earlier rewrite replaced a def. */
      for (unsigned j = 0; j < n; ++j) {
         if (j != i && r[j].add && !match_add(r[j].add, &r[j]))
            r[j].add = NULL;
      }

      bool cand[MAX_IMPL_ROWS] = {false};
      bool has_cross_block = false;
      unsigned cand_count = 0;
      for (unsigned j = 0; j < n; ++j) {
         if (j == i || !r[j].add)
            continue;
         if (r[j].loop != r[i].loop)
            continue;
         if (!same_scalar(r[i].x, r[j].x) || !same_scalar(r[i].s, r[j].s) ||
             !same_scalar(r[i].y_base, r[j].y_base))
            continue;
         if (!instr_strictly_dominates(&r[i].add->instr, &r[j].add->instr))
            continue;
         cand[j] = true;
         cand_count++;
         if (r[j].add->instr.block != r[i].add->instr.block)
            has_cross_block = true;
      }

      if (!cand_count || !has_cross_block)
         continue;

      bool in_group[MAX_IMPL_ROWS] = {false};
      unsigned eliminated_muls = 0;
      unsigned base_mul_uses_in_group = 1; /* r[i].add itself */
      for (unsigned j = 0; j < n; ++j) {
         if (!cand[j])
            continue;
         if (r[j].c == 0) {
            in_group[j] = true;
            if (r[j].mul == r[i].mul)
               ++base_mul_uses_in_group;
            continue;
         }

         unsigned mul_uses_in_group = 0;
         bool first_for_mul = true;
         for (unsigned k = 0; k < n; ++k) {
            if (!cand[k] || r[k].mul != r[j].mul)
               continue;
            if (k < j)
               first_for_mul = false;
            ++mul_uses_in_group;
         }
         if (mul_uses_in_group == count_def_uses(r[j].mul)) {
            in_group[j] = true;
            if (first_for_mul)
               ++eliminated_muls;
         }
      }

      const bool kills_base_mul_other_uses =
         base_mul_uses_in_group > 1 &&
         base_mul_uses_in_group == count_def_uses(r[i].mul);
      if (eliminated_muls == 0 && !kills_base_mul_other_uses)
         continue;

      nir_def *base = &r[i].add->def;
      for (unsigned j = n; j-- > 0;) {
         if (!in_group[j])
            continue;
         const uint32_t c = r[j].c;
         const uint32_t d = r[j].d;
         b->cursor = nir_before_instr(&r[j].add->instr);

         nir_def *rep;
         if (c == 0 && d == 0) {
            rep = base;
         } else if (c == 0) {
            rep = nir_iadd_imm(b, base, d);
            rep->divergent = true;
         } else {
            nir_def *s_def = nir_mov_scalar(b, r[i].s);
            s_def->divergent = false;
            nir_def *off =
               c == 1u ? s_def : nir_imul(b, nir_imm_int(b, c), s_def);
            off->divergent = false;
            if (d != 0) {
               off = nir_iadd_imm(b, off, d);
               off->divergent = false;
            }
            rep = nir_iadd(b, base, off);
            rep->divergent = true;
         }

         nir_def_replace(&r[j].add->def, rep);
         r[j].add = NULL;
      }
      progress = true;
   }

   return progress;
}

struct step_row {
   nir_alu_instr *add;
   nir_def *mul;          /* imul def, or NULL for bare shifted imul */
   nir_loop *loop;        /* innermost enclosing loop */
   nir_scalar x;
   nir_scalar s0;         /* unshifted stride base */
   nir_scalar y;
   uint32_t c;
   uint32_t s_sh;
};

static void
decompose_stride_shift(nir_scalar s, nir_scalar *s0_out, uint32_t *sh_out)
{
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_ishl &&
       s.def->bit_size == 32 && s.def->num_components == 1) {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(sh)) {
         uint32_t k = (uint32_t)nir_scalar_as_uint(sh);
         if (k >= 1u && k <= 4u) {
            nir_scalar base = nir_scalar_chase_alu_src(s, 0);
            if (!base.def->divergent && !nir_scalar_is_const(base)) {
               *s0_out = base;
               *sh_out = k;
               return;
            }
         }
      }
   }
   *s0_out = s;
   *sh_out = 0;
}

/* Match imul(iadd(x, #c), s), bare imul(x, s), or ishl(imul(x, s0), #sh)
 * where stride s is a non-constant uniform and x is non-constant (divergent
 * or convergent such as workgroup_id-derived indices). */
static bool
match_step_row_mul(nir_scalar val, struct step_row *r)
{
   if (!nir_scalar_is_alu(val) || val.def->bit_size != 32 ||
       val.def->num_components != 1)
      return false;

   nir_op op = nir_scalar_alu_op(val);
   if (op == nir_op_ishl) {
      nir_scalar sh = nir_scalar_chase_alu_src(val, 1);
      if (!nir_scalar_is_const(sh))
         return false;
      uint32_t k = (uint32_t)nir_scalar_as_uint(sh);
      if (k < 1u || k > 4u)
         return false;
      nir_scalar inner = nir_scalar_chase_alu_src(val, 0);
      if (!scalar_is_i32_imul(inner))
         return false;
      for (unsigned m = 0; m < 2; ++m) {
         nir_scalar xx = nir_scalar_chase_alu_src(inner, m);
         nir_scalar ss = nir_scalar_chase_alu_src(inner, 1 - m);
         if (!ss.def->divergent && !nir_scalar_is_const(ss) &&
             !nir_scalar_is_const(xx) && !same_scalar(xx, ss)) {
            r->x = xx;
            r->s0 = ss;
            r->s_sh = k;
            r->c = 0;
            r->mul = NULL;
            return true;
         }
      }
      return false;
   }

   if (op != nir_op_imul)
      return false;

   for (unsigned m = 0; m < 2; ++m) {
      nir_scalar sum = nir_scalar_chase_alu_src(val, m);
      nir_scalar s = nir_scalar_chase_alu_src(val, 1 - m);
      if (s.def->divergent || nir_scalar_is_const(s))
         continue;
      nir_scalar xx;
      uint32_t cc = 0;
      if (match_add_const(sum, &xx, &cc) && !nir_scalar_is_const(xx)) {
         r->x = xx;
         decompose_stride_shift(s, &r->s0, &r->s_sh);
         r->c = cc;
         r->mul = val.def;
         return true;
      }
   }

   for (unsigned m = 0; m < 2; ++m) {
      nir_scalar xx = nir_scalar_chase_alu_src(val, m);
      nir_scalar s = nir_scalar_chase_alu_src(val, 1 - m);
      if (!s.def->divergent && !nir_scalar_is_const(s) &&
          !nir_scalar_is_const(xx) && !same_scalar(xx, s)) {
         r->x = xx;
         decompose_stride_shift(s, &r->s0, &r->s_sh);
         r->c = 0;
         r->mul = val.def;
         return true;
      }
   }

   return false;
}

static bool
match_step_add(nir_alu_instr *alu, struct step_row *r)
{
   if (alu->op != nir_op_iadd || alu->def.bit_size != 32 ||
       alu->def.num_components != 1)
      return false;
   nir_scalar def = nir_get_scalar(&alu->def, 0);
   for (unsigned m = 0; m < 2; ++m) {
      if (match_step_row_mul(nir_scalar_chase_alu_src(def, m), r)) {
         nir_scalar yy = nir_scalar_chase_alu_src(def, 1 - m);
         if (r->mul && yy.def == r->mul)
            continue;
         if (!r->x.def->divergent && !yy.def->divergent)
            continue;
         r->add = alu;
         r->y = yy;
         return true;
      }
   }
   return false;
}

/* After rewriting a consecutive step chain `chain_defs[0..chain_len-1]` with
 * stride `step_def`, also rewrite any later constant-offset copies
 * `iadd(chain_defs[k], #d)` in the same block into `prev_d + step_def` so
 * `chain_defs[1..chain_len-1]` die before later unrolled chunks instead of
 * remaining live across the whole block. */
static bool
rewrite_chain_const_offsets(nir_builder *b, nir_block *block,
                            nir_def **chain_defs, unsigned chain_len,
                            nir_def *step_def)
{
   if (chain_len < 3 || chain_len > MAX_BLOCK_ROWS)
      return false;

   /* Collect iadd(chain_defs[k], #d) uses in block order. */
   struct {
      nir_alu_instr *add;
      unsigned k;
      uint32_t d;
   } offs[MAX_BLOCK_ROWS];
   unsigned nr_offs = 0;

   nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_alu || nr_offs >= MAX_BLOCK_ROWS)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      nir_scalar base;
      uint32_t d = 0;
      if (!match_add_const(nir_get_scalar(&alu->def, 0), &base, &d))
         continue;
      for (unsigned k = 0; k < chain_len; ++k) {
         if (base.def == chain_defs[k] && base.comp == 0) {
            offs[nr_offs].add = alu;
            offs[nr_offs].k = k;
            offs[nr_offs].d = d;
            nr_offs++;
            break;
         }
      }
   }
   if (nr_offs < chain_len)
      return false;

   bool progress = false;
   bool used[MAX_BLOCK_ROWS] = {false};
   for (unsigned i = 0; i < nr_offs; ++i) {
      if (used[i] || offs[i].k != 0)
         continue;
      const uint32_t d = offs[i].d;
      unsigned idx[MAX_BLOCK_ROWS];
      idx[0] = i;
      unsigned found = 1;
      for (unsigned j = i + 1; j < nr_offs && found < chain_len; ++j) {
         if (!used[j] && offs[j].d == d && offs[j].k == found)
            idx[found++] = j;
      }
      if (found != chain_len)
         continue;

      nir_def *prev = &offs[idx[0]].add->def;
      used[idx[0]] = true;
      for (unsigned k = 1; k < chain_len; ++k) {
         nir_alu_instr *alu = offs[idx[k]].add;
         b->cursor = nir_before_instr(&alu->instr);
         nir_def *rep = nir_iadd(b, prev, step_def);
         rep->divergent = alu->def.divergent;
         nir_def_replace(&alu->def, rep);
         prev = rep;
         used[idx[k]] = true;
      }
      progress = true;
   }
   return progress;
}

/* Match 32-bit scalar `ishl(val, #sh)` or `imul(val, #(1 << sh))` for
 * `1 <= sh <= 4`. */
static bool
match_const_scale(nir_alu_instr *alu, nir_scalar *val_out, uint32_t *sh_out)
{
   if (match_const_shl(alu, val_out, sh_out))
      return true;
   if (alu->op == nir_op_imul && alu->def.bit_size == 32 &&
       alu->def.num_components == 1) {
      nir_scalar def = nir_get_scalar(&alu->def, 0);
      for (unsigned k = 0; k < 2; ++k) {
         nir_scalar cc = nir_scalar_chase_alu_src(def, k);
         if (!nir_scalar_is_const(cc))
            continue;
         uint32_t m = (uint32_t)nir_scalar_as_uint(cc);
         if (m == 2u || m == 4u || m == 8u || m == 16u) {
            *val_out = nir_scalar_chase_alu_src(def, 1 - k);
            *sh_out = util_logbase2(m);
            return true;
         }
      }
   }
   return false;
}

/* True if every use of `def` is directly `scale(def, #sh)` for the same
 * constant `sh` (1..4). */
static bool
all_uses_are_direct_scale(nir_def *def, uint32_t *sh_out)
{
   uint32_t sh = 0;
   bool any = false;
   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src))
         return false;
      nir_instr *u = nir_src_use_instr(src);
      if (u->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *alu = nir_instr_as_alu(u);
      nir_scalar val;
      uint32_t ash = 0;
      if (!match_const_scale(alu, &val, &ash) || val.def != def ||
          val.comp != 0)
         return false;
      if (!any) {
         sh = ash;
         any = true;
      } else if (ash != sh) {
         return false;
      }
   }
   if (!any)
      return false;
   *sh_out = sh;
   return true;
}

/* True if every use of `def` is either `scale(def, #sh)` or `iadd(def, #d)`
 * whose every use is `scale(..., #sh)` for the same constant `sh` (1..4). */
static bool
all_uses_are_const_scaled(nir_def *def, uint32_t *sh_out)
{
   uint32_t sh = 0;
   bool any = false;
   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src))
         return false;
      nir_instr *u = nir_src_use_instr(src);
      if (u->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *alu = nir_instr_as_alu(u);
      nir_scalar val;
      uint32_t ash = 0;
      if (match_const_scale(alu, &val, &ash) && val.def == def &&
          val.comp == 0) {
         if (!any) {
            sh = ash;
            any = true;
         } else if (ash != sh) {
            return false;
         }
         continue;
      }
      nir_scalar base;
      uint32_t d = 0;
      if (match_add_const(nir_get_scalar(&alu->def, 0), &base, &d) &&
          base.def == def && base.comp == 0 &&
          all_uses_are_direct_scale(&alu->def, &ash)) {
         if (!any) {
            sh = ash;
            any = true;
         } else if (ash != sh) {
            return false;
         }
         continue;
      }
      return false;
   }
   if (!any)
      return false;
   *sh_out = sh;
   return true;
}

static void
replace_const_scaled_uses(nir_builder *b, nir_def *def, nir_def *shifted,
                          uint32_t sh)
{
   nir_foreach_use_safe(src, def) {
      nir_instr *u = nir_src_use_instr(src);
      if (u == nir_def_instr(shifted))
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(u);
      nir_scalar val;
      uint32_t ash = 0;
      if (match_const_scale(alu, &val, &ash)) {
         nir_def_replace(&alu->def, shifted);
      } else {
         nir_scalar base;
         uint32_t d = 0;
         bool ok = match_add_const(nir_get_scalar(&alu->def, 0), &base, &d);
         assert(ok);
         (void)ok;
         b->cursor = nir_before_instr(&alu->instr);
         nir_def *off_shifted = nir_iadd_imm(b, shifted, d << sh);
         off_shifted->divergent = shifted->divergent;
         nir_foreach_use_safe(us, &alu->def) {
            nir_alu_instr *salu = nir_instr_as_alu(nir_src_use_instr(us));
            nir_def_replace(&salu->def, off_shifted);
         }
         if (nir_def_is_unused(&alu->def))
            nir_instr_remove(&alu->instr);
      }
   }
}

/* On no-preamble targets (e.g. G18G), `c * stride` cannot hoist into a
 * constant program, so keeping `imul(x + c, stride)` alive across unrolled
 * chunks or guarded row branches wastes both multiplies and GPRs. Rewrite
 * ascending step-1 runs sharing `(x, stride, loop)` across dominating blocks
 * into `addr_k = addr_{k-1} + stride` whenever every shifted `imul` dies. */
static bool
opt_step_chain_impl(nir_builder *b, nir_function_impl *impl)
{
   struct util_dynarray rows_arr = UTIL_DYNARRAY_INIT;

   nir_foreach_block(block, impl) {
      nir_loop *loop = enclosing_loop(block);
      nir_foreach_instr(instr, block) {
         struct step_row r;
         if (instr->type == nir_instr_type_alu &&
             match_step_add(nir_instr_as_alu(instr), &r)) {
            r.loop = loop;
            util_dynarray_append(&rows_arr, r);
         }
      }
   }

   const unsigned n = util_dynarray_num_elements(&rows_arr, struct step_row);
   if (n < 2) {
      util_dynarray_fini(&rows_arr);
      return false;
   }

   nir_metadata_require(impl, nir_metadata_dominance);
   nir_index_instrs(impl);
   struct step_row *rows = rows_arr.data;
   bool progress = false;

   for (unsigned i = 0; i < n; ++i) {
      if (!rows[i].add)
         continue;
      if (!match_step_add(rows[i].add, &rows[i])) {
         rows[i].add = NULL;
         continue;
      }

      /* Collect all rows at the same loop nesting sharing (x, s0, s_sh). */
      unsigned fam[MAX_IMPL_ROWS];
      unsigned nr_fam = 0;
      for (unsigned j = i; j < n && nr_fam < MAX_IMPL_ROWS; ++j) {
         if (!rows[j].add || rows[j].loop != rows[i].loop)
            continue;
         if (j != i && !match_step_add(rows[j].add, &rows[j])) {
            rows[j].add = NULL;
            continue;
         }
         if (same_scalar(rows[i].x, rows[j].x) &&
             same_scalar(rows[i].s0, rows[j].s0) &&
             rows[i].s_sh == rows[j].s_sh)
            fam[nr_fam++] = j;
      }
      if (nr_fam < 2)
         continue;

      /* Partition fam[] by y and extract maximal ascending step-1 dominating
       * chains (so sibling if/else branches sharing y form separate chains). */
      bool y_done[MAX_IMPL_ROWS] = {false};
      unsigned run_start[MAX_IMPL_ROWS];
      unsigned run_len[MAX_IMPL_ROWS];
      unsigned run_members[MAX_IMPL_ROWS];
      unsigned nr_runs = 0;
      unsigned total_members = 0;
      bool has_c0_start = false;

      for (unsigned a = 0; a < nr_fam; ++a) {
         if (y_done[a])
            continue;
         unsigned sub[MAX_IMPL_ROWS];
         unsigned nr_sub = 0;
         for (unsigned c = a; c < nr_fam; ++c) {
            if (!y_done[c] && same_scalar(rows[fam[a]].y, rows[fam[c]].y)) {
               y_done[c] = true;
               sub[nr_sub++] = c;
            }
         }
         if (nr_sub < 2)
            continue;

         /* Sort sub[] by ascending c (preserving block/impl order on ties). */
         for (unsigned p = 1; p < nr_sub; ++p) {
            unsigned key = sub[p];
            unsigned q = p;
            while (q > 0 && rows[fam[sub[q - 1]]].c > rows[fam[key]].c) {
               sub[q] = sub[q - 1];
               q--;
            }
            sub[q] = key;
         }

         bool sub_used[MAX_IMPL_ROWS] = {false};
         for (unsigned s0 = 0; s0 < nr_sub; ++s0) {
            if (sub_used[s0])
               continue;
            unsigned chain[MAX_IMPL_ROWS];
            unsigned clen = 0;
            chain[clen++] = s0;
            unsigned cur = s0;
            for (unsigned nxt = s0 + 1; nxt < nr_sub; ++nxt) {
               if (sub_used[nxt])
                  continue;
               const struct step_row *prev_r = &rows[fam[sub[cur]]];
               const struct step_row *cur_r = &rows[fam[sub[nxt]]];
               if (cur_r->c == prev_r->c + 1u &&
                   instr_strictly_dominates(&prev_r->add->instr,
                                            &cur_r->add->instr)) {
                  chain[clen++] = nxt;
                  cur = nxt;
               }
            }

            const bool starts_at_c0 = rows[fam[sub[chain[0]]]].c == 0;
            if (clen < (starts_at_c0 ? 2u : 3u))
               continue;

            run_start[nr_runs] = total_members;
            run_len[nr_runs] = clen;
            for (unsigned k = 0; k < clen; ++k) {
               sub_used[chain[k]] = true;
               run_members[total_members++] = fam[sub[chain[k]]];
            }
            has_c0_start |= starts_at_c0;
            nr_runs++;
         }
      }

      if (nr_runs == 0)
         continue;

      /* Verify every shifted imul replaced by a step (k >= 1 in each run) has
       * all of its uses covered by the valid runs so it actually dies. */
      bool all_dead = true;
      unsigned eliminated_muls = 0;
      for (unsigned r_idx = 0; r_idx < nr_runs && all_dead; ++r_idx) {
         const unsigned base_off = run_start[r_idx];
         for (unsigned k = 1; k < run_len[r_idx]; ++k) {
            nir_def *mul = rows[run_members[base_off + k]].mul;
            if (!mul) {
               all_dead = false;
               break;
            }
            unsigned covered = 0;
            bool first_seen = true;
            for (unsigned r2 = 0; r2 < nr_runs; ++r2) {
               const unsigned b2 = run_start[r2];
               for (unsigned k2 = 1; k2 < run_len[r2]; ++k2) {
                  if (rows[run_members[b2 + k2]].mul != mul)
                     continue;
                  if (r2 < r_idx || (r2 == r_idx && k2 < k))
                     first_seen = false;
                  covered++;
               }
            }
            if (covered != count_def_uses(mul)) {
               all_dead = false;
               break;
            }
            if (first_seen)
               eliminated_muls++;
         }
      }

      const unsigned min_muls = has_c0_start ? 1u : 2u;
      if (!all_dead || eliminated_muls < min_muls)
         continue;

      for (unsigned r_idx = 0; r_idx < nr_runs; ++r_idx) {
         const unsigned base_off = run_start[r_idx];
         const unsigned len = run_len[r_idx];
         nir_def *chain_defs[MAX_IMPL_ROWS];
         bool same_block = true;
         nir_block *run_blk = rows[run_members[base_off]].add->instr.block;
         for (unsigned k = 1; k < len; ++k) {
            if (rows[run_members[base_off + k]].add->instr.block != run_blk) {
               same_block = false;
               break;
            }
         }

         /* If every step `k = 0..len-1` is only used via `<< post_sh` (or
          * `(addr_k + #d) << post_sh`), lift the chain into shifted space
          * (`prev_sh + (s << post_sh)`) so `addr_0` dies immediately after its
          * shift and per-step shifts vanish. */
         uint32_t post_sh = 0;
         bool step_in_shifted = false;
         if (rows[i].s_sh == 0 && len >= 2) {
            bool all_post_scaled = true;
            for (unsigned k = 0; k < len; ++k) {
               uint32_t ksh = 0;
               if (!all_uses_are_const_scaled(
                      &rows[run_members[base_off + k]].add->def, &ksh) ||
                   (k > 0 && ksh != post_sh)) {
                  all_post_scaled = false;
                  break;
               }
               post_sh = ksh;
            }
            step_in_shifted = all_post_scaled && post_sh >= 1u && post_sh <= 4u;
         }

         b->cursor = nir_before_instr(&rows[run_members[base_off + 1]].add->instr);
         nir_def *s0_def = nir_mov_scalar(b, rows[i].s0);
         s0_def->divergent = false;

         if (step_in_shifted) {
            nir_alu_instr *start_alu = rows[run_members[base_off]].add;
            b->cursor = nir_after_instr(&start_alu->instr);
            nir_def *prev = nir_ishl_imm(b, &start_alu->def, post_sh);
            prev->divergent = start_alu->def.divergent;
            replace_const_scaled_uses(b, &start_alu->def, prev, post_sh);
            rows[run_members[base_off]].add = NULL;

            for (unsigned k = 1; k < len; ++k) {
               const unsigned ri = run_members[base_off + k];
               nir_alu_instr *alu = rows[ri].add;
               b->cursor = nir_before_instr(&alu->instr);
               nir_def *rep =
                  nir_imadshl_agx(b, prev, nir_imm_int(b, 1), s0_def,
                                  nir_imm_int(b, post_sh));
               rep->divergent = alu->def.divergent;
               replace_const_scaled_uses(b, &alu->def, rep, post_sh);
               if (nir_def_is_unused(&alu->def))
                  nir_instr_remove(&alu->instr);
               prev = rep;
               rows[ri].add = NULL;
            }
            continue;
         }

         nir_def *step_def =
            rows[i].s_sh ? nir_ishl_imm(b, s0_def, rows[i].s_sh) : s0_def;
         step_def->divergent = false;

         nir_def *prev = &rows[run_members[base_off]].add->def;
         chain_defs[0] = prev;
         rows[run_members[base_off]].add = NULL;

         for (unsigned k = 1; k < len; ++k) {
            const unsigned ri = run_members[base_off + k];
            nir_alu_instr *alu = rows[ri].add;
            b->cursor = nir_before_instr(&alu->instr);
            nir_def *rep = nir_iadd(b, prev, step_def);
            rep->divergent = alu->def.divergent;
            nir_def_replace(&alu->def, rep);
            prev = rep;
            chain_defs[k] = rep;
            rows[ri].add = NULL;
         }

         if (nr_runs == 1 && same_block)
            rewrite_chain_const_offsets(b, run_blk, chain_defs, len, step_def);
      }

      progress = true;
   }

   util_dynarray_fini(&rows_arr);
   return progress;
}

bool
agx_nir_opt_uniform_stride_ex(nir_shader *shader, bool has_preamble)
{
   bool any = false;
   const nir_divergence_options div_opts =
      shader->options ? shader->options->divergence_analysis_options : 0;
   struct util_dynarray rows = UTIL_DYNARRAY_INIT;

   nir_foreach_function_impl(impl, shader) {
      if (!impl_has_uniform_stride_candidate(impl)) {
         nir_no_progress(impl);
         continue;
      }

      if (!(impl->valid_metadata & nir_metadata_divergence))
         nir_divergence_analysis_impl(impl, div_opts);

      nir_builder b = nir_builder_create(impl);
      bool progress = opt_dominating_base_groups(&b, impl, &rows);
      nir_foreach_block(block, impl)
         progress |= opt_shift_strided_base_block(&b, impl, block);
      if (!has_preamble)
         progress |= opt_step_chain_impl(&b, impl);
      nir_foreach_block(block, impl) {
         progress |= opt_block(&b, block, &rows);
         progress |= opt_shift_strided_base_block(&b, impl, block);
      }
      any |= nir_progress(progress, impl, nir_metadata_control_flow);
   }
   util_dynarray_fini(&rows);
   return any;
}

bool
agx_nir_opt_uniform_stride(nir_shader *shader)
{
   return agx_nir_opt_uniform_stride_ex(shader, true);
}
