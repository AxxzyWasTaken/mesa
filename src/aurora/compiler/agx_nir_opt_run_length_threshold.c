/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"

/*
 * Replace bounded consecutive-true run-length threshold checks:
 *
 *    run_0 = c_0 ? 1 : 0
 *    run_i = c_i ? (run_{i-1} + 1) : 0
 *    max_i = max(max_{i-1}, run_i)
 *    hit   = (max_{N-1} >= K)        (2 <= K <= N <= 32)
 *
 * with a bitmask test over c_0 .. c_{N-1}:
 *
 *    1. Pack c_0 .. c_{P-1} (where P <= N is the shortest repeating prefix of
 *       the condition sequence, e.g. P = 16 for a 24-step wrap-around ring)
 *       into 8-bit chunks using inline-immediate masks 1, 2, 4, ..., 128 and
 *       balanced OR trees, then extend to N bits via shift-OR.
 *    2. Test for >= K consecutive 1-bits via O(log K) shift-AND steps:
 *          cur = 1;
 *          while (cur < K) {
 *             step = min(cur, K - cur);
 *             acc &= acc >> step;
 *             cur += step;
 *          }
 *          hit = (acc != 0);
 *
 * This turns O(N)-depth serial bcsel/iadd/imax chains into a shallow parallel
 * bitmask reduction with zero materialized 32-bit immediates and is bit-exact
 * for every boolean input pattern.
 */

#define MAX_RUN_LEN 32u
#define MIN_RUN_LEN 4u

struct run_cond {
   nir_def *def;
   bool invert;
};

static bool
is_const_uint(nir_scalar s, uint64_t val)
{
   s = nir_scalar_chase_movs(s);
   return nir_scalar_is_const(s) && nir_scalar_as_uint(s) == val;
}

static bool
match_bool_src(nir_scalar s, struct run_cond *out)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 1 || s.comp != 0 || s.def->num_components != 1)
      return false;

   bool inv = false;
   while (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_inot) {
      inv = !inv;
      s = nir_scalar_chase_alu_src(s, 0);
      s = nir_scalar_chase_movs(s);
   }
   if (s.def->bit_size != 1 || s.comp != 0 || s.def->num_components != 1)
      return false;

   out->def = s.def;
   out->invert = inv;
   return true;
}

/* Match run_0 == (c_0 ? 1 : 0). */
static bool
match_run_base_scalar(nir_scalar s, struct run_cond *cond_out)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) || s.def->num_components != 1)
      return false;

   nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_b2i32 || op == nir_op_b2i16)
      return match_bool_src(nir_scalar_chase_alu_src(s, 0), cond_out);

   if (op == nir_op_bcsel) {
      nir_scalar c = nir_scalar_chase_alu_src(s, 0);
      nir_scalar t = nir_scalar_chase_alu_src(s, 1);
      nir_scalar f = nir_scalar_chase_alu_src(s, 2);
      if (is_const_uint(t, 1) && is_const_uint(f, 0))
         return match_bool_src(c, cond_out);
      if (is_const_uint(t, 0) && is_const_uint(f, 1)) {
         if (!match_bool_src(c, cond_out))
            return false;
         cond_out->invert = !cond_out->invert;
         return true;
      }
   }

   return false;
}

static bool
match_run_base(nir_def *def, struct run_cond *cond_out)
{
   return match_run_base_scalar(nir_get_scalar(def, 0), cond_out);
}

/* Match run_0 or max(0, run_0). */
static bool
match_max_base(nir_def *def, struct run_cond *cond_out)
{
   if (match_run_base(def, cond_out))
      return true;

   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(def, 0));
   if (!nir_scalar_is_alu(s) || s.def->num_components != 1)
      return false;

   nir_op op = nir_scalar_alu_op(s);
   if (op != nir_op_imax && op != nir_op_umax)
      return false;

   nir_scalar a = nir_scalar_chase_alu_src(s, 0);
   nir_scalar b = nir_scalar_chase_alu_src(s, 1);
   if (is_const_uint(a, 0))
      return match_run_base_scalar(b, cond_out);
   if (is_const_uint(b, 0))
      return match_run_base_scalar(a, cond_out);
   return false;
}

/* Match run_i = bcsel(c_i, run_{i-1} + 1, 0), including the algebraically
 * folded step-1 form bcsel(c_1, bcsel(c_0, 2, 1), 0). */
static bool
match_run_step(nir_def *def, struct run_cond *cond_out,
               nir_def **prev_run_out, bool *has_folded_base_out,
               struct run_cond *folded_base_out)
{
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(def, 0));
   if (!nir_scalar_is_alu(s) || s.def->num_components != 1 ||
       nir_scalar_alu_op(s) != nir_op_bcsel)
      return false;

   nir_scalar c = nir_scalar_chase_alu_src(s, 0);
   nir_scalar t = nir_scalar_chase_alu_src(s, 1);
   nir_scalar f = nir_scalar_chase_alu_src(s, 2);

   nir_scalar inc;
   bool inv = false;
   if (is_const_uint(f, 0)) {
      inc = nir_scalar_chase_movs(t);
   } else if (is_const_uint(t, 0)) {
      inc = nir_scalar_chase_movs(f);
      inv = true;
   } else {
      return false;
   }

   if (!match_bool_src(c, cond_out))
      return false;
   if (inv)
      cond_out->invert = !cond_out->invert;

   if (!nir_scalar_is_alu(inc) || inc.def->num_components != 1)
      return false;

   nir_op iop = nir_scalar_alu_op(inc);
   if (iop == nir_op_iadd) {
      nir_scalar a = nir_scalar_chase_alu_src(inc, 0);
      nir_scalar b = nir_scalar_chase_alu_src(inc, 1);
      if (is_const_uint(b, 1)) {
         a = nir_scalar_chase_movs(a);
         if (a.def->num_components != 1)
            return false;
         *prev_run_out = a.def;
         *has_folded_base_out = false;
         return true;
      }
      if (is_const_uint(a, 1)) {
         b = nir_scalar_chase_movs(b);
         if (b.def->num_components != 1)
            return false;
         *prev_run_out = b.def;
         *has_folded_base_out = false;
         return true;
      }
      return false;
   }

   if (iop == nir_op_bcsel) {
      nir_scalar bc = nir_scalar_chase_alu_src(inc, 0);
      nir_scalar bt = nir_scalar_chase_alu_src(inc, 1);
      nir_scalar bf = nir_scalar_chase_alu_src(inc, 2);
      if (is_const_uint(bt, 2) && is_const_uint(bf, 1)) {
         if (!match_bool_src(bc, folded_base_out))
            return false;
         *prev_run_out = NULL;
         *has_folded_base_out = true;
         return true;
      }
      if (is_const_uint(bt, 1) && is_const_uint(bf, 2)) {
         if (!match_bool_src(bc, folded_base_out))
            return false;
         folded_base_out->invert = !folded_base_out->invert;
         *prev_run_out = NULL;
         *has_folded_base_out = true;
         return true;
      }
   }

   return false;
}

static bool
match_threshold_cmp(nir_alu_instr *alu, nir_def **max_def_out,
                    unsigned *k_out, bool *invert_out)
{
   if (alu->def.num_components != 1 || alu->def.bit_size != 1)
      return false;

   nir_op op = alu->op;
   if (op != nir_op_ige && op != nir_op_uge &&
       op != nir_op_ilt && op != nir_op_ult)
      return false;

   nir_scalar s0 = nir_scalar_chase_movs(nir_get_scalar(alu->src[0].src.ssa,
                                                        alu->src[0].swizzle[0]));
   nir_scalar s1 = nir_scalar_chase_movs(nir_get_scalar(alu->src[1].src.ssa,
                                                        alu->src[1].swizzle[0]));

   bool c0 = nir_scalar_is_const(s0);
   bool c1 = nir_scalar_is_const(s1);
   if (c0 == c1)
      return false;

   nir_def *var = c1 ? s0.def : s1.def;
   if (var->num_components != 1 || (var->bit_size != 16 && var->bit_size != 32))
      return false;

   int64_t cval;
   if (op == nir_op_ige || op == nir_op_ilt)
      cval = nir_scalar_as_int(c1 ? s1 : s0);
   else {
      uint64_t uval = nir_scalar_as_uint(c1 ? s1 : s0);
      if (uval > MAX_RUN_LEN)
         return false;
      cval = (int64_t)uval;
   }

   int64_t k = 0;
   bool inv = false;
   if (c1) {
      /* var OP C */
      if (op == nir_op_ige || op == nir_op_uge) {
         k = cval;
         inv = false;
      } else {
         /* var < C  <=>  !(var >= C) */
         k = cval;
         inv = true;
      }
   } else {
      /* C OP var */
      if (op == nir_op_ilt || op == nir_op_ult) {
         /* C < var  <=>  var >= C + 1 */
         k = cval + 1;
         inv = false;
      } else {
         /* C >= var  <=>  !(var >= C + 1) */
         k = cval + 1;
         inv = true;
      }
   }

   if (k < 2 || k > (int64_t)MAX_RUN_LEN)
      return false;

   *max_def_out = var;
   *k_out = (unsigned)k;
   *invert_out = inv;
   return true;
}

static bool
extract_run_chain(nir_def *max_def, struct run_cond *conds_out,
                  unsigned *len_out)
{
   struct run_cond rev[MAX_RUN_LEN];
   unsigned count = 0;
   bool found_base = false;

   nir_def *cur_max = max_def;
   nir_def *expected_run = NULL;

   while (count < MAX_RUN_LEN) {
      nir_scalar ms = nir_scalar_chase_movs(nir_get_scalar(cur_max, 0));
      if (!nir_scalar_is_alu(ms) || ms.def->num_components != 1)
         return false;

      nir_op mop = nir_scalar_alu_op(ms);
      if (mop != nir_op_imax && mop != nir_op_umax)
         return false;

      nir_def *a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(ms, 0)).def;
      nir_def *b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(ms, 1)).def;

      nir_def *prev_max = NULL;
      nir_def *run_i = NULL;
      struct run_cond step_cond = {0};
      nir_def *prev_run = NULL;
      bool has_folded_base = false;
      struct run_cond folded_base = {0};

      bool matched = false;
      for (unsigned side = 0; side < 2; ++side) {
         nir_def *cand_run = side == 0 ? b : a;
         nir_def *cand_prev_max = side == 0 ? a : b;
         if (expected_run && cand_run != expected_run)
            continue;
         if (match_run_step(cand_run, &step_cond, &prev_run,
                            &has_folded_base, &folded_base)) {
            run_i = cand_run;
            prev_max = cand_prev_max;
            matched = true;
            break;
         }
      }
      if (!matched)
         return false;

      /* Ensure intermediate max/run nodes are not consumed outside the chain
       * (otherwise the chain remains live and rewriting would duplicate work). */
      if (cur_max != max_def && !list_is_singular(&cur_max->uses))
         return false;
      /* run_i is used by cur_max and (for i < N-1) by run_{i+1}'s iadd. */
      unsigned run_uses = 0;
      nir_foreach_use(u, run_i)
         run_uses++;
      const unsigned allowed_run_uses = (cur_max == max_def) ? 1u : 2u;
      if (run_uses > allowed_run_uses)
         return false;

      rev[count++] = step_cond;

      if (has_folded_base) {
         struct run_cond base_cond = {0};
         if (!match_max_base(prev_max, &base_cond) ||
             base_cond.def != folded_base.def ||
             base_cond.invert != folded_base.invert)
            return false;
         if (count >= MAX_RUN_LEN)
            return false;
         rev[count++] = base_cond;
         found_base = true;
         break;
      }

      /* Check if prev_run and prev_max reach the base step run_0. */
      struct run_cond base_run = {0};
      struct run_cond base_max = {0};
      if (match_run_base(prev_run, &base_run) &&
          match_max_base(prev_max, &base_max) &&
          base_run.def == base_max.def &&
          base_run.invert == base_max.invert) {
         if (count >= MAX_RUN_LEN)
            return false;
         rev[count++] = base_run;
         found_base = true;
         break;
      }

      cur_max = prev_max;
      expected_run = prev_run;
   }

   if (!found_base || count < MIN_RUN_LEN || count > MAX_RUN_LEN)
      return false;

   for (unsigned i = 0; i < count; ++i)
      conds_out[i] = rev[count - 1 - i];
   *len_out = count;
   return true;
}

static bool
cond_equal(struct run_cond a, struct run_cond b)
{
   return a.def == b.def && a.invert == b.invert;
}

/* Build a balanced 16-bit OR-tree over up to 8 boolean bits into bits
 * 0..(len-1) using 8-bit inline-immediate masks 1, 2, 4, ..., 128. */
static nir_def *
emit_chunk_mask16(nir_builder *b, const struct run_cond *conds, unsigned len)
{
   assert(len >= 1 && len <= 8);
   nir_def *terms[8];
   for (unsigned i = 0; i < len; ++i) {
      nir_def *bit = nir_imm_intN_t(b, 1u << i, 16);
      nir_def *zero = nir_imm_intN_t(b, 0, 16);
      terms[i] = conds[i].invert ? nir_bcsel(b, conds[i].def, zero, bit)
                                 : nir_bcsel(b, conds[i].def, bit, zero);
   }

   unsigned n = len;
   while (n > 1) {
      unsigned out = 0;
      for (unsigned i = 0; i + 1 < n; i += 2)
         terms[out++] = nir_ior(b, terms[i], terms[i + 1]);
      if (n & 1)
         terms[out++] = terms[n - 1];
      n = out;
   }
   return terms[0];
}

static nir_def *
emit_run_length_bitmask(nir_builder *b, const struct run_cond *conds,
                        unsigned n)
{
   /* Find the shortest repeating prefix period P <= n (e.g. P = 16 for a
    * 24-step wrap-around ring) so wrapped conditions reuse already-packed bits. */
   unsigned period = n;
   for (unsigned p = 1; p < n; ++p) {
      bool ok = true;
      for (unsigned i = p; i < n; ++i) {
         if (!cond_equal(conds[i], conds[i - p])) {
            ok = false;
            break;
         }
      }
      if (ok) {
         period = p;
         break;
      }
   }

   /* Pack 8-bit chunks in 16-bit registers so halves coalesce via
    * pack_32_2x16_split without << 16 shifts, and N <= 16 stays 16-bit. */
   nir_def *chunks[4] = {NULL, NULL, NULL, NULL};
   unsigned num_chunks = DIV_ROUND_UP(period, 8u);
   for (unsigned c = 0; c < num_chunks; ++c) {
      unsigned len = MIN2(8u, period - c * 8u);
      chunks[c] = emit_chunk_mask16(b, &conds[c * 8u], len);
   }

   nir_def *lo16 = chunks[0];
   if (num_chunks >= 2)
      lo16 = nir_ior(b, lo16, nir_ishl_imm(b, chunks[1], 8));

   if (n <= 16) {
      nir_def *mask16 = lo16;
      unsigned filled = period;
      while (filled < n) {
         unsigned rem = n - filled;
         unsigned take = MIN2(filled, rem);
         nir_def *src = (take == filled)
                           ? mask16
                           : nir_iand_imm(b, mask16, (1u << take) - 1u);
         mask16 = nir_ior(b, mask16, nir_ishl_imm(b, src, filled));
         filled += take;
      }
      return mask16;
   }

   /* Common wrap-around case: period == 16 with 16 < n <= 32. Build hi16
    * directly from chunk0 / lo16 and coalesce via pack_32_2x16_split. */
   if (period == 16) {
      unsigned rem = n - 16;
      nir_def *hi16;
      if (rem == 16)
         hi16 = lo16;
      else if (rem == 8)
         hi16 = chunks[0];
      else if (rem < 8)
         hi16 = nir_iand_imm(b, chunks[0], (1u << rem) - 1u);
      else
         hi16 = nir_iand_imm(b, lo16, (1u << rem) - 1u);
      return nir_pack_32_2x16_split(b, lo16, hi16);
   }

   nir_def *mask;
   if (num_chunks <= 2) {
      mask = nir_u2u32(b, lo16);
   } else {
      nir_def *hi16 = chunks[2];
      if (num_chunks >= 4)
         hi16 = nir_ior(b, hi16, nir_ishl_imm(b, chunks[3], 8));
      mask = nir_pack_32_2x16_split(b, lo16, hi16);
   }

   unsigned filled = period;
   while (filled < n) {
      unsigned rem = n - filled;
      unsigned take = MIN2(filled, rem);
      nir_def *src;
      if (take == filled) {
         src = mask;
      } else if (take == 8 && period >= 8) {
         src = nir_u2u32(b, chunks[0]);
      } else {
         src = nir_iand_imm(b, mask, (UINT32_C(1) << take) - 1u);
      }
      mask = nir_ior(b, mask, nir_ishl_imm(b, src, filled));
      filled += take;
   }

   return mask;
}

bool
agx_nir_opt_run_length_threshold(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      bool impl_progress = false;

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *cmp = nir_instr_as_alu(instr);
            nir_def *max_def = NULL;
            unsigned k = 0;
            bool invert = false;
            if (!match_threshold_cmp(cmp, &max_def, &k, &invert))
               continue;

            /* Only rewrite if every use of max_def is this comparison, so the
             * original serial chain becomes dead for DCE. */
            if (!list_is_singular(&max_def->uses))
               continue;

            struct run_cond conds[MAX_RUN_LEN];
            unsigned n = 0;
            if (!extract_run_chain(max_def, conds, &n))
               continue;

            /* Insert right before max_def so all condition SSA defs dominate
             * the insertion point and only a single 1-bit result crosses into
             * any later block containing cmp. */
            nir_builder b = nir_builder_at(nir_before_def(max_def));

            nir_def *res;
            if (k > n) {
               res = nir_imm_bool(&b, invert);
            } else {
               nir_def *acc = emit_run_length_bitmask(&b, conds, n);
               unsigned cur = 1;
               while (cur < k) {
                  unsigned step = MIN2(cur, k - cur);
                  acc = nir_iand(&b, acc, nir_ushr_imm(&b, acc, step));
                  cur += step;
               }
               res = invert ? nir_ieq_imm(&b, acc, 0) : nir_ine_imm(&b, acc, 0);
            }

            nir_def_replace(&cmp->def, res);
            impl_progress = true;
         }
      }

      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_progress(false, impl, nir_metadata_all);
      }
   }

   return progress;
}
