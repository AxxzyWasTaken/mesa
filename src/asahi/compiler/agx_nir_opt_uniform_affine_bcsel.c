/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "nir.h"
#include "nir_builder.h"
#include "util/hash_table.h"

/*
 * Fold 32-bit float selects with uniform conditions whose arms are affine
 * functions of the same divergent scalar `x` with uniform coefficients:
 *
 *   bcsel(u_cond, x, (x + u_b) * u_a)  ->  (x + k_add) * k_mul
 *   bcsel(u_cond, x, x * u_a + u_b)    ->  ffma(x, k_mul, k_add)
 *   bcsel(u_cond, x, x * u_a)          ->  fmul(x, k_mul)
 *   bcsel(u_cond, x, x + u_b)          ->  fadd(x, k_add)
 *
 * where k_mul and k_add are uniform expressions (selected by u_cond) that
 * agx_nir_opt_preamble() hoists into the constant program (0 main ALU, 0 GPRs).
 * An arm without an addend contributes -0.0 to k_add, the IEEE additive
 * identity: x + -0.0 == x for every non-NaN x, including -0.0.
 *
 * An arm that is x itself has no float instruction whose relaxed controls
 * permit changing its bits, and x need not be a float at all. The replacement
 * still runs x through an fadd, fmul or ffma on that arm, which may quiet or
 * canonicalize a NaN and flush a denormal. Such a select is folded only when
 * every use provably cannot observe that (identity_arm_uses_are_relaxed_fp) or
 * when x is an integer conversion, whose values the identity op returns bit for
 * bit (identity_arm_is_exact_int_to_float).
 *
 * Keep a scale outside an addition. Distributing it rounds the scaled bias
 * independently, so even exact cancellation can leave a nonzero residual.
 *
 * Also factor shared-bias negated step chains in the same basic block:
 *
 *   (bias - (z + dz))                  ->  (bias - z) - dz
 *   (bias - (dz * k + z))              ->  ffma(-dz, k, bias - z)
 *
 * when (bias - z) is already computed in the same block and the intermediate
 * step is single-use.
 */

struct affine_form {
   nir_scalar base;
   nir_scalar mul;        /* def == NULL means implicit 1.0f */
   nir_scalar add;        /* def == NULL means implicit -0.0f */
   nir_def *pre_add;      /* inner fadd for (base + add) * mul */
   unsigned ops;          /* number of divergent ALU ops matched */
   nir_def *single_use_def; /* outer divergent ALU def, if any */
};

/* Check whether `def` can be hoisted into @preamble by nir_opt_preamble().
 * Rejects loop-variant uniform values (phis) and non-hoistable uniform ops
 * (workgroup_id, workgroup_size, subgroup ops, writable memory) so new
 * coefficient expressions always hoist out of the main shader body. */
static bool
is_preamble_movable(nir_def *def, struct hash_table *cache, unsigned depth)
{
   struct hash_entry *he = _mesa_hash_table_search(cache, def);
   if (he)
      return (uintptr_t)he->data != 0;

   if (depth == 0)
      return false;

   /* Break cycles conservatively before recursing. */
   _mesa_hash_table_insert(cache, def, (void *)(uintptr_t)0);

   bool ok = false;
   nir_instr *instr = nir_def_instr(def);
   switch (instr->type) {
   case nir_instr_type_load_const:
      ok = true;
      break;
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      ok = true;
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         if (!is_preamble_movable(alu->src[i].src.ssa, cache, depth - 1)) {
            ok = false;
            break;
         }
      }
      break;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_uniform:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_load_sysval_agx:
      case nir_intrinsic_image_size:
      case nir_intrinsic_image_deref_size:
      case nir_intrinsic_bindless_image_size: {
         const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
         ok = true;
         for (unsigned i = 0; i < info->num_srcs; ++i) {
            if (!is_preamble_movable(intr->src[i].ssa, cache, depth - 1)) {
               ok = false;
               break;
            }
         }
         break;
      }
      default:
         ok = false;
         break;
      }
      break;
   }
   default:
      ok = false;
      break;
   }

   _mesa_hash_table_insert(cache, def, (void *)(uintptr_t)(ok ? 1 : 0));
   return ok;
}

static bool
scalar_is_preamble_f32(nir_scalar s, struct hash_table *cache)
{
   return s.def && s.def->bit_size == 32 &&
          is_preamble_movable(s.def, cache, 16);
}

static bool
scalar_is_main_f32(nir_scalar s, struct hash_table *cache)
{
   return s.def && s.def->bit_size == 32 &&
          !is_preamble_movable(s.def, cache, 16);
}

static bool
scalar_float_equal(nir_scalar a, nir_scalar b)
{
   a = nir_scalar_chase_movs(a);
   b = nir_scalar_chase_movs(b);
   if (nir_scalar_equal(a, b))
      return true;
   return nir_scalar_is_const(a) && nir_scalar_is_const(b) &&
          a.def->bit_size == 32 && b.def->bit_size == 32 &&
          fui(nir_scalar_as_float(a)) == fui(nir_scalar_as_float(b));
}

static bool
def_has_single_alu_use(const nir_def *def)
{
   return list_is_singular(&def->uses);
}

static unsigned
collect_affine_forms(nir_scalar raw, struct affine_form out[3],
                     struct hash_table *cache)
{
   unsigned n = 0;
   nir_scalar s = nir_scalar_chase_movs(raw);
   if (!scalar_is_main_f32(s, cache))
      return 0;

   /* Depth 0: identity x. No instruction on this arm licenses a change to x,
    * so try_fold_uniform_affine_bcsel() pairs it only under the proofs at
    * identity_arm_uses_are_relaxed_fp() and identity_arm_is_exact_int_to_float().
    */
   out[n++] = (struct affine_form){
      .base = s,
      .ops = 0,
   };

   if (!nir_scalar_is_alu(s))
      return n;

   nir_alu_instr *alu = nir_def_as_alu(s.def);
   if (alu->fp_math_ctrl != nir_fp_fast_math)
      return n;

   if (alu->op == nir_op_fadd) {
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      nir_scalar d = {NULL, 0}, u = {NULL, 0};
      if (scalar_is_main_f32(s0, cache) && scalar_is_preamble_f32(s1, cache)) {
         d = s0;
         u = s1;
      } else if (scalar_is_main_f32(s1, cache) &&
                 scalar_is_preamble_f32(s0, cache)) {
         d = s1;
         u = s0;
      }
      if (d.def) {
         out[n++] = (struct affine_form){
            .base = d,
            .add = u,
            .ops = 1,
            .single_use_def = &alu->def,
         };
         /* Depth 2: fadd(fmul(x, u_a), u_b) */
         if (nir_scalar_is_alu(d)) {
            nir_alu_instr *inner = nir_def_as_alu(d.def);
            if (inner->fp_math_ctrl == nir_fp_fast_math &&
                inner->op == nir_op_fmul) {
               nir_scalar m0 =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(d, 0));
               nir_scalar m1 =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(d, 1));
               if (scalar_is_main_f32(m0, cache) &&
                   scalar_is_preamble_f32(m1, cache)) {
                  out[n++] = (struct affine_form){
                     .base = m0,
                     .mul = m1,
                     .add = u,
                     .ops = 2,
                     .single_use_def = &alu->def,
                  };
               } else if (scalar_is_main_f32(m1, cache) &&
                          scalar_is_preamble_f32(m0, cache)) {
                  out[n++] = (struct affine_form){
                     .base = m1,
                     .mul = m0,
                     .add = u,
                     .ops = 2,
                     .single_use_def = &alu->def,
                  };
               }
            }
         }
      }
   } else if (alu->op == nir_op_fmul) {
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      nir_scalar d = {NULL, 0}, u = {NULL, 0};
      if (scalar_is_main_f32(s0, cache) && scalar_is_preamble_f32(s1, cache)) {
         d = s0;
         u = s1;
      } else if (scalar_is_main_f32(s1, cache) &&
                 scalar_is_preamble_f32(s0, cache)) {
         d = s1;
         u = s0;
      }
      if (d.def) {
         out[n++] = (struct affine_form){
            .base = d,
            .mul = u,
            .ops = 1,
            .single_use_def = &alu->def,
         };
         /* Depth 2: fmul(fadd(x, u_b), u_a) */
         if (nir_scalar_is_alu(d)) {
            nir_alu_instr *inner = nir_def_as_alu(d.def);
            if (inner->fp_math_ctrl == nir_fp_fast_math &&
                inner->op == nir_op_fadd) {
               nir_scalar a0 =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(d, 0));
               nir_scalar a1 =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(d, 1));
               if (scalar_is_main_f32(a0, cache) &&
                   scalar_is_preamble_f32(a1, cache)) {
                  out[n++] = (struct affine_form){
                     .base = a0,
                     .mul = u,
                     .add = a1,
                     .pre_add = d.def,
                     .ops = 2,
                     .single_use_def = &alu->def,
                  };
               } else if (scalar_is_main_f32(a1, cache) &&
                          scalar_is_preamble_f32(a0, cache)) {
                  out[n++] = (struct affine_form){
                     .base = a1,
                     .mul = u,
                     .add = a0,
                     .pre_add = d.def,
                     .ops = 2,
                     .single_use_def = &alu->def,
                  };
               }
            }
         }
      }
   } else if (alu->op == nir_op_ffma) {
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      nir_scalar s2 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 2));
      if (scalar_is_preamble_f32(s2, cache)) {
         if (scalar_is_main_f32(s0, cache) &&
             scalar_is_preamble_f32(s1, cache)) {
            out[n++] = (struct affine_form){
               .base = s0,
               .mul = s1,
               .add = s2,
               .ops = 1,
               .single_use_def = &alu->def,
            };
         } else if (scalar_is_main_f32(s1, cache) &&
                    scalar_is_preamble_f32(s0, cache)) {
            out[n++] = (struct affine_form){
               .base = s1,
               .mul = s0,
               .add = s2,
               .ops = 1,
               .single_use_def = &alu->def,
            };
         }
      }
   }

   return n;
}

static nir_def *
emit_uniform_scalar(nir_builder *b, nir_scalar s, float fallback)
{
   if (!s.def) {
      nir_def *c = nir_imm_float(b, fallback);
      c->divergent = false;
      return c;
   }
   nir_def *d = nir_mov_scalar(b, s);
   d->divergent = false;
   return d;
}

static bool
is_const_float(nir_def *def, float val)
{
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(def, 0));
   return nir_scalar_is_const(s) &&
          fui(nir_scalar_as_float(s)) == fui(val);
}

/* Count only directly consumed operations. A move skipped by the matcher
 * may itself have other uses, keeping the original arithmetic live.
 */
static unsigned
dead_arm_ops(const struct affine_form *arm, nir_def *src)
{
   if (arm->single_use_def != src || !def_has_single_alu_use(src))
      return 0;

   if (!arm->pre_add || !def_has_single_alu_use(arm->pre_add))
      return 1;

   nir_alu_instr *mul = nir_def_as_alu(src);
   return 1 + (mul->src[0].src.ssa == arm->pre_add ||
               mul->src[1].src.ssa == arm->pre_add);
}

/* Whether every use of `def`, through moves, vecs and the data sources of
 * selects, is a source of fadd, fmul or ffma with no float controls set. Such a
 * user's own controls already let it treat a zero input as either sign and
 * leave its result undefined for an Inf or NaN input. These ops may flush
 * denormal operands unless the shader preserves fp32 denormals, and under
 * preservation x + -0.0, x * 1.0 and fma(x, 1.0, -0.0) return a denormal x
 * unchanged. So a user cannot tell x from the identity op applied to x, and the
 * replacement can keep relaxed controls itself.
 *
 * Anything else may observe the raw bits and fails: stores, other intrinsics,
 * texture sources, phis, if conditions, integer ops, conversions, comparisons,
 * and float ops that pass bits through rather than round (fneg, fabs, fmin...).
 */
static bool
identity_arm_uses_are_relaxed_fp(nir_def *def, unsigned depth)
{
   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src))
         return false;

      nir_instr *user = nir_src_use_instr(src);
      if (user->type != nir_instr_type_alu)
         return false;

      nir_alu_instr *alu = nir_instr_as_alu(user);
      unsigned index = (nir_alu_src *)container_of(src, nir_alu_src, src) -
                       alu->src;

      switch (alu->op) {
      case nir_op_fadd:
      case nir_op_fmul:
      case nir_op_ffma:
         if (alu->fp_math_ctrl != nir_fp_fast_math)
            return false;
         break;
      case nir_op_bcsel:
         if (index == 0)
            return false;
         FALLTHROUGH;
      default:
         if (alu->op != nir_op_bcsel && !nir_op_is_vec_or_mov(alu->op))
            return false;
         if (depth == 0 || !identity_arm_uses_are_relaxed_fp(&alu->def,
                                                              depth - 1))
            return false;
         break;
      }
   }

   return true;
}

/* Whether x is u2f32 or i2f32. Every value they produce is finite, not NaN and
 * not denormal: zero or at least 1.0 in magnitude, for any source size. The
 * identity op on such an x, x + -0.0, x * 1.0 or fma(x, 1.0, -0.0), returns
 * x bit for bit, including either sign of zero. The replacement must then not
 * relax its own result, so it is built with signed zeros preserved and exact.
 */
static bool
identity_arm_is_exact_int_to_float(nir_scalar x)
{
   if (!nir_scalar_is_alu(x))
      return false;

   nir_op op = nir_scalar_alu_op(x);
   return op == nir_op_u2f32 || op == nir_op_i2f32;
}

static bool
try_fold_uniform_affine_bcsel(nir_builder *b, nir_alu_instr *sel,
                              struct hash_table *cache)
{
   if (sel->op != nir_op_bcsel || sel->def.bit_size != 32 ||
       sel->def.num_components != 1)
      return false;

   nir_scalar cond = nir_scalar_chase_movs(nir_get_scalar(
      sel->src[0].src.ssa, sel->src[0].swizzle[0]));
   if (!cond.def || !is_preamble_movable(cond.def, cache, 16))
      return false;

   nir_scalar t_sc =
      nir_get_scalar(sel->src[1].src.ssa, sel->src[1].swizzle[0]);
   nir_scalar f_sc =
      nir_get_scalar(sel->src[2].src.ssa, sel->src[2].swizzle[0]);

   struct affine_form tf[3], ff[3];
   unsigned nt = collect_affine_forms(t_sc, tf, cache);
   unsigned nf = collect_affine_forms(f_sc, ff, cache);
   if (!nt || !nf)
      return false;

   int best_ti = -1, best_fi = -1;
   unsigned best_ops = 0;
   for (unsigned ti = 0; ti < nt; ++ti) {
      for (unsigned fi = 0; fi < nf; ++fi) {
         if (!nir_scalar_equal(tf[ti].base, ff[fi].base))
            continue;
         unsigned ops = tf[ti].ops + ff[fi].ops;
         if (ops > best_ops) {
            best_ops = ops;
            best_ti = (int)ti;
            best_fi = (int)fi;
         }
      }
   }
   if (best_ti < 0 || best_ops == 0)
      return false;

   const struct affine_form *ft = &tf[best_ti];
   const struct affine_form *ff_sel = &ff[best_fi];

   /* An identity, a lone add or a lone multiply fits either order. A
    * multiply with a following bias cannot share an add-first sequence.
    */
   bool add_first = ft->pre_add || ff_sel->pre_add;
   if (add_first && ((!ft->pre_add && ft->mul.def && ft->add.def) ||
                     (!ff_sel->pre_add && ff_sel->mul.def && ff_sel->add.def)))
      return false;

   /* Removing the select must strictly reduce the divergent ALU count. */
   unsigned dead = dead_arm_ops(ft, t_sc.def) + dead_arm_ops(ff_sel, f_sc.def);
   if (dead < (add_first ? 2 : 1))
      return false;

   /* An identity arm needs one of the two proofs. Decide before emitting
    * anything so a rejected select is left untouched. */
   uint32_t res_fp_math_ctrl = nir_fp_fast_math;
   if (ft->ops == 0 || ff_sel->ops == 0) {
      if (identity_arm_uses_are_relaxed_fp(&sel->def, 8)) {
         /* Keep relaxed controls: later folds rely on them. */
      } else if (identity_arm_is_exact_int_to_float(ft->base)) {
         /* Selecting one channel of a uniform vector for a lone exact
          * add increased native instruction counts on M5. Keep scalar
          * biases and scaled arms eligible.
          */
         const struct affine_form *arm = ft->ops ? ft : ff_sel;
         if (!arm->mul.def && arm->add.def &&
             arm->add.def->num_components > 1)
            return false;

         res_fp_math_ctrl = nir_fp_preserve_signed_zero | nir_fp_exact;
      } else {
         return false;
      }
   }

   b->cursor = nir_before_instr(&sel->instr);

   nir_def *cond_def = nir_mov_scalar(b, cond);
   _mesa_hash_table_insert(cache, cond_def, (void *)(uintptr_t)1);

   nir_def *a_t = emit_uniform_scalar(b, ft->mul, 1.0f);
   nir_def *a_f = emit_uniform_scalar(b, ff_sel->mul, 1.0f);
   nir_def *b_t = emit_uniform_scalar(b, ft->add, -0.0f);
   nir_def *b_f = emit_uniform_scalar(b, ff_sel->add, -0.0f);
   _mesa_hash_table_insert(cache, a_t, (void *)(uintptr_t)1);
   _mesa_hash_table_insert(cache, a_f, (void *)(uintptr_t)1);
   _mesa_hash_table_insert(cache, b_t, (void *)(uintptr_t)1);
   _mesa_hash_table_insert(cache, b_f, (void *)(uintptr_t)1);

   nir_def *k_mul;
   if (scalar_float_equal(nir_get_scalar(a_t, 0), nir_get_scalar(a_f, 0))) {
      k_mul = a_t;
   } else {
      k_mul = nir_bcsel(b, cond_def, a_t, a_f);
      _mesa_hash_table_insert(cache, k_mul, (void *)(uintptr_t)1);
   }

   nir_def *k_add;
   if (scalar_float_equal(nir_get_scalar(b_t, 0), nir_get_scalar(b_f, 0))) {
      k_add = b_t;
   } else {
      k_add = nir_bcsel(b, cond_def, b_t, b_f);
      _mesa_hash_table_insert(cache, k_add, (void *)(uintptr_t)1);
   }

   nir_def *x = nir_mov_scalar(b, ft->base);
   _mesa_hash_table_insert(cache, x, (void *)(uintptr_t)0);

   /* Dropping a +0.0 addend changes -0.0 results, which only two relaxed
    * arithmetic arms permit; an identity arm contributes -0.0. */
   uint32_t saved_fp_math_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl = res_fp_math_ctrl;
   nir_def *res;
   if (is_const_float(k_mul, 1.0f)) {
      res = nir_fadd(b, x, k_add);
   } else if (is_const_float(k_add, -0.0f) || is_const_float(k_add, 0.0f)) {
      res = nir_fmul(b, x, k_mul);
   } else if (add_first) {
      res = nir_fmul(b, nir_fadd(b, x, k_add), k_mul);
   } else {
      res = nir_ffma(b, x, k_mul, k_add);
   }
   b->fp_math_ctrl = saved_fp_math_ctrl;
   _mesa_hash_table_insert(cache, res, (void *)(uintptr_t)0);

   nir_def_replace(&sel->def, res);
   return true;
}

struct bias_sub_entry {
   nir_scalar bias;
   nir_scalar z;
   nir_def *diff; /* fadd(bias, fneg(z)) */
};

static bool
match_fneg_scalar(nir_scalar s, nir_scalar *inner_out)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s))
      return false;
   nir_alu_instr *alu = nir_def_as_alu(s.def);
   if (alu->op != nir_op_fneg || alu->fp_math_ctrl != nir_fp_fast_math)
      return false;
   *inner_out = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   return true;
}

static bool
try_factor_shared_bias_sub(nir_builder *b, nir_alu_instr *add,
                           struct bias_sub_entry *entries, unsigned *n_entries,
                           unsigned max_entries)
{
   if (add->op != nir_op_fadd || add->fp_math_ctrl != nir_fp_fast_math ||
       add->def.bit_size != 32 || add->def.num_components != 1)
      return false;

   nir_scalar s0 = nir_scalar_chase_movs(
      nir_get_scalar(add->src[0].src.ssa, add->src[0].swizzle[0]));
   nir_scalar s1 = nir_scalar_chase_movs(
      nir_get_scalar(add->src[1].src.ssa, add->src[1].swizzle[0]));

   nir_scalar bias = {NULL, 0}, neg_src = {NULL, 0}, neg_inner = {NULL, 0};
   if (match_fneg_scalar(s1, &neg_inner)) {
      bias = s0;
      neg_src = s1;
   } else if (match_fneg_scalar(s0, &neg_inner)) {
      bias = s1;
      neg_src = s0;
   } else {
      return false;
   }

   /* Check if neg_inner is single-use fadd(z, dz) or ffma(dz, k, z) where
    * (bias - z) is already computed earlier in this block. */
   if (nir_scalar_is_alu(neg_inner) && def_has_single_alu_use(neg_src.def) &&
       def_has_single_alu_use(neg_inner.def)) {
      nir_alu_instr *step = nir_def_as_alu(neg_inner.def);
      if (step->fp_math_ctrl == nir_fp_fast_math &&
          (step->op == nir_op_fadd || step->op == nir_op_ffma)) {
         for (unsigned i = 0; i < *n_entries; ++i) {
            if (!nir_scalar_equal(entries[i].bias, bias))
               continue;
            if (step->op == nir_op_fadd) {
               nir_scalar a0 = nir_scalar_chase_movs(
                  nir_scalar_chase_alu_src(neg_inner, 0));
               nir_scalar a1 = nir_scalar_chase_movs(
                  nir_scalar_chase_alu_src(neg_inner, 1));
               nir_scalar dz = {NULL, 0};
               if (nir_scalar_equal(a0, entries[i].z))
                  dz = a1;
               else if (nir_scalar_equal(a1, entries[i].z))
                  dz = a0;
               if (dz.def) {
                  b->cursor = nir_before_instr(&add->instr);
                  nir_def *ndz = nir_fneg(b, nir_mov_scalar(b, dz));
                  nir_def *res = nir_fadd(b, entries[i].diff, ndz);
                  res->divergent = add->def.divergent;
                  nir_def_replace(&add->def, res);
                  return true;
               }
            } else {
               nir_scalar a0 = nir_scalar_chase_movs(
                  nir_scalar_chase_alu_src(neg_inner, 0));
               nir_scalar a1 = nir_scalar_chase_movs(
                  nir_scalar_chase_alu_src(neg_inner, 1));
               nir_scalar a2 = nir_scalar_chase_movs(
                  nir_scalar_chase_alu_src(neg_inner, 2));
               if (nir_scalar_equal(a2, entries[i].z)) {
                  b->cursor = nir_before_instr(&add->instr);
                  nir_def *ndz = nir_fneg(b, nir_mov_scalar(b, a0));
                  nir_def *res =
                     nir_ffma(b, ndz, nir_mov_scalar(b, a1), entries[i].diff);
                  res->divergent = add->def.divergent;
                  nir_def_replace(&add->def, res);
                  return true;
               }
            }
         }
      }
   }

   if (*n_entries < max_entries) {
      entries[(*n_entries)++] = (struct bias_sub_entry){
         .bias = bias,
         .z = neg_inner,
         .diff = &add->def,
      };
   }
   return false;
}

bool
agx_nir_opt_uniform_affine_bcsel(nir_shader *shader)
{
   struct hash_table *cache = _mesa_pointer_hash_table_create(NULL);
   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      nir_foreach_block(block, impl) {
         struct bias_sub_entry subs[16];
         unsigned n_subs = 0;

         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);

            if (try_fold_uniform_affine_bcsel(&b, alu, cache)) {
               impl_progress = true;
               continue;
            }
            if (try_factor_shared_bias_sub(&b, alu, subs, &n_subs,
                                           ARRAY_SIZE(subs))) {
               impl_progress = true;
               continue;
            }
         }
      }

      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   _mesa_hash_table_destroy(cache, NULL);
   return progress;
}
