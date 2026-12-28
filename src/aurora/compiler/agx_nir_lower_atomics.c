/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_math.h"
#include "agx_nir.h"

static bool
is_swap_atomic(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_global_atomic_swap ||
          intr->intrinsic == nir_intrinsic_shared_atomic_swap;
}

static bool
needs_cas_loop(const nir_intrinsic_instr *intr, bool native_fadd)
{
   const bool swap = is_swap_atomic(intr);
   if (!swap &&
       intr->intrinsic != nir_intrinsic_global_atomic &&
       intr->intrinsic != nir_intrinsic_shared_atomic)
      return false;

   if (intr->def.bit_size == 16)
      return true;

   if (intr->def.bit_size != 32)
      return false;

   if (swap)
      return nir_intrinsic_atomic_op(intr) == nir_atomic_op_fcmpxchg;

   switch (nir_intrinsic_atomic_op(intr)) {
   case nir_atomic_op_fadd:
      return !native_fadd || intr->intrinsic == nir_intrinsic_shared_atomic;
   case nir_atomic_op_fmin:
   case nir_atomic_op_fmax:
      return true;
   default:
      return false;
   }
}

static nir_def *
load_current(nir_builder *b, bool is_shared, nir_def *addr, unsigned base,
             unsigned bit_size, enum gl_access_qualifier access)
{
   if (is_shared) {
      /* On AGX3 after agx_nir_lower_shared_element_index(), ordinary
       * load_shared offsets count scalar elements while shared atomics stay
       * byte-addressed; scale the initial load offset to match. */
      nir_def *load_addr =
         b->shader->info.shared_element_index_agx
            ? nir_ushr_imm(b, addr, util_logbase2(bit_size / 8))
            : addr;
      return nir_load_shared(b, 1, bit_size, load_addr,
                             .base = base,
                             .align_mul = bit_size / 8,
                             .access = access | ACCESS_ATOMIC);
   }

   return nir_load_global(b, 1, bit_size, addr,
                          .align_mul = bit_size / 8,
                          .access = access | ACCESS_ATOMIC | ACCESS_COHERENT);
}

static nir_def *
compare_swap(nir_builder *b, bool is_shared, nir_def *addr, unsigned base,
             unsigned bit_size, enum gl_access_qualifier access,
             nir_def *compare, nir_def *replacement)
{
   if (is_shared) {
      return nir_shared_atomic_swap(b, bit_size, addr, compare, replacement,
                                    .base = base,
                                    .atomic_op = nir_atomic_op_cmpxchg,
                                    .access = access);
   }

   return nir_global_atomic_swap(b, bit_size, addr, compare, replacement,
                                 .atomic_op = nir_atomic_op_cmpxchg,
                                 .access = access);
}

static nir_def *
feq32_denorm_preserve(nir_builder *b, nir_def *x, nir_def *y)
{
   /* Exact bitwise IEEE-754 FP32 equality without FP ALU so denormals are
    * never flushed when agx_nir_lower_denorm_preserve() has already run. */
   nir_def *abs_x = nir_iand_imm(b, x, 0x7fffffffu);
   nir_def *abs_y = nir_iand_imm(b, y, 0x7fffffffu);
   nir_def *not_nan =
      nir_iand(b, nir_ule_imm(b, abs_x, 0x7f800000u),
               nir_ule_imm(b, abs_y, 0x7f800000u));
   nir_def *both_zero = nir_ieq_imm(b, nir_ior(b, abs_x, abs_y), 0u);
   nir_def *equal = nir_ior(b, nir_ieq(b, x, y), both_zero);
   return nir_iand(b, not_nan, equal);
}

static nir_def *
fminmax32_denorm_preserve(nir_builder *b, bool is_max, nir_def *x, nir_def *y)
{
   /* Exact bitwise IEEE-754 FP32 minNum/maxNum without FP ALU so denormals are
    * never flushed when agx_nir_lower_denorm_preserve() has already run. */
   nir_def *nan_x =
      nir_ult(b, nir_imm_int(b, 0x7f800000u), nir_iand_imm(b, x, 0x7fffffffu));
   nir_def *nan_y =
      nir_ult(b, nir_imm_int(b, 0x7f800000u), nir_iand_imm(b, y, 0x7fffffffu));
   nir_def *kx = nir_bcsel(b, nir_ilt_imm(b, x, 0), nir_inot(b, x),
                           nir_ixor(b, x, nir_imm_int(b, 0x80000000u)));
   nir_def *ky = nir_bcsel(b, nir_ilt_imm(b, y, 0), nir_inot(b, y),
                           nir_ixor(b, y, nir_imm_int(b, 0x80000000u)));
   nir_def *take_x = is_max ? nir_uge(b, kx, ky) : nir_uge(b, ky, kx);
   nir_def *ordered = nir_bcsel(b, take_x, x, y);
   return nir_bcsel(b, nan_x, y, nir_bcsel(b, nan_y, x, ordered));
}

static nir_def *
fp32_exponent(nir_builder *b, nir_def *x)
{
   return nir_iand_imm(b, nir_ushr_imm(b, x, 23), 0xff);
}

static nir_def *
fp32_is_denorm(nir_builder *b, nir_def *x)
{
   return nir_iand(b, nir_ieq_imm(b, fp32_exponent(b, x), 0),
                   nir_ine_imm(b, nir_iand_imm(b, x, 0x7fffff), 0));
}

static nir_def *
fp32_is_zero(nir_builder *b, nir_def *x)
{
   return nir_ieq_imm(b, nir_iand_imm(b, x, 0x7fffffff), 0);
}

static nir_def *
fp32_is_finite(nir_builder *b, nir_def *x)
{
   return nir_ine_imm(b, fp32_exponent(b, x), 0xff);
}

static void
fp32_unpack(nir_builder *b, nir_def *x, nir_def **sig, nir_def **e)
{
   nir_def *biased = fp32_exponent(b, x);
   nir_def *m = nir_iand_imm(b, x, 0x7fffff);
   nir_def *denorm = nir_ieq_imm(b, biased, 0);
   *sig = nir_bcsel(b, denorm, m, nir_ior_imm(b, m, 0x800000));
   *e = nir_bcsel(b, denorm, nir_imm_int(b, 1), biased);
}

static nir_def *
fp32_msb64(nir_builder *b, nir_def *p)
{
   nir_def *lo = nir_unpack_64_2x32_split_x(b, p);
   nir_def *hi = nir_unpack_64_2x32_split_y(b, p);
   return nir_bcsel(b, nir_ine_imm(b, hi, 0),
                    nir_iadd_imm(b, nir_ufind_msb(b, hi), 32),
                    nir_ufind_msb(b, lo));
}

static nir_def *
fp32_round_pack(nir_builder *b, nir_def *sign, nir_def *p, nir_def *e, bool rtz)
{
   nir_def *lo = nir_unpack_64_2x32_split_x(b, p);
   nir_def *n = fp32_msb64(b, p);

   nir_def *biased = nir_iadd_imm(b, nir_iadd(b, n, e), 127);
   nir_def *normal = nir_ige_imm(b, biased, 1);
   nir_def *shift = nir_bcsel(b, normal, nir_iadd_imm(b, n, -23),
                              nir_ineg(b, nir_iadd_imm(b, e, 149)));
   nir_def *base = nir_bcsel(
      b, normal, nir_ishl_imm(b, nir_iadd_imm(b, biased, -1), 23),
      nir_imm_int(b, 0));

   nir_def *q_left =
      nir_ishl(b, lo, nir_umin_imm(b, nir_ineg(b, shift), 31));

   nir_def *s = nir_umin_imm(b, shift, 63);
   nir_def *q = nir_ushr(b, p, s);
   nir_def *q_right = nir_u2u32(b, q);
   if (!rtz) {
      nir_def *rem = nir_isub(b, p, nir_ishl(b, q, s));
      nir_def *half = nir_ishl(b, nir_imm_int64(b, 1),
                               nir_iadd_imm(b, nir_umax_imm(b, s, 1), -1));
      nir_def *odd = nir_ine_imm(b, nir_iand_imm(b, q_right, 1), 0);
      nir_def *up = nir_ior(b, nir_ult(b, half, rem),
                            nir_iand(b, nir_ieq(b, rem, half), odd));
      up = nir_iand(b, up, nir_ine_imm(b, s, 0));
      q_right = nir_iadd(b, q_right, nir_b2i32(b, up));
   }
   q_right = nir_bcsel(b, nir_ilt(b, nir_imm_int(b, 63), shift),
                       nir_imm_int(b, 0), q_right);

   nir_def *bits = nir_iadd(
      b, base, nir_bcsel(b, nir_ilt_imm(b, shift, 0), q_left, q_right));
   bits = nir_bcsel(b, nir_ilt(b, nir_imm_int(b, 254), biased),
                    nir_imm_int(b, rtz ? 0x7f7fffff : 0x7f800000), bits);
   return nir_ior(b, bits, sign);
}

static nir_def *
fadd32_denorm_preserve(nir_builder *b, nir_def *x, nir_def *y)
{
   /* Exact FP32 addition preserving denormal operands and results when
    * agx_nir_lower_denorm_preserve() has already run. */
   const bool rtz = nir_is_rounding_mode_rtz(
      b->shader->info.float_controls_execution_mode, 32);
   nir_def *native = nir_fadd(b, x, y);

   nir_def *slow = nir_ior(
      b, nir_ior(b, fp32_is_denorm(b, x), fp32_is_denorm(b, y)),
      nir_iand(b, nir_ieq_imm(b, fp32_exponent(b, native), 0),
               nir_inot(b, nir_iand(b, fp32_is_zero(b, x), fp32_is_zero(b, y)))));
   slow = nir_iand(b, slow,
                   nir_iand(b, fp32_is_finite(b, x), fp32_is_finite(b, y)));

   nir_if *nif = nir_push_if(b, slow);
   nir_def *sx, *ex, *sy, *ey;
   fp32_unpack(b, x, &sx, &ex);
   fp32_unpack(b, y, &sy, &ey);
   nir_def *emin = nir_imin(b, ex, ey);
   nir_def *d = nir_isub(b, nir_imax(b, ex, ey), emin);

   nir_def *dx = nir_umin_imm(b, nir_isub(b, ex, emin), 38);
   nir_def *dy = nir_umin_imm(b, nir_isub(b, ey, emin), 38);
   nir_def *ax = nir_ishl(b, nir_u2u64(b, sx), dx);
   nir_def *ay = nir_ishl(b, nir_u2u64(b, sy), dy);

   nir_def *nx = nir_ilt_imm(b, x, 0);
   nir_def *ny = nir_ilt_imm(b, y, 0);
   nir_def *same = nir_ieq(b, nx, ny);
   nir_def *x_ge = nir_uge(b, ax, ay);
   nir_def *mag = nir_bcsel(b, same, nir_iadd(b, ax, ay),
                            nir_bcsel(b, x_ge, nir_isub(b, ax, ay),
                                      nir_isub(b, ay, ax)));
   nir_def *sign = nir_iand_imm(b, nir_bcsel(b, nir_ior(b, same, x_ge), x, y),
                                0x80000000u);

   nir_def *zero = nir_ieq_imm(b, mag, 0);
   nir_def *sum = fp32_round_pack(
      b, sign, nir_bcsel(b, zero, nir_imm_int64(b, 1), mag),
      nir_iadd_imm(b, emin, -150), rtz);
   sum = nir_bcsel(b, zero, nir_imm_int(b, 0), sum);

   nir_def *far = native;
   if (rtz) {
      nir_def *x_big = nir_ilt(b, ey, ex);
      nir_def *big = nir_bcsel(b, x_big, x, y);
      nir_def *small = nir_bcsel(b, x_big, y, x);
      nir_def *step =
         nir_iand(b, nir_inot(b, same), nir_inot(b, fp32_is_zero(b, small)));
      far = nir_bcsel(b, step, nir_iadd_imm(b, big, -1), big);
   }
   nir_def *exact = nir_bcsel(b, nir_ilt(b, nir_imm_int(b, 38), d), far, sum);
   nir_pop_if(b, nif);
   return nir_if_phi(b, exact, native);
}

static bool
lower_16bit_atomic(nir_builder *b, nir_intrinsic_instr *intr)
{
   const bool is_shared = intr->intrinsic == nir_intrinsic_shared_atomic ||
                          intr->intrinsic == nir_intrinsic_shared_atomic_swap;
   const bool is_swap = is_swap_atomic(intr);
   const nir_atomic_op op = nir_intrinsic_atomic_op(intr);
   const enum gl_access_qualifier access = nir_intrinsic_access(intr);
   nir_def *compare = is_swap ? intr->src[1].ssa : NULL;
   nir_def *operand = intr->src[is_swap ? 2 : 1].ssa;

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *full_addr =
      is_shared ? nir_iadd_imm(b, intr->src[0].ssa, nir_intrinsic_base(intr))
                : intr->src[0].ssa;
   nir_def *aligned = nir_iand_imm(b, full_addr, ~(uint64_t)3);
   nir_def *shift =
      nir_u2u32(b, nir_ishl_imm(b, nir_iand_imm(b, full_addr, 2), 3));
   if (is_shared) {
      b->shader->info.shared_size =
         ALIGN_POT(b->shader->info.shared_size, 4);
   }

   nir_def *mask = nir_ishl(b, nir_imm_int(b, 0xffff), shift);
   nir_def *inv_mask = nir_inot(b, mask);

   /* 16-bit bitwise atomics (and/or/xor) lower directly to a single native
    * 32-bit atomic by supplying the identity value (0 for or/xor, 0xffff for
    * and) in the sibling halfword: no initial load, no CAS loop, and no false
    * contention with the adjacent 16-bit element. */
   if (!is_swap && (op == nir_atomic_op_iand || op == nir_atomic_op_ior ||
                    op == nir_atomic_op_ixor)) {
      nir_def *op32 = nir_ishl(b, nir_u2u32(b, operand), shift);
      if (op == nir_atomic_op_iand)
         op32 = nir_ior(b, op32, inv_mask);

      nir_def *old_word =
         is_shared
            ? nir_shared_atomic(b, 32, aligned, op32, .base = 0,
                                .atomic_op = op, .access = access)
            : nir_global_atomic(b, 32, aligned, op32, .atomic_op = op,
                                .access = access);
      nir_def *old16 = nir_u2u16(b, nir_ushr(b, old_word, shift));
      nir_def_replace(&intr->def, old16);
      return true;
   }

   nir_def *initial = load_current(b, is_shared, aligned, 0, 32, access);

   nir_phi_instr *phi = nir_phi_instr_create(b->shader);
   nir_def_init(&phi->instr, &phi->def, 1, 32);

   nir_loop *loop = nir_push_loop(b);
   nir_phi_instr_add_src(phi, nir_def_block(initial), initial);
   nir_def *old_word = &phi->def;
   nir_def *old16 = nir_u2u16(b, nir_ushr(b, old_word, shift));
   nir_def *new16;
   const unsigned save_fp_math_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;
   if (is_swap) {
      nir_def *match = op == nir_atomic_op_fcmpxchg
                          ? nir_feq(b, old16, compare)
                          : nir_ieq(b, old16, compare);
      nir_break_if(b, nir_inot(b, match));
      new16 = operand;
   } else if (op == nir_atomic_op_xchg) {
      new16 = operand;
   } else {
      new16 = nir_build_alu2(b, nir_atomic_op_to_alu(op), old16, operand);
   }
   b->fp_math_ctrl = save_fp_math_ctrl;

   /* Avoid issuing a write-intent cmpxchg when a min/max atomic leaves the
    * target halfword bit-identical (preserves signed zero, NaN, and FTZ). */
   if (!is_swap && (op == nir_atomic_op_imin || op == nir_atomic_op_imax ||
                    op == nir_atomic_op_umin || op == nir_atomic_op_umax ||
                    op == nir_atomic_op_fmin || op == nir_atomic_op_fmax)) {
      nir_break_if(b, nir_ieq(b, new16, old16));
   }

   nir_def *new_word =
      nir_ior(b, nir_iand(b, old_word, inv_mask),
              nir_ishl(b, nir_u2u32(b, new16), shift));
   nir_def *seen_word =
      compare_swap(b, is_shared, aligned, 0, 32, access, old_word, new_word);
   nir_break_if(b, nir_ieq(b, seen_word, old_word));
   nir_phi_instr_add_src(phi, nir_loop_last_block(loop), seen_word);
   nir_pop_loop(b, loop);

   b->cursor = nir_before_block(nir_loop_first_block(loop));
   nir_builder_instr_insert(b, &phi->instr);

   nir_def_replace(&intr->def, old16);
   return true;
}

struct lower_atomics_opts {
   bool native_fadd;
   bool hw_ftz_fp32;
};

static bool
lower(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct lower_atomics_opts *opts = data;
   if (!needs_cas_loop(intr, opts->native_fadd))
      return false;

   if (intr->def.bit_size == 16)
      return lower_16bit_atomic(b, intr);

   const bool is_shared = intr->intrinsic == nir_intrinsic_shared_atomic ||
                          intr->intrinsic == nir_intrinsic_shared_atomic_swap;
   const bool is_swap = is_swap_atomic(intr);
   const unsigned base = is_shared ? nir_intrinsic_base(intr) : 0;
   const unsigned bit_size = intr->def.bit_size;
   const enum gl_access_qualifier access = nir_intrinsic_access(intr);

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *addr = intr->src[0].ssa;
   if (is_shared && base != 0)
      addr = nir_iadd_imm(b, addr, base);

   nir_def *initial = load_current(b, is_shared, addr, 0, bit_size, access);

   nir_phi_instr *phi = nir_phi_instr_create(b->shader);
   nir_def_init(&phi->instr, &phi->def, 1, bit_size);

   nir_loop *loop = nir_push_loop(b);
   nir_phi_instr_add_src(phi, nir_def_block(initial), initial);
   nir_def *old = &phi->def;
   nir_def *updated;
   const unsigned save_fp_math_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;
   const bool preserve_fp32 =
      opts->hw_ftz_fp32 &&
      (b->shader->info.float_controls_execution_mode &
       FLOAT_CONTROLS_DENORM_PRESERVE_FP32) != 0;
   const nir_atomic_op op = nir_intrinsic_atomic_op(intr);
   if (is_swap) {
      nir_def *match = preserve_fp32
                          ? feq32_denorm_preserve(b, old, intr->src[1].ssa)
                          : nir_feq(b, old, intr->src[1].ssa);
      nir_break_if(b, nir_inot(b, match));
      updated = intr->src[2].ssa;
   } else {
      if (preserve_fp32 && op == nir_atomic_op_fadd) {
         updated = fadd32_denorm_preserve(b, old, intr->src[1].ssa);
      } else if (preserve_fp32 &&
                 (op == nir_atomic_op_fmin || op == nir_atomic_op_fmax)) {
         updated = fminmax32_denorm_preserve(b, op == nir_atomic_op_fmax, old,
                                             intr->src[1].ssa);
      } else {
         updated =
            nir_build_alu2(b, nir_atomic_op_to_alu(op), old, intr->src[1].ssa);
      }
   }
   b->fp_math_ctrl = save_fp_math_ctrl;

   /* Avoid issuing a write-intent cmpxchg when fmin/fmax leaves the stored
    * bits unchanged (exact bitwise compare preserves -0.0/+0.0, NaN, FTZ, and
    * DenormPreserve). */
   if (!is_swap && (op == nir_atomic_op_fmin || op == nir_atomic_op_fmax))
      nir_break_if(b, nir_ieq(b, updated, old));

   nir_def *seen =
      compare_swap(b, is_shared, addr, 0, bit_size, access, old, updated);
   nir_break_if(b, nir_ieq(b, seen, old));
   nir_phi_instr_add_src(phi, nir_loop_last_block(loop), seen);
   nir_pop_loop(b, loop);

   b->cursor = nir_before_block(nir_loop_first_block(loop));
   nir_builder_instr_insert(b, &phi->instr);

   nir_def_replace(&intr->def, old);
   return true;
}

bool
agx_nir_lower_atomics_ex(nir_shader *s, bool native_fadd, bool hw_ftz_fp32)
{
   struct lower_atomics_opts opts = {
      .native_fadd = native_fadd,
      .hw_ftz_fp32 = hw_ftz_fp32,
   };
   return nir_shader_intrinsics_pass(s, lower, nir_metadata_none, &opts);
}

bool
agx_nir_lower_atomics(nir_shader *s, bool native_fadd)
{
   return agx_nir_lower_atomics_ex(s, native_fadd, true);
}
