/* Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "util/format/u_format.h"
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

static uint64_t
ref_split_carry(uint32_t a, uint32_t b, uint32_t lo, int64_t extra_bytes)
{
   uint32_t carry = lo < a ? 1u : 0u;
   uint32_t hi = b + carry;
   uint64_t ptr = (uint64_t)lo | ((uint64_t)hi << 32);
   return ptr + (uint64_t)extra_bytes;
}

static uint64_t
eval_agx_load_addr(nir_shader *s, nir_intrinsic_instr *load)
{
   EXPECT_TRUE(nir_src_is_const(load->src[0]) &&
               nir_src_is_const(load->src[1]));
   const unsigned mem_base = nir_intrinsic_base(load);
   const unsigned format_shift =
      util_logbase2(util_format_get_blocksize(nir_intrinsic_format(load)));
   const uint32_t index = nir_src_as_uint(load->src[1]);
   const uint64_t ext = nir_intrinsic_sign_extend(load)
                           ? (uint64_t)(int64_t)(int32_t)index
                           : (uint64_t)index;
   const unsigned scale = (mem_base & AGX_NIR_MEMORY_INDEX_BYTES)
                             ? 0u
                             : format_shift + (mem_base & 3u);
   const int64_t byte_off =
      (int16_t)(mem_base >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
   return nir_src_as_uint(load->src[0]) + (ext << scale) + (uint64_t)byte_off;
}

static bool
shader_has_op(nir_shader *s, nir_op op)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == op)
            return true;
      }
   }
   return false;
}

static nir_intrinsic_instr *
find_intrinsic(nir_shader *s, nir_intrinsic_op op)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == op)
            return nir_instr_as_intrinsic(instr);
      }
   }
   return NULL;
}

static const uint32_t edge_u32[] = {
   0u, 1u, 4u, 7u, 0xffffu, 0x7fffffffu, 0x80000000u, 0xfffffffeu, 0xffffffffu,
};

TEST(LowerAddressSplitCarry, DirectIaddAndAllCarryForms)
{
   enum carry_form {
      FORM_BCSEL_ULT,
      FORM_BCSEL_UGE_SWAP,
      FORM_B2I32_ULT,
      FORM_U2U32_ULT,
      FORM_HI_BCSEL_PLUS1,
      FORM_HI_BCSEL_UGE_PLUS1,
      FORM_ZERO_BASE_HI,
      FORM_UNPACK_RECOVER_PTR,
   };

   const carry_form forms[] = {
      FORM_BCSEL_ULT,       FORM_BCSEL_UGE_SWAP,     FORM_B2I32_ULT,
      FORM_U2U32_ULT,       FORM_HI_BCSEL_PLUS1,     FORM_HI_BCSEL_UGE_PLUS1,
      FORM_ZERO_BASE_HI,    FORM_UNPACK_RECOVER_PTR,
   };

   for (carry_form form : forms) {
      for (uint32_t a_val : edge_u32) {
         for (uint32_t d_val : edge_u32) {
            const uint32_t b_val =
               (form == FORM_ZERO_BASE_HI) ? 0u : 0xffffffffu;
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "split_carry");
            nir_def *p64 = nir_load_preamble(&b, 1, 64, .base = 0);
            nir_def *a = (form == FORM_UNPACK_RECOVER_PTR)
                            ? nir_unpack_64_2x32_split_x(&b, p64)
                            : nir_load_preamble(&b, 1, 32, .base = 4);
            nir_def *hi_base = (form == FORM_UNPACK_RECOVER_PTR)
                                  ? nir_unpack_64_2x32_split_y(&b, p64)
                                  : nir_load_preamble(&b, 1, 32, .base = 6);
            nir_def *d = nir_load_preamble(&b, 1, 32, .base = 8);
            nir_def *lo = nir_iadd(&b, a, d);
            nir_def *hi = NULL;

            switch (form) {
            case FORM_BCSEL_ULT:
            case FORM_UNPACK_RECOVER_PTR:
               hi = nir_iadd(&b, hi_base,
                             nir_bcsel(&b, nir_ult(&b, lo, a),
                                       nir_imm_int(&b, 1), nir_imm_int(&b, 0)));
               break;
            case FORM_BCSEL_UGE_SWAP:
               hi = nir_iadd(&b, hi_base,
                             nir_bcsel(&b, nir_uge(&b, lo, a),
                                       nir_imm_int(&b, 0), nir_imm_int(&b, 1)));
               break;
            case FORM_B2I32_ULT:
               hi = nir_iadd(&b, hi_base, nir_b2i32(&b, nir_ult(&b, lo, a)));
               break;
            case FORM_U2U32_ULT:
               hi = nir_iadd(&b, hi_base, nir_u2u32(&b, nir_ult(&b, lo, a)));
               break;
            case FORM_HI_BCSEL_PLUS1:
               hi = nir_bcsel(&b, nir_ult(&b, lo, a), nir_iadd_imm(&b, hi_base, 1),
                              hi_base);
               break;
            case FORM_HI_BCSEL_UGE_PLUS1:
               hi = nir_bcsel(&b, nir_uge(&b, lo, a), hi_base,
                              nir_iadd_imm(&b, hi_base, 1));
               break;
            case FORM_ZERO_BASE_HI:
               hi = nir_bcsel(&b, nir_ult(&b, lo, a), nir_imm_int(&b, 1),
                              nir_imm_int(&b, 0));
               break;
            }

            nir_def *addr = nir_pack_64_2x32_split(&b, lo, hi);
            nir_def *v = nir_load_global_constant(&b, 1, 32, addr,
                                                  .align_mul = 4);
            nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 12),
                             .align_mul = 4);

            agx_nir_lower_address(b.shader, true, true, true);
            nir_validate_shader(b.shader, "lowered");

            ASSERT_FALSE(shader_has_op(b.shader, nir_op_ult));
            ASSERT_FALSE(shader_has_op(b.shader, nir_op_uge));
            if (form == FORM_UNPACK_RECOVER_PTR) {
               ASSERT_FALSE(shader_has_op(b.shader, nir_op_pack_64_2x32_split));
            }

            nir_intrinsic_instr *ld =
               find_intrinsic(b.shader, nir_intrinsic_load_constant_agx);
            ASSERT_NE(ld, nullptr);
            EXPECT_FALSE(nir_intrinsic_sign_extend(ld));

            b.cursor = nir_before_impl(nir_shader_get_entrypoint(b.shader));
            if (form == FORM_UNPACK_RECOVER_PTR) {
               uint64_t p_val = (uint64_t)a_val | ((uint64_t)b_val << 32);
               nir_def_rewrite_uses(p64, nir_imm_int64(&b, p_val));
            } else {
               nir_def_rewrite_uses(a, nir_imm_int(&b, a_val));
               if (form != FORM_ZERO_BASE_HI)
                  nir_def_rewrite_uses(hi_base, nir_imm_int(&b, b_val));
            }
            nir_def_rewrite_uses(d, nir_imm_int(&b, d_val));
            nir_opt_constant_folding(b.shader);

            const uint64_t got = eval_agx_load_addr(b.shader, ld);
            const uint64_t exp = ref_split_carry(a_val, b_val, a_val + d_val, 0);
            EXPECT_EQ(got, exp)
               << "form=" << form << " a=" << a_val << " d=" << d_val;
            ralloc_free(b.shader);
         }
      }
   }
}

TEST(LowerAddressSplitCarry, NestedImadshlDepth1And2WrappingSubexprs)
{
   /* Test both depth-1: imadshl_agx(iadd(A, off), 1, idx, 2)
    * and depth-2: imadshl_agx(iadd(off, iadd(4, A)), 1, idx, 3)
    * across inputs where off + (idx << s) itself wraps mod 2^32. */
   const uint32_t sample[] = {0u, 10u, 0xfffffff0u, 0xffffffffu};

   for (unsigned depth = 1; depth <= 2; ++depth) {
      for (uint32_t a_val : sample) {
         for (uint32_t off_val : sample) {
            for (uint32_t idx_val : sample) {
               const uint32_t b_val = 0x12345678u;
               nir_builder b = nir_builder_init_simple_shader(
                  MESA_SHADER_COMPUTE, &agx_nir_options, "nested_carry");
               nir_def *a = nir_load_preamble(&b, 1, 32, .base = 0);
               nir_def *hi_base = nir_load_preamble(&b, 1, 32, .base = 2);
               nir_def *off = nir_load_preamble(&b, 1, 32, .base = 4);
               nir_def *idx = nir_load_preamble(&b, 1, 32, .base = 6);

               nir_def *lo;
               uint32_t lo_val;
               if (depth == 1) {
                  nir_def *t = nir_iadd(&b, a, off);
                  lo = nir_imadshl_agx(&b, t, nir_imm_int(&b, 1), idx,
                                       nir_imm_int(&b, 2));
                  lo_val = (a_val + off_val) + (idx_val << 2);
               } else {
                  nir_def *t0 = nir_iadd(&b, nir_imm_int(&b, 4), a);
                  nir_def *t1 = nir_iadd(&b, off, t0);
                  lo = nir_imadshl_agx(&b, t1, nir_imm_int(&b, 1), idx,
                                       nir_imm_int(&b, 3));
                  lo_val = (off_val + (4u + a_val)) + (idx_val << 3);
               }

               nir_def *carry = nir_bcsel(&b, nir_ult(&b, lo, a),
                                          nir_imm_int(&b, 1),
                                          nir_imm_int(&b, 0));
               nir_def *hi = nir_iadd(&b, hi_base, carry);
               nir_def *addr = nir_pack_64_2x32_split(&b, lo, hi);
               nir_def *v = nir_load_global_constant(&b, 1, 32, addr,
                                                     .align_mul = 4);
               nir_store_global(&b, v,
                                nir_load_preamble(&b, 1, 64, .base = 8),
                                .align_mul = 4);

               agx_nir_lower_address(b.shader, true, true, true);
               nir_validate_shader(b.shader, "nested");
               ASSERT_FALSE(shader_has_op(b.shader, nir_op_ult));

               nir_intrinsic_instr *ld =
                  find_intrinsic(b.shader, nir_intrinsic_load_constant_agx);
               ASSERT_NE(ld, nullptr);

               b.cursor = nir_before_impl(nir_shader_get_entrypoint(b.shader));
               nir_def_rewrite_uses(a, nir_imm_int(&b, a_val));
               nir_def_rewrite_uses(hi_base, nir_imm_int(&b, b_val));
               nir_def_rewrite_uses(off, nir_imm_int(&b, off_val));
               nir_def_rewrite_uses(idx, nir_imm_int(&b, idx_val));
               nir_opt_constant_folding(b.shader);

               EXPECT_EQ(eval_agx_load_addr(b.shader, ld),
                         ref_split_carry(a_val, b_val, lo_val, 0))
                  << "depth=" << depth << " a=" << a_val << " off=" << off_val
                  << " idx=" << idx_val;
               ralloc_free(b.shader);
            }
         }
      }
   }
}

TEST(LowerAddressSplitCarry, OuterConstOffsetAndLateAgxByteOffsets)
{
   /* Test both:
    * (1) pre-lowering load_global(pack_64(lo, hi) + 12)
    * (2) post-lowering agx_nir_fold_agx_byte_offsets on load_agx(pack_64, k)
    *     with sign_extend=1 and base shift=0/1 (+12, +24, -8) as well as
    *     rejection when scaled k overflows int16_t. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "outer_const");
      nir_def *a = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *hi_base = nir_load_preamble(&b, 1, 32, .base = 2);
      nir_def *d = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *lo = nir_iadd(&b, a, d);
      nir_def *hi = nir_iadd(&b, hi_base,
                             nir_bcsel(&b, nir_ult(&b, lo, a),
                                       nir_imm_int(&b, 1), nir_imm_int(&b, 0)));
      nir_def *addr = nir_iadd_imm(&b, nir_pack_64_2x32_split(&b, lo, hi), 12);
      nir_def *v = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                       .align_mul = 4);

      agx_nir_lower_address(b.shader, true, true, true);
      nir_validate_shader(b.shader, "outer_const");
      ASSERT_FALSE(shader_has_op(b.shader, nir_op_ult));

      nir_intrinsic_instr *ld =
         find_intrinsic(b.shader, nir_intrinsic_load_agx);
      ASSERT_NE(ld, nullptr);
      EXPECT_EQ((int16_t)(nir_intrinsic_base(ld) >>
                          AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
                12);

      b.cursor = nir_before_impl(nir_shader_get_entrypoint(b.shader));
      nir_def_rewrite_uses(a, nir_imm_int(&b, 0xfffffff0u));
      nir_def_rewrite_uses(hi_base, nir_imm_int(&b, 0x10u));
      nir_def_rewrite_uses(d, nir_imm_int(&b, 0x30u));
      nir_opt_constant_folding(b.shader);
      EXPECT_EQ(eval_agx_load_addr(b.shader, ld),
                ref_split_carry(0xfffffff0u, 0x10u, 0xfffffff0u + 0x30u, 12));
      ralloc_free(b.shader);
   }

   struct late_case {
      int32_t k;
      int base_shift;
      bool se;
      bool expect_fold;
      int16_t expect_byte_off;
   };
   const late_case cases[] = {
      {0, 0, false, true, 0},
      {3, 0, true, true, 12},
      {3, 1, true, true, 24},
      {-2, 0, true, true, -8},
      {10000, 0, true, false, 0}, /* 40000 > INT16_MAX */
   };

   for (const late_case &tc : cases) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "late_fold");
      nir_def *a = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *hi_base = nir_load_preamble(&b, 1, 32, .base = 2);
      nir_def *off = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *idx = nir_load_preamble(&b, 1, 32, .base = 6);
      nir_def *lo = nir_imadshl_agx(&b, nir_iadd(&b, a, off),
                                    nir_imm_int(&b, 1), idx,
                                    nir_imm_int(&b, 2));
      nir_def *hi = nir_iadd(&b, hi_base,
                             nir_bcsel(&b, nir_ult(&b, lo, a),
                                       nir_imm_int(&b, 1), nir_imm_int(&b, 0)));
      nir_def *addr = nir_pack_64_2x32_split(&b, lo, hi);
      nir_def *v = nir_load_agx(&b, 1, 32, addr, nir_imm_int(&b, tc.k),
                                .base = tc.base_shift,
                                .format = PIPE_FORMAT_R32_UINT,
                                .sign_extend = tc.se);
      nir_store_agx(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                    nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);

      bool progress = agx_nir_fold_agx_byte_offsets(b.shader, true, false);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "late_fold");
      EXPECT_EQ(progress, tc.expect_fold);

      nir_intrinsic_instr *ld =
         find_intrinsic(b.shader, nir_intrinsic_load_agx);
      ASSERT_NE(ld, nullptr);
      if (tc.expect_fold) {
         EXPECT_FALSE(shader_has_op(b.shader, nir_op_ult));
         EXPECT_FALSE(nir_intrinsic_sign_extend(ld));
         EXPECT_EQ((int16_t)(nir_intrinsic_base(ld) >>
                             AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
                   tc.expect_byte_off);

         b.cursor = nir_before_impl(nir_shader_get_entrypoint(b.shader));
         nir_def_rewrite_uses(a, nir_imm_int(&b, 0xfffffff4u));
         nir_def_rewrite_uses(hi_base, nir_imm_int(&b, 0x20u));
         nir_def_rewrite_uses(off, nir_imm_int(&b, 0x10u));
         nir_def_rewrite_uses(idx, nir_imm_int(&b, 0x40000001u));
         nir_opt_constant_folding(b.shader);

         uint32_t lo_val = (0xfffffff4u + 0x10u) + (0x40000001u << 2);
         EXPECT_EQ(eval_agx_load_addr(b.shader, ld),
                   ref_split_carry(0xfffffff4u, 0x20u, lo_val,
                                   tc.expect_byte_off));
      } else {
         EXPECT_TRUE(shader_has_op(b.shader, nir_op_ult));
      }
      ralloc_free(b.shader);
   }
}

TEST(LowerAddressSplitCarry, RejectsUnsoundAndInvalidTargets)
{
   /* 1. Wrong comparison direction: ult(A, lo), uge(A, lo), uge(lo, A) with (1, 0) */
   for (int bad = 0; bad < 3; ++bad) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "bad_cmp");
      nir_def *a = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *hi_base = nir_load_preamble(&b, 1, 32, .base = 2);
      nir_def *d = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *lo = nir_iadd(&b, a, d);
      nir_def *cond = (bad == 0)
                         ? nir_ult(&b, a, lo)
                         : (bad == 1 ? nir_uge(&b, a, lo) : nir_uge(&b, lo, a));
      nir_op expect_op = (bad == 0) ? nir_op_ult : nir_op_uge;
      nir_def *hi = nir_iadd(&b, hi_base,
                             nir_bcsel(&b, cond, nir_imm_int(&b, 1),
                                       nir_imm_int(&b, 0)));
      nir_def *v = nir_load_global_constant(
         &b, 1, 32, nir_pack_64_2x32_split(&b, lo, hi), .align_mul = 4);
      nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                       .align_mul = 4);

      agx_nir_lower_address(b.shader, true, true, true);
      EXPECT_TRUE(shader_has_op(b.shader, expect_op)) << "bad=" << bad;
      ralloc_free(b.shader);
   }

   /* 2. Non-additive use of A (shifted, multiplied, or subtracted) */
   for (int kind = 0; kind < 4; ++kind) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "non_add");
      nir_def *a = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *hi_base = nir_load_preamble(&b, 1, 32, .base = 2);
      nir_def *d = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *other = nir_load_preamble(&b, 1, 32, .base = 6);
      nir_def *lo;
      nir_def *cmp_rhs = a;
      if (kind == 0) {
         lo = nir_ishl_imm(&b, nir_iadd(&b, a, d), 1);
      } else if (kind == 1) {
         lo = nir_imul(&b, a, d);
      } else if (kind == 2) {
         lo = nir_imsubshl_agx(&b, d, nir_imm_int(&b, 1), a,
                               nir_imm_int(&b, 0));
      } else {
         /* Unrelated comparand: ult(lo, other) */
         lo = nir_iadd(&b, a, d);
         cmp_rhs = other;
      }
      nir_def *hi = nir_iadd(&b, hi_base,
                             nir_bcsel(&b, nir_ult(&b, lo, cmp_rhs),
                                       nir_imm_int(&b, 1), nir_imm_int(&b, 0)));
      nir_def *v = nir_load_global_constant(
         &b, 1, 32, nir_pack_64_2x32_split(&b, lo, hi), .align_mul = 4);
      nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                       .align_mul = 4);

      agx_nir_lower_address(b.shader, true, true, true);
      EXPECT_TRUE(shader_has_op(b.shader, nir_op_ult)) << "kind=" << kind;
      ralloc_free(b.shader);
   }

   /* 3. Non-0/1 carry select (2, 0) */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "bad_val");
      nir_def *a = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *hi_base = nir_load_preamble(&b, 1, 32, .base = 2);
      nir_def *d = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *lo = nir_iadd(&b, a, d);
      nir_def *hi = nir_iadd(&b, hi_base,
                             nir_bcsel(&b, nir_ult(&b, lo, a),
                                       nir_imm_int(&b, 2), nir_imm_int(&b, 0)));
      nir_def *v = nir_load_global_constant(
         &b, 1, 32, nir_pack_64_2x32_split(&b, lo, hi), .align_mul = 4);
      nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                       .align_mul = 4);

      agx_nir_lower_address(b.shader, true, true, true);
      EXPECT_TRUE(shader_has_op(b.shader, nir_op_ult));
      ralloc_free(b.shader);
   }

   /* 4. AGX2 (byte_indices=false) and global_atomic must not emit byte index
    * for unscaled 32-bit offsets, while exact scaled offsets still fold. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx2_unscaled");
      nir_def *a = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *hi_base = nir_load_preamble(&b, 1, 32, .base = 2);
      nir_def *d = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *lo = nir_iadd(&b, a, d);
      nir_def *hi = nir_iadd(&b, hi_base,
                             nir_bcsel(&b, nir_ult(&b, lo, a),
                                       nir_imm_int(&b, 1), nir_imm_int(&b, 0)));
      nir_def *v = nir_load_global_constant(
         &b, 1, 32, nir_pack_64_2x32_split(&b, lo, hi), .align_mul = 4);
      nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                       .align_mul = 4);

      agx_nir_lower_address(b.shader, false, false, true);
      nir_intrinsic_instr *ld =
         find_intrinsic(b.shader, nir_intrinsic_load_constant_agx);
      ASSERT_NE(ld, nullptr);
      EXPECT_EQ(nir_intrinsic_base(ld) & AGX_NIR_MEMORY_INDEX_BYTES, 0u);
      EXPECT_TRUE(shader_has_op(b.shader, nir_op_ult));
      ralloc_free(b.shader);
   }

   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx2_scaled");
      nir_def *a = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *hi_base = nir_load_preamble(&b, 1, 32, .base = 2);
      nir_def *idx =
         nir_iand_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0xffff);
      nir_def *lo = nir_iadd(&b, a, nir_ishl_imm(&b, idx, 2));
      nir_def *hi = nir_iadd(&b, hi_base,
                             nir_bcsel(&b, nir_ult(&b, lo, a),
                                       nir_imm_int(&b, 1), nir_imm_int(&b, 0)));
      nir_def *v = nir_load_global_constant(
         &b, 1, 32, nir_pack_64_2x32_split(&b, lo, hi), .align_mul = 4);
      nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                       .align_mul = 4);

      agx_nir_lower_address(b.shader, false, false, true);
      nir_validate_shader(b.shader, "agx2_scaled");
      nir_intrinsic_instr *ld =
         find_intrinsic(b.shader, nir_intrinsic_load_constant_agx);
      ASSERT_NE(ld, nullptr);
      EXPECT_EQ(nir_intrinsic_base(ld) & AGX_NIR_MEMORY_INDEX_BYTES, 0u);
      EXPECT_FALSE(shader_has_op(b.shader, nir_op_ult));
      ralloc_free(b.shader);
   }

   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "atomic_unscaled");
      nir_def *a = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *hi_base = nir_load_preamble(&b, 1, 32, .base = 2);
      nir_def *d = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *lo = nir_iadd(&b, a, d);
      nir_def *hi = nir_iadd(&b, hi_base,
                             nir_bcsel(&b, nir_ult(&b, lo, a),
                                       nir_imm_int(&b, 1), nir_imm_int(&b, 0)));
      nir_def *v = nir_global_atomic(&b, 32, nir_pack_64_2x32_split(&b, lo, hi),
                                     nir_imm_int(&b, 1),
                                     .atomic_op = nir_atomic_op_iadd);
      nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                       .align_mul = 4);

      agx_nir_lower_address(b.shader, true, true, true);
      EXPECT_TRUE(shader_has_op(b.shader, nir_op_ult));
      ralloc_free(b.shader);
   }
}

TEST(LowerAddressSplitCarry, RejectsUnaryAndVectorCondInputs)
{
   enum cond_case {
      CASE_BCSEL_INOT,
      CASE_B2I32_INOT,
      CASE_U2U32_B2B1,
      CASE_HI_BCSEL_INOT_PLUS1,
      CASE_ZERO_HI_B2I32_INOT,
      CASE_BCSEL_BALL_IEQUAL2,
      CASE_B2I32_BANY_INEQUAL2,
      CASE_U2U32_NON_BOOL1_U16,
      CASE_COUNT,
   };

   for (int tc = 0; tc < CASE_COUNT; ++tc) {
      for (int late = 0; late < 2; ++late) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "unary_vec_cond");
         nir_def *a = nir_load_preamble(&b, 1, 32, .base = 0);
         nir_def *hi_base = nir_load_preamble(&b, 1, 32, .base = 2);
         nir_def *d = nir_load_preamble(&b, 1, 32, .base = 4);
         nir_def *lo = nir_iadd(&b, a, d);
         nir_def *hi = NULL;

         switch (tc) {
         case CASE_BCSEL_INOT: {
            nir_def *cond = nir_inot(&b, nir_ult(&b, lo, a));
            hi = nir_iadd(&b, hi_base,
                          nir_bcsel(&b, cond, nir_imm_int(&b, 1),
                                    nir_imm_int(&b, 0)));
            break;
         }
         case CASE_B2I32_INOT: {
            nir_def *cond = nir_inot(&b, nir_ult(&b, lo, a));
            hi = nir_iadd(&b, hi_base, nir_b2i32(&b, cond));
            break;
         }
         case CASE_U2U32_B2B1: {
            nir_def *flag32 = nir_load_preamble(&b, 1, 32, .base = 6);
            nir_def *cond = nir_b2b1(&b, flag32);
            hi = nir_iadd(&b, hi_base, nir_u2u32(&b, cond));
            break;
         }
         case CASE_HI_BCSEL_INOT_PLUS1: {
            nir_def *cond = nir_inot(&b, nir_ult(&b, lo, a));
            hi = nir_bcsel(&b, cond, nir_iadd_imm(&b, hi_base, 1), hi_base);
            break;
         }
         case CASE_ZERO_HI_B2I32_INOT: {
            nir_def *cond = nir_inot(&b, nir_ult(&b, lo, a));
            hi = nir_b2i32(&b, cond);
            break;
         }
         case CASE_BCSEL_BALL_IEQUAL2: {
            nir_def *cond =
               nir_ball_iequal2(&b, nir_vec2(&b, lo, a), nir_vec2(&b, a, lo));
            hi = nir_iadd(&b, hi_base,
                          nir_bcsel(&b, cond, nir_imm_int(&b, 1),
                                    nir_imm_int(&b, 0)));
            break;
         }
         case CASE_B2I32_BANY_INEQUAL2: {
            nir_def *cond = nir_bany_inequal2(&b, nir_vec2(&b, lo, a),
                                              nir_vec2(&b, a, lo));
            hi = nir_iadd(&b, hi_base, nir_b2i32(&b, cond));
            break;
         }
         case CASE_U2U32_NON_BOOL1_U16: {
            hi = nir_iadd(&b, hi_base, nir_u2u32(&b, nir_u2u16(&b, d)));
            break;
         }
         default:
            UNREACHABLE("unexpected case");
         }

         nir_def *addr = nir_pack_64_2x32_split(&b, lo, hi);
         if (!late) {
            nir_def *v = nir_load_global_constant(&b, 1, 32, addr,
                                                  .align_mul = 4);
            nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                             .align_mul = 4);
            agx_nir_lower_address(b.shader, true, true, true);
            nir_validate_shader(b.shader, "unary_vec_cond_lower");
            EXPECT_TRUE(shader_has_op(b.shader, nir_op_pack_64_2x32_split))
               << "tc=" << tc;
         } else {
            nir_def *v = nir_load_agx(&b, 1, 32, addr, nir_imm_int(&b, 0),
                                      .base = 0, .format = PIPE_FORMAT_R32_UINT,
                                      .sign_extend = false);
            nir_store_agx(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                          nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);
            EXPECT_FALSE(agx_nir_fold_agx_byte_offsets(b.shader, true, false))
               << "tc=" << tc;
            nir_validate_shader(b.shader, "unary_vec_cond_late");
            EXPECT_TRUE(shader_has_op(b.shader, nir_op_pack_64_2x32_split))
               << "tc=" << tc;
         }
         ralloc_free(b.shader);
      }
   }
}

TEST(LowerAddressSplitCarry, PreservesSubFormatPeelShift)
{
   struct subfmt_case {
      unsigned bits;
      enum pipe_format fmt;
      unsigned shift;
      int32_t late_k;
      bool late_se;
      int16_t expect_late_byte_off;
   };
   const subfmt_case cases[] = {
      /* R32_UINT (format_shift=2) with exact sub-format shift 1 */
      {32, PIPE_FORMAT_R32_UINT, 1, 0, false, 0},
      {32, PIPE_FORMAT_R32_UINT, 1, 3, true, 12},
      /* R32G32_UINT (format_shift=3) with exact sub-format shift 2 */
      {64, PIPE_FORMAT_R32G32_UINT, 2, 0, false, 0},
      {64, PIPE_FORMAT_R32G32_UINT, 2, 2, true, 16},
   };

   const uint32_t idx_samples[] = {0u, 1u, 7u, 0x123u, 0xffffu};

   for (const subfmt_case &tc : cases) {
      for (uint32_t idx_val : idx_samples) {
         const uint32_t a_val = 0xfffffff0u;
         const uint32_t b_val = 0x20u;
         const uint32_t d_val = (idx_val & 0xffffu) << tc.shift;

         /* 1. Pre-lowering agx_nir_lower_address */
         if (tc.late_k == 0) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "subfmt_lower");
            nir_def *a = nir_load_preamble(&b, 1, 32, .base = 0);
            nir_def *hi_base = nir_load_preamble(&b, 1, 32, .base = 2);
            nir_def *idx_raw = nir_load_preamble(&b, 1, 32, .base = 4);
            nir_def *idx = nir_iand_imm(&b, idx_raw, 0xffff);
            nir_def *lo = nir_iadd(&b, a, nir_ishl_imm(&b, idx, tc.shift));
            nir_def *hi =
               nir_iadd(&b, hi_base,
                        nir_bcsel(&b, nir_ult(&b, lo, a), nir_imm_int(&b, 1),
                                  nir_imm_int(&b, 0)));
            nir_def *addr = nir_pack_64_2x32_split(&b, lo, hi);
            nir_def *v = nir_load_global(&b, 1, tc.bits, addr,
                                         .align_mul = tc.bits / 8);
            nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                             .align_mul = tc.bits / 8);

            agx_nir_lower_address(b.shader, true, true, true);
            nir_validate_shader(b.shader, "subfmt_lower");
            ASSERT_FALSE(shader_has_op(b.shader, nir_op_ult));

            nir_intrinsic_instr *ld =
               find_intrinsic(b.shader, nir_intrinsic_load_agx);
            ASSERT_NE(ld, nullptr);
            EXPECT_NE(nir_intrinsic_base(ld) & AGX_NIR_MEMORY_INDEX_BYTES, 0u);

            b.cursor = nir_before_impl(nir_shader_get_entrypoint(b.shader));
            nir_def_rewrite_uses(a, nir_imm_int(&b, a_val));
            nir_def_rewrite_uses(hi_base, nir_imm_int(&b, b_val));
            nir_def_rewrite_uses(idx_raw, nir_imm_int(&b, idx_val));
            nir_opt_constant_folding(b.shader);

            EXPECT_EQ(eval_agx_load_addr(b.shader, ld),
                      ref_split_carry(a_val, b_val, a_val + d_val, 0))
               << "lower bits=" << tc.bits << " shift=" << tc.shift
               << " idx=" << idx_val;
            ralloc_free(b.shader);
         }

         /* 2. Late agx_nir_fold_agx_byte_offsets */
         {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "subfmt_late");
            nir_def *a = nir_load_preamble(&b, 1, 32, .base = 0);
            nir_def *hi_base = nir_load_preamble(&b, 1, 32, .base = 2);
            nir_def *idx_raw = nir_load_preamble(&b, 1, 32, .base = 4);
            nir_def *idx = nir_iand_imm(&b, idx_raw, 0xffff);
            nir_def *lo = nir_iadd(&b, a, nir_ishl_imm(&b, idx, tc.shift));
            nir_def *hi =
               nir_iadd(&b, hi_base,
                        nir_bcsel(&b, nir_ult(&b, lo, a), nir_imm_int(&b, 1),
                                  nir_imm_int(&b, 0)));
            nir_def *addr = nir_pack_64_2x32_split(&b, lo, hi);
            nir_def *v = nir_load_agx(&b, 1, tc.bits, addr,
                                      nir_imm_int(&b, tc.late_k), .base = 0,
                                      .format = tc.fmt,
                                      .sign_extend = tc.late_se);
            nir_store_agx(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                          nir_imm_int(&b, 0), .format = tc.fmt);

            ASSERT_TRUE(agx_nir_fold_agx_byte_offsets(b.shader, true, false));
            nir_opt_dce(b.shader);
            nir_validate_shader(b.shader, "subfmt_late");
            ASSERT_FALSE(shader_has_op(b.shader, nir_op_ult));

            nir_intrinsic_instr *ld =
               find_intrinsic(b.shader, nir_intrinsic_load_agx);
            ASSERT_NE(ld, nullptr);
            EXPECT_FALSE(nir_intrinsic_sign_extend(ld));
            EXPECT_NE(nir_intrinsic_base(ld) & AGX_NIR_MEMORY_INDEX_BYTES, 0u);
            EXPECT_EQ((int16_t)(nir_intrinsic_base(ld) >>
                                AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
                      tc.expect_late_byte_off);

            b.cursor = nir_before_impl(nir_shader_get_entrypoint(b.shader));
            nir_def_rewrite_uses(a, nir_imm_int(&b, a_val));
            nir_def_rewrite_uses(hi_base, nir_imm_int(&b, b_val));
            nir_def_rewrite_uses(idx_raw, nir_imm_int(&b, idx_val));
            nir_opt_constant_folding(b.shader);

            EXPECT_EQ(eval_agx_load_addr(b.shader, ld),
                      ref_split_carry(a_val, b_val, a_val + d_val,
                                      tc.expect_late_byte_off))
               << "late bits=" << tc.bits << " shift=" << tc.shift
               << " k=" << tc.late_k << " idx=" << idx_val;
            ralloc_free(b.shader);
         }
      }
   }
}

TEST(LowerAddressSplitCarry, MultiChipEndToEndCompile)
{
   const enum agx_chip chips[] = {AGX_CHIP_G15S, AGX_CHIP_G17S, AGX_CHIP_G18G};
   for (enum agx_chip chip : chips) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "e2e_split_carry");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *desc_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *desc = nir_load_global_constant(&b, 4, 32, desc_ptr,
                                               .align_mul = 16);
      nir_def *base_lo = nir_channel(&b, desc, 0);
      nir_def *base_hi = nir_channel(&b, desc, 1);
      nir_def *stream_off = nir_channel(&b, desc, 2);

      nir_def *sum = nir_imm_int(&b, 0);
      for (unsigned v = 0; v < 3; ++v) {
         nir_def *idx = nir_iadd_imm(&b, gid, v);
         nir_def *lo =
            nir_iadd(&b, nir_iadd(&b, base_lo, stream_off),
                     nir_ishl_imm(&b, idx, 2));
         nir_def *carry = nir_bcsel(&b, nir_ult(&b, lo, base_lo),
                                    nir_imm_int(&b, 1), nir_imm_int(&b, 0));
         nir_def *hi = nir_iadd(&b, base_hi, carry);
         nir_def *ptr = nir_pack_64_2x32_split(&b, lo, hi);
         nir_def *val = nir_load_global_constant(&b, 1, 32, ptr,
                                                 .align_mul = 4);
         sum = nir_iadd(&b, sum, val);
      }
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_store_global(&b, sum,
                       nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_ishl_imm(&b, gid, 2))),
                       .align_mul = 4);

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.dev.soft_fault = true;
      key.reserved_preamble = 8;
      key.checked_offsets = true;
      key.agx3_native_cprog = true;
      key.g17p_native_uniforms = true;

      agx_preprocess_nir_native(b.shader, chip);
      struct agx_shader_part out = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &out))
         << "chip=" << (int)chip;
      EXPECT_GT(out.info.binary_size, 0u);
      EXPECT_FALSE(shader_has_op(b.shader, nir_op_ult))
         << "chip=" << (int)chip;
      free(out.binary);
      ralloc_free(b.shader);
   }
}

} // namespace
