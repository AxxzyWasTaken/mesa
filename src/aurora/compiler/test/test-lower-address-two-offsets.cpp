/* Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "util/format/u_format.h"
#include "agx_nir.h"
}

/* agx_nir_lower_address on a pointer indexed twice, as a cooperative matrix
 * load from a buffer reference is: ((p + k) + u2u64(r << 4)) + u2u64(c << 1)
 * for a 16-bit element in column c of row r. Where the two offsets provably
 * sum below 2^32 they become one 32-bit index from p + k, and no 64-bit add
 * is left; elsewhere the access must still name the original address.
 */

namespace {

struct options {
   bool byte_indices, byte_offsets, checked_offsets;
};

static const struct options all_options[] = {
   {false, true, false}, {true, true, false}, {true, false, false},
   {false, false, false}, {true, false, true}, {false, true, true},
};

static uint64_t
reference(uint64_t p, int64_t k, uint32_t r, uint32_t c)
{
   return p + (uint64_t)k + (uint64_t)(uint32_t)(r << 4) +
          (uint64_t)(uint32_t)(c << 1);
}

struct lowered {
   uint64_t address;
   bool merged; /* no 64-bit add left */
};

static lowered
lower(struct options o, uint32_t rmask, uint32_t cmask, uint64_t p_value,
      int64_t k, uint32_t r_value, uint32_t c_value)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "two");
   nir_def *p = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *r = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *c = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *row = nir_ishl_imm(&b, nir_iand_imm(&b, r, rmask), 4);
   nir_def *col = nir_ishl_imm(&b, nir_iand_imm(&b, c, cmask), 1);
   nir_def *addr = nir_iadd(
      &b, nir_iadd(&b, nir_iadd_imm(&b, p, k), nir_u2u64(&b, row)),
      nir_u2u64(&b, col));
   nir_def *v = nir_load_global(&b, 1, 16, addr, .align_mul = 2);
   nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                    .align_mul = 2);

   agx_nir_lower_address(b.shader, o.byte_indices, o.byte_offsets,
                         o.checked_offsets);

   lowered result = {0, true};
   nir_intrinsic_instr *load = NULL;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->def.bit_size == 64 &&
             nir_instr_as_alu(instr)->op != nir_op_iadd)
            result.merged = false;
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_agx)
            load = nir_instr_as_intrinsic(instr);
      }
   }
   EXPECT_NE(load, nullptr);
   if (!load) {
      ralloc_free(b.shader);
      return result;
   }

   /* The only 64-bit add left may be p + k, and only for a k that the byte
    * offset cannot take. */
   nir_scalar base = nir_scalar_chase_movs(nir_get_scalar(load->src[0].ssa, 0));
   if (base.def != p &&
       !(nir_scalar_is_alu(base) && nir_scalar_alu_op(base) == nir_op_iadd &&
         nir_scalar_chase_alu_src(base, 0).def == p &&
         nir_scalar_is_const(nir_scalar_chase_alu_src(base, 1))))
      result.merged = false;

   b.cursor = nir_before_impl(nir_shader_get_entrypoint(b.shader));
   nir_def_rewrite_uses(p, nir_imm_int64(&b, p_value));
   nir_def_rewrite_uses(r, nir_imm_int(&b, r_value));
   nir_def_rewrite_uses(c, nir_imm_int(&b, c_value));
   nir_opt_constant_folding(b.shader);
   EXPECT_TRUE(nir_src_is_const(load->src[0]) && nir_src_is_const(load->src[1]));

   const unsigned mem_base = nir_intrinsic_base(load);
   const unsigned format_shift =
      util_logbase2(util_format_get_blocksize(nir_intrinsic_format(load)));
   const uint32_t index = nir_src_as_uint(load->src[1]);
   const uint64_t ext = nir_intrinsic_sign_extend(load)
                           ? (uint64_t)(int64_t)(int32_t)index
                           : (uint64_t)index;
   const unsigned scale = (mem_base & AGX_NIR_MEMORY_INDEX_BYTES)
                             ? 0
                             : format_shift + (mem_base & 7);
   result.address =
      nir_src_as_uint(load->src[0]) + (ext << scale) +
      (uint64_t)(int64_t)(int16_t)(mem_base >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
   ralloc_free(b.shader);
   return result;
}

static const uint32_t values[] = {0, 1, 7, 0xffff, 0x0fffffff, 0x10000000,
                                  0x7fffffff, 0x80000000, 0xffffffff};
static const int64_t ks[] = {0, 16, 4096, 0x123450, -16};

TEST(LowerAddressTwoOffsets, BoundedOffsetsBecomeOneIndex)
{
   const uint64_t p = 0x0000123400000000ull;
   for (struct options o : all_options) {
      for (int64_t k : ks) {
         for (uint32_t r : values) {
            for (uint32_t c : values) {
               lowered l = lower(o, 7, 7, p, k, r, c);
               EXPECT_TRUE(l.merged) << "k " << k;
               EXPECT_EQ(l.address, reference(p, k, r & 7, c & 7))
                  << std::hex << "r 0x" << r << " c 0x" << c << " k " << k;
            }
         }
      }
   }
}

/* Offsets that may sum to 4 GiB or more, or wrap on their own, stay apart
 * where that is needed, and the address is the original one either way. */
TEST(LowerAddressTwoOffsets, UnboundedOffsetsKeepTheirAddress)
{
   const uint64_t p = 0x0000123400000000ull;
   const uint32_t masks[][2] = {
      {0xffffffff, 7},          /* r << 4 wraps */
      {0x0fffffff, 0xffffffff}, /* c << 1 wraps */
      {0x0fffffff, 0x7fffffff}, /* each fits, the sum does not */
      {0x07ffffff, 0x3fffffff}, /* the sum fits: one index */
   };
   for (struct options o : all_options) {
      for (auto &m : masks) {
         for (uint32_t r : values) {
            for (uint32_t c : values) {
               lowered l = lower(o, m[0], m[1], p, 16, r, c);
               if (m[0] == 0x07ffffff) {
                  EXPECT_TRUE(l.merged);
               }
               EXPECT_EQ(l.address, reference(p, 16, r & m[0], c & m[1]))
                  << std::hex << "masks 0x" << m[0] << " 0x" << m[1] << " r 0x"
                  << r << " c 0x" << c;
            }
         }
      }
   }
}

} // namespace
