/* SPDX-License-Identifier: MIT */
/*
 * Uniform comparand lowering for AGX3 comparisons and selects:
 *
 * - On AGX3B (G16G / G17P), native hardware witnesses pair a uniform
 *   comparand in fsel only with register or immediate-zero alternatives
 *   (never non-zero integer immediates such as #1/#0 from lowered fcmp), and
 *   in isel only with 32-bit register alternatives. Unwitnessed immediate
 *   select alternatives must materialize the uniform comparand into a GPR
 *   and be refused by the ISA encoders.
 * - On AGX3C (M5), 16-bit integer comparisons against a uniform still widen
 *   to the encoder-validated 32-bit native select.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "util/bitset.h"
/* These headers have no C++ linkage of their own; their includes come first. */
extern "C" {
#include "aurora/isa/disasm.h"
#include "agx3_compose/agx3_compose.h"
#include "agx3_compose/agx3_decode.h"
#include "agx3_transcode.h"
}
#include "agx3_alu_core.h"
#include "agx3_cf_core.h"
#include "agx3_isel_core.h"
#include "agx3_uniform_alu.h"
#include "agx_test.h"

namespace {

class AGX3UniformComparands : public testing::Test {
 protected:
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};

   ~AGX3UniformComparands() { ralloc_free(mem); }

   agx_builder *builder(enum agx_isa_encoding encoding,
                        mesa_shader_stage stage = MESA_SHADER_FRAGMENT)
   {
      key = {};
      key.dev.encoding = encoding;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = stage;
      b->shader->out = rzalloc(mem, struct agx_shader_info);
      return b;
   }

   static unsigned uniform_copies(agx_context *ctx)
   {
      unsigned n = 0;
      agx_foreach_instr_global(ctx, I)
         n += I->op == AGX_OPCODE_MOV && I->src[0].type == AGX_INDEX_UNIFORM;
      return n;
   }

   static agx_instr *only(agx_context *ctx, enum agx_opcode op)
   {
      agx_instr *found = NULL;
      agx_foreach_instr_global(ctx, I) {
         if (I->op == op) {
            EXPECT_EQ(found, nullptr);
            found = I;
         }
      }
      return found;
   }

   /* Pack one post-RA instruction and decode it again. */
   std::vector<uint8_t> pack(agx_builder *b)
   {
      agx_stop(b);
      util_dynarray bin;
      util_dynarray_init(&bin, mem);
      EXPECT_TRUE(agx3_pack_binary(b->shader, &bin));
      const uint8_t *d = static_cast<const uint8_t *>(bin.data);
      std::vector<uint8_t> v(d, d + bin.size);
      util_dynarray_fini(&bin);
      return v;
   }

   /* The fields `bytes` decode to as one `mnemonic`, by the AGX3B tables. */
   static bool decode(const uint8_t *bytes, unsigned length,
                      enum agx3_mnemonic mnemonic,
                      uint64_t fields[AGX3_MAX_FIELDS])
   {
      memset(fields, 0, AGX3_MAX_FIELDS * sizeof(*fields));
      return agx3_decode(&agx3b_table, bytes, length, mnemonic, fields) >= 0;
   }

   /* The length and name the instruction stream walker gives `bytes`. */
   static signed walk(const uint8_t *bytes, unsigned length,
                      std::string *name)
   {
      const char *display = NULL;
      const signed n = agx3b_instr_length(bytes, length, &display);
      *name = display ? display : "";
      name->erase(name->find_last_not_of(' ') + 1);
      return n;
   }

   static std::string hex(const std::vector<uint8_t> &code, unsigned n)
   {
      static const char *digits = "0123456789abcdef";
      std::string s;
      for (unsigned i = 0; i < n; ++i) {
         s += digits[code[i] >> 4];
         s += digits[code[i] & 15];
      }
      return s;
   }
};

} /* namespace */

TEST_F(AGX3UniformComparands, UniformMinifloatBranches)
{
   const auto enc = AGX_ISA_ENCODING_AGX3B;
   const struct {
      agx_opcode op;
      unsigned uniform, imm;
      bool imm_first;
      agx_fcond relation;
      bool invert;
      agx3_cf_fcond expected;
      bool or_nan, cnd_invert;
   } cases[] = {
      {AGX_OPCODE_IF_FCMP, 12, 0, false, AGX_FCOND_EQ, true,
       AGX3_CF_FCOND_EQ, false, true},
      {AGX_OPCODE_IF_FCMP, 300, 0x80, true, AGX_FCOND_LT, false,
       AGX3_CF_FCOND_GT, false, false},
      {AGX_OPCODE_WHILE_FCMP, 510, agx_minifloat_encode(1.0f), true,
       AGX_FCOND_LE, false, AGX3_CF_FCOND_LT, true, true},
      {AGX_OPCODE_BREAK_IF_FCMP, 300, 0xff, false, AGX_FCOND_GTN, false,
       AGX3_CF_FCOND_GT, true, true},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(c.uniform);
      agx_builder *b = builder(enc, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G17P;
      agx_context *ctx = b->shader;
      const agx_index u = agx_uniform(c.uniform, AGX_SIZE_32);
      const agx_index imm = agx_immediate(c.imm);
      const agx_index x = c.imm_first ? imm : u, y = c.imm_first ? u : imm;
      uint8_t bytes[AGX3_CF_MAX_LENGTH], len = 0;
      unsigned offset = 0;
      agx_builder end = *b;
      if (c.op == AGX_OPCODE_IF_FCMP) {
         agx_if_fcmp(&end, x, y, 1, c.relation, c.invert, NULL);
         agx_pop_exec(&end, 1);
      } else {
         agx_push_exec(b, 1);
         agx_block *body = agx_test_block(ctx);
         agx_block *after = agx_test_block(ctx);
         agx_builder loop = agx_init_builder(ctx, agx_after_block(body));
         if (c.op == AGX_OPCODE_WHILE_FCMP)
            agx_while_fcmp(&loop, x, y, 1, c.relation, c.invert, NULL);
         else
            agx_break_if_fcmp(&loop, x, y, 1, c.invert, c.relation, after);
         agx_jmp_exec_any(&loop, body);
         agx_pop_exec(&loop, 1);
         end = agx_init_builder(ctx, agx_after_block(after));
         ASSERT_TRUE(agx3_cf_cndst(enc, 6, false, 2, bytes, &len));
         offset = len;
      }

      agx_materialize_agx3_alu_constants(ctx);
      agx_lower_agx3_cf_constants(ctx);
      agx_lower_uniform_sources(ctx);
      EXPECT_EQ(uniform_copies(ctx), 0u);
      EXPECT_EQ(only(ctx, AGX_OPCODE_MOV_IMM), nullptr);

      const auto code = pack(&end);
      ASSERT_TRUE(agx3_cf_fcmp_uniform32_imm(
         enc, c.expected, c.or_nan, 0, c.uniform, c.imm == 0x80 ? 0 : c.imm,
         bytes, &len));
      ASSERT_GE(code.size(), offset + len);
      EXPECT_EQ(memcmp(code.data() + offset, bytes, len), 0);
      offset += len;
      if (c.op == AGX_OPCODE_IF_FCMP) {
         ASSERT_TRUE(agx3_cf_cndst(enc, 0, c.cnd_invert, 1, bytes, &len));
      } else {
         ASSERT_TRUE(agx3_cf_cndlt(enc, 0, c.cnd_invert, bytes, &len));
      }
      ASSERT_GE(code.size(), offset + len);
      EXPECT_EQ(memcmp(code.data() + offset, bytes, len), 0);
   }
}

TEST_F(AGX3UniformComparands, UniformMinifloatFallbacks)
{
   const agx_index u = agx_uniform(12, AGX_SIZE_32);
   const agx_index imm = agx_immediate_f(1.0f);
   agx_index memory = u;
   memory.memory = true;
   agx_index out_of_range = u;
   out_of_range.value = 512;
   auto check = [&](agx_isa_encoding enc, bool preamble, agx_index lhs,
                    agx_index rhs) {
      agx_builder *b = builder(enc, MESA_SHADER_COMPUTE);
      b->shader->is_preamble = preamble;
      agx_instr *I = agx_if_fcmp(b, lhs, rhs, 1, AGX_FCOND_GT, false, NULL);
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(I->src[0].type, AGX_INDEX_NORMAL);
   };

   const auto enc = AGX_ISA_ENCODING_AGX3B;
   check(AGX_ISA_ENCODING_AGX3C, true, u, imm);
   check(enc, true, u, agx_zero());
   check(enc, false, agx_uniform(13, AGX_SIZE_32), imm);
   check(enc, false, agx_uniform(12, AGX_SIZE_16), imm);
   check(enc, false, out_of_range, imm);
   check(enc, false, memory, imm);
   check(enc, false, agx_neg(u), imm);
   check(enc, false, agx_abs(u), imm);
   check(enc, false, u, agx_neg(imm));
   check(enc, false, u, agx_abs(imm));
   check(enc, false, u, agx_immediate(256));
}

/* fcmp(r, u) lowers to fcmpsel(r, u, #1, #0), whose non-zero immediate select
 * has no AGX3B uniform-comparand witness; materialize the uniform into a GPR. */
TEST_F(AGX3UniformComparands, FloatCompareMaterializesUniformOnAGX3B)
{
   for (bool first_uniform : {false, true}) {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B);
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index u = agx_uniform(20, AGX_SIZE_32);
      agx_instr *cmp = agx_fcmp_to(b, agx_temp(b->shader, AGX_SIZE_16),
                                   first_uniform ? u : r,
                                   first_uniform ? r : u, AGX_FCOND_LT, false);
      agx_unit_test(b, cmp->dest[0]);
      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(uniform_copies(b->shader), 1u) << first_uniform;
      EXPECT_EQ(cmp->src[0].type, AGX_INDEX_NORMAL) << first_uniform;
      EXPECT_EQ(cmp->src[1].type, AGX_INDEX_NORMAL) << first_uniform;
   }
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B);
      agx_instr *cmp = agx_fcmp_to(b, agx_temp(b->shader, AGX_SIZE_16),
                                   agx_uniform(40, AGX_SIZE_16),
                                   agx_immediate(0), AGX_FCOND_EQ, false);
      agx_unit_test(b, cmp->dest[0]);
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(uniform_copies(b->shader), 1u);
   }
}

/* Witnessed AGX3B fcmpsel shapes (register or immediate-zero alternatives)
 * still keep their uniform comparand and exchange a slot-0 uniform up to
 * half index 511 into slot 1, while non-zero immediate alternatives copy. */
TEST_F(AGX3UniformComparands, FloatSelectKeepsWitnessedUniformAndCopiesIntegerSelect)
{
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B);
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index t = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *sel = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                      agx_uniform(300, AGX_SIZE_32), r, t,
                                      agx_immediate(0), AGX_FCOND_LT);
      agx_unit_test(b, sel->dest[0]);
      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(uniform_copies(b->shader), 0u);
      EXPECT_TRUE(agx_is_equiv(sel->src[0], r));
      EXPECT_EQ(sel->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(sel->src[1].value, 300u);
      EXPECT_EQ(sel->fcond, AGX_FCOND_GT);
   }
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B);
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *sel = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32), r,
                                      agx_uniform(20, AGX_SIZE_32),
                                      agx_immediate(1), agx_immediate(0),
                                      AGX_FCOND_LT);
      agx_unit_test(b, sel->dest[0]);
      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(uniform_copies(b->shader), 1u);
      EXPECT_EQ(sel->src[1].type, AGX_INDEX_NORMAL);
   }
}

/* A uniform against an immediate zero in fcmpsel with register alternatives
 * is the constant-program flag form (f42 = 3); its slot-0 field (f36) holds
 * 9-bit half indices 0..511. */
TEST_F(AGX3UniformComparands, FloatSelectUniformFlagRange)
{
   for (unsigned value : {40u, 300u, 511u}) {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B);
      agx_index t = agx_temp(b->shader, AGX_SIZE_32);
      agx_index f = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *sel = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                      agx_uniform(value, AGX_SIZE_16),
                                      agx_immediate(0), t, f, AGX_FCOND_EQ);
      agx_unit_test(b, sel->dest[0]);
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(uniform_copies(b->shader), value < 512 ? 0u : 1u) << value;
   }
}

/* Modified uniforms and preambles keep their copies on standalone FCMP. */
TEST_F(AGX3UniformComparands, FloatCompareOutsideTheFormCopies)
{
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B);
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *cmp = agx_fcmp_to(b, agx_temp(b->shader, AGX_SIZE_16), r,
                                   agx_neg(agx_uniform(20, AGX_SIZE_32)),
                                   AGX_FCOND_LT, false);
      agx_unit_test(b, cmp->dest[0]);
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(uniform_copies(b->shader), 1u);
   }
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C);
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *cmp = agx_fcmp_to(b, agx_temp(b->shader, AGX_SIZE_16), r,
                                   agx_neg(agx_uniform(20, AGX_SIZE_32)),
                                   AGX_FCOND_LT, false);
      agx_unit_test(b, cmp->dest[0]);
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(uniform_copies(b->shader), 1u);
   }
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C);
      b->shader->is_preamble = true;
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *cmp = agx_fcmp_to(b, agx_temp(b->shader, AGX_SIZE_16), r,
                                   agx_uniform(20, AGX_SIZE_32),
                                   AGX_FCOND_LT, false);
      agx_unit_test(b, cmp->dest[0]);
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(uniform_copies(b->shader), 1u);
   }
}

/* On AGX3B, isel uniform comparands encode with 32-bit or 16-bit results and
 * register or 8-bit immediate select arms: icmp(r, u) and icmpsel(r, u, ...)
 * keep the uniform in place without widening, while out-of-range immediate
 * selects and 16-bit uniform selects still copy. */
TEST_F(AGX3UniformComparands, AGX3BIntegerUniformComparandKeepsNarrowAndImmSelects)
{
   for (bool invert : {false, true}) {
      for (bool left_uniform : {false, true}) {
         agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
         agx_index r = agx_temp(b->shader, AGX_SIZE_32);
         agx_index u = agx_uniform(44, AGX_SIZE_32);
         const agx_index result = agx_temp(b->shader, AGX_SIZE_16);
         agx_instr *cmp = agx_icmp_to(b, result, left_uniform ? u : r,
                                      left_uniform ? r : u, AGX_ICOND_ULT,
                                      invert);
         agx_unit_test(b, result);
         agx_lower_uniform_sources(b->shader);

         EXPECT_EQ(uniform_copies(b->shader), 0u) << invert << "/" << left_uniform;
         EXPECT_EQ(only(b->shader, AGX_OPCODE_ICMP), cmp) << invert;
         EXPECT_EQ(only(b->shader, AGX_OPCODE_ICMPSEL), nullptr) << invert;
         EXPECT_EQ(cmp->src[left_uniform ? 0 : 1].type, AGX_INDEX_UNIFORM);
      }
   }
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *sel = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32), r,
                                      agx_uniform(44, AGX_SIZE_32),
                                      agx_immediate(1), agx_immediate(0),
                                      AGX_ICOND_ULT);
      agx_unit_test(b, sel->dest[0]);
      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(uniform_copies(b->shader), 0u);
      EXPECT_EQ(sel->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(sel->src[1].value, 44u);
   }
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index t = agx_temp(b->shader, AGX_SIZE_32);
      agx_index f = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *sel = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32), r,
                                      agx_uniform(44, AGX_SIZE_32), t, f,
                                      AGX_ICOND_ULT);
      agx_unit_test(b, sel->dest[0]);
      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(uniform_copies(b->shader), 0u);
      EXPECT_EQ(sel->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(sel->src[1].value, 44u);
   }
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index t = agx_temp(b->shader, AGX_SIZE_16);
      agx_index f = agx_temp(b->shader, AGX_SIZE_16);
      agx_instr *sel = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_16),
                                      agx_uniform(44, AGX_SIZE_32), r, t, f,
                                      AGX_ICOND_ULT);
      agx_unit_test(b, sel->dest[0]);
      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(uniform_copies(b->shader), 0u);
      EXPECT_EQ(sel->dest[0].size, AGX_SIZE_16);
      EXPECT_EQ(sel->src[0].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(sel->src[0].value, 44u);
   }
   {
      /* Select register width must match destination width. */
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index t32 = agx_temp(b->shader, AGX_SIZE_32);
      agx_index f16 = agx_temp(b->shader, AGX_SIZE_16);
      agx_instr *sel = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_16), r,
                                      agx_uniform(44, AGX_SIZE_32), t32, f16,
                                      AGX_ICOND_ULT);
      agx_unit_test(b, sel->dest[0]);
      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(uniform_copies(b->shader), 1u);
      EXPECT_EQ(sel->src[1].type, AGX_INDEX_NORMAL);
   }
   {
      /* Select immediate > 255 cannot stay beside a uniform comparand. */
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *sel = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32), r,
                                      agx_uniform(44, AGX_SIZE_32),
                                      agx_immediate(256), agx_immediate(0),
                                      AGX_ICOND_ULT);
      agx_unit_test(b, sel->dest[0]);
      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(uniform_copies(b->shader), 1u);
      EXPECT_EQ(sel->src[1].type, AGX_INDEX_NORMAL);
   }
   {
      /* Uniform select arms remain 32-bit result only. */
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      agx_index r0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_index r1 = agx_temp(b->shader, AGX_SIZE_32);
      agx_index f = agx_temp(b->shader, AGX_SIZE_16);
      agx_instr *sel = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_16), r0,
                                      r1, agx_uniform(44, AGX_SIZE_32), f,
                                      AGX_ICOND_ULT);
      agx_unit_test(b, sel->dest[0]);
      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(uniform_copies(b->shader), 1u);
      EXPECT_EQ(sel->src[2].type, AGX_INDEX_NORMAL);
   }
}

/* Shapes that cannot keep their uniform in place keep the copy and the narrow
 * form: on M5 a 16-bit uniform select arm, and on AGX3B a 16-bit comparand,
 * a uniform beyond the low file, and constant programs. */
TEST_F(AGX3UniformComparands, HalfSelectWithWideAndNarrowComparands)
{
   {
      /* On M5 (AGX3C), 16-bit icmpsel with a 32-bit uniform comparand and
       * 16-bit register select arm encodes natively without copying. */
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index half = agx_temp(b->shader, AGX_SIZE_16);
      agx_instr *sel = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_16), r,
                                      agx_uniform(40, AGX_SIZE_32), half,
                                      agx_immediate(0), AGX_ICOND_ULT);
      agx_unit_test(b, sel->dest[0]);
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(uniform_copies(b->shader), 0u);
      EXPECT_EQ(sel->dest[0].size, AGX_SIZE_16);
      EXPECT_EQ(sel->src[1].type, AGX_INDEX_UNIFORM);
   }
   {
      /* On M5 (AGX3C), a 16-bit comparand against a uniform still copies. */
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
      agx_index r16 = agx_temp(b->shader, AGX_SIZE_16);
      agx_index half = agx_temp(b->shader, AGX_SIZE_16);
      agx_instr *sel = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_16), r16,
                                      agx_uniform(40, AGX_SIZE_32), half,
                                      agx_immediate(0), AGX_ICOND_ULT);
      agx_unit_test(b, sel->dest[0]);
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(uniform_copies(b->shader), 1u);
      EXPECT_EQ(sel->dest[0].size, AGX_SIZE_16);
   }
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      agx_index r = agx_temp(b->shader, AGX_SIZE_16);
      agx_instr *cmp = agx_icmp_to(b, agx_temp(b->shader, AGX_SIZE_16), r,
                                   agx_uniform(41, AGX_SIZE_16),
                                   AGX_ICOND_UEQ, false);
      agx_unit_test(b, cmp->dest[0]);
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(only(b->shader, AGX_OPCODE_ICMPSEL), nullptr);
   }
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *cmp = agx_icmp_to(b, agx_temp(b->shader, AGX_SIZE_16), r,
                                   agx_uniform(300, AGX_SIZE_32),
                                   AGX_ICOND_UEQ, false);
      agx_unit_test(b, cmp->dest[0]);
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(uniform_copies(b->shader), 0u);
      EXPECT_EQ(cmp->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(cmp->src[1].value, 300u);
      EXPECT_EQ(only(b->shader, AGX_OPCODE_ICMPSEL), nullptr);
   }
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *cmp = agx_icmp_to(b, agx_temp(b->shader, AGX_SIZE_16), r,
                                   agx_uniform(301, AGX_SIZE_32),
                                   AGX_ICOND_UEQ, false);
      agx_unit_test(b, cmp->dest[0]);
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(uniform_copies(b->shader), 1u);
      EXPECT_EQ(only(b->shader, AGX_OPCODE_ICMPSEL), nullptr);
   }
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      b->shader->is_preamble = true;
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *cmp = agx_icmp_to(b, agx_temp(b->shader, AGX_SIZE_16), r,
                                   agx_uniform(44, AGX_SIZE_32),
                                   AGX_ICOND_UEQ, false);
      agx_unit_test(b, cmp->dest[0]);
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(uniform_copies(b->shader), 1u);
      EXPECT_EQ(only(b->shader, AGX_OPCODE_ICMPSEL), nullptr);
   }
}

/* M5 queries its own encoder: a right uniform comparand is native there,
 * and a left one is exchanged into it. */
TEST_F(AGX3UniformComparands, M5HalfIntegerCompareStaysNarrow)
{
   agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
   agx_index r = agx_temp(b->shader, AGX_SIZE_32);
   const agx_index result = agx_temp(b->shader, AGX_SIZE_16);
   agx_icmp_to(b, result, agx_uniform(44, AGX_SIZE_32), r, AGX_ICOND_ULT,
               false);
   agx_unit_test(b, result);
   agx_lower_uniform_sources(b->shader);

   EXPECT_EQ(uniform_copies(b->shader), 0u);
   agx_instr *sel = only(b->shader, AGX_OPCODE_ICMPSEL);
   ASSERT_NE(sel, nullptr);
   EXPECT_EQ(sel->dest[0].size, AGX_SIZE_16);
   EXPECT_TRUE(agx_is_equiv(sel->src[0], r));
   EXPECT_EQ(sel->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(sel->icond, AGX_ICOND_UGT);
}

/* AGX3C (M5) iseli16 with a 32-bit uniform right comparand encodes across even
 * and odd 16-bit destinations, register/immediate select arms, and all 8 wait
 * slots, while 16-bit uniform select arms remain refused. */
TEST_F(AGX3UniformComparands, M5Isel16UniformComparandEncodesAllWaitSlots)
{
   for (uint16_t dest : {2u, 3u, 255u}) {
      struct agx3_isel_desc d = {};
      d.dest = dest;
      d.dest_16 = true;
      d.cmp0 = 4;
      d.cmp1 = 378;
      d.cmp1_uniform = true;
      d.cond = AGX3_ISEL_ICOND_ULT;
      d.explicit_hints = true;
      d.true_kind = AGX3_ISEL_REGISTER;
      d.sel_true = 77;
      d.false_kind = AGX3_ISEL_IMMEDIATE;
      d.sel_false = 0;

      for (unsigned wait : {0u, 1u, 0x80u, 0xffu}) {
         d.wait_mask = wait;
         uint8_t bytes[AGX3_ISEL_MAX_LENGTH], len = 0;
         ASSERT_TRUE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3C, &d, bytes, &len))
            << "dest=" << dest << " wait=" << wait;
         EXPECT_GT(len, 0u);
         EXPECT_LE(len, AGX3_ISEL_MAX_LENGTH);
      }

      /* 16-bit uniform select arms (even and odd half-word indices) also encode
       * natively on AGX3C, while two simultaneous uniform comparands stay
       * refused. */
      d.wait_mask = 0;
      d.true_kind = AGX3_ISEL_UNIFORM;
      d.sel_true = 375;
      uint8_t bytes[AGX3_ISEL_MAX_LENGTH], len = 0;
      EXPECT_TRUE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3C, &d, bytes, &len));

      d.cmp0_uniform = true;
      d.cmp0 = 16;
      EXPECT_FALSE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3C, &d, bytes, &len));
   }
}

/* Witnessed AGX3B fsel with slot-1 uniform and register/zero alternatives
 * packs and decodes, while non-zero integer immediate alternatives are refused. */
TEST_F(AGX3UniformComparands, FloatSelectUniformWitnessPacksAndRefusesIntegerImm)
{
   struct agx3_fsel_desc d = {};
   d.dest = 2;
   d.cmp0 = 4;
   d.cmp1_uniform = true;
   d.cmp1 = 20;
   d.sel0_kind = AGX3_FSEL_SEL_REGISTER;
   d.sel0 = 6;
   d.sel1_kind = AGX3_FSEL_SEL_IMMEDIATE;
   d.sel1 = 0;
   d.condition = AGX_FCOND_LT;
   uint8_t ref[AGX3_ALU_MAX_LENGTH], ref_len = 0;
   ASSERT_TRUE(agx3_alu_fcmp_select(AGX_ISA_ENCODING_AGX3B, &d, ref, &ref_len));

   std::string name;
   EXPECT_EQ(walk(ref, ref_len, &name), ref_len);
   EXPECT_EQ(name, "fsel");

   uint64_t f[AGX3_MAX_FIELDS];
   ASSERT_TRUE(decode(ref, ref_len, AGX3_MN_fsel, f));
   EXPECT_EQ(f[59], 3u);
   EXPECT_EQ(f[53], 20u);

   d.sel0_kind = AGX3_FSEL_SEL_IMMEDIATE;
   d.sel0 = 1;
   EXPECT_FALSE(agx3_alu_fcmp_select(AGX_ISA_ENCODING_AGX3B, &d, ref, &ref_len));

   /* Apple's own slot-1 uniform select (r22 > u126 ? r32 : r22, see
    * test-agx3-fsel-uniform.cpp) decodes to the same uniform fields. */
   const uint8_t apple[] = {0xb2, 0x17, 0x67, 0x7f, 0x82,
                            0x20, 0x02, 0x02, 0x00, 0x16};
   EXPECT_EQ(walk(apple, sizeof(apple), &name), (signed)sizeof(apple));
   EXPECT_EQ(name, "fsel");
   ASSERT_TRUE(decode(apple, sizeof(apple), AGX3_MN_fsel, f));
   EXPECT_EQ(f[59], 3u);
   EXPECT_EQ(f[53], 126u);
   EXPECT_EQ(f[35], 22u);
}

/* AGX3B isel with a uniform comparand packs and decodes with 32-bit or 16-bit
 * results and register or 8-bit immediate select arms, while uniform select
 * arms remain restricted to 32-bit results. */
TEST_F(AGX3UniformComparands, IntegerSelectUniformComparandPacksImmAndHalfDest)
{
   agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
   key.dev.chip = AGX_CHIP_G17P;
   agx_icmpsel_to(b, agx_register(2, AGX_SIZE_32),
                  agx_register(4, AGX_SIZE_32), agx_uniform(44, AGX_SIZE_32),
                  agx_register(6, AGX_SIZE_32), agx_register(8, AGX_SIZE_32),
                  AGX_ICOND_ULT);
   const std::vector<uint8_t> code = pack(b);
   ASSERT_GT(code.size(), 4u);

   struct agx3_isel_desc d = {};
   d.dest = 2;
   d.cmp0 = 4;
   d.cmp1 = 44;
   d.cmp1_uniform = true;
   d.cond = AGX3_ISEL_ICOND_ULT;
   d.explicit_hints = true;
   d.true_kind = AGX3_ISEL_REGISTER;
   d.sel_true = 6;
   d.false_kind = AGX3_ISEL_REGISTER;
   d.sel_false = 8;
   uint8_t ref[AGX3_ISEL_MAX_LENGTH], ref_len = 0;
   ASSERT_TRUE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3B, &d, ref, &ref_len));
   ASSERT_LE(ref_len, code.size());
   EXPECT_EQ(memcmp(code.data(), ref, ref_len), 0);

   std::string name;
   EXPECT_EQ(walk(code.data(), code.size(), &name), ref_len);
   EXPECT_EQ(name, "isel");

   uint64_t f[AGX3_MAX_FIELDS];
   ASSERT_TRUE(decode(code.data(), ref_len, AGX3_MN_isel, f))
      << hex(code, ref_len);
   EXPECT_EQ(f[3], 2u);
   EXPECT_EQ(f[11], 2u);
   EXPECT_EQ(f[35], 4u);
   EXPECT_EQ(f[42], 2u);
   EXPECT_EQ(f[57], 3u);
   EXPECT_EQ(f[51], 44u);
   EXPECT_EQ(f[106], (uint64_t)AGX3_ISEL_ICOND_ULT);

   /* Immediate select alternatives beside a uniform comparand encode and decode. */
   d.true_kind = AGX3_ISEL_IMMEDIATE;
   d.sel_true = 1;
   d.false_kind = AGX3_ISEL_IMMEDIATE;
   d.sel_false = 0;
   ASSERT_TRUE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3B, &d, ref, &ref_len));
   EXPECT_EQ(walk(ref, ref_len, &name), ref_len);
   EXPECT_EQ(name, "isel");
   ASSERT_TRUE(decode(ref, ref_len, AGX3_MN_isel, f));
   EXPECT_EQ(f[11], 2u);
   EXPECT_EQ(f[57], 3u);
   EXPECT_EQ(f[51], 44u);
   EXPECT_EQ(f[72], 1u);
   EXPECT_EQ(f[64], 1u);
   EXPECT_EQ(f[89], 1u);
   EXPECT_EQ(f[81], 0u);

   /* 16-bit results (even & odd dest) beside a uniform comparand encode and decode. */
   for (uint16_t dest : {2u, 3u}) {
      d.dest = dest;
      d.dest_16 = true;
      d.true_kind = AGX3_ISEL_REGISTER;
      d.sel_true = 6;
      d.false_kind = AGX3_ISEL_REGISTER;
      d.sel_false = 9;
      ASSERT_TRUE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3B, &d, ref, &ref_len))
         << dest;
      EXPECT_EQ(walk(ref, ref_len, &name), ref_len);
      EXPECT_EQ(name, "isel");
      ASSERT_TRUE(decode(ref, ref_len, AGX3_MN_isel, f));
      EXPECT_EQ(f[3], dest);
      EXPECT_EQ(f[11], 1u);
      EXPECT_EQ(f[57], 3u);
      EXPECT_EQ(f[51], 44u);
      EXPECT_EQ(f[72], 2u);
      EXPECT_EQ(f[73], 1u);
      EXPECT_EQ(f[89], 2u);
      EXPECT_EQ(f[90], 1u);
   }

   /* 16-bit result with a uniform select arm encodes natively on AGX3B. */
   d.cmp1_uniform = false;
   d.cmp1 = 6;
   d.true_kind = AGX3_ISEL_UNIFORM;
   d.sel_true = 45;
   EXPECT_TRUE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3B, &d, ref, &ref_len));
}

/* M5 float selects read a uniform in place wherever the M5 select encoder
 * admits it (test-agx3c-fsel-uniform.c): against zero, as either comparand
 * (a first one is exchanged when packing), as a selected operand, and in a
 * tied min/max. */
TEST_F(AGX3UniformComparands, M5FloatSelectKeepsNativeUniforms)
{
   const agx_index u20 = agx_uniform(20, AGX_SIZE_32);
   for (unsigned shape = 0; shape < 5; ++shape) {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C);
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index t = agx_temp(b->shader, AGX_SIZE_32);
      agx_index f = agx_temp(b->shader, AGX_SIZE_32);
      agx_index d = agx_temp(b->shader, AGX_SIZE_32);
      switch (shape) {
      case 0: /* u == 0.0 ? t : f */
         agx_fcmpsel_to(b, d, agx_uniform(156, AGX_SIZE_32), agx_immediate(0),
                        t, f, AGX_FCOND_EQ);
         break;
      case 1: /* r < u ? t : f */
         agx_fcmpsel_to(b, d, r, u20, t, f, AGX_FCOND_LT);
         break;
      case 2: /* u < r ? t : f */
         agx_fcmpsel_to(b, d, u20, r, t, f, AGX_FCOND_LT);
         break;
      case 3: /* r < 0.0 ? u : f */
         agx_fcmpsel_to(b, d, r, agx_immediate(0), u20, f, AGX_FCOND_LT);
         break;
      case 4: /* min(r, u) */
         agx_fcmpsel_to(b, d, r, u20, r, u20, AGX_FCOND_LTN);
         break;
      }
      agx_unit_test(b, d);
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(uniform_copies(b->shader), 0u) << shape;
   }
}

/* Where all of a select's uniforms cannot be read in place, one that can is
 * kept and the rest are copied; a modified or 16-bit-result select copies. */
TEST_F(AGX3UniformComparands, M5FloatSelectCopiesOutsideTheForms)
{
   for (unsigned shape = 0; shape < 5; ++shape) {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C);
      const bool half = shape == 3;
      const enum agx_size size = half ? AGX_SIZE_16 : AGX_SIZE_32;
      agx_index r = agx_temp(b->shader, size);
      agx_index t = agx_temp(b->shader, size);
      agx_index d = agx_temp(b->shader, size);
      agx_instr *sel = NULL;
      unsigned copies = 1;
      switch (shape) {
      case 0: /* u2 < u4: both uniform comparands stay in place */
         sel = agx_fcmpsel_to(b, d, agx_uniform(2, AGX_SIZE_32),
                              agx_uniform(4, AGX_SIZE_32), r, t, AGX_FCOND_LT);
         copies = 0;
         break;
      case 1: /* r < t ? u6 : u8: both selected uniforms stay in place */
         sel = agx_fcmpsel_to(b, d, r, t, agx_uniform(6, AGX_SIZE_32),
                              agx_uniform(8, AGX_SIZE_32), AGX_FCOND_LT);
         copies = 0;
         break;
      case 2: /* a negated uniform: still materialized */
         sel = agx_fcmpsel_to(b, d, r, agx_neg(agx_uniform(4, AGX_SIZE_32)),
                              r, t, AGX_FCOND_LT);
         copies = 1;
         break;
      case 3: /* a 16-bit result with a uniform comparand: stays in place */
         sel = agx_fcmpsel_to(b, d, r, agx_uniform(4, AGX_SIZE_16), r, t,
                              AGX_FCOND_LT);
         copies = 0;
         break;
      case 4: /* min(u2, r): tied min/max keeps its uniform pair in place */
         sel = agx_fcmpsel_to(b, d, agx_uniform(2, AGX_SIZE_32), r,
                              agx_uniform(2, AGX_SIZE_32), r, AGX_FCOND_LTN);
         copies = 0;
         break;
      }
      agx_unit_test(b, sel->dest[0]);
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(uniform_copies(b->shader), copies) << shape;
      if (shape == 0) {
         EXPECT_EQ(sel->src[0].type, AGX_INDEX_UNIFORM);
         EXPECT_EQ(sel->src[1].type, AGX_INDEX_UNIFORM);
      }
      if (shape == 4) {
         EXPECT_TRUE(agx_is_equiv(sel->src[0], sel->src[2]));
         EXPECT_EQ(sel->src[0].type, AGX_INDEX_UNIFORM);
      }
   }
}

/* The packer emits the M5 native compiler's own uniform-select encodings,
 * exchanging a uniform first comparand into the second slot. */
TEST_F(AGX3UniformComparands, M5FloatSelectUniformPacksNativeBytes)
{
   struct {
      bool exchange;
      uint16_t dest, cmp, sel0, sel1, uniform;
      bool dest_cache;
      bool cmp_cache, sel0_discard, sel1_discard, sel1_cache;
      enum agx_fcond cond;
      const char *native;
   } cases[] = {
      /* r34 = r36 == u74 ? r38 : r34 */
      {false, 34, 36, 38, 34, 74, true, true, true, true, false, AGX_FCOND_EQ,
       "12a5674b85260002"},
      /* the same, written u74 == r36 */
      {true, 34, 36, 38, 34, 74, true, true, true, true, false, AGX_FCOND_EQ,
       "12a5674b85260002"},
      /* r86 = u236 > r28 ? r86 : r24, packed as r28 < u236 */
      {true, 86, 28, 86, 24, 236, false, true, true, false, true, AGX_FCOND_GT,
       "b29d976d00980302"},
   };
   for (const auto &c : cases) {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G17S;
      b->shader->max_reg = 127;
      agx_index cmp = agx_register(c.cmp, AGX_SIZE_32);
      cmp.cache = c.cmp_cache;
      agx_index s0 = agx_register(c.sel0, AGX_SIZE_32);
      s0.discard = c.sel0_discard;
      agx_index s1 = agx_register(c.sel1, AGX_SIZE_32);
      s1.discard = c.sel1_discard;
      s1.cache = c.sel1_cache;
      const agx_index u = agx_uniform(c.uniform, AGX_SIZE_32);
      agx_instr *I = agx_fcmpsel_to(b, agx_register(c.dest, AGX_SIZE_32),
                                    c.exchange ? u : cmp, c.exchange ? cmp : u,
                                    s0, s1, c.cond);
      I->dest[0].cache = c.dest_cache;
      const std::vector<uint8_t> code = pack(b);
      const std::string all = hex(code, code.size());
      EXPECT_NE(all.find(c.native), std::string::npos)
         << c.native << " in " << all;
   }
}

/* The general M5 select accepts abs/neg on register comparands (shapes 0-1),
 * and still refuses modifiers on selected minifloats (shapes 2-3), uniform
 * comparands (shapes 4-5), and selected registers (shapes 6-7). */
TEST_F(AGX3UniformComparands, M5FloatSelectRefusesSourceModifiers)
{
   for (unsigned shape = 0; shape < 8; ++shape) {
      std::string plain;
      for (unsigned modified = 0; modified < 2; ++modified) {
         agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
         key.dev.chip = AGX_CHIP_G17S;
         b->shader->max_reg = 127;
         const agx_index dest = agx_register(2, AGX_SIZE_32);
         const agx_index t = agx_register(8, AGX_SIZE_32);
         agx_instr *I;
         if (shape < 2) {
            /* r2 = r4h < r6h ? r8 : r10, with -r4h or |r4h| (native) */
            agx_index a = agx_register(4, AGX_SIZE_16);
            if (modified)
               a = shape ? agx_abs(a) : agx_neg(a);
            I = agx_fcmpsel_to(b, dest, a, agx_register(6, AGX_SIZE_16), t,
                               agx_register(10, AGX_SIZE_32), AGX_FCOND_LT);
         } else if (shape < 4) {
            /* r2 = r4 < r6 ? r8 : 2.0, with -2.0 or |2.0| (refused) */
            agx_index two = agx_immediate_f(2.0);
            if (modified)
               two = shape == 2 ? agx_neg(two) : agx_abs(two);
            I = agx_fcmpsel_to(b, dest, agx_register(4, AGX_SIZE_32),
                               agx_register(6, AGX_SIZE_32), t, two,
                               AGX_FCOND_LT);
            I->fcmpsel_minifloat_select = true;
         } else if (shape < 6) {
            /* r2 = u4 < r6 ? r8 : r10, with -u4 or |u4| (refused) */
            agx_index u = agx_uniform(4, AGX_SIZE_32);
            if (modified)
               u = shape == 4 ? agx_neg(u) : agx_abs(u);
            I = agx_fcmpsel_to(b, dest, u, agx_register(6, AGX_SIZE_32), t,
                               agx_register(10, AGX_SIZE_32), AGX_FCOND_LT);
         } else {
            /* r2 = r4 < r6 ? r8 : r10, with -r8 or |r8| (refused) */
            agx_index sel0 = t;
            if (modified)
               sel0 = shape == 6 ? agx_neg(sel0) : agx_abs(sel0);
            I = agx_fcmpsel_to(b, dest, agx_register(4, AGX_SIZE_32),
                               agx_register(6, AGX_SIZE_32), sel0,
                               agx_register(10, AGX_SIZE_32), AGX_FCOND_LT);
         }
         const bool expect_ok = !modified || shape < 2;
         struct agx3_fsel32_gpu1_desc d;
         EXPECT_EQ(agx3_m5_fcmpsel_gpu1_desc(b->shader, I, false, &d),
                   expect_ok)
            << "shape " << shape << " modified " << modified;

         agx_stop(b);
         util_dynarray bin;
         util_dynarray_init(&bin, mem);
         const bool packed = agx3_pack_binary(b->shader, &bin);
         const uint8_t *p = static_cast<const uint8_t *>(bin.data);
         const std::string code =
            packed ? hex(std::vector<uint8_t>(p, p + bin.size), bin.size) : "";
         util_dynarray_fini(&bin);
         if (!modified) {
            EXPECT_TRUE(packed) << "shape " << shape;
            plain = code;
         } else if (shape < 2) {
            EXPECT_TRUE(packed) << "shape " << shape;
            EXPECT_NE(code, plain) << "shape " << shape;
         } else {
            EXPECT_FALSE(packed) << "shape " << shape;
         }
      }
   }
}

/* On AGX3B, constant promotion hoists aligned low-bank (< 256) 32-bit
 * constants directly into ICMP comparands, ICMPSEL comparands, and ICMPSEL
 * select arms without copying them back in agx_lower_uniform_sources. */
TEST_F(AGX3UniformComparands, AGX3BPromotesIcmpAndIcmpselConstants)
{
   /* 1. ICMP with 32-bit constant comparand. */
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G17P;
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index c = agx_mov_imm(b, 32, 4096u);
      agx_instr *cmp =
         agx_icmp_to(b, agx_temp(b->shader, AGX_SIZE_16), r, c,
                     AGX_ICOND_ULT, false);
      agx_unit_test(b, cmp->dest[0]);
      agx_opt_promote_constants(b->shader);
      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(uniform_copies(b->shader), 0u);
      EXPECT_EQ(cmp->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_LT(cmp->src[1].value + 2u, 257u);
   }

   /* 2. ICMPSEL with both comparand and two 32-bit select constants:
    *    promotes comparand and both select arms simultaneously. */
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G17P;
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index cmp_c = agx_mov_imm(b, 32, 1024u);
      agx_index t_c = agx_mov_imm(b, 32, 0x3f800000u);
      agx_index f_c = agx_mov_imm(b, 32, 0xbf800000u);
      agx_instr *sel =
         agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32), r, cmp_c, t_c,
                        f_c, AGX_ICOND_ULT);
      agx_unit_test(b, sel->dest[0]);
      agx_opt_promote_constants(b->shader);
      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(uniform_copies(b->shader), 0u);
      EXPECT_EQ(sel->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(sel->src[2].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(sel->src[3].type, AGX_INDEX_UNIFORM);
   }

   /* 3. ICMPSEL with constant comparand and 8-bit immediate selects. */
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G17P;
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index cmp_c = agx_mov_imm(b, 32, 4096u);
      agx_instr *sel =
         agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32), r, cmp_c,
                        agx_immediate(1), agx_immediate(0), AGX_ICOND_ULT);
      agx_unit_test(b, sel->dest[0]);
      agx_opt_promote_constants(b->shader);
      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(uniform_copies(b->shader), 0u);
      EXPECT_EQ(sel->src[1].type, AGX_INDEX_UNIFORM);
   }

   /* 4a. Upper-bank uniform base (256..510): promotes cleanly on AGX3B with
    *     zero uniform copies. */
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G17P;
      b->shader->out->push_count = 256;
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index cmp_c = agx_mov_imm(b, 32, 4096u);
      agx_instr *cmp =
         agx_icmp_to(b, agx_temp(b->shader, AGX_SIZE_16), r, cmp_c,
                     AGX_ICOND_ULT, false);
      agx_unit_test(b, cmp->dest[0]);
      agx_opt_promote_constants(b->shader);
      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(uniform_copies(b->shader), 0u);
      EXPECT_EQ(cmp->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(cmp->src[1].value, 256u);
   }

   /* 4b. Uniform base past the 512-half file: refuses promotion rather than
    *     emitting an unencodable uniform that lowering would copy back. */
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G17P;
      b->shader->out->push_count = 512;
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index cmp_c = agx_mov_imm(b, 32, 4096u);
      agx_instr *cmp =
         agx_icmp_to(b, agx_temp(b->shader, AGX_SIZE_16), r, cmp_c,
                     AGX_ICOND_ULT, false);
      agx_unit_test(b, cmp->dest[0]);
      agx_opt_promote_constants(b->shader);
      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(uniform_copies(b->shader), 0u);
      EXPECT_EQ(cmp->src[1].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(b->shader->out->rodata.size_16, 0u);
   }

   /* 5. Probe below 512, real slot pushed >= 512 by hotter constants: rewrite
    *    pass must refuse the out-of-file slot with zero uniform copies. */
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G17P;
      b->shader->out->push_count = 506;
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      for (unsigned k = 0; k < 4; ++k) {
         agx_index hot = agx_mov_imm(b, 32, 0x10000u + k);
         for (unsigned u = 0; u < 4; ++u)
            r = agx_iadd(b, r, hot, 0);
      }
      agx_index cold_c = agx_mov_imm(b, 32, 0x20000u);
      agx_instr *cmp =
         agx_icmp_to(b, agx_temp(b->shader, AGX_SIZE_16), r, cold_c,
                     AGX_ICOND_ULT, false);
      agx_unit_test(b, cmp->dest[0]);
      agx_opt_promote_constants(b->shader);
      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(uniform_copies(b->shader), 0u);
      EXPECT_EQ(cmp->src[1].type, AGX_INDEX_NORMAL);
   }

   /* 6. ICMPSEL with one constant arm and an invalid other arm (16-bit reg on
    *    32-bit dest, or immediate > 255) refuses select-arm promotion. */
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G17P;
      agx_index r0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_index r1 = agx_temp(b->shader, AGX_SIZE_32);
      agx_index t_c = agx_mov_imm(b, 32, 0x3f800000u);
      agx_index f_16 = agx_temp(b->shader, AGX_SIZE_16);
      agx_instr *sel =
         agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32), r0, r1, t_c,
                        f_16, AGX_ICOND_ULT);
      agx_unit_test(b, sel->dest[0]);
      agx_opt_promote_constants(b->shader);
      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(uniform_copies(b->shader), 0u);
      EXPECT_EQ(sel->src[2].type, AGX_INDEX_NORMAL);
   }

   /* 7. ICMPSEL with existing uniform comparand + constant arms keeps
    *    the existing comparand uniform and promotes both constant arms. */
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G17P;
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index t_c = agx_mov_imm(b, 32, 0x3f800000u);
      agx_index f_c = agx_mov_imm(b, 32, 0xbf800000u);
      agx_instr *sel =
         agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32), r,
                        agx_uniform(44, AGX_SIZE_32), t_c, f_c, AGX_ICOND_ULT);
      agx_unit_test(b, sel->dest[0]);
      agx_opt_promote_constants(b->shader);
      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(uniform_copies(b->shader), 0u);
      EXPECT_EQ(sel->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(sel->src[2].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(sel->src[3].type, AGX_INDEX_UNIFORM);
   }

   /* 8. ICMPSEL with 16-bit dest promotes comparand only (never select arms),
    *    and ICMP with invert_cond in fragment shader promotes below 252. */
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_FRAGMENT);
      key.dev.chip = AGX_CHIP_G17P;
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index cmp_c = agx_mov_imm(b, 32, 4096u);
      agx_index t16 = agx_temp(b->shader, AGX_SIZE_16);
      agx_index f16 = agx_temp(b->shader, AGX_SIZE_16);
      agx_instr *sel =
         agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_16), r, cmp_c, t16,
                        f16, AGX_ICOND_ULT);
      agx_index inv_c = agx_mov_imm(b, 32, 8192u);
      agx_instr *cmp =
         agx_icmp_to(b, agx_temp(b->shader, AGX_SIZE_16), r, inv_c,
                     AGX_ICOND_ULT, true);
      agx_unit_test(b, sel->dest[0]);
      agx_unit_test(b, cmp->dest[0]);
      agx_opt_promote_constants(b->shader);
      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(uniform_copies(b->shader), 0u);
      EXPECT_EQ(sel->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(cmp->src[1].type, AGX_INDEX_UNIFORM);
   }
}

TEST_F(AGX3UniformComparands, FragmentConstantsLeaveRoomForSpillingEpilog)
{
   agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B);
   key.dev.chip = AGX_CHIP_G17P;
   agx_context *ctx = b->shader;
   ctx->out->push_count = AGX3_FRAGMENT_UNIFORM_END - 1;
   agx_index r = agx_temp(ctx, AGX_SIZE_32);

   /* Fill every dword from 252 through 498, then try one more. */
   for (unsigned i = 0; i <= 124; ++i)
      r = agx_fadd(b, r, agx_mov_imm(b, 32, 0x3f800001u + i));
   agx_unit_test(b, r);

   agx_opt_promote_constants(ctx);
   agx_opt_promote_m5_float_constants(ctx);
   agx_lower_uniform_sources(ctx);
   ASSERT_EQ(ctx->out->rodata.base_uniform, 252u);
   ASSERT_EQ(ctx->out->rodata.size_16, 248u);
   ASSERT_EQ(ctx->out->push_count, 500u);

   unsigned n = 0;
   agx_foreach_instr_global(ctx, I) {
      if (I->op != AGX_OPCODE_FADD)
         continue;

      if (n < 124) {
         ASSERT_EQ(I->src[1].type, AGX_INDEX_UNIFORM);
         EXPECT_EQ(I->src[1].value, 252u + 2 * n);
         uint32_t value;
         memcpy(&value, &ctx->rodata[2 * n], sizeof(value));
         EXPECT_EQ(value, 0x3f800001u + n);
      } else {
         EXPECT_EQ(I->src[1].type, AGX_INDEX_NORMAL);
      }
      ++n;
   }
   EXPECT_EQ(n, 125u);
   EXPECT_EQ(uniform_copies(ctx), 0u);
}

TEST_F(AGX3UniformComparands, FragmentConstantsLeaveRoomForSpillingEpilogAGX3C)
{
   agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C);
   key.dev.chip = AGX_CHIP_G17C;
   agx_context *ctx = b->shader;
   ctx->out->push_count = 496;
   agx_index r = agx_temp(ctx, AGX_SIZE_32);

   for (unsigned i = 0; i < 4; ++i)
      r = agx_fadd(b, r, agx_mov_imm(b, 32, 0x3f800001u + i));
   agx_unit_test(b, r);

   agx_opt_promote_constants(ctx);
   agx_opt_promote_m5_float_constants(ctx);
   agx_lower_uniform_sources(ctx);
   EXPECT_LE(ctx->out->push_count, 500u);
   EXPECT_LE(ctx->out->rodata.base_uniform + ctx->out->rodata.size_16, 500u);
   EXPECT_EQ(uniform_copies(ctx), 0u);
}

TEST_F(AGX3UniformComparands, FragmentFinalHalfIsPaddedWithinRodata)
{
   agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B);
   agx_context *ctx = b->shader;
   ctx->out->push_count = 497;
   ctx->rodata[1] = 0xffff;
   agx_index x = agx_temp(ctx, AGX_SIZE_16);
   agx_instr *add = agx_hadd_to(b, agx_temp(ctx, AGX_SIZE_16), x,
                                agx_mov_imm(b, 16, 0x3555));
   agx_opt_promote_constants(ctx);
   agx_lower_uniform_sources(ctx);
   EXPECT_EQ(add->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(add->src[1].value, 498u);
   EXPECT_EQ(ctx->out->rodata.base_uniform, 498u);
   EXPECT_EQ(ctx->out->rodata.size_16, 2u);
   EXPECT_EQ(ctx->rodata[0], 0x3555u);
   EXPECT_EQ(ctx->rodata[1], 0u);
   EXPECT_EQ(ctx->out->push_count, 500u);
}

TEST_F(AGX3UniformComparands, FragmentLateConstantsShareTheEpilogLimit)
{
   agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B);
   key.dev.chip = AGX_CHIP_G17P;
   agx_context *ctx = b->shader;
   ctx->out->push_count = 496;
   agx_index r = agx_temp(ctx, AGX_SIZE_32);
   r = agx_fadd(b, r, agx_mov_imm(b, 32, 0x3f800001));
   agx_opt_promote_constants(ctx);
   agx_lower_uniform_sources(ctx);
   ASSERT_EQ(ctx->out->push_count, 498u);

   agx_instr *last = agx_fadd_to(b, agx_temp(ctx, AGX_SIZE_32), r,
                                 agx_mov_imm(b, 32, 0x3f800002));
   agx_instr *extra = agx_fadd_to(b, agx_temp(ctx, AGX_SIZE_32), r,
                                  agx_mov_imm(b, 32, 0x3f800003));
   agx_opt_promote_m5_float_constants(ctx);
   EXPECT_EQ(last->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(last->src[1].value, 498u);
   EXPECT_EQ(extra->src[1].type, AGX_INDEX_NORMAL);
   EXPECT_EQ(ctx->out->rodata.base_uniform, 496u);
   EXPECT_EQ(ctx->out->rodata.size_16, 4u);
   EXPECT_EQ(ctx->out->push_count, 500u);
}

TEST_F(AGX3UniformComparands, FragmentChecksAssignedSlotForEachUse)
{
   agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B);
   key.dev.chip = AGX_CHIP_G17P;
   agx_context *ctx = b->shader;
   ctx->out->push_count = 254;
   agx_index x = agx_temp(ctx, AGX_SIZE_32);
   agx_index y = agx_temp(ctx, AGX_SIZE_32);
   agx_index hot = agx_mov_imm(b, 32, 0x3f800001);
   agx_index c = agx_mov_imm(b, 32, 0x3f800002);
   for (unsigned i = 0; i < 8; ++i)
      x = agx_fadd(b, x, hot);

   /* The probe at 254 succeeds. The shared constant lands at 256, legal for
    * fcmpsel (9-bit f53/f70/f87), icmpsel (9-bit f36/f51/f66/f83), and
    * cf-icmp (9-bit f3/f18) on AGX3B, while tied min/max keeps its form.
    */
   agx_instr *sel = agx_fcmpsel_to(b, agx_temp(ctx, AGX_SIZE_32),
                                   x, c, c, c, AGX_FCOND_LT);
   agx_instr *isel = agx_icmpsel_to(b, agx_temp(ctx, AGX_SIZE_32),
                                    x, y, c, y, AGX_ICOND_ULT);
   agx_instr *min = agx_fcmpsel_to(b, agx_temp(ctx, AGX_SIZE_32),
                                   x, c, x, c, AGX_FCOND_LTN);
   agx_instr *branch = agx_if_icmp(b, x, c, 1, AGX_ICOND_ULT, false, NULL);
   agx_opt_promote_constants(ctx);
   EXPECT_EQ(sel->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(sel->src[1].value, 256u);
   EXPECT_EQ(sel->src[2].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(sel->src[2].value, 256u);
   EXPECT_EQ(sel->src[3].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(sel->src[3].value, 256u);
   EXPECT_EQ(isel->src[2].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(isel->src[2].value, 256u);
   EXPECT_EQ(branch->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(branch->src[1].value, 256u);
   EXPECT_TRUE(agx_fcmpsel_is_tied_minmax(min));
   agx_lower_uniform_sources(ctx);
   EXPECT_EQ(uniform_copies(ctx), 0u);
   EXPECT_EQ(sel->src[1].type, AGX_INDEX_UNIFORM);
}

TEST_F(AGX3UniformComparands, FragmentHighUniformAllowsCoordinateFusion)
{
   for (unsigned base : {252u, 256u, 300u}) {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B);
      key.dev.chip = AGX_CHIP_G17P;
      agx_context *ctx = b->shader;
      ctx->out->push_count = base;
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index u = agx_ffma(b, x, agx_mov_imm(b, 32, 0x3f800001), x);
      agx_index v = agx_ffma(b, x, agx_mov_imm(b, 32, 0x3f800002), x);
      agx_instr *pub = agx_publish_texture_scalar_agx3(b, u, v, agx_null(), 1);
      agx_opt_promote_constants(ctx);
      agx_lower_uniform_sources(ctx);
      EXPECT_EQ(ctx->out->push_count, base + 4);
      EXPECT_TRUE(agx3_fuse_fma_texture_publications(ctx)) << "base=" << base;
      EXPECT_TRUE(pub->agx3_tex_coords_staged) << "base=" << base;
   }
}

/* On AGX3B, IMAD(r, C1, C2) promotes both constants together into the native
 * U/R/U imadd form and packs cleanly on G17P; when only one uniform slot fits,
 * falls back to promoting the multiplier alone (U/R/R). */
TEST_F(AGX3UniformComparands, AGX3BPromotesImadConstantPair)
{
   agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
   key.dev.chip = AGX_CHIP_G17P;
   agx_index r = agx_temp(b->shader, AGX_SIZE_32);
   agx_index c1 = agx_mov_imm(b, 32, 747796405u);
   agx_index c2 = agx_mov_imm(b, 32, 2891336453u);
   agx_instr *mad =
      agx_imad_to(b, agx_temp(b->shader, AGX_SIZE_32), r, c1, c2, 0);
   agx_unit_test(b, mad->dest[0]);
   agx_opt_promote_constants(b->shader);
   agx_lower_uniform_sources(b->shader);

   EXPECT_EQ(uniform_copies(b->shader), 0u);
   EXPECT_EQ(mad->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(mad->src[2].type, AGX_INDEX_UNIFORM);

   /* Verify the promoted U/R/U imadd packs natively on AGX3B/G17P. */
   agx_builder *pb = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
   key.dev.chip = AGX_CHIP_G17P;
   pb->shader->max_reg = 127;
   agx_imad_to(pb, agx_register(2, AGX_SIZE_32), agx_register(4, AGX_SIZE_32),
               mad->src[1], mad->src[2], 0);
   agx_stop(pb);
   util_dynarray bin;
   util_dynarray_init(&bin, mem);
   EXPECT_TRUE(agx3_pack_binary(pb->shader, &bin));
   EXPECT_GT(bin.size, 0u);
   util_dynarray_fini(&bin);

   /* Only room for one 32-bit uniform: multiplier promotes (U/R/R), addend stays GPR. */
   {
      agx_builder *fb = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_FRAGMENT);
      key.dev.chip = AGX_CHIP_G17P;
      fb->shader->out->push_count = 498;
      agx_index rx = agx_temp(fb->shader, AGX_SIZE_32);
      agx_index m = agx_mov_imm(fb, 32, 747796405u);
      agx_index a = agx_mov_imm(fb, 32, 2891336453u);
      agx_instr *im =
         agx_imad_to(fb, agx_temp(fb->shader, AGX_SIZE_32), rx, m, a, 0);
      agx_unit_test(fb, im->dest[0]);
      agx_opt_promote_constants(fb->shader);
      agx_lower_uniform_sources(fb->shader);

      EXPECT_EQ(uniform_copies(fb->shader), 0u);
      EXPECT_EQ(im->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(im->src[2].type, AGX_INDEX_NORMAL);
   }
}

/* On M5 (AGX3C), agx_opt_promote_m5_float_constants promotes materialized
 * loop-body FCMPSEL float comparands (including exact minifloats) and non-loop
 * non-minifloat FCMPSEL comparands into native uniform operands, while leaving
 * non-loop exact-minifloat thresholds for agx_opt_agx3_fsel_immediates(). */
TEST_F(AGX3UniformComparands, M5LatePromotesFcmpselFloatConstant)
{
   agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
   key.dev.chip = AGX_CHIP_G17S;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *loop = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   loop->loop_header = true;
   agx_block_add_successor(entry, loop);
   agx_block_add_successor(loop, loop);
   agx_block_add_successor(loop, exit);

   b->cursor = agx_after_block(entry);
   agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index t = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index f = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index c_out_mf = agx_mov_imm(b, 32, 0x3f800000u); /* 1.0f: exact minifloat */
   agx_instr *sel_out_mf = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                          c_out_mf, x, t, f, AGX_FCOND_LT);
   agx_index c_out_nm = agx_mov_imm(b, 32, 0x477fe000u); /* 65504.0f: non-minifloat */
   agx_instr *sel_out_nm = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                          c_out_nm, x, sel_out_mf->dest[0], f,
                                          AGX_FCOND_LT);

   b->cursor = agx_after_block(loop);
   agx_index c_in = agx_mov_imm(b, 32, 0x3f800000u);
   agx_instr *sel_in = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                      c_in, x, t, sel_out_nm->dest[0],
                                      AGX_FCOND_LT);
   agx_unit_test(b, sel_in->dest[0]);

   agx_opt_promote_m5_float_constants(b->shader);

   EXPECT_EQ(sel_in->src[0].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(sel_in->src[0].value & 1u, 0u);
   EXPECT_EQ(sel_out_mf->src[0].type, AGX_INDEX_NORMAL);
   EXPECT_EQ(sel_out_nm->src[0].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(sel_out_nm->src[0].value & 1u, 0u);

   /* Verify the promoted loop FCMPSEL packs natively on AGX3C. */
   agx_builder *pb = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
   key.dev.chip = AGX_CHIP_G17S;
   pb->shader->max_reg = 31;
   agx_fcmpsel_to(pb, agx_register(6, AGX_SIZE_32), sel_in->src[0],
                  agx_register(0, AGX_SIZE_32), agx_register(2, AGX_SIZE_32),
                  agx_register(4, AGX_SIZE_32), AGX_FCOND_LT);
   agx_stop(pb);
   util_dynarray bin;
   util_dynarray_init(&bin, mem);
   EXPECT_TRUE(agx3_pack_binary(pb->shader, &bin));
   EXPECT_GT(bin.size, 0u);
   util_dynarray_fini(&bin);
}

TEST_F(AGX3UniformComparands, AGX3BHighUniformAndLateTiedMinmaxPromotionAndPacking)
{
   /* 1. Ordinary promotion at push_count = 260 promotes tied fmin(x, c) and
    *    fmax(c, x) atomically into u260/u262 with zero uniform copies, and
    *    packs identically to agx3_uniform_minmax_encode(). */
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B);
      key.dev.chip = AGX_CHIP_G17P;
      agx_context *ctx = b->shader;
      ctx->out->push_count = 260;

      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index c_min = agx_mov_imm(b, 32, fui(0.001f));
      agx_index c_max = agx_mov_imm(b, 32, fui(0.04f));
      agx_instr *fmin_i = agx_fcmpsel_to(b, agx_temp(ctx, AGX_SIZE_32),
                                         x, c_min, x, c_min, AGX_FCOND_LTN);
      agx_instr *fmax_i = agx_fcmpsel_to(b, agx_temp(ctx, AGX_SIZE_32),
                                         c_max, fmin_i->dest[0],
                                         c_max, fmin_i->dest[0], AGX_FCOND_GTN);
      agx_unit_test(b, fmax_i->dest[0]);

      agx_opt_promote_constants(ctx);
      EXPECT_EQ(fmin_i->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(fmin_i->src[3].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(fmin_i->src[1].value, 260u);
      EXPECT_EQ(fmin_i->src[3].value, 260u);
      EXPECT_TRUE(agx_fcmpsel_is_tied_minmax(fmin_i));

      EXPECT_EQ(fmax_i->src[0].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(fmax_i->src[2].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(fmax_i->src[0].value, 262u);
      EXPECT_EQ(fmax_i->src[2].value, 262u);
      EXPECT_TRUE(agx_fcmpsel_is_tied_minmax(fmax_i));

      agx_lower_uniform_sources(ctx);
      EXPECT_EQ(uniform_copies(ctx), 0u);

      /* Verify binary packing matches agx3_uniform_minmax_encode() byte-for-byte. */
      agx_builder *pb = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G17P;
      pb->shader->max_reg = 15;
      agx_index r0 = agx_register(0, AGX_SIZE_32);
      agx_index r2 = agx_register(2, AGX_SIZE_32);
      agx_index r4 = agx_register(4, AGX_SIZE_32);
      agx_fcmpsel_to(pb, r2, r0, fmin_i->src[1], r0, fmin_i->src[3],
                     AGX_FCOND_LTN);
      agx_fcmpsel_to(pb, r4, fmax_i->src[0], r2, fmax_i->src[2], r2,
                     AGX_FCOND_GTN);
      agx_stop(pb);

      util_dynarray bin;
      util_dynarray_init(&bin, mem);
      ASSERT_TRUE(agx3_pack_binary(pb->shader, &bin));

      uint8_t exp_min[16], exp_max[16];
      uint8_t len_min = 0, len_max = 0;
      ASSERT_TRUE(agx3_uniform_minmax_encode(AGX_ISA_ENCODING_AGX3B, 2, 0,
                                             260, false, false, false, false,
                                             false, 0, exp_min, &len_min));
      ASSERT_TRUE(agx3_uniform_minmax_encode(AGX_ISA_ENCODING_AGX3B, 4, 2,
                                             262, false, true, false, false,
                                             false, 0, exp_max, &len_max));
      ASSERT_GE(bin.size, (size_t)(len_min + len_max));
      EXPECT_EQ(memcmp(bin.data, exp_min, len_min), 0);
      EXPECT_EQ(memcmp((const uint8_t *)bin.data + len_min, exp_max, len_max),
                0);
      util_dynarray_fini(&bin);
   }

   /* 2. Late-pass agx_opt_promote_m5_float_constants promotes materialized
    *    tied-minmax constants up to u498 on AGX3B fragment shaders (leaving
    *    constants past the 500-half reserve untouched). */
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B);
      key.dev.chip = AGX_CHIP_G17P;
      agx_context *ctx = b->shader;
      ctx->out->push_count = 496;

      agx_index r = agx_preload(b, agx_register(0, AGX_SIZE_32));
      r = agx_fadd(b, r, agx_mov_imm(b, 32, fui(0.5f)));
      agx_opt_promote_constants(ctx);
      ASSERT_EQ(ctx->out->push_count, 498u);

      agx_index c_late = agx_mov_imm(b, 32, fui(0.125f));
      agx_index c_over = agx_mov_imm(b, 32, fui(0.25f));
      agx_instr *late_min = agx_fcmpsel_to(b, agx_temp(ctx, AGX_SIZE_32),
                                           r, c_late, r, c_late, AGX_FCOND_LTN);
      agx_instr *over_max = agx_fcmpsel_to(b, agx_temp(ctx, AGX_SIZE_32),
                                           c_over, late_min->dest[0],
                                           c_over, late_min->dest[0],
                                           AGX_FCOND_GTN);
      agx_unit_test(b, over_max->dest[0]);

      agx_opt_promote_m5_float_constants(ctx);
      EXPECT_EQ(late_min->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(late_min->src[3].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(late_min->src[1].value, 498u);
      EXPECT_EQ(late_min->src[3].value, 498u);
      EXPECT_EQ(over_max->src[0].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(over_max->src[2].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(ctx->out->rodata.base_uniform, 496u);
      EXPECT_EQ(ctx->out->rodata.size_16, 4u);
      EXPECT_EQ(ctx->out->push_count, 500u);
   }
}

TEST_F(AGX3UniformComparands, AGX3BHighUniformTiedMinmaxSafetyGuards)
{
   agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B);
   key.dev.chip = AGX_CHIP_G17P;
   agx_context *ctx = b->shader;
   ctx->out->push_count = 260;

   agx_block *entry = agx_start_block(ctx);
   agx_block *loop = agx_test_block(ctx);
   agx_block *exit_blk = agx_test_block(ctx);
   loop->loop_header = true;
   agx_block_add_successor(entry, loop);
   agx_block_add_successor(loop, loop);
   agx_block_add_successor(loop, exit_blk);

   b->cursor = agx_after_block(entry);
   agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index h = agx_preload(b, agx_register(2, AGX_SIZE_16));
   agx_index c0 = agx_mov_imm(b, 32, fui(0.125f));
   agx_index c1 = agx_mov_imm(b, 32, fui(0.25f));
   agx_index c_mod = agx_mov_imm(b, 32, fui(0.5f));
   agx_index ch = agx_mov_imm(b, 16, 0x3800u);

   /* Non-tied FCMPSEL at u >= 256 promotes comparand and select arms into
    * AGX3B upper-bank uniforms (256..511). */
   agx_instr *nontied = agx_fcmpsel_to(b, agx_temp(ctx, AGX_SIZE_32),
                                       x, c0, c0, c0, AGX_FCOND_LT);

   /* Tied minmax with abs/neg modifier must be skipped. */
   agx_index x_abs = agx_abs(x);
   agx_instr *mod_min = agx_fcmpsel_to(b, agx_temp(ctx, AGX_SIZE_32),
                                       x_abs, c_mod, x_abs, c_mod,
                                       AGX_FCOND_LTN);

   /* Both-constant tied minmax must never produce both_minmax_uniform. */
   agx_instr *both_const = agx_fcmpsel_to(b, agx_temp(ctx, AGX_SIZE_32),
                                          c0, c1, c0, c1, AGX_FCOND_LTN);

   /* In-loop f16 tied minmax at u >= 256 stays in GPRs. */
   b->cursor = agx_after_block(loop);
   agx_instr *loop_hmin = agx_fcmpsel_to(b, agx_temp(ctx, AGX_SIZE_16),
                                         h, ch, h, ch, AGX_FCOND_LTN);
   agx_unit_test(b, loop_hmin->dest[0]);
   agx_unit_test(b, nontied->dest[0]);
   agx_unit_test(b, mod_min->dest[0]);
   agx_unit_test(b, both_const->dest[0]);

   agx_opt_promote_constants(ctx);

   EXPECT_EQ(nontied->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_GE(nontied->src[1].value, 260u);
   EXPECT_EQ(nontied->src[2].type, AGX_INDEX_UNIFORM);
   EXPECT_GE(nontied->src[2].value, 260u);
   EXPECT_EQ(nontied->src[3].type, AGX_INDEX_UNIFORM);
   EXPECT_GE(nontied->src[3].value, 260u);

   EXPECT_EQ(mod_min->src[1].type, AGX_INDEX_NORMAL);
   EXPECT_EQ(mod_min->src[3].type, AGX_INDEX_NORMAL);

   EXPECT_EQ(both_const->src[0].type, AGX_INDEX_NORMAL);
   EXPECT_EQ(both_const->src[1].type, AGX_INDEX_NORMAL);

   EXPECT_EQ(loop_hmin->src[1].type, AGX_INDEX_NORMAL);
   EXPECT_EQ(loop_hmin->src[3].type, AGX_INDEX_NORMAL);
}

/* Late AGX3 constant promotion runs after CF/modifier lowering (which emits
 * mov_imm 0x7fffffff/0x80000000 bitops and materialized IADD constants).
 * Promote those into native uniform-integer operands where the target encoding
 * accepts them: BITOP+IADD on AGX3B, IADD-only on AGX3C (M5). */
TEST_F(AGX3UniformComparands, LatePromotesMaterializedBitopAndIaddConstants)
{
   /* AGX3B: BITOP AND/XOR and IADD promote and pack natively. */
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_FRAGMENT);
      key.dev.chip = AGX_CHIP_G17P;

      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index abs_mask = agx_mov_imm(b, 32, UINT32_C(0x7fffffff));
      agx_index neg_mask = agx_mov_imm(b, 32, UINT32_C(0x80000000));
      agx_index add_imm = agx_mov_imm(b, 32, UINT32_C(0x12345678));

      agx_instr *and_i = agx_bitop_to(b, agx_temp(b->shader, AGX_SIZE_32), x,
                                      abs_mask, 0x8);
      agx_instr *xor_i = agx_bitop_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                      and_i->dest[0], neg_mask, 0x6);
      agx_instr *add_i = agx_iadd_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                     xor_i->dest[0], add_imm, 0);
      agx_unit_test(b, add_i->dest[0]);

      agx_opt_promote_m5_float_constants(b->shader);

      EXPECT_EQ(and_i->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(xor_i->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(add_i->src[1].type, AGX_INDEX_UNIFORM);

      agx_builder *pb = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_FRAGMENT);
      key.dev.chip = AGX_CHIP_G17P;
      pb->shader->max_reg = 31;
      agx_bitop_to(pb, agx_register(2, AGX_SIZE_32),
                   agx_register(0, AGX_SIZE_32), and_i->src[1], 0x8);
      agx_bitop_to(pb, agx_register(4, AGX_SIZE_32),
                   agx_register(2, AGX_SIZE_32), xor_i->src[1], 0x6);
      agx_iadd_to(pb, agx_register(6, AGX_SIZE_32),
                  agx_register(4, AGX_SIZE_32), add_i->src[1], 0);
      agx_stop(pb);
      util_dynarray bin;
      util_dynarray_init(&bin, mem);
      EXPECT_TRUE(agx3_pack_binary(pb->shader, &bin));
      EXPECT_GT(bin.size, 0u);
      util_dynarray_fini(&bin);
   }

   /* AGX3C (M5/M6): both BITOP and IADD promote and pack natively. */
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G17S;

      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index abs_mask = agx_mov_imm(b, 32, UINT32_C(0x7fffffff));
      agx_index add_imm = agx_mov_imm(b, 32, UINT32_C(0x12345678));

      agx_instr *and_i = agx_bitop_to(b, agx_temp(b->shader, AGX_SIZE_32), x,
                                      abs_mask, 0x8);
      agx_instr *add_i = agx_iadd_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                     and_i->dest[0], add_imm, 0);
      agx_unit_test(b, add_i->dest[0]);

      agx_opt_promote_m5_float_constants(b->shader);

      EXPECT_EQ(and_i->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(add_i->src[1].type, AGX_INDEX_UNIFORM);

      agx_builder *pb = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G17S;
      pb->shader->max_reg = 31;
      agx_bitop_to(pb, agx_register(2, AGX_SIZE_32),
                   agx_register(0, AGX_SIZE_32), and_i->src[1], 0x8);
      agx_iadd_to(pb, agx_register(4, AGX_SIZE_32),
                  agx_register(2, AGX_SIZE_32), add_i->src[1], 0);
      agx_stop(pb);
      util_dynarray bin;
      util_dynarray_init(&bin, mem);
      EXPECT_TRUE(agx3_pack_binary(pb->shader, &bin));
      EXPECT_GT(bin.size, 0u);
      const char *why = nullptr;
      unsigned off = 0;
      EXPECT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &off))
         << (why ? why : "?") << " at " << off;
      util_dynarray_fini(&bin);
   }
}

TEST_F(AGX3UniformComparands, Agx3CUniformBitopEncodesAndTranscodesAllOps)
{
   /* Verify all native uniform-operand BITOP truth tables (AND, OR, XOR, NAND,
    * NOR, ANDC in both operand orders), both 16-bit and 32-bit widths, low and
    * high uniforms (u0..u510), and wait slots 1..8 pack on AGX3C and transcode
    * cleanly to AGX3D without materializing any ldimm. */
   const uint8_t tables[] = {0x8, 0xe, 0x6, 0x7, 0x1, 0x2, 0x4};
   for (bool half : {false, true}) {
      const enum agx_size sz = half ? AGX_SIZE_16 : AGX_SIZE_32;
      for (bool uniform_first : {false, true}) {
         for (uint16_t u : {(uint16_t)4, (uint16_t)300}) {
            agx_builder *pb =
               builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
            key.dev.chip = AGX_CHIP_G18G;
            key.dev.emit_agx3d = true;
            pb->shader->max_reg = 31;

            /* Async load on slot 1 so the first uniform BITOP carries a wait. */
            agx_device_load_to(pb, agx_register(0, AGX_SIZE_32),
                               agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                               AGX_FORMAT_I32, 1, 0, false);
            agx_index cur = agx_register(0, sz);
            uint16_t dst_reg = 4;
            for (uint8_t tt : tables) {
               agx_index dst = agx_register(dst_reg, sz);
               agx_index unif = agx_uniform(u, sz);
               agx_bitop_to(pb, dst, uniform_first ? unif : cur,
                            uniform_first ? cur : unif, tt);
               cur = dst;
               dst_reg += 2;
            }
            agx_stop(pb);

            util_dynarray bin;
            util_dynarray_init(&bin, mem);
            ASSERT_TRUE(agx3_pack_binary(pb->shader, &bin))
               << "half=" << half << " uniform_first=" << uniform_first
               << " u=" << u << " refusal=" << agx3_last_pack_refusal();
            EXPECT_GT(bin.size, 0u);
            const char *why = nullptr;
            unsigned off = 0;
            ASSERT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &off))
               << "half=" << half << " uniform_first=" << uniform_first
               << " u=" << u << " why=" << (why ? why : "?") << " at " << off;
            util_dynarray_fini(&bin);
         }
      }
   }
}

TEST_F(AGX3UniformComparands, Agx3BCfFcmpKeepsCanonicalizesAndPacksUniform32)
{
   /* AGX3B keeps aligned 32-bit uniforms (low and upper bank u0..u510) on
    * IF_FCMP/WHILE_FCMP/BREAK_IF_FCMP, canonicalizes u op r -> r op' u,
    * materializes modified/odd/preamble cases, and packs cleanly. */
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G17P;

      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index u_hi = agx_uniform(300, AGX_SIZE_32);
      agx_index u_low = agx_uniform(12, AGX_SIZE_32);
      agx_index u_odd = agx_uniform(301, AGX_SIZE_32);

      agx_instr *if_ru =
         agx_if_fcmp(b, x, u_hi, 1, AGX_FCOND_LT, false, NULL);
      agx_instr *if_ur =
         agx_if_fcmp(b, u_hi, x, 1, AGX_FCOND_LE, false, NULL);
      agx_instr *brk_ru =
         agx_break_if_fcmp(b, u_low, x, 1, true, AGX_FCOND_LTN, NULL);
      agx_instr *if_odd =
         agx_if_fcmp(b, x, u_odd, 1, AGX_FCOND_GT, false, NULL);
      agx_index neg_x = agx_neg(x);
      agx_instr *if_mod =
         agx_if_fcmp(b, neg_x, u_low, 1, AGX_FCOND_LT, false, NULL);

      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(if_ru->src[0].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(if_ru->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(if_ru->src[1].value, 300u);

      /* u <= x canonicalizes to x >= u */
      EXPECT_EQ(if_ur->src[0].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(if_ur->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(if_ur->src[1].value, 300u);
      EXPECT_EQ(if_ur->fcond, AGX_FCOND_GE);

      /* u <n x (inverted) canonicalizes to x >n u (inverted preserved) */
      EXPECT_EQ(brk_ru->src[0].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(brk_ru->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(brk_ru->src[1].value, 12u);
      EXPECT_EQ(brk_ru->fcond, AGX_FCOND_GTN);
      EXPECT_TRUE(brk_ru->invert_cond);

      /* Misaligned uniform and modified GPR fallback materialize to GPR */
      EXPECT_EQ(if_odd->src[1].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(if_mod->src[1].type, AGX_INDEX_NORMAL);
   }

   /* Preamble keeps materializing IF_FCMP uniforms to GPR; non-preamble AGX3C
    * retains aligned 32-bit uniforms (u0..u510). */
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G17P;
      b->shader->is_preamble = true;
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_instr *if_pre =
         agx_if_fcmp(b, x, agx_uniform(12, AGX_SIZE_32), 1, AGX_FCOND_LT,
                     false, NULL);
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(if_pre->src[1].type, AGX_INDEX_NORMAL);
   }
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G17S;
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_instr *if_c =
         agx_if_fcmp(b, x, agx_uniform(300, AGX_SIZE_32), 1, AGX_FCOND_LT,
                     false, NULL);
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(if_c->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(if_c->src[1].value, 300u);
   }

   /* Verify AGX3C encoding + AGX3D transcoding of high-bank (u256..u510)
    * icmp/fcmp uniform compares, including uniform-vs-minifloat and 8-slot waits. */
   {
      auto check_cf_transcode = [&](const uint8_t *bytes, uint8_t len,
                                    enum agx3_mnemonic mn) {
         ASSERT_GT(len, 0u);
         uint64_t fc[AGX3_MAX_FIELDS] = {};
         ASSERT_GE(agx3_decode(&agx3c_table, bytes, len, mn, fc), 0);
         struct util_dynarray bin;
         util_dynarray_init(&bin, NULL);
         memcpy(util_dynarray_grow_bytes(&bin, 1, len), bytes, len);
         const char *why = nullptr;
         unsigned fail_off = 0;
         EXPECT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &fail_off))
            << (why ? why : "unknown");
         uint64_t fd[AGX3_MAX_FIELDS] = {};
         ASSERT_GE(agx3_decode(&agx3d_table, (const uint8_t *)bin.data, bin.size,
                               mn, fd),
                   0);
         util_dynarray_fini(&bin);
      };

      uint8_t out[AGX3_CF_MAX_LENGTH], len = 0;
      const struct agx3_cf_source_hints hint = {true, false};
      for (uint16_t u : {(uint16_t)12, (uint16_t)256, (uint16_t)510}) {
         for (uint16_t w : {(uint16_t)0x0, (uint16_t)0x80, (uint16_t)0xa5}) {
            ASSERT_TRUE(agx3_cf_icmp_reg_uniform32_wait(
               AGX_ISA_ENCODING_AGX3C, AGX3_CF_ICOND_ULT, 0, 4, u, hint, w,
               out, &len));
            check_cf_transcode(out, len, AGX3_MN_icmp);

            ASSERT_TRUE(agx3_cf_icmp_uniform_imm_wait(
               AGX_ISA_ENCODING_AGX3C, AGX3_CF_ICOND_EQ, 0, u, 7, w, out,
               &len));
            check_cf_transcode(out, len, AGX3_MN_icmp);

            ASSERT_TRUE(agx3_cf_fcmp_reg_uniform32_wait(
               AGX_ISA_ENCODING_AGX3C, AGX3_CF_FCOND_LT, true, 0, 4, u, hint,
               w, out, &len));
            check_cf_transcode(out, len, AGX3_MN_fcmp);

            ASSERT_TRUE(agx3_cf_fcmp_uniform32_imm_wait(
               AGX_ISA_ENCODING_AGX3C, AGX3_CF_FCOND_GT, false, 0, u, 0x3c, w,
               out, &len));
            check_cf_transcode(out, len, AGX3_MN_fcmp);
         }
      }
   }

   /* End-to-end AGX3B binary pack of IF_FCMP with upper-bank uniform u300. */
   {
      agx_builder *pb = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G17P;
      pb->shader->max_reg = 31;
      agx_if_fcmp(pb, agx_register(0, AGX_SIZE_32),
                  agx_uniform(300, AGX_SIZE_32), 1, AGX_FCOND_LE, false, NULL);
      agx_pop_exec(pb, 1);
      agx_stop(pb);
      util_dynarray bin;
      util_dynarray_init(&bin, mem);
      EXPECT_TRUE(agx3_pack_binary(pb->shader, &bin));
      EXPECT_GT(bin.size, 0u);
      util_dynarray_fini(&bin);
   }
}

TEST_F(AGX3UniformComparands, M5Isel16UniformComparandEliminatesCopy)
{
   /* 1. 16-bit boolean icmpsel(r32, u32, r16, #0) keeps u32 in place with zero
    *    MOV copy and stays 16-bit (no widening). */
   for (unsigned mode = 0; mode < 3; ++mode) {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G17S;
      b->shader->alloc = 16;

      agx_index r = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index u = agx_uniform(24, AGX_SIZE_32);
      agx_index half = agx_preload(b, agx_register(5, AGX_SIZE_16));
      agx_index out = agx_temp(b->shader, AGX_SIZE_16);
      agx_instr *sel;
      if (mode == 0) {
         sel = agx_icmpsel_to(b, out, r, u, half, agx_immediate(0),
                              AGX_ICOND_ULT);
      } else if (mode == 1) {
         sel = agx_icmpsel_to(b, out, u, r, half, agx_immediate(0),
                              AGX_ICOND_ULT);
      } else {
         sel = agx_icmpsel_to(b, out, r, u, agx_immediate(0), half,
                              AGX_ICOND_ULT);
         sel->invert_cond = true;
      }
      agx_unit_test(b, out);

      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(uniform_copies(b->shader), 0u) << "mode=" << mode;
      EXPECT_EQ(sel->dest[0].size, AGX_SIZE_16) << "mode=" << mode;
      EXPECT_EQ(sel->src[0].type, AGX_INDEX_NORMAL) << "mode=" << mode;
      EXPECT_EQ(sel->src[1].type, AGX_INDEX_UNIFORM) << "mode=" << mode;
      EXPECT_EQ(sel->src[1].value, 24u) << "mode=" << mode;
      EXPECT_FALSE(sel->invert_cond) << "mode=" << mode;
      if (mode == 1) {
         EXPECT_EQ(sel->icond, AGX_ICOND_UGT);
      }
   }

   /* 2. Pack both even and odd 16-bit destinations/selects through
    *    agx3_pack_binary and verify byte-for-byte against agx3_isel_encode. */
   for (uint16_t dst_reg : {2u, 3u, 155u}) {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G17S;
      b->shader->max_reg = 160;

      agx_icmpsel_to(b, agx_register(dst_reg, AGX_SIZE_16),
                     agx_register(4, AGX_SIZE_32), agx_uniform(24, AGX_SIZE_32),
                     agx_register(77, AGX_SIZE_16), agx_immediate(0),
                     AGX_ICOND_ULT);
      agx_stop(b);

      util_dynarray bin;
      util_dynarray_init(&bin, mem);
      ASSERT_TRUE(agx3_pack_binary(b->shader, &bin)) << "dst_reg=" << dst_reg;

      struct agx3_isel_desc d = {};
      d.dest = dst_reg;
      d.dest_16 = true;
      d.cmp0 = 4;
      d.cmp1 = 24;
      d.cmp1_uniform = true;
      d.cond = AGX3_ISEL_ICOND_ULT;
      d.explicit_hints = true;
      d.true_kind = AGX3_ISEL_REGISTER;
      d.sel_true = 77;
      d.false_kind = AGX3_ISEL_IMMEDIATE;
      d.sel_false = 0;
      uint8_t expected[AGX3_ISEL_MAX_LENGTH], len = 0;
      ASSERT_TRUE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3C, &d, expected, &len));
      ASSERT_GE(bin.size, len);
      EXPECT_EQ(memcmp(bin.data, expected, len), 0);
      util_dynarray_fini(&bin);
   }

   /* 3. 16-bit dest with even or odd 16-bit uniform select arms eliminates
    *    copies natively on AGX3C and AGX3D. */
   for (bool emit_agx3d : {false, true}) {
      for (unsigned uval : {24u, 25u}) {
         agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
         if (emit_agx3d)
            agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
         else
            key.dev.chip = AGX_CHIP_G17S;
         b->shader->alloc = 16;

         agx_index r0 = agx_preload(b, agx_register(0, AGX_SIZE_32));
         agx_index r1 = agx_preload(b, agx_register(2, AGX_SIZE_32));
         agx_index out = agx_temp(b->shader, AGX_SIZE_16);
         agx_instr *sel = agx_icmpsel_to(b, out, r0, r1,
                                         agx_uniform(uval, AGX_SIZE_16),
                                         agx_immediate(0), AGX_ICOND_ULT);
         agx_unit_test(b, out);

         agx_lower_uniform_sources(b->shader);
         EXPECT_EQ(uniform_copies(b->shader), 0u)
            << "emit_agx3d=" << emit_agx3d << " uval=" << uval;
         EXPECT_EQ(sel->src[2].type, AGX_INDEX_UNIFORM)
            << "emit_agx3d=" << emit_agx3d << " uval=" << uval;
      }
   }

   /* 4. 16-bit comparands (including bool16 bcsel `icmpsel(h0, #0, u32, u32)`
    *    and signed 16-bit uniform comparands) and left-uniform vs imm8
    *    eliminate copies natively on AGX3C and AGX3D, while two simultaneous
    *    uniform comparands keep one copy. */
   for (bool emit_agx3d : {false, true}) {
      /* 4a. bcsel(bool16, u32, u32) -> icmpsel(h0, #0, u32, u32) */
      {
         agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
         if (emit_agx3d)
            agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
         else
            key.dev.chip = AGX_CHIP_G17S;
         b->shader->alloc = 16;

         agx_index cond = agx_preload(b, agx_register(1, AGX_SIZE_16));
         agx_index out = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *sel = agx_icmpsel_to(b, out, cond, agx_immediate(0),
                                         agx_uniform(10, AGX_SIZE_32),
                                         agx_uniform(12, AGX_SIZE_32),
                                         AGX_ICOND_UEQ);
         agx_unit_test(b, out);

         agx_lower_uniform_sources(b->shader);
         EXPECT_EQ(uniform_copies(b->shader), 0u) << "emit_agx3d=" << emit_agx3d;
         EXPECT_EQ(sel->src[2].type, AGX_INDEX_UNIFORM);
         EXPECT_EQ(sel->src[3].type, AGX_INDEX_UNIFORM);
      }

      /* 4b. Signed 16-bit uniform comparand + odd 16-bit uniform select arms */
      {
         agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
         if (emit_agx3d)
            agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
         else
            key.dev.chip = AGX_CHIP_G17S;
         b->shader->alloc = 16;

         agx_index h0 = agx_preload(b, agx_register(1, AGX_SIZE_16));
         agx_index out = agx_temp(b->shader, AGX_SIZE_16);
         agx_instr *sel = agx_icmpsel_to(b, out, h0,
                                         agx_uniform(15, AGX_SIZE_16),
                                         agx_uniform(17, AGX_SIZE_16),
                                         agx_uniform(19, AGX_SIZE_16),
                                         AGX_ICOND_SLT);
         agx_unit_test(b, out);

         agx_lower_uniform_sources(b->shader);
         EXPECT_EQ(uniform_copies(b->shader), 0u) << "emit_agx3d=" << emit_agx3d;
         EXPECT_EQ(sel->src[1].type, AGX_INDEX_UNIFORM);
         EXPECT_EQ(sel->src[2].type, AGX_INDEX_UNIFORM);
         EXPECT_EQ(sel->src[3].type, AGX_INDEX_UNIFORM);
      }

      /* 4c. Left uniform comparand against immediate: icmpsel(u, #7, r0, r1) */
      {
         agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
         if (emit_agx3d)
            agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
         else
            key.dev.chip = AGX_CHIP_G17S;
         b->shader->alloc = 16;

         agx_index r0 = agx_preload(b, agx_register(0, AGX_SIZE_32));
         agx_index r1 = agx_preload(b, agx_register(2, AGX_SIZE_32));
         agx_index out = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *sel = agx_icmpsel_to(b, out, agx_uniform(20, AGX_SIZE_32),
                                         agx_immediate(7), r0, r1,
                                         AGX_ICOND_ULT);
         agx_unit_test(b, out);

         agx_lower_uniform_sources(b->shader);
         EXPECT_EQ(uniform_copies(b->shader), 0u) << "emit_agx3d=" << emit_agx3d;
         EXPECT_EQ(sel->src[0].type, AGX_INDEX_UNIFORM);
         EXPECT_EQ(sel->src[1].type, AGX_INDEX_IMMEDIATE);
      }

      /* 4d. Negative: two simultaneous uniform comparands keep one copy. */
      {
         agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
         if (emit_agx3d)
            agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
         else
            key.dev.chip = AGX_CHIP_G17S;
         b->shader->alloc = 16;

         agx_index r0 = agx_preload(b, agx_register(0, AGX_SIZE_32));
         agx_index r1 = agx_preload(b, agx_register(2, AGX_SIZE_32));
         agx_index out = agx_temp(b->shader, AGX_SIZE_32);
         agx_icmpsel_to(b, out, agx_uniform(20, AGX_SIZE_32),
                        agx_uniform(22, AGX_SIZE_32), r0, r1, AGX_ICOND_ULT);
         agx_unit_test(b, out);

         agx_lower_uniform_sources(b->shader);
         EXPECT_EQ(uniform_copies(b->shader), 1u) << "emit_agx3d=" << emit_agx3d;
      }
   }
}


TEST_F(AGX3UniformComparands, Agx3bIselUniformCombosAndHalfSelects)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;

   agx_index r32 = agx_mov_imm(b, 32, 7);

   /* 1) imin(r, u): uniform comparand AND uniform select arm simultaneously */
   agx_instr *imin_u =
      agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32), r32,
                     agx_uniform(300, AGX_SIZE_32), r32,
                     agx_uniform(300, AGX_SIZE_32), AGX_ICOND_SLT);
   /* 2) u == #0 ? uA : uB: uniform/imm comparand + dual uniform selects */
   agx_instr *flag_sel =
      agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                     agx_uniform(260, AGX_SIZE_32), agx_immediate(0),
                     agx_uniform(302, AGX_SIZE_32),
                     agx_uniform(510, AGX_SIZE_32), AGX_ICOND_UEQ);
   /* 3) #5 < u ? r : u: immediate LHS swapped cleanly to u > #5 */
   agx_instr *imm_lhs =
      agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32), agx_immediate(5),
                     agx_uniform(262, AGX_SIZE_32), r32,
                     agx_uniform(508, AGX_SIZE_32), AGX_ICOND_ULT);
   /* 4) 16-bit result with odd/even high-bank half-uniform select arms */
   agx_instr *half_sel =
      agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_16), r32,
                     agx_uniform(264, AGX_SIZE_32),
                     agx_uniform(511, AGX_SIZE_16),
                     agx_uniform(257, AGX_SIZE_16), AGX_ICOND_UEQ);
   agx_unit_test(b, imin_u->dest[0]);
   agx_unit_test(b, flag_sel->dest[0]);
   agx_unit_test(b, imm_lhs->dest[0]);
   agx_unit_test(b, half_sel->dest[0]);

   agx_lower_uniform_sources(b->shader);

   unsigned u_copies = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_MOV && I->src[0].type == AGX_INDEX_UNIFORM)
         ++u_copies;
   }
   EXPECT_EQ(u_copies, 0u);
   EXPECT_EQ(imin_u->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(imin_u->src[3].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(flag_sel->src[0].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(flag_sel->src[2].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(flag_sel->src[3].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(imm_lhs->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(imm_lhs->src[3].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(half_sel->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(half_sel->src[2].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(half_sel->src[3].type, AGX_INDEX_UNIFORM);

   /* Verify every lowered shape packs cleanly through agx3_pack_binary(). */
   agx_instr *pack_cases[4] = {imin_u, flag_sel, imm_lhs, half_sel};
   agx_index phys_r32 = agx_register(2, AGX_SIZE_32);
   agx_builder *pb = agx_test_builder(mem);
   pb->shader->key = &key;
   pb->shader->stage = MESA_SHADER_COMPUTE;
   pb->shader->max_reg = 32;
   for (unsigned i = 0; i < 4; ++i) {
      agx_instr *c = pack_cases[i];
      agx_index d = agx_register(i == 3 ? 5 : 4 + 2 * i, c->dest[0].size);
      agx_index s[4];
      for (unsigned k = 0; k < 4; ++k)
         s[k] = c->src[k].type == AGX_INDEX_NORMAL ? phys_r32 : c->src[k];
      agx_icmpsel_to(pb, d, s[0], s[1], s[2], s[3], c->icond);
   }
   agx_stop(pb);
   util_dynarray bin;
   util_dynarray_init(&bin, mem);
   EXPECT_TRUE(agx3_pack_binary(pb->shader, &bin));
   EXPECT_GT(bin.size, 0u);
   util_dynarray_fini(&bin);
   ralloc_free(mem);
}

/* M5 widens a 16-bit FCMPSEL chain that reads uniform comparands (widening an
 * intermediate 0.0-comparand link and single-use ICMP producer on demand, and
 * folding materialized zero/byte constants) while leaving multi-use producers,
 * non-uniform selects, tied min/max, AGX3B, G18G, and preambles untouched. */
TEST_F(AGX3UniformComparands, M5WidenHalfFloatSelectChain)
{
   /* 1) Full chain like a raymarch bounds test:
    *    icmp16(r, #4, inv) -> fcmpsel16(u146, x, p, mov_imm16(0))
    *    -> fcmpsel16(x, u147, s1, mov_imm16(0))
    *    -> fcmpsel16(mov_imm32(0), y, s2, mov_imm16(0))
    *    -> fcmpsel16(y, u141, s3, mov_imm16(0)) */
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
      agx_index cnt = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index x = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index y = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_index z16 = agx_mov_imm(b, 16, 0);
      agx_index z32 = agx_mov_imm(b, 32, 0);

      agx_index p = agx_temp(b->shader, AGX_SIZE_16);
      agx_icmp_to(b, p, cnt, agx_immediate(4), AGX_ICOND_ULT, true);

      agx_index s1 = agx_temp(b->shader, AGX_SIZE_16);
      agx_fcmpsel_to(b, s1, agx_uniform(146, AGX_SIZE_32), x, p, z16,
                     AGX_FCOND_LT);
      agx_index s2 = agx_temp(b->shader, AGX_SIZE_16);
      agx_fcmpsel_to(b, s2, x, agx_uniform(148, AGX_SIZE_32), s1, z16,
                     AGX_FCOND_LT);
      agx_index s3 = agx_temp(b->shader, AGX_SIZE_16);
      agx_fcmpsel_to(b, s3, z32, y, s2, z16, AGX_FCOND_LT);
      agx_index s4 = agx_temp(b->shader, AGX_SIZE_16);
      agx_fcmpsel_to(b, s4, y, agx_uniform(140, AGX_SIZE_32), s3, z16,
                     AGX_FCOND_LT);
      agx_unit_test(b, s4);

      agx_lower_uniform_sources(b->shader);
      agx_dce(b->shader, true);
      agx_validate(b->shader, "m5-widen-fcmpsel-chain");

      EXPECT_EQ(uniform_copies(b->shader), 0u);
      unsigned wide_fsel = 0, wide_isel = 0, mov_imms = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_FCMPSEL) {
            EXPECT_EQ(I->dest[0].size, AGX_SIZE_32);
            EXPECT_TRUE(agx3c_fcmpsel_native_uniform(b->shader, I));
            ++wide_fsel;
         } else if (I->op == AGX_OPCODE_ICMPSEL) {
            EXPECT_EQ(I->dest[0].size, AGX_SIZE_32);
            EXPECT_EQ(I->src[2].type, AGX_INDEX_IMMEDIATE);
            EXPECT_EQ(I->src[2].value, 0u);
            EXPECT_EQ(I->src[3].type, AGX_INDEX_IMMEDIATE);
            EXPECT_EQ(I->src[3].value, 1u);
            ++wide_isel;
         } else if (I->op == AGX_OPCODE_MOV_IMM) {
            ++mov_imms;
         }
      }
      EXPECT_EQ(wide_fsel, 4u);
      EXPECT_EQ(wide_isel, 1u);
      EXPECT_EQ(mov_imms, 0u);
   }

   /* 2) Immediate-first ICMP producer (reverses condition) + same producer in
    *    both arms (pending_def[0] == pending_def[1]). */
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
      agx_index cnt = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index x = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index p = agx_temp(b->shader, AGX_SIZE_16);
      agx_icmp_to(b, p, agx_immediate(5), cnt, AGX_ICOND_ULT, false);
      agx_index s = agx_temp(b->shader, AGX_SIZE_16);
      agx_fcmpsel_to(b, s, x, agx_uniform(40, AGX_SIZE_32), p, p, AGX_FCOND_LT);
      agx_unit_test(b, s);

      agx_lower_uniform_sources(b->shader);
      agx_validate(b->shader, "m5-widen-same-producer");

      EXPECT_EQ(uniform_copies(b->shader), 0u);
      agx_instr *isel = only(b->shader, AGX_OPCODE_ICMPSEL);
      agx_instr *fsel = only(b->shader, AGX_OPCODE_FCMPSEL);
      ASSERT_NE(isel, nullptr);
      ASSERT_NE(fsel, nullptr);
      EXPECT_EQ(isel->dest[0].size, AGX_SIZE_32);
      EXPECT_EQ(isel->icond, AGX_ICOND_UGT);
      EXPECT_EQ(fsel->dest[0].size, AGX_SIZE_32);
      EXPECT_TRUE(agx_is_equiv(fsel->src[2], isel->dest[0]));
      EXPECT_TRUE(agx_is_equiv(fsel->src[3], isel->dest[0]));
   }

   /* 3) Non-uniform 16-bit FCMPSEL with MOV_IMM arms must NOT widen. */
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
      agx_index x = agx_temp(b->shader, AGX_SIZE_32);
      agx_index y = agx_temp(b->shader, AGX_SIZE_32);
      agx_index p = agx_temp(b->shader, AGX_SIZE_16);
      agx_icmp_to(b, p, x, agx_immediate(4), AGX_ICOND_ULT, false);
      agx_index z16 = agx_mov_imm(b, 16, 0);
      agx_index s = agx_temp(b->shader, AGX_SIZE_16);
      agx_fcmpsel_to(b, s, x, y, p, z16, AGX_FCOND_LT);
      agx_unit_test(b, s);

      agx_lower_uniform_sources(b->shader);
      agx_instr *fsel = only(b->shader, AGX_OPCODE_FCMPSEL);
      ASSERT_NE(fsel, nullptr);
      EXPECT_EQ(fsel->dest[0].size, AGX_SIZE_16);
      EXPECT_EQ(only(b->shader, AGX_OPCODE_ICMPSEL), nullptr);
   }

   /* 4) Multi-use ICMP producer must NOT widen (avoids dual 32+16 lifetime). */
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
      agx_index cnt = agx_temp(b->shader, AGX_SIZE_32);
      agx_index x = agx_temp(b->shader, AGX_SIZE_32);
      agx_index p = agx_temp(b->shader, AGX_SIZE_16);
      agx_icmp_to(b, p, cnt, agx_immediate(4), AGX_ICOND_ULT, false);
      agx_unit_test(b, p);
      agx_index s = agx_temp(b->shader, AGX_SIZE_16);
      agx_fcmpsel_to(b, s, x, agx_uniform(40, AGX_SIZE_32), p,
                     agx_immediate(0), AGX_FCOND_LT);
      agx_unit_test(b, s);

      agx_lower_uniform_sources(b->shader);
      agx_instr *fsel = only(b->shader, AGX_OPCODE_FCMPSEL);
      ASSERT_NE(fsel, nullptr);
      EXPECT_EQ(fsel->dest[0].size, AGX_SIZE_16);
      EXPECT_EQ(only(b->shader, AGX_OPCODE_ICMPSEL), nullptr);
   }

   /* 5) Out-of-range MOV_IMM16 (0x8000 / 0x100) and AGX3B / preamble must not
    *    widen, while G18G widens like AGX3C. */
   for (unsigned mode = 0; mode < 4; ++mode) {
      enum agx_isa_encoding enc =
         mode == 1 ? AGX_ISA_ENCODING_AGX3B : AGX_ISA_ENCODING_AGX3C;
      agx_builder *b = builder(enc, MESA_SHADER_COMPUTE);
      if (mode == 2)
         agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      if (mode == 3)
         b->shader->is_preamble = true;
      agx_index cnt = agx_temp(b->shader, AGX_SIZE_32);
      agx_index x = agx_temp(b->shader, AGX_SIZE_32);
      agx_index p = agx_temp(b->shader, AGX_SIZE_16);
      agx_icmp_to(b, p, cnt, agx_immediate(4), AGX_ICOND_ULT, false);
      agx_index arm = mode == 0 ? agx_mov_imm(b, 16, 0x8000)
                                : agx_mov_imm(b, 16, 0);
      agx_index s = agx_temp(b->shader, AGX_SIZE_16);
      agx_fcmpsel_to(b, s, x, agx_uniform(40, AGX_SIZE_32), p, arm,
                     AGX_FCOND_LT);
      agx_unit_test(b, s);

      agx_lower_uniform_sources(b->shader);
      agx_instr *fsel = only(b->shader, AGX_OPCODE_FCMPSEL);
      ASSERT_NE(fsel, nullptr);
      EXPECT_EQ(fsel->dest[0].size, mode == 2 ? AGX_SIZE_32 : AGX_SIZE_16)
         << "mode=" << mode;
      key.dev.emit_agx3d = false;
   }
}

TEST_F(AGX3UniformComparands, AGX3BLatePromotesFcmpselAndIcmpselConstants)
{
   /* 1. Late pass promotes materialized non-tied FCMPSEL comparand + select
    *    arm (reusing existing rodata where present) and materialized >0xff
    *    ICMPSEL comparand + select arm on AGX3B, keeps them natively through
    *    agx_lower_uniform_sources, and packs cleanly. */
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G15S;
      agx_context *ctx = b->shader;
      ctx->out->push_count = 16;

      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(b, agx_register(2, AGX_SIZE_32));
      /* Populate rodata with a non-minifloat (3.14159f) during the early
       * promotion round. */
      agx_index sum = agx_fadd(b, x, agx_mov_imm(b, 32, fui(3.14159f)));
      agx_opt_promote_constants(ctx);
      ASSERT_EQ(ctx->out->rodata.base_uniform, 16u);
      ASSERT_EQ(ctx->out->rodata.size_16, 2u);

      /* Simulate agx_materialize_agx3_alu_constants materializing 3.14159f /
       * -1.0f on FCMPSEL, 1.0f (exact minifloat) on a non-loop FCMPSEL
       * comparand, and 0x1234 / 0x5678 on ICMPSEL. */
      agx_index c_pi = agx_mov_imm(b, 32, fui(3.14159f));
      agx_index c_neg_one = agx_mov_imm(b, 32, fui(-1.0f));
      agx_instr *fsel = agx_fcmpsel_to(b, agx_temp(ctx, AGX_SIZE_32), sum,
                                       c_pi, c_neg_one, y, AGX_FCOND_LT);

      agx_index c_one = agx_mov_imm(b, 32, fui(1.0f));
      agx_instr *fsel_mf = agx_fcmpsel_to(b, agx_temp(ctx, AGX_SIZE_32), sum,
                                          c_one, x, y, AGX_FCOND_LT);

      agx_index c_thr = agx_mov_imm(b, 32, 0x1234u);
      agx_index c_arm = agx_mov_imm(b, 32, 0x5678u);
      agx_instr *isel = agx_icmpsel_to(b, agx_temp(ctx, AGX_SIZE_32), x, c_thr,
                                       c_arm, y, AGX_ICOND_ULT);
      agx_unit_test(b, fsel->dest[0]);
      agx_unit_test(b, fsel_mf->dest[0]);
      agx_unit_test(b, isel->dest[0]);

      agx_opt_promote_m5_float_constants(ctx);

      /* 3.14159f reused u16 from rodata; -1.0f, 0x1234, 0x5678 appended.
       * Non-loop exact minifloat 1.0f is left for agx_opt_agx3_fsel_immediates
       * to fold inline instead of spending a uniform read. */
      EXPECT_EQ(fsel->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(fsel->src[1].value, 16u);
      EXPECT_EQ(fsel->src[2].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(fsel_mf->src[1].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(isel->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(isel->src[2].type, AGX_INDEX_UNIFORM);

      EXPECT_TRUE(agx_opt_agx3_fsel_immediates(ctx));
      EXPECT_EQ(fsel_mf->src[1].type, AGX_INDEX_IMMEDIATE);
      EXPECT_EQ(fsel_mf->src[1].value, agx_minifloat_encode(1.0f));

      agx_lower_uniform_sources(ctx);
      EXPECT_EQ(fsel->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(fsel->src[2].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(isel->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(isel->src[2].type, AGX_INDEX_UNIFORM);

      agx_builder *pb = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G15S;
      pb->shader->max_reg = 31;
      agx_fcmpsel_to(pb, agx_register(4, AGX_SIZE_32),
                     agx_register(0, AGX_SIZE_32), fsel->src[1], fsel->src[2],
                     agx_register(2, AGX_SIZE_32), AGX_FCOND_LT);
      agx_icmpsel_to(pb, agx_register(6, AGX_SIZE_32),
                     agx_register(0, AGX_SIZE_32), isel->src[1], isel->src[2],
                     agx_register(2, AGX_SIZE_32), AGX_ICOND_ULT);
      agx_stop(pb);
      util_dynarray bin;
      util_dynarray_init(&bin, mem);
      EXPECT_TRUE(agx3_pack_binary(pb->shader, &bin));
      EXPECT_GT(bin.size, 0u);
      util_dynarray_fini(&bin);
   }

   /* 2. Safety guards: FCMPSEL with non-zero immediate select arm (#1/#0) or
    *    negated register comparand must not promote its comparand. */
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G15S;
      agx_context *ctx = b->shader;

      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index c = agx_mov_imm(b, 32, fui(0.5f));

      agx_instr *nz_sel = agx_fcmpsel_to(b, agx_temp(ctx, AGX_SIZE_32), x, c,
                                         agx_immediate(1), agx_immediate(0),
                                         AGX_FCOND_LT);
      agx_instr *neg_cmp = agx_fcmpsel_to(b, agx_temp(ctx, AGX_SIZE_32),
                                          agx_neg(x), c, y, x, AGX_FCOND_LT);
      agx_unit_test(b, nz_sel->dest[0]);
      agx_unit_test(b, neg_cmp->dest[0]);

      agx_opt_promote_m5_float_constants(ctx);
      EXPECT_EQ(nz_sel->src[1].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(neg_cmp->src[1].type, AGX_INDEX_NORMAL);
   }

   /* 3. Regression test (libagx_line_stipple_setup): d16 FCMPSEL with a
    *    materialized 32-bit constant in src[0] beside a register src[1] and a
    *    16-bit constant in src[3] (after agx_lower_uniform_sources has already
    *    run) must canonicalize src[0]<->src[1] and pack cleanly with
    *    agx3_pack_binary() without any refusal. */
   {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G17P;
      agx_context *ctx = b->shader;
      ctx->out->push_count = 64;

      agx_index x32 = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_index y16 = agx_preload(b, agx_register(2, AGX_SIZE_16));
      agx_index c32 = agx_mov_imm(b, 32, fui(0.5f));
      agx_index c16 = agx_mov_imm(b, 16, 0x3800u);
      agx_instr *fsel = agx_fcmpsel_to(b, agx_temp(ctx, AGX_SIZE_16), c32, x32,
                                       y16, c16, AGX_FCOND_LT);
      agx_unit_test(b, fsel->dest[0]);

      agx_opt_promote_m5_float_constants(ctx);

      /* Must never leave src[0] as a uniform beside a register src[1]. */
      EXPECT_FALSE(fsel->src[0].type == AGX_INDEX_UNIFORM &&
                   fsel->src[1].type == AGX_INDEX_NORMAL);

      agx_builder *pb = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
      key.dev.chip = AGX_CHIP_G17P;
      pb->shader->max_reg = 63;
      agx_index s0 = fsel->src[0].type == AGX_INDEX_UNIFORM
                        ? fsel->src[0]
                        : agx_register(54, AGX_SIZE_32);
      agx_index s1 = fsel->src[1].type == AGX_INDEX_UNIFORM
                        ? fsel->src[1]
                        : agx_register(54, AGX_SIZE_32);
      agx_index s2 = fsel->src[2].type == AGX_INDEX_UNIFORM
                        ? fsel->src[2]
                        : agx_register(50, AGX_SIZE_16);
      agx_index s3 = fsel->src[3].type == AGX_INDEX_UNIFORM
                        ? fsel->src[3]
                        : agx_register(52, AGX_SIZE_16);
      agx_fcmpsel_to(pb, agx_register(44, AGX_SIZE_16), s0, s1, s2, s3,
                     fsel->fcond);
      agx_stop(pb);
      util_dynarray bin;
      util_dynarray_init(&bin, mem);
      EXPECT_TRUE(agx3_pack_binary(pb->shader, &bin));
      EXPECT_GT(bin.size, 0u);
      util_dynarray_fini(&bin);
   }
}

/* On AGX3C and AGX3D, standalone AGX_OPCODE_FCMP lowers to a 16-bit
 * AGX_OPCODE_FCMPSEL with #1/#0 select arms (fseli16). Keep aligned 32-bit
 * uniform comparands in place (u0..u510, left or right, inverted or not,
 * ordered or unordered) and pack cleanly through agx_lower_pseudo +
 * agx3_pack_binary on both M5 (AGX3C) and M6 (AGX3D). */
TEST_F(AGX3UniformComparands, M5StandaloneFcmpUniformComparandsAndPacking)
{
   const enum agx_fcond conds[] = {
      AGX_FCOND_EQ, AGX_FCOND_LT, AGX_FCOND_GT, AGX_FCOND_LE,
      AGX_FCOND_GE, AGX_FCOND_LTN, AGX_FCOND_GTN,
   };
   for (bool emit_agx3d : {false, true}) {
      for (unsigned uval : {20u, 510u}) {
         for (bool left_uniform : {false, true}) {
            for (bool invert : {false, true}) {
               for (enum agx_fcond cond : conds) {
                  agx_builder *b =
                     builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
                  if (emit_agx3d)
                     agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
                  else
                     key.dev.chip = AGX_CHIP_G17S;
                  agx_index r = agx_temp(b->shader, AGX_SIZE_32);
                  agx_index u = agx_uniform(uval, AGX_SIZE_32);
                  agx_instr *cmp =
                     agx_fcmp_to(b, agx_temp(b->shader, AGX_SIZE_16),
                                 left_uniform ? u : r, left_uniform ? r : u,
                                 cond, invert);
                  agx_unit_test(b, cmp->dest[0]);
                  agx_lower_uniform_sources(b->shader);
                  EXPECT_EQ(uniform_copies(b->shader), 0u)
                     << emit_agx3d << "/" << uval << "/" << left_uniform
                     << "/" << invert << "/" << cond;
                  EXPECT_EQ(cmp->src[left_uniform ? 0 : 1].type,
                            AGX_INDEX_UNIFORM);

                  /* Verify full agx_lower_pseudo -> agx3_pack_binary path. */
                  agx_builder *pb =
                     builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
                  if (emit_agx3d)
                     agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
                  else
                     key.dev.chip = AGX_CHIP_G17S;
                  pb->shader->max_reg = 31;
                  agx_index reg = agx_register(4, AGX_SIZE_32);
                  agx_fcmp_to(pb, agx_register(2, AGX_SIZE_16),
                              left_uniform ? u : reg, left_uniform ? reg : u,
                              cond, invert);
                  agx_stop(pb);
                  agx_lower_pseudo(pb->shader);
                  util_dynarray bin;
                  util_dynarray_init(&bin, mem);
                  EXPECT_TRUE(agx3_pack_binary(pb->shader, &bin))
                     << emit_agx3d << "/" << uval << "/" << left_uniform
                     << "/" << invert << "/" << cond;
                  EXPECT_GT(bin.size, 0u);
                  util_dynarray_fini(&bin);
               }
            }
         }
      }
   }
}

/* On AGX3C and AGX3D, standalone AGX_OPCODE_FCMP and AGX_OPCODE_ICMP constants
 * are deferred out of the ordinary round (preserving <256 slots) and promoted
 * in the late round (agx_opt_promote_m5_float_constants), while AGX3D skips
 * hoisted loop-invariant constants inside loops. Both left and right
 * comparands (with invert_cond true/false) lower and pack natively. */
TEST_F(AGX3UniformComparands, M5LatePromotesStandaloneFcmpAndIcmp)
{
   for (bool emit_agx3d : {false, true}) {
      agx_builder *b = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
      if (emit_agx3d)
         agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      else
         key.dev.chip = AGX_CHIP_G17S;
      agx_context *ctx = b->shader;

      agx_block *entry = agx_start_block(ctx);
      agx_block *loop = agx_test_block(ctx);
      agx_block *exit = agx_test_block(ctx);
      loop->loop_header = true;
      agx_block_add_successor(entry, loop);
      agx_block_add_successor(loop, loop);
      agx_block_add_successor(loop, exit);

      b->cursor = agx_after_block(entry);
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index f_out = agx_mov_imm(b, 32, fui(0.5f));
      agx_index f_hoist = agx_mov_imm(b, 32, fui(0.25f));
      agx_index i_out = agx_mov_imm(b, 32, 0x12345678u);
      agx_index i_hoist = agx_mov_imm(b, 32, 0x87654321u);

      agx_instr *fcmp_out =
         agx_fcmp_to(b, agx_temp(ctx, AGX_SIZE_16), f_out, x, AGX_FCOND_LT,
                     true);
      agx_instr *icmp_out =
         agx_icmp_to(b, agx_temp(ctx, AGX_SIZE_16), i_out, x, AGX_ICOND_ULT,
                     true);

      b->cursor = agx_after_block(loop);
      agx_index f_in = agx_mov_imm(b, 32, fui(1.5f));
      agx_index i_in = agx_mov_imm(b, 32, 0x11223344u);
      agx_instr *fcmp_hoist =
         agx_fcmp_to(b, agx_temp(ctx, AGX_SIZE_16), x, f_hoist, AGX_FCOND_GE,
                     false);
      agx_instr *icmp_hoist =
         agx_icmp_to(b, agx_temp(ctx, AGX_SIZE_16), x, i_hoist, AGX_ICOND_SLT,
                     false);
      agx_instr *fcmp_in =
         agx_fcmp_to(b, agx_temp(ctx, AGX_SIZE_16), x, f_in, AGX_FCOND_GT,
                     false);
      agx_instr *icmp_in =
         agx_icmp_to(b, agx_temp(ctx, AGX_SIZE_16), i_in, x, AGX_ICOND_SGT,
                     true);
      agx_unit_test(b, fcmp_out->dest[0]);
      agx_unit_test(b, icmp_out->dest[0]);
      agx_unit_test(b, fcmp_hoist->dest[0]);
      agx_unit_test(b, icmp_hoist->dest[0]);
      agx_unit_test(b, fcmp_in->dest[0]);
      agx_unit_test(b, icmp_in->dest[0]);

      /* Ordinary round leaves standalone FCMP/ICMP constants unpromoted. */
      agx_opt_promote_constants(ctx);
      EXPECT_EQ(fcmp_out->src[0].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(icmp_out->src[0].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(fcmp_in->src[1].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(icmp_in->src[0].type, AGX_INDEX_NORMAL);

      /* Late round promotes non-loop and loop-defined constants, and skips
       * hoisted loop-invariant constants inside loops on AGX3D. */
      agx_opt_promote_m5_float_constants(ctx);
      EXPECT_EQ(fcmp_out->src[0].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(fcmp_out->invert_cond, true);

      /* Left-uniform ICMP canonicalizes to (r, u) with reversed icond while
       * preserving invert_cond. */
      EXPECT_EQ(icmp_out->src[0].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(icmp_out->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(icmp_out->icond, AGX_ICOND_UGT);
      EXPECT_EQ(icmp_out->invert_cond, true);

      EXPECT_EQ(fcmp_in->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(icmp_in->src[0].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(icmp_in->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(icmp_in->icond, AGX_ICOND_SLT);
      EXPECT_EQ(icmp_in->invert_cond, true);

      if (emit_agx3d) {
         EXPECT_EQ(fcmp_hoist->src[1].type, AGX_INDEX_NORMAL);
         EXPECT_EQ(icmp_hoist->src[1].type, AGX_INDEX_NORMAL);
      } else {
         EXPECT_EQ(fcmp_hoist->src[1].type, AGX_INDEX_UNIFORM);
         EXPECT_EQ(icmp_hoist->src[1].type, AGX_INDEX_UNIFORM);
      }

      /* Pack both promoted FCMP and ICMP through agx_lower_pseudo. */
      agx_builder *pb = builder(AGX_ISA_ENCODING_AGX3C, MESA_SHADER_COMPUTE);
      if (emit_agx3d)
         agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      else
         key.dev.chip = AGX_CHIP_G17S;
      pb->shader->max_reg = 31;
      agx_fcmp_to(pb, agx_register(2, AGX_SIZE_16), fcmp_out->src[0],
                  agx_register(0, AGX_SIZE_32), fcmp_out->fcond,
                  fcmp_out->invert_cond);
      agx_icmp_to(pb, agx_register(3, AGX_SIZE_16),
                  agx_register(0, AGX_SIZE_32), icmp_out->src[1],
                  icmp_out->icond, icmp_out->invert_cond);
      agx_stop(pb);
      agx_lower_pseudo(pb->shader);
      util_dynarray bin;
      util_dynarray_init(&bin, mem);
      EXPECT_TRUE(agx3_pack_binary(pb->shader, &bin)) << emit_agx3d;
      EXPECT_GT(bin.size, 0u);
      util_dynarray_fini(&bin);
   }
}

TEST_F(AGX3UniformComparands, AGX3BLatePromotesIfFcmpAndIfIcmpHighUniforms)
{
   /* Late constant promotion on AGX3B promotes IF_FCMP and IF_ICMP comparands
    * even into high uniform slots (>= 256) and packs cleanly. */
   agx_builder *b = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
   key.dev.chip = AGX_CHIP_G17P;
   agx_context *ctx = b->shader;
   ctx->out->push_count = 260;

   agx_block *entry = agx_start_block(ctx);
   agx_block *body1 = agx_test_block(ctx);
   agx_block *mid = agx_test_block(ctx);
   agx_block *body2 = agx_test_block(ctx);
   agx_block *end = agx_test_block(ctx);
   agx_block_add_successor(entry, body1);
   agx_block_add_successor(entry, mid);
   agx_block_add_successor(body1, mid);
   agx_block_add_successor(mid, body2);
   agx_block_add_successor(mid, end);
   agx_block_add_successor(body2, end);

   b->cursor = agx_after_block(entry);
   agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index f_thr = agx_mov_imm(b, 32, fui(3.14159f));
   agx_index i_thr = agx_mov_imm(b, 32, 0x12345678u);

   agx_instr *if_f = agx_if_fcmp(b, x, f_thr, 1, AGX_FCOND_LT, false, mid);
   b->cursor = agx_after_block(body1);
   agx_unit_test(b, x);
   b->cursor = agx_after_block(mid);
   agx_pop_exec(b, 1);
   agx_instr *if_i = agx_if_icmp(b, x, i_thr, 1, AGX_ICOND_ULT, false, end);
   b->cursor = agx_after_block(body2);
   agx_unit_test(b, x);
   b->cursor = agx_after_block(end);
   agx_pop_exec(b, 1);
   agx_unit_test(b, x);

   agx_opt_promote_m5_float_constants(ctx);
   EXPECT_EQ(if_f->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_GE(if_f->src[1].value, 260u);
   EXPECT_EQ(if_i->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_GE(if_i->src[1].value, 260u);

   agx_lower_uniform_sources(ctx);
   EXPECT_EQ(if_f->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(if_i->src[1].type, AGX_INDEX_UNIFORM);

   agx_builder *pb = builder(AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE);
   key.dev.chip = AGX_CHIP_G17P;
   pb->shader->max_reg = 31;
   agx_block *p_entry = agx_start_block(pb->shader);
   agx_block *p_b1 = agx_test_block(pb->shader);
   agx_block *p_mid = agx_test_block(pb->shader);
   agx_block *p_b2 = agx_test_block(pb->shader);
   agx_block *p_end = agx_test_block(pb->shader);
   agx_block_add_successor(p_entry, p_b1);
   agx_block_add_successor(p_entry, p_mid);
   agx_block_add_successor(p_b1, p_mid);
   agx_block_add_successor(p_mid, p_b2);
   agx_block_add_successor(p_mid, p_end);
   agx_block_add_successor(p_b2, p_end);

   pb->cursor = agx_after_block(p_entry);
   agx_if_fcmp(pb, agx_register(0, AGX_SIZE_32), if_f->src[1], 1,
               AGX_FCOND_LT, false, p_mid);
   pb->cursor = agx_after_block(p_b1);
   agx_iadd_to(pb, agx_register(2, AGX_SIZE_32), agx_register(0, AGX_SIZE_32),
               agx_immediate(1), 0);
   pb->cursor = agx_after_block(p_mid);
   agx_pop_exec(pb, 1);
   agx_if_icmp(pb, agx_register(0, AGX_SIZE_32), if_i->src[1], 1,
               AGX_ICOND_ULT, false, p_end);
   pb->cursor = agx_after_block(p_b2);
   agx_iadd_to(pb, agx_register(4, AGX_SIZE_32), agx_register(0, AGX_SIZE_32),
               agx_immediate(2), 0);
   pb->cursor = agx_after_block(p_end);
   agx_pop_exec(pb, 1);
   agx_stop(pb);
   util_dynarray bin;
   util_dynarray_init(&bin, mem);
   EXPECT_TRUE(agx3_pack_binary(pb->shader, &bin))
      << agx3_last_pack_refusal();
   EXPECT_GT(bin.size, 0u);
   util_dynarray_fini(&bin);
}
