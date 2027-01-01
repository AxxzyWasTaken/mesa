/* Copyright 2027 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */
#include <functional>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
#include "agx_nir.h"
}

/* 16-bit integer code that AGX3 has no single instruction for. The compiler
 * has to split it: if the packer refuses one instruction, the application
 * doesn't get its pipeline.
 */

namespace {

struct target {
   agx_chip chip;
   const char *name;
};

const target targets[] = {
   {AGX_CHIP_G13G, "G13G"}, {AGX_CHIP_G15G, "G15G"}, {AGX_CHIP_G16G, "G16G"},
   {AGX_CHIP_G16S, "G16S"}, {AGX_CHIP_G17P, "G17P"}, {AGX_CHIP_G17G, "G17G"},
   {AGX_CHIP_G17S, "G17S"}, {AGX_CHIP_G18G, "G18G"},
};

typedef std::function<nir_def *(nir_builder *, nir_def *, nir_def *, nir_def *)>
   expression;

/* Which of the three operands come from uniforms, such as 16-bit push constants,
 * instead of registers.
 */
enum { X = 1, Y = 2, Z = 4 };

bool
compiles(agx_chip chip, const expression &build, unsigned uniforms = 0,
         unsigned *instrs = nullptr)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "half");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *id = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, nir_imul_imm(&b, id, 16)));
   nir_def *in = nir_load_global(&b, 4, 32, addr);
   nir_intrinsic_set_align(nir_def_as_intrinsic(in), 16, 0);

   nir_def *half[3];
   for (unsigned i = 0; i < 3; ++i)
      half[i] = (uniforms & (1u << i))
                   ? agx_test_load_preamble(&b, 1, 16, 4 + i)
                   : nir_u2u16(&b, nir_channel(&b, in, i));

   nir_def *result = build(&b, half[0], half[1], half[2]);
   nir_intrinsic_instr *store =
      nir_store_global(&b, nir_u2u32(&b, result), nir_iadd_imm(&b, addr, 4096));
   nir_intrinsic_set_align(store, 4, 0);

   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, chip);
   key.no_preamble = true;
   key.reserved_preamble = 16;
   agx_preprocess_nir(b.shader);

   agx_shader_part part = {};
   const bool ok = agx_compile_shader_nir(b.shader, &key, &part);
   if (instrs)
      *instrs = part.info.stats.instrs;
   free(part.binary);
   ralloc_free(b.shader);
   return ok;
}

void
check(const std::string &name, const expression &build)
{
   for (const target &t : targets) {
      for (unsigned uniforms = 0; uniforms < 8; ++uniforms) {
         EXPECT_TRUE(compiles(t.chip, build, uniforms))
            << name << " on " << t.name << " with uniforms " << uniforms;
      }
   }
}

/* The two expressions have to need the same number of instructions. */
void
check_same_cost(agx_chip chip, const std::string &name, const expression &build,
                const expression &reference)
{
   unsigned instrs = 0, expected = 0;
   ASSERT_TRUE(compiles(chip, build, 0, &instrs)) << name;
   ASSERT_TRUE(compiles(chip, reference, 0, &expected)) << name;
   EXPECT_EQ(instrs, expected) << name << " on chip " << chip;
}

} /* namespace */

TEST(AGX3HalfInteger, MultiplySubtract)
{
   check("a * b - c", [](nir_builder *b, nir_def *x, nir_def *y, nir_def *z) {
      return nir_isub(b, nir_imul(b, x, y), z);
   });
   check("a * a - a", [](nir_builder *b, nir_def *x, nir_def *, nir_def *) {
      return nir_isub(b, nir_imul(b, x, x), x);
   });

   for (unsigned k : {3u, 7u, 100u, 0xfffeu}) {
      check("a * " + std::to_string(k) + " - c",
            [=](nir_builder *b, nir_def *x, nir_def *, nir_def *z) {
               return nir_isub(b, nir_imul_imm(b, x, k), z);
            });
      check("a * b - " + std::to_string(k),
            [=](nir_builder *b, nir_def *x, nir_def *y, nir_def *) {
               return nir_isub(b, nir_imul(b, x, y), nir_imm_intN_t(b, k, 16));
            });
   }
}

TEST(AGX3HalfInteger, SubtractShifted)
{
   for (unsigned n = 1; n < 16; ++n) {
      check("a - (b << " + std::to_string(n) + ")",
            [=](nir_builder *b, nir_def *x, nir_def *y, nir_def *) {
               return nir_isub(b, x, nir_ishl_imm(b, y, n));
            });
      check("-(b << " + std::to_string(n) + ")",
            [=](nir_builder *b, nir_def *, nir_def *y, nir_def *) {
               return nir_ineg(b, nir_ishl_imm(b, y, n));
            });
      check("a * b - (c << " + std::to_string(n) + ")",
            [=](nir_builder *b, nir_def *x, nir_def *y, nir_def *z) {
               return nir_isub(b, nir_imul(b, x, y), nir_ishl_imm(b, z, n));
            });
   }
}

TEST(AGX3HalfInteger, ShiftLeft)
{
   for (unsigned n = 1; n < 16; ++n) {
      check("a << " + std::to_string(n),
            [=](nir_builder *b, nir_def *x, nir_def *, nir_def *) {
               return nir_ishl_imm(b, x, n);
            });
   }
}

TEST(AGX3HalfInteger, InvertedBitwise)
{
   const struct {
      const char *name;
      nir_def *(*build)(nir_builder *, nir_def *, nir_def *);
   } ops[] = {
      {"~(a & b)", [](nir_builder *b, nir_def *x,
                      nir_def *y) { return nir_inot(b, nir_iand(b, x, y)); }},
      {"~(a | b)", [](nir_builder *b, nir_def *x,
                      nir_def *y) { return nir_inot(b, nir_ior(b, x, y)); }},
      {"~(a ^ b)", [](nir_builder *b, nir_def *x,
                      nir_def *y) { return nir_inot(b, nir_ixor(b, x, y)); }},
      {"~a & b", [](nir_builder *b, nir_def *x,
                    nir_def *y) { return nir_iand(b, nir_inot(b, x), y); }},
      {"~a | b", [](nir_builder *b, nir_def *x,
                    nir_def *y) { return nir_ior(b, nir_inot(b, x), y); }},
   };

   for (const auto &op : ops) {
      check(op.name, [&](nir_builder *b, nir_def *x, nir_def *y, nir_def *) {
         return op.build(b, x, y);
      });

      /* Constants on either side, and halves that come from a 32-bit value. */
      for (unsigned k : {1u, 128u, 130u, 255u, 0x1234u, 0xff00u}) {
         const std::string constant = " with " + std::to_string(k);
         check(op.name + constant + " second",
               [&](nir_builder *b, nir_def *x, nir_def *, nir_def *) {
                  return op.build(b, x, nir_imm_intN_t(b, k, 16));
               });
         check(op.name + constant + " first",
               [&](nir_builder *b, nir_def *, nir_def *y, nir_def *) {
                  return op.build(b, nir_imm_intN_t(b, k, 16), y);
               });
         check(op.name + constant + " and a 32-bit source",
               [&](nir_builder *b, nir_def *x, nir_def *y, nir_def *) {
                  nir_def *wide = nir_imul(b, nir_u2u32(b, x), nir_u2u32(b, y));
                  return op.build(b, nir_u2u16(b, wide),
                                  nir_imm_intN_t(b, k, 16));
               });
      }
   }
}

/* M5 and M6 have single instructions for these, so they must stay whole. */
TEST(AGX3HalfInteger, InvertedBitwiseSingle)
{
   for (agx_chip chip : {AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      /* The optimizer turns the large constant into ~k. */
      for (unsigned k : {1u, 100u, 130u, 255u}) {
         check_same_cost(
            chip, "a | ~" + std::to_string(k),
            [=](nir_builder *b, nir_def *x, nir_def *y, nir_def *) {
               return nir_ior(b, nir_imul(b, x, y),
                              nir_imm_intN_t(b, k ^ 0xffff, 16));
            },
            [=](nir_builder *b, nir_def *x, nir_def *y, nir_def *) {
               return nir_ior(b, nir_imul(b, x, y), nir_imm_intN_t(b, k, 16));
            });
      }

      /* One source is the low half of a 32-bit value. */
      const auto low_half = [](nir_builder *b, nir_def *x, nir_def *y) {
         return nir_u2u16(b, nir_imul(b, nir_u2u32(b, x), nir_u2u32(b, y)));
      };
      check_same_cost(
         chip, "~(a & b) with a 32-bit source",
         [=](nir_builder *b, nir_def *x, nir_def *y, nir_def *z) {
            return nir_inot(b, nir_iand(b, low_half(b, x, y), z));
         },
         [=](nir_builder *b, nir_def *x, nir_def *y, nir_def *z) {
            return nir_iand(b, low_half(b, x, y), z);
         });
      check_same_cost(
         chip, "~(a ^ b) with a 32-bit source",
         [=](nir_builder *b, nir_def *x, nir_def *y, nir_def *z) {
            return nir_inot(b, nir_ixor(b, low_half(b, x, y), z));
         },
         [=](nir_builder *b, nir_def *x, nir_def *y, nir_def *z) {
            return nir_ixor(b, low_half(b, x, y), z);
         });
   }
}
