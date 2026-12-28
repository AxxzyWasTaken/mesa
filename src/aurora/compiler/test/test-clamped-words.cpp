/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <array>
#include <vector>

#include <gtest/gtest.h>

#include "compiler/nir/nir_builder.h"
#include "nir_constant_expressions.h"

extern "C" {
#include "util/format/u_format.h"
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

constexpr uint64_t BASE = 0x7ffff0000ull;
constexpr uint32_t CLAMP = 0x7fffffc0;

enum shape { SHAPE_INNER, SHAPE_OUTER, SHAPE_CONST_LIMIT, SHAPE_UNALIGNED };

struct word {
   uint32_t c, k;
};

struct inputs {
   uint32_t x, shift, size;
};

/* The descriptor and shift come from constant memory, and so are uniform. */
constexpr uint64_t DESC = 0x100, SHIFT = 0x200;

nir_builder
build(const std::vector<word> &words, enum shape shape, bool constant = false,
      bool uniform_shift = true, bool store_between = false)
{
   const gl_access_qualifier access =
      store_between
         ? (gl_access_qualifier)0
         : (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "clamped words");

   nir_def *desc = nir_load_global_constant(&b, 4, 32, nir_imm_int64(&b, DESC),
                                            .align_mul = 16);
   nir_def *base = nir_pack_64_2x32(&b, nir_channels(&b, desc, 0x3));
   nir_def *size = nir_channel(&b, desc, 2);
   nir_def *shift = uniform_shift
                       ? nir_load_global_constant(
                            &b, 1, 32, nir_imm_int64(&b, SHIFT), .align_mul = 4)
                       : nir_load_subgroup_id(&b);
   shift = nir_iand_imm(&b, shift, 12);
   nir_def *x = nir_load_local_invocation_index(&b);
   nir_def *limit =
      shape == SHAPE_CONST_LIMIT
         ? nir_imm_int(&b, CLAMP)
         : nir_iadd(&b, nir_imm_int(&b, CLAMP), nir_ineg(&b, shift));

   for (unsigned i = 0; i < words.size(); ++i) {
      nir_def *o = nir_umin(&b, nir_iadd_imm(&b, x, words[i].c), limit);

      if (shape == SHAPE_INNER || shape == SHAPE_CONST_LIMIT)
         o = nir_iand_imm(&b, o, ~3u);
      if (shape == SHAPE_INNER || shape == SHAPE_UNALIGNED)
         o = nir_iadd_imm(&b, o, words[i].k);
      if (shape != SHAPE_CONST_LIMIT)
         o = nir_iadd(&b, o, shift);
      if (shape == SHAPE_OUTER)
         o = nir_iand_imm(&b, o, ~3u);
      if (shape == SHAPE_OUTER || shape == SHAPE_CONST_LIMIT)
         o = nir_iadd_imm(&b, o, words[i].k);

      nir_def *v =
         constant
            ? nir_load_global_constant_bounded(&b, 1, 32, base, o, size,
                                               .access = access, .align_mul = 4)
            : nir_load_global_bounded(&b, 1, 32, base, o, size,
                                      .access = access, .align_mul = 4);
      nir_store_shared(&b, v, nir_imm_int(&b, i * 4), .align_mul = 4);

      if (store_between) {
         nir_store_global(&b, v, nir_iadd_imm(&b, base, i * 4), .align_mul = 4);
      }
   }

   nir_opt_constant_folding(b.shader);
   nir_opt_copy_prop(b.shader);
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);
   return b;
}

uint32_t
memory_at(uint64_t address)
{
   return (uint32_t)(address * 0x9e3779b1u) ^ 0x5bd1e995;
}

struct interpreter {
   nir_function_impl *impl;
   struct inputs in;
   std::vector<std::array<nir_const_value, NIR_MAX_VEC_COMPONENTS>> values;
   std::vector<uint32_t> out;
   nir_block *previous = NULL;
   unsigned loads = 0;

   interpreter(nir_shader *s, struct inputs in)
       : impl(nir_shader_get_entrypoint(s)), in(in), values(impl->ssa_alloc),
         out(64)
   {
      run(&impl->body);
   }

   uint64_t u(const nir_src &src)
   {
      const nir_const_value v = values[src.ssa->index][0];
      return src.ssa->bit_size == 64   ? v.u64
             : src.ssa->bit_size == 32 ? v.u32
                                       : v.b;
   }

   void run(struct exec_list *list)
   {
      foreach_list_typed(nir_cf_node, node, node, list) {
         if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            run(u(nif->condition) ? &nif->then_list : &nif->else_list);
         } else {
            ASSERT_EQ(node->type, nir_cf_node_block);
            run_block(nir_cf_node_as_block(node));
         }
      }
   }

   void run_block(nir_block *block)
   {
      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_load_const: {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            for (unsigned c = 0; c < lc->def.num_components; ++c)
               values[lc->def.index][c] = lc->value[c];
            break;
         }
         case nir_instr_type_phi: {
            nir_phi_instr *phi = nir_instr_as_phi(instr);
            nir_foreach_phi_src(src, phi) {
               if (src->pred == previous)
                  values[phi->def.index] = values[src->src.ssa->index];
            }
            break;
         }
         case nir_instr_type_alu:
            run_alu(nir_instr_as_alu(instr));
            break;
         case nir_instr_type_intrinsic:
            run_intrinsic(nir_instr_as_intrinsic(instr));
            break;
         default:
            FAIL() << "unexpected instruction";
         }
      }

      previous = block;
   }

   void run_alu(nir_alu_instr *alu)
   {
      const nir_op_info *info = &nir_op_infos[alu->op];
      nir_const_value src[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS];
      nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
      unsigned bit_size =
         nir_alu_type_get_type_size(info->output_type) ? 0 : alu->def.bit_size;

      for (unsigned i = 0; i < info->num_inputs; ++i) {
         nir_def *def = alu->src[i].src.ssa;
         for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(alu, i); ++c)
            src[i][c] = values[def->index][alu->src[i].swizzle[c]];
         srcs[i] = src[i];
         if (!bit_size && !nir_alu_type_get_type_size(info->input_types[i]))
            bit_size = def->bit_size;
      }

      uint16_t poison = 0;
      nir_eval_const_opcode(alu->op, values[alu->def.index].data(), &poison,
                            alu->def.num_components, bit_size ? bit_size : 32,
                            srcs, 0);
   }

   void run_intrinsic(nir_intrinsic_instr *intr)
   {
      if (intr->intrinsic == nir_intrinsic_store_shared) {
         out[u(intr->src[1]) / 4] = u(intr->src[0]);
         return;
      }

      auto &def = values[intr->def.index];

      switch (intr->intrinsic) {
      case nir_intrinsic_load_local_invocation_index:
         def[0].u32 = in.x;
         break;
      case nir_intrinsic_load_subgroup_id:
         def[0].u32 = in.shift;
         break;
      case nir_intrinsic_load_preamble:
         def[0].u32 = nir_intrinsic_base(intr) == 0 ? in.x : in.shift;
         break;
      case nir_intrinsic_load_global_bounded:
      case nir_intrinsic_load_global_constant_bounded: {
         const uint64_t offset = u(intr->src[1]), bound = u(intr->src[2]);
         def[0].u32 =
            offset + 4 <= bound ? memory_at(u(intr->src[0]) + offset) : 0;
         ++loads;
         break;
      }
      case nir_intrinsic_load_global:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_agx:
      case nir_intrinsic_load_constant_agx: {
         uint64_t address;
         if (intr->intrinsic == nir_intrinsic_load_agx ||
             intr->intrinsic == nir_intrinsic_load_constant_agx) {
            const uint64_t base = u(intr->src[0]);
            const uint32_t idx = (uint32_t)u(intr->src[1]);
            const uint64_t ext = nir_intrinsic_sign_extend(intr)
                                    ? (uint64_t)(int64_t)(int32_t)idx
                                    : (uint64_t)idx;
            const unsigned mem_base = nir_intrinsic_base(intr);
            const enum pipe_format format = nir_intrinsic_format(intr);
            const unsigned fs =
               util_logbase2(util_format_get_blocksize(format));
            const unsigned scale = (mem_base & AGX_NIR_MEMORY_INDEX_BYTES)
                                      ? 0
                                      : fs + (mem_base & 7);
            address = base + (ext << scale) +
                      (uint64_t)(int64_t)(int16_t)(
                         mem_base >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
         } else {
            address = u(intr->src[0]);
         }

         if (address == DESC) {
            def[0].u32 = (uint32_t)BASE;
            def[1].u32 = (uint32_t)(BASE >> 32);
            def[2].u32 = in.size;
            def[3].u32 = 0;
            break;
         } else if (address == SHIFT) {
            def[0].u32 = in.shift;
            break;
         }

         /* An unchecked load must stay inside the buffer. */
         EXPECT_GE(address, BASE);
         EXPECT_LE(address + 4 * intr->num_components, BASE + in.size)
            << "x " << in.x << " shift " << in.shift << " size " << in.size;
         for (unsigned c = 0; c < intr->num_components; ++c)
            def[c].u32 = memory_at(address + 4 * c);
         ++loads;
         break;
      }
      default:
         FAIL() << nir_intrinsic_infos[intr->intrinsic].name;
      }
   }
};

unsigned
count_ifs(nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s))
      n += nir_block_get_following_if(block) != NULL;
   return n;
}

/* Every offset near a wrap, the clamp and the end of the buffer reads what the
 * separate loads did. Returns the loads the in-bounds case takes.
 */
unsigned
check(const std::vector<word> &words, enum shape shape, bool constant = false,
      bool uniform_shift = true)
{
   nir_builder a = build(words, shape, constant, uniform_shift);
   nir_builder b = build(words, shape, constant, uniform_shift);

   EXPECT_TRUE(agx_nir_opt_clamped_words(b.shader));
   nir_validate_shader(b.shader, "clamped words");
   EXPECT_EQ(count_ifs(b.shader), 1u);

   const uint32_t sizes[] = {0,     4,         100,        1002,      CLAMP - 4,
                             CLAMP, CLAMP + 4, 0x7ffffff0, 0xffffffff};
   const uint32_t shifts[] = {0, 4, 12};

   for (uint32_t size : sizes) {
      for (uint32_t shift : shifts) {
         const uint32_t centers[] = {0, 256, size, CLAMP, 0x80000040};

         for (uint32_t center : centers) {
            for (int delta = -80; delta <= 80; ++delta) {
               /* Words that are not aligned down start out aligned. */
               uint32_t x = center + (uint32_t)delta;
               if (shape == SHAPE_UNALIGNED)
                  x &= ~3u;

               const struct inputs in = {x, shift, size};
               interpreter before(a.shader, in), after(b.shader, in);
               EXPECT_EQ(before.out, after.out)
                  << "x " << x << " shift " << shift << " size " << size;
               if (::testing::Test::HasFailure())
                  return 0;
            }
         }
      }
   }

   const unsigned loads = interpreter(b.shader, {256, 4, 4096}).loads;
   ralloc_free(a.shader);
   ralloc_free(b.shader);
   return loads;
}

class ClampedWords : public ::testing::Test {
 protected:
   ClampedWords()
   {
      glsl_type_singleton_init_or_ref();
   }
   ~ClampedWords()
   {
      glsl_type_singleton_decref();
   }
};

const std::vector<word> pairs = {
   {0x18, 0}, {0x18, 4}, {0x10, 0}, {0x10, 4},
   {0x20, 0}, {0x20, 4}, {0x28, 4}, {0x28, 0},
};

const std::vector<word> negative = {
   {(uint32_t)-8, 0}, {(uint32_t)-4, 0}, {0, 0}, {4, 0}, {8, 0},
};

} /* namespace */

TEST_F(ClampedWords, SharedShift)
{
   EXPECT_EQ(check(pairs, SHAPE_INNER), 2u);
   EXPECT_EQ(check(pairs, SHAPE_INNER, true), 2u);
   EXPECT_EQ(check(pairs, SHAPE_INNER, false, false), 2u);
   EXPECT_EQ(check(negative, SHAPE_INNER), 2u);
}

TEST_F(ClampedWords, AlignedAfterShift)
{
   EXPECT_EQ(check(pairs, SHAPE_OUTER), 2u);
   EXPECT_EQ(check(negative, SHAPE_OUTER), 2u);
}

TEST_F(ClampedWords, ConstantLimit)
{
   EXPECT_EQ(check(pairs, SHAPE_CONST_LIMIT), 2u);
   EXPECT_EQ(check(negative, SHAPE_CONST_LIMIT), 2u);
}

TEST_F(ClampedWords, AlignedIndex)
{
   EXPECT_EQ(check(pairs, SHAPE_UNALIGNED), 2u);
}

/* A hole costs less than another load. */
TEST_F(ClampedWords, Holes)
{
   EXPECT_EQ(check({{0, 0}, {8, 0}, {12, 0}, {16, 0}, {28, 0}}, SHAPE_INNER),
             2u);
}

static void
expect_unchanged(const std::vector<word> &words, bool store_between = false)
{
   nir_builder b = build(words, SHAPE_INNER, false, true, store_between);
   EXPECT_FALSE(agx_nir_opt_clamped_words(b.shader));
   EXPECT_EQ(count_ifs(b.shader), 0u);
   ralloc_free(b.shader);
}

TEST_F(ClampedWords, Unprofitable)
{
   /* Too few words, and words no vector load covers together. */
   expect_unchanged({{0, 0}, {4, 0}, {8, 0}});
   expect_unchanged({{0, 0}, {32, 0}, {64, 0}, {96, 0}});

   /* Words whose alignment below four bytes differs are not adjacent. */
   expect_unchanged({{0, 0}, {5, 0}, {10, 0}, {15, 0}});
}

TEST_F(ClampedWords, StoreBetween)
{
   expect_unchanged({{0, 0}, {4, 0}, {8, 0}, {12, 0}}, true);
}

/* The second group is indexed by a word of the first. */
TEST_F(ClampedWords, DependentGroups)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "dependent clamped words");
   nir_def *base = nir_imm_int64(&b, BASE);
   nir_def *size = nir_imm_int(&b, 4096);
   nir_def *x = nir_load_local_invocation_index(&b);
   nir_def *sum = nir_imm_int(&b, 0);

   for (unsigned g = 0; g < 2; ++g) {
      nir_def *next = NULL;
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *o = nir_iand_imm(
            &b, nir_umin_imm(&b, nir_iadd_imm(&b, x, i * 4), CLAMP), ~3u);
         next = nir_load_global_bounded(&b, 1, 32, base, o, size,
                                        .access = ACCESS_CAN_REORDER,
                                        .align_mul = 4);
         sum = nir_iadd(&b, sum, next);
      }
      x = next;
   }
   nir_store_shared(&b, sum, nir_imm_int(&b, 0), .align_mul = 4);
   nir_opt_constant_folding(b.shader);
   nir_opt_cse(b.shader);

   EXPECT_TRUE(agx_nir_opt_clamped_words(b.shader));
   nir_validate_shader(b.shader, "dependent clamped words");
   EXPECT_EQ(count_ifs(b.shader), 2u);
   ralloc_free(b.shader);
}

/* The fast-path guard tests the wrapped 32-bit offset before tagging the
 * vector loads ACCESS_IN_BOUNDS. Untrusted SPIR-V NoUnsignedWrap flags and
 * 32-bit amul on the checked index or shift must be cleared so
 * agx_nir_lower_address() with checked offsets cannot widen a wrapping shift
 * or multiply into a 64-bit out-of-bounds read.
 */
TEST_F(ClampedWords, WrappingIndexClearsNowrapForCheckedAddressLowering)
{
   enum index_kind {
      KIND_ISHL_NUW,
      KIND_IAND_ISHL_NUW,
      KIND_IOR_ISHL_NUW,
      KIND_AMUL,
   };

   auto build_case = [](enum index_kind kind, enum shape shape,
                        const std::vector<word> &words, nir_def **idx_op_out) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "clamped words nowrap");

      nir_def *desc = nir_load_global_constant(
         &b, 4, 32, nir_imm_int64(&b, DESC), .align_mul = 16);
      nir_def *base = nir_pack_64_2x32(&b, nir_channels(&b, desc, 0x3));
      nir_def *size = nir_channel(&b, desc, 2);
      /* Unbounded 32-bit index so range analysis cannot prove the shift safe. */
      nir_def *i = nir_load_preamble(&b, 1, 32, .base = 0);

      nir_def *x = NULL;
      nir_def *idx_op = NULL;
      switch (kind) {
      case KIND_ISHL_NUW:
         idx_op = nir_ishl_imm(&b, i, 4);
         nir_def_as_alu(idx_op)->no_unsigned_wrap = true;
         x = idx_op;
         break;
      case KIND_IAND_ISHL_NUW:
         idx_op = nir_ishl_imm(&b, i, 4);
         nir_def_as_alu(idx_op)->no_unsigned_wrap = true;
         x = nir_iand_imm(&b, idx_op, ~3u);
         break;
      case KIND_IOR_ISHL_NUW:
         idx_op = nir_ishl_imm(&b, i, 4);
         nir_def_as_alu(idx_op)->no_unsigned_wrap = true;
         x = nir_ior_imm(&b, idx_op, 4u);
         break;
      case KIND_AMUL:
         idx_op = nir_amul_imm(&b, i, 16);
         x = idx_op;
         break;
      }
      if (idx_op_out)
         *idx_op_out = idx_op;

      nir_def *limit = nir_imm_int(&b, CLAMP);
      for (unsigned w = 0; w < words.size(); ++w) {
         nir_def *o =
            nir_umin(&b, nir_iadd_imm(&b, x, words[w].c), limit);
         if (shape == SHAPE_CONST_LIMIT)
            o = nir_iand_imm(&b, o, ~3u);
         o = nir_iadd_imm(&b, o, words[w].k);

         nir_def *v = nir_load_global_bounded(
            &b, 1, 32, base, o, size,
            .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                            ACCESS_CAN_REORDER),
            .align_mul = 4);
         nir_store_shared(&b, v, nir_imm_int(&b, w * 4), .align_mul = 4);
      }

      nir_opt_constant_folding(b.shader);
      nir_opt_copy_prop(b.shader);
      nir_opt_cse(b.shader);
      nir_opt_dce(b.shader);
      return b;
   };

   const std::vector<word> zero_based = {{0, 0}, {4, 0}, {8, 0}, {12, 0}};
   const std::vector<word> offset_based = {
      {0x10, 0}, {0x14, 0}, {0x18, 0}, {0x1c, 0},
   };

   struct test_case {
      enum index_kind kind;
      enum shape shape;
      const std::vector<word> *words;
      uint32_t wrap_i;
   };

   const test_case cases[] = {
      {KIND_ISHL_NUW, SHAPE_UNALIGNED, &zero_based, 0x10000000u},
      {KIND_ISHL_NUW, SHAPE_CONST_LIMIT, &zero_based, 0x10000000u},
      {KIND_IAND_ISHL_NUW, SHAPE_UNALIGNED, &zero_based, 0x10000000u},
      {KIND_IOR_ISHL_NUW, SHAPE_UNALIGNED, &zero_based, 0x10000000u},
      {KIND_AMUL, SHAPE_UNALIGNED, &zero_based, 0x10000000u},
      {KIND_AMUL, SHAPE_UNALIGNED, &offset_based, 0x0fffffffu},
   };

   for (const test_case &tc : cases) {
      for (bool agx3 : {true, false}) {
         nir_builder ref = build_case(tc.kind, tc.shape, *tc.words, NULL);
         nir_def *idx_op = NULL;
         nir_builder opt = build_case(tc.kind, tc.shape, *tc.words, &idx_op);

         ASSERT_TRUE(agx_nir_opt_clamped_words(opt.shader));
         nir_validate_shader(opt.shader, "clamped words nowrap opt");
         EXPECT_EQ(count_ifs(opt.shader), 1u);

         nir_alu_instr *alu = nir_def_as_alu(idx_op);
         EXPECT_FALSE(alu->no_unsigned_wrap);
         EXPECT_FALSE(alu->no_signed_wrap);
         if (tc.kind == KIND_AMUL) {
            EXPECT_EQ(alu->op, nir_op_imul);
         }

         nir_opt_algebraic(opt.shader);
         agx_nir_fold_aligned_masks(opt.shader);
         nir_opt_copy_prop(opt.shader);
         nir_opt_constant_folding(opt.shader);
         nir_opt_dce(opt.shader);
         agx_nir_lower_address(opt.shader, agx3, agx3, true);
         nir_validate_shader(opt.shader, "clamped words nowrap lowered");

         const uint32_t test_indices[] = {tc.wrap_i, tc.wrap_i + 1u, 0u, 1u,
                                          256u};
         for (uint32_t idx : test_indices) {
            const struct inputs in = {idx, 0, 4096};
            interpreter before(ref.shader, in), after(opt.shader, in);
            EXPECT_EQ(before.out, after.out)
               << "kind " << tc.kind << " shape " << tc.shape << " agx3 "
               << agx3 << " i " << std::hex << idx;
            if (idx == tc.wrap_i) {
               EXPECT_EQ(after.loads, 1u);
            }
         }

         ralloc_free(ref.shader);
         ralloc_free(opt.shader);
      }
   }
}

TEST_F(ClampedWords, WrappingShiftClearsNowrapForCheckedAddressLowering)
{
   for (bool uniform_shift : {true, false}) {
      for (bool use_amul : {false, true}) {
         auto build_shift_case = [&](nir_def **shift_op_out) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "clamped words shift");

            nir_def *desc = nir_load_global_constant(
               &b, 4, 32, nir_imm_int64(&b, DESC), .align_mul = 16);
            nir_def *base = nir_pack_64_2x32(&b, nir_channels(&b, desc, 0x3));
            nir_def *size = nir_channel(&b, desc, 2);
            nir_def *raw_s =
               uniform_shift
                  ? nir_load_global_constant(
                       &b, 1, 32, nir_imm_int64(&b, SHIFT), .align_mul = 4)
                  : nir_load_preamble(&b, 1, 32, .base = 4);
            nir_def *shift = use_amul ? nir_amul_imm(&b, raw_s, 4)
                                      : nir_ishl_imm(&b, raw_s, 2);
            if (!use_amul)
               nir_def_as_alu(shift)->no_unsigned_wrap = true;
            if (shift_op_out)
               *shift_op_out = shift;

            nir_def *x = nir_load_local_invocation_index(&b);
            nir_def *limit =
               nir_iadd(&b, nir_imm_int(&b, CLAMP), nir_ineg(&b, shift));

            for (unsigned w = 0; w < 4; ++w) {
               nir_def *o = nir_umin(&b, nir_iadd_imm(&b, x, w * 4), limit);
               o = nir_iand_imm(&b, o, ~3u);
               o = nir_iadd(&b, o, shift);

               nir_def *v = nir_load_global_bounded(
                  &b, 1, 32, base, o, size,
                  .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                                  ACCESS_CAN_REORDER),
                  .align_mul = 4);
               nir_store_shared(&b, v, nir_imm_int(&b, w * 4), .align_mul = 4);
            }

            nir_opt_constant_folding(b.shader);
            nir_opt_copy_prop(b.shader);
            nir_opt_cse(b.shader);
            nir_opt_dce(b.shader);
            return b;
         };

         nir_builder ref = build_shift_case(NULL);
         nir_def *shift_op = NULL;
         nir_builder opt = build_shift_case(&shift_op);

         ASSERT_TRUE(agx_nir_opt_clamped_words(opt.shader));
         nir_validate_shader(opt.shader, "clamped words shift opt");
         EXPECT_EQ(count_ifs(opt.shader), 1u);

         nir_alu_instr *alu = nir_def_as_alu(shift_op);
         EXPECT_FALSE(alu->no_unsigned_wrap);
         EXPECT_FALSE(alu->no_signed_wrap);
         if (use_amul) {
            EXPECT_EQ(alu->op, nir_op_imul);
         }

         nir_opt_algebraic(opt.shader);
         agx_nir_fold_aligned_masks(opt.shader);
         nir_opt_copy_prop(opt.shader);
         nir_opt_constant_folding(opt.shader);
         nir_opt_dce(opt.shader);
         agx_nir_lower_address(opt.shader, true, true, true);
         nir_validate_shader(opt.shader, "clamped words shift lowered");

         /* raw_s = 0x40000001 wraps raw_s * 4 to 4 in 32-bit arithmetic. */
         const struct inputs in = {0u, 0x40000001u, 4096u};
         interpreter before(ref.shader, in), after(opt.shader, in);
         EXPECT_EQ(before.out, after.out)
            << "uniform_shift " << uniform_shift << " use_amul " << use_amul;
         EXPECT_EQ(after.loads, 1u);

         ralloc_free(ref.shader);
         ralloc_free(opt.shader);
      }
   }
}

TEST_F(ClampedWords, AliasingStoreAndBarrierHazards)
{
   /* 0: aliased RO load_global_bounded (no RESTRICT) across store_global -> blocked
    * 1: restrict RO load_global_bounded across barrier -> blocked
    * 2: restrict RO load_global_bounded across store_global -> optimizes
    * 3: load_global_constant_bounded across store_global + barrier -> optimizes */
   for (unsigned mode = 0; mode < 4; ++mode) {
      SCOPED_TRACE(mode);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "clamped_words_hazards");

      nir_def *desc = nir_load_global_constant(
         &b, 4, 32, nir_imm_int64(&b, DESC), .align_mul = 16);
      nir_def *base = nir_pack_64_2x32(&b, nir_channels(&b, desc, 0x3));
      nir_def *size = nir_channel(&b, desc, 2);
      nir_def *out_base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_load_local_invocation_index(&b);
      nir_def *limit = nir_imm_int(&b, CLAMP);

      const gl_access_qualifier acc = (gl_access_qualifier)(
         ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
         ((mode == 1 || mode == 2) ? ACCESS_RESTRICT : 0));

      nir_def *sum = nir_imm_int(&b, 0);
      for (unsigned w = 0; w < 4; ++w) {
         nir_def *o =
            nir_iand_imm(&b, nir_umin(&b, nir_iadd_imm(&b, x, w * 4), limit), ~3u);
         nir_def *v =
            mode == 3
               ? nir_load_global_constant_bounded(&b, 1, 32, base, o, size,
                                                  .align_mul = 4)
               : nir_load_global_bounded(&b, 1, 32, base, o, size,
                                         .access = acc, .align_mul = 4);
         sum = nir_iadd(&b, sum, v);
         if (w == 1) {
            if (mode == 0 || mode == 2 || mode == 3) {
               nir_store_global(&b, sum, out_base, .write_mask = 1,
                                .align_mul = 4);
            }
            if (mode == 1 || mode == 3) {
               nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                           .memory_scope = SCOPE_WORKGROUP,
                           .memory_semantics = NIR_MEMORY_ACQ_REL,
                           .memory_modes = nir_var_mem_global);
            }
         }
      }
      nir_store_shared(&b, sum, nir_imm_int(&b, 0), .align_mul = 4);
      nir_opt_constant_folding(b.shader);
      nir_opt_cse(b.shader);

      const bool expect_opt = mode >= 2;
      EXPECT_EQ(agx_nir_opt_clamped_words(b.shader), expect_opt);
      nir_validate_shader(b.shader, "clamped_words_hazards");
      EXPECT_EQ(count_ifs(b.shader), expect_opt ? 1u : 0u);
      ralloc_free(b.shader);
   }
}
