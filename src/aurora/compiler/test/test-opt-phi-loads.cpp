/* SPDX-License-Identifier: MIT */

#include <map>
#include <vector>
#include "compiler/nir/nir_builder.h"
#include <gtest/gtest.h>
extern "C" {
#include "agx_compiler.h"
#include "agx_nir.h"
}

namespace {

constexpr auto READ_ONLY =
   (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

struct Side {
   uint64_t base;
   int32_t index;
   unsigned flags; /* BASE without the byte offset */
   bool sign_extend;
   int offset_B; /* of the structure */

   uint64_t address(unsigned size_B, int field_B) const
   {
      const unsigned shift = flags == AGX_NIR_MEMORY_INDEX_BYTES
                                ? 0
                                : flags + util_logbase2(size_B);
      const uint64_t index64 =
         sign_extend ? (uint64_t)(int64_t)index : (uint64_t)(uint32_t)index;
      return base + (index64 << shift) + (int64_t)(offset_B + field_B);
   }
};

class PhiLoads : public testing::Test {
 protected:
   PhiLoads()
       : b(nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                          "phi loads"))
   {
      out = nir_load_preamble(&b, 1, 64, .base = 0);
      cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   }

   ~PhiLoads()
   {
      ralloc_free(b.shader);
   }

   /* One definition per value, as after CSE. */
   nir_def *constant(uint64_t value)
   {
      nir_def *&def = constants[value];
      if (!def) {
         nir_builder top = nir_builder_at(nir_before_impl(b.impl));
         def = nir_imm_int64(&top, value);
      }
      return def;
   }

   nir_def *load(const Side &side, int field_B, unsigned num_components,
                 unsigned bit_size = 32,
                 enum gl_access_qualifier access = READ_ONLY)
   {
      nir_def *index = nir_imm_int(&b, side.index);
      if (opaque) {
         index = nir_load_preamble(&b, 1, 32, .base = 100);
         indices.push_back({index, side.index});
      }
      return nir_load_agx(
         &b, num_components, bit_size, constant(side.base), index,
         .access = access,
         .base = static_cast<int>(
            side.flags | (unsigned)(uint16_t)(side.offset_B + field_B)
                            << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
         .format = bit_size == 16 ? PIPE_FORMAT_R16_UINT : PIPE_FORMAT_R32_UINT,
         .sign_extend = side.sign_extend);
   }

   void store(nir_def *value)
   {
      nir_store_global(&b, value, nir_iadd_imm(&b, out, 16 * stores++),
                       .align_mul = 4);
   }

   /* Merge `count` words that each side loads in vectors of its own size. */
   std::vector<nir_def *> structure(const Side &a, const Side &c,
                                    unsigned count, unsigned bit_size = 32,
                                    enum gl_access_qualifier access = READ_ONLY)
   {
      std::vector<nir_def *> words[2];
      nir_if *nif = nir_push_if(&b, cond);
      for (unsigned s = 0; s < 2; ++s) {
         const unsigned width = s ? 3 : 4;
         for (unsigned i = 0; i < count; i += width) {
            const unsigned n = MIN2(width, count - i);
            nir_def *vec =
               load(s ? c : a, i * bit_size / 8, n, bit_size, access);
            for (unsigned j = 0; j < n; ++j)
               words[s].push_back(nir_channel(&b, vec, j));
         }
         /* One side computes one index. */
         if (opaque) {
            nir_def *index = NULL;
            for (auto &i : indices) {
               if (nir_def_block(i.def) != nir_cursor_current_block(b.cursor))
                  continue;
               if (index)
                  nir_def_rewrite_uses(i.def, index);
               else
                  index = i.def;
            }
         }
         if (s == 0)
            nir_push_else(&b, nif);
      }
      nir_pop_if(&b, nif);
      merge = nir_cursor_current_block(b.cursor);
      sides_of_merge[0] = nir_if_last_then_block(nif);
      sides_of_merge[1] = nir_if_last_else_block(nif);

      std::vector<nir_def *> phis;
      for (unsigned i = 0; i < count; ++i)
         phis.push_back(nir_if_phi(&b, words[0][i], words[1][i]));
      return phis;
   }

   /* Use each word in a later branch. */
   nir_block *use_later(const std::vector<nir_def *> &words)
   {
      nir_push_if(&b, cond);
      nir_block *block = nir_cursor_current_block(b.cursor);
      for (nir_def *word : words)
         store(word);
      nir_pop_if(&b, NULL);
      return block;
   }

   bool run()
   {
      nir_divergence_analysis(b.shader);
      nir_validate_shader(b.shader, "before phi loads");
      const bool progress = agx_nir_opt_phi_loads(b.shader);
      nir_validate_shader(b.shader, "after phi loads");

      /* Reveal the indices, so that the addresses fold. */
      for (auto &index : indices) {
         nir_builder at = nir_builder_at(nir_after_def(index.def));
         nir_def_rewrite_uses(index.def, nir_imm_int(&at, index.value));
      }
      indices.clear();
      constants.clear();
      nir_metadata_invalidate(b.shader);
      nir_opt_dce(b.shader);
      nir_opt_constant_folding(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after cleanup");
      return progress;
   }

   std::vector<nir_intrinsic_instr *> loads(nir_block *in = NULL)
   {
      std::vector<nir_intrinsic_instr *> list;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic || (in && in != block))
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_agx ||
                intr->intrinsic == nir_intrinsic_load_constant_agx)
               list.push_back(intr);
         }
      }
      return list;
   }

   unsigned count_phis(nir_block *block)
   {
      unsigned count = 0;
      nir_foreach_phi(phi, block)
         ++count;
      return count;
   }

   nir_builder b;
   struct Index {
      nir_def *def;
      int32_t value;
   };

   nir_def *out, *cond;
   bool opaque = false; /* hide the values of indices from the pass */
   std::vector<Index> indices;
   std::map<uint64_t, nir_def *> constants;
   nir_block *merge = NULL, *sides_of_merge[2] = {};
   unsigned stores = 0;
};

constexpr Side TABLE = {0x1000000000, 3, 2, false, 80};
constexpr Side BUFFER = {0x2000000000, 768, AGX_NIR_MEMORY_INDEX_BYTES, false,
                         0};

} // namespace

TEST_F(PhiLoads, LoadsTheStructureWhereItIsUsed)
{
   auto words = structure(TABLE, BUFFER, 12);
   nir_block *user = use_later(words);

   ASSERT_TRUE(run());
   EXPECT_EQ(count_phis(merge), 1u);
   EXPECT_EQ(loads().size(), 3u);
   EXPECT_EQ(loads(user).size(), 3u);
   for (nir_intrinsic_instr *intr : loads()) {
      EXPECT_EQ(intr->def.num_components, 4u);
      EXPECT_EQ(nir_intrinsic_access(intr), READ_ONLY);
   }
   EXPECT_FALSE(agx_nir_opt_phi_loads(b.shader));
}

/* Whichever side ran, a moved load reads what that side read. */
TEST_F(PhiLoads, KeepsEveryAddress)
{
   const Side sides[] = {
      TABLE,
      BUFFER,
      {0x1000000000, -5, 0, true, 32},
      {0x1000000000, -5, 1, false, -64},
      {0x1000000000, 0, 3, false, 0},
      {0xfffffff0, 0x7fffffff, 3, true, 32000},
      {0x3000000000, -4096, AGX_NIR_MEMORY_INDEX_BYTES, true, -32768},
   };

   for (unsigned variant = 0; variant < 4; ++variant) {
      const unsigned bit_size = variant & 1 ? 32 : 16;
      const unsigned size_B = bit_size / 8;
      const unsigned count = 10;
      opaque = variant & 2;

      for (const Side &a : sides) {
         for (const Side &c : sides) {
            nir_block *user = use_later(structure(a, c, count, bit_size));
            ASSERT_TRUE(run());

            unsigned loaded = 0;
            for (nir_intrinsic_instr *intr : loads(user)) {
               const unsigned raw_flags =
                  nir_intrinsic_base(intr) & ~AGX_NIR_MEMORY_BYTE_OFFSET_MASK;
               const int64_t offset_B =
                  (int16_t)(nir_intrinsic_base(intr) >>
                            AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
               if (nir_def_instr(intr->src[0].ssa)->type ==
                   nir_instr_type_phi) {
                  ASSERT_EQ(nir_src_as_uint(intr->src[1]), 0u);
                  nir_phi_instr *phi = nir_def_as_phi(intr->src[0].ssa);
                  ASSERT_EQ(phi->instr.block, merge);
                  for (unsigned s = 0; s < 2; ++s) {
                     nir_src src =
                        nir_phi_get_src_from_block(phi, sides_of_merge[s])->src;
                     ASSERT_TRUE(nir_src_is_const(src));
                     EXPECT_EQ(nir_src_as_uint(src) + offset_B,
                               (s ? c : a).address(size_B, loaded * size_B));
                  }
               } else {
                  /* Same-base/flags/offset pairs merge a 32-bit index phi
                   * instead of materializing 64-bit addresses. */
                  ASSERT_TRUE(nir_src_is_const(intr->src[0]));
                  ASSERT_EQ(nir_def_instr(intr->src[1].ssa)->type,
                            nir_instr_type_phi);
                  nir_phi_instr *idx_phi = nir_def_as_phi(intr->src[1].ssa);
                  ASSERT_EQ(idx_phi->instr.block, merge);
                  ASSERT_EQ(idx_phi->def.bit_size, 32u);
                  const uint64_t base = nir_src_as_uint(intr->src[0]);
                  const unsigned shift =
                     raw_flags == AGX_NIR_MEMORY_INDEX_BYTES
                        ? 0
                        : raw_flags + util_logbase2(size_B);
                  const bool sext = nir_intrinsic_sign_extend(intr);
                  for (unsigned s = 0; s < 2; ++s) {
                     nir_src src =
                        nir_phi_get_src_from_block(idx_phi, sides_of_merge[s])
                           ->src;
                     ASSERT_TRUE(nir_src_is_const(src));
                     const uint64_t idx64 =
                        sext ? (uint64_t)(int64_t)nir_src_as_int(src)
                             : (uint64_t)nir_src_as_uint(src);
                     EXPECT_EQ(base + (idx64 << shift) + offset_B,
                               (s ? c : a).address(size_B, loaded * size_B));
                  }
               }
               loaded += intr->def.num_components;
            }
            EXPECT_EQ(loaded, count);
         }
      }
   }
}

/* Constant indices in different units still belong to one structure. */
TEST_F(PhiLoads, FoldsConstantIndices)
{
   std::vector<nir_def *> words[2];
   nir_push_if(&b, cond);
   for (const Side &side :
        {Side{0x1000000000, 5, 2, false, 0}, Side{0x1000000000, 24, 0, true, 0},
         Side{0x1000000000, 112, 8, false, 0}}) {
      nir_def *vec = load(side, 0, 4);
      for (unsigned i = 0; i < 4; ++i)
         words[0].push_back(nir_channel(&b, vec, i));
   }
   nir_push_else(&b, NULL);
   for (unsigned v = 0; v < 3; ++v) {
      nir_def *vec = load(BUFFER, 16 * v, 4);
      for (unsigned i = 0; i < 4; ++i)
         words[1].push_back(nir_channel(&b, vec, i));
   }
   nir_pop_if(&b, NULL);
   merge = nir_cursor_current_block(b.cursor);

   std::vector<nir_def *> phis;
   for (unsigned i = 0; i < 12; ++i)
      phis.push_back(nir_if_phi(&b, words[0][i], words[1][i]));
   nir_block *user = use_later(phis);

   ASSERT_TRUE(run());
   EXPECT_EQ(count_phis(merge), 1u);
   EXPECT_EQ(loads(user).size(), 3u);
}

/* Moving a load to where two branches part would not shorten anything. */
TEST_F(PhiLoads, KeepsFieldsThatTwoBranchesRead)
{
   auto words = structure(TABLE, BUFFER, 8);
   use_later(words);
   use_later(words);
   EXPECT_FALSE(run());
}

TEST_F(PhiLoads, MovesConversionsWithTheLoad)
{
   std::vector<nir_def *> words[2];
   nir_push_if(&b, cond);
   nir_def *vec = load(TABLE, 0, 4);
   for (unsigned i = 0; i < 4; ++i)
      words[0].push_back(nir_f2f16(&b, nir_channel(&b, vec, i)));
   nir_def *other = load(TABLE, 16, 2);
   for (unsigned i = 0; i < 2; ++i)
      words[0].push_back(nir_u2u16(&b, nir_channel(&b, other, i)));
   nir_def *tail = load(TABLE, 24, 2);
   for (unsigned i = 0; i < 2; ++i)
      words[0].push_back(nir_u2u16(&b, nir_channel(&b, tail, i)));
   nir_push_else(&b, NULL);
   vec = load(BUFFER, 0, 4);
   for (unsigned i = 0; i < 4; ++i)
      words[1].push_back(nir_f2f16(&b, nir_channel(&b, vec, i)));
   other = load(BUFFER, 16, 2);
   for (unsigned i = 0; i < 2; ++i)
      words[1].push_back(nir_u2u16(&b, nir_channel(&b, other, i)));
   /* The two sides read the last words differently. */
   tail = load(BUFFER, 24, 2);
   for (unsigned i = 0; i < 2; ++i)
      words[1].push_back(nir_f2f16(&b, nir_channel(&b, tail, i)));
   nir_pop_if(&b, NULL);
   merge = nir_cursor_current_block(b.cursor);

   std::vector<nir_def *> phis;
   for (unsigned i = 0; i < 8; ++i)
      phis.push_back(nir_if_phi(&b, words[0][i], words[1][i]));
   nir_block *user = use_later(phis);

   ASSERT_TRUE(run());
   /* The address, and the two words that do not match. */
   EXPECT_EQ(count_phis(merge), 3u);
   ASSERT_EQ(loads(user).size(), 2u);
   EXPECT_EQ(loads(user)[0]->def.num_components, 4u);
   EXPECT_EQ(loads(user)[1]->def.num_components, 2u);
}

TEST_F(PhiLoads, StaysOutOfDeeperLoops)
{
   auto words = structure(TABLE, BUFFER, 8);
   nir_push_if(&b, cond);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader =
      nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   for (nir_def *word : words)
      store(word);
   nir_push_if(&b, nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, loop);
   nir_pop_if(&b, NULL);

   ASSERT_TRUE(run());
   EXPECT_EQ(loads(preheader).size(), 2u);
   EXPECT_EQ(loads().size(), 2u);
}

TEST_F(PhiLoads, LeavesOtherPhisAlone)
{
   enum Case { Mutable, Volatile, Small, UsedAtOnce, LoadedBefore };
   for (Case c : {Mutable, Volatile, Small, UsedAtOnce, LoadedBefore}) {
      SCOPED_TRACE(c);
      const auto access =
         c == Mutable ? (enum gl_access_qualifier)0
         : c == Volatile
            ? (enum gl_access_qualifier)(READ_ONLY | ACCESS_VOLATILE)
            : READ_ONLY;

      if (c == LoadedBefore) {
         nir_def *first = load(TABLE, 0, 4), *second = load(BUFFER, 0, 4);
         nir_def *a[4], *d[4];
         for (unsigned i = 0; i < 4; ++i) {
            a[i] = nir_channel(&b, first, i);
            d[i] = nir_channel(&b, second, i);
         }
         nir_push_if(&b, cond);
         nir_push_else(&b, NULL);
         nir_pop_if(&b, NULL);

         std::vector<nir_def *> words;
         for (unsigned i = 0; i < 4; ++i)
            words.push_back(nir_if_phi(&b, a[i], d[i]));
         use_later(words);
         EXPECT_FALSE(run());
         continue;
      }

      auto words = structure(TABLE, BUFFER, c == Small ? 2 : 8, 32, access);
      if (c == UsedAtOnce) {
         for (nir_def *word : words)
            store(word);
      } else {
         use_later(words);
      }
      EXPECT_FALSE(run());
   }
}

/* 32-bit loads at non-word-stride byte offsets (e.g. 0 and 2) must not be
 * merged into one vector load, or the second word would alias the first. */
TEST_F(PhiLoads, DoesNotMergeUnalignedWordOffsets)
{
   const int offsets[] = {0, 2, 8, 12, 16, 20};
   std::vector<nir_def *> words[2];
   nir_if *nif = nir_push_if(&b, cond);
   for (unsigned s = 0; s < 2; ++s) {
      for (int off : offsets)
         words[s].push_back(load(s ? BUFFER : TABLE, off, 1, 32));
      if (s == 0)
         nir_push_else(&b, nif);
   }
   nir_pop_if(&b, nif);
   merge = nir_cursor_current_block(b.cursor);
   sides_of_merge[0] = nir_if_last_then_block(nif);
   sides_of_merge[1] = nir_if_last_else_block(nif);

   std::vector<nir_def *> phis;
   for (size_t i = 0; i < sizeof(offsets) / sizeof(offsets[0]); ++i)
      phis.push_back(nir_if_phi(&b, words[0][i], words[1][i]));
   nir_block *user = use_later(phis);

   ASSERT_TRUE(run());
   EXPECT_EQ(count_phis(merge), 1u);
   /* Offsets 0 and 2 must be two separate 1-component loads; 8, 12, 16, 20
    * pack into a single 4-component load. */
   auto moved = loads(user);
   ASSERT_EQ(moved.size(), 3u);
   EXPECT_EQ(moved[0]->def.num_components, 1u);
   EXPECT_EQ(moved[1]->def.num_components, 1u);
   EXPECT_EQ(moved[2]->def.num_components, 4u);

   const int expected_off[] = {0, 2, 8};
   for (unsigned k = 0; k < 3; ++k) {
      nir_phi_instr *phi = nir_def_as_phi(moved[k]->src[0].ssa);
      const int64_t offset_B = (int16_t)(nir_intrinsic_base(moved[k]) >>
                                         AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
      for (unsigned s = 0; s < 2; ++s) {
         nir_src src =
            nir_phi_get_src_from_block(phi, sides_of_merge[s])->src;
         ASSERT_TRUE(nir_src_is_const(src));
         EXPECT_EQ(nir_src_as_uint(src) + offset_B,
                   (s ? BUFFER : TABLE).address(4, expected_off[k]));
      }
   }
}

/* A vector load with a surviving use inside a branch must not be duplicated
 * after the merge. */
TEST_F(PhiLoads, LeavesPartiallyUsedLoadsAlone)
{
   std::vector<nir_def *> words[2];
   nir_if *nif = nir_push_if(&b, cond);
   nir_def *a0 = load(TABLE, 0, 4);
   nir_def *a1 = load(TABLE, 16, 4);
   /* Use component 3 of a1 inside the then branch so a1 cannot be removed. */
   store(nir_channel(&b, a1, 3));
   for (unsigned i = 0; i < 4; ++i)
      words[0].push_back(nir_channel(&b, a0, i));
   for (unsigned i = 0; i < 3; ++i)
      words[0].push_back(nir_channel(&b, a1, i));

   nir_push_else(&b, nif);
   nir_def *b0 = load(BUFFER, 0, 4);
   nir_def *b1 = load(BUFFER, 16, 4);
   for (unsigned i = 0; i < 4; ++i)
      words[1].push_back(nir_channel(&b, b0, i));
   for (unsigned i = 0; i < 3; ++i)
      words[1].push_back(nir_channel(&b, b1, i));
   nir_pop_if(&b, nif);
   merge = nir_cursor_current_block(b.cursor);

   std::vector<nir_def *> phis;
   for (size_t i = 0; i < words[0].size(); ++i)
      phis.push_back(nir_if_phi(&b, words[0][i], words[1][i]));
   nir_block *user = use_later(phis);

   ASSERT_TRUE(run());
   /* Only the 4 words from a0/b0 move; the 3 words from a1/b1 stay as phis
    * so a1 is not loaded twice on the then path. */
   EXPECT_EQ(count_phis(merge), 4u);
   ASSERT_EQ(loads(user).size(), 1u);
   EXPECT_EQ(loads(user)[0]->def.num_components, 4u);
}

/* A wide structure loaded before a branch and conditionally replaced inside
 * one arm sinks to a single 32-bit index phi and preserves vec4 coalescing
 * across unused middle components of an original vec4 load. */
TEST_F(PhiLoads, DominatingSideUsesIndexPhiAndCoalescesVec4Gap)
{
   opaque = true;
   const Side dom_side = {0x1000000000, 5, 2, false, 64};
   const Side alt_side = {0x1000000000, 17, 2, false, 64};

   nir_def *d0 = load(dom_side, 0, 4);
   nir_def *d1 = load(dom_side, 16, 4);
   nir_def *d2 = load(dom_side, 32, 4);
   /* Use one component before the branch so the dominating loads stay live
    * prior to the branch while their merged fields no longer span the branch. */
   store(nir_channel(&b, d0, 0));

   /* Re-use one opaque index across the dominating side's three loads. */
   nir_def *dom_idx = indices[0].def;
   for (size_t i = 1; i < indices.size(); ++i)
      nir_def_rewrite_uses(indices[i].def, dom_idx);

   std::vector<nir_def *> dom_words;
   for (unsigned i = 0; i < 4; ++i)
      dom_words.push_back(nir_channel(&b, d0, i));
   for (unsigned i = 0; i < 4; ++i)
      dom_words.push_back(nir_channel(&b, d1, i));
   for (unsigned i : {0u, 1u, 3u})
      dom_words.push_back(nir_channel(&b, d2, i));

   nir_if *nif = nir_push_if(&b, cond);
   const size_t alt_start = indices.size();
   nir_def *a0 = load(alt_side, 0, 4);
   nir_def *a1 = load(alt_side, 16, 4);
   nir_def *a2 = load(alt_side, 32, 4);
   nir_def *alt_idx = indices[alt_start].def;
   for (size_t i = alt_start + 1; i < indices.size(); ++i)
      nir_def_rewrite_uses(indices[i].def, alt_idx);

   std::vector<nir_def *> alt_words;
   for (unsigned i = 0; i < 4; ++i)
      alt_words.push_back(nir_channel(&b, a0, i));
   for (unsigned i = 0; i < 4; ++i)
      alt_words.push_back(nir_channel(&b, a1, i));
   for (unsigned i : {0u, 1u, 3u})
      alt_words.push_back(nir_channel(&b, a2, i));

   nir_push_else(&b, nif);
   nir_pop_if(&b, nif);
   merge = nir_cursor_current_block(b.cursor);
   sides_of_merge[0] = nir_if_last_then_block(nif);
   sides_of_merge[1] = nir_if_last_else_block(nif);

   /* Select components .x/.y/.w from d2/a2 (gap at .z) plus all of d0/d1. */
   std::vector<nir_def *> phis;
   for (size_t i = 0; i < dom_words.size(); ++i)
      phis.push_back(nir_if_phi(&b, alt_words[i], dom_words[i]));

   nir_block *user = use_later(phis);
   ASSERT_TRUE(run());

   /* Only one 32-bit index phi remains in the merge block. */
   EXPECT_EQ(count_phis(merge), 1u);
   nir_phi_instr *idx_phi = NULL;
   nir_foreach_phi(phi, merge)
      idx_phi = phi;
   ASSERT_NE(idx_phi, nullptr);
   EXPECT_EQ(idx_phi->def.bit_size, 32u);

   /* The three original vec4 loads (including the .x/.y/.w gapped load)
    * remain three vec4 loads in `user`, with zero in-branch loads left. */
   EXPECT_EQ(loads(sides_of_merge[0]).size(), 0u);
   auto moved = loads(user);
   ASSERT_EQ(moved.size(), 3u);
   for (unsigned k = 0; k < 3; ++k) {
      EXPECT_EQ(moved[k]->def.num_components, 4u);
      EXPECT_EQ(moved[k]->src[1].ssa, &idx_phi->def);
   }
}

/* Small dominating-side groups (< 16 halves) stay untouched so we do not
 * duplicate loads for tiny savings. */
TEST_F(PhiLoads, LeavesSmallDominatingGroupAlone)
{
   opaque = true;
   const Side dom_side = {0x1000000000, 5, 2, false, 64};
   const Side alt_side = {0x1000000000, 17, 2, false, 64};

   nir_def *d0 = load(dom_side, 0, 4);
   store(nir_channel(&b, d0, 0));
   nir_def *dw[4], *aw[4];
   for (unsigned i = 0; i < 4; ++i)
      dw[i] = nir_channel(&b, d0, i);

   nir_if *nif = nir_push_if(&b, cond);
   nir_def *a0 = load(alt_side, 0, 4);
   for (unsigned i = 0; i < 4; ++i)
      aw[i] = nir_channel(&b, a0, i);
   nir_push_else(&b, nif);
   nir_pop_if(&b, nif);
   merge = nir_cursor_current_block(b.cursor);

   std::vector<nir_def *> phis;
   for (unsigned i = 0; i < 4; ++i)
      phis.push_back(nir_if_phi(&b, aw[i], dw[i]));
   use_later(phis);
   EXPECT_FALSE(run());
}
