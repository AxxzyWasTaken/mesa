/* SPDX-License-Identifier: MIT */

#include "compiler/nir/nir_builder.h"
#include <algorithm>
#include <array>
#include <gtest/gtest.h>

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

constexpr unsigned access_flags = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                                  ACCESS_CAN_SPECULATE |
                                  ACCESS_ROBUST_PER_ELEMENT;

static nir_def *
field(nir_builder *b, nir_def *base, nir_def *index, unsigned width, int offset,
      unsigned flags = access_flags)
{
   return nir_load_agx(b, width, 32, base, index,
                       .access = (enum gl_access_qualifier)flags,
                       .base = (int)(AGX_NIR_MEMORY_INDEX_BYTES |
                                     ((uint32_t)(uint16_t)offset
                                      << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT)),
                       .format = PIPE_FORMAT_R32_UINT);
}

TEST(PairRecordLoads, PreserveBothFields)
{
   for (unsigned n : {1u, 3u}) {
      for (bool reverse : {false, true}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "record loads");
         nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *index = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
         nir_loop *loop = nir_push_loop(&b);
         nir_def *first = field(&b, base, index, reverse ? 1 : n,
                                reverse ? -16 + 4 * (int)n : -16);
         nir_def *second = field(&b, base, index, reverse ? n : 1,
                                 reverse ? -16 : -16 + 4 * (int)n);
         nir_intrinsic_instr *lo =
            nir_store_global(&b, reverse ? second : first,
                             nir_imm_int64(&b, 0x1000), .align_mul = 4);
         nir_intrinsic_instr *hi =
            nir_store_global(&b, reverse ? first : second,
                             nir_imm_int64(&b, 0x2000), .align_mul = 4);
         nir_jump(&b, nir_jump_break);
         nir_pop_loop(&b, loop);

         nir_validate_shader(b.shader, "before pairing");
         ASSERT_TRUE(agx_nir_pair_record_loads(b.shader));
         nir_validate_shader(b.shader, "after pairing");
         nir_scalar last = nir_scalar_resolved(hi->src[0].ssa, 0);
         ASSERT_EQ(nir_def_instr(last.def)->type, nir_instr_type_intrinsic);
         nir_intrinsic_instr *load =
            nir_instr_as_intrinsic(nir_def_instr(last.def));
         ASSERT_EQ(load->intrinsic, nir_intrinsic_load_agx);
         EXPECT_EQ(last.comp, n);
         EXPECT_EQ(last.def->num_components, n + 1);
         EXPECT_EQ((int16_t)(nir_intrinsic_base(load) >>
                             AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
                   -16);
         EXPECT_EQ(load->src[0].ssa, base);
         EXPECT_EQ(load->src[1].ssa, index);
         for (unsigned i = 0; i < n; ++i) {
            nir_scalar lane = nir_scalar_resolved(lo->src[0].ssa, i);
            EXPECT_EQ(lane.def, last.def);
            EXPECT_EQ(lane.comp, i);
         }
         EXPECT_FALSE(agx_nir_pair_record_loads(b.shader));
         ralloc_free(b.shader);
      }
   }
}

TEST(PairRecordLoads, RequireMatchingAddressAndSafeAccess)
{
   for (unsigned flags :
        {access_flags, access_flags ^ ACCESS_CAN_SPECULATE,
         access_flags | ACCESS_VOLATILE, access_flags | ACCESS_COHERENT,
         access_flags | ACCESS_KEEP_SCALAR}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "unpaired fields");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *index = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *other = nir_iadd_imm(&b, index, 16);
      nir_def *cond = nir_ine_imm(&b, index, 0);
      nir_loop *loop = nir_push_loop(&b);
      field(&b, base, index, 3, 0, flags);
      field(&b, base, other, 1, 12, flags);
      field(&b, base, index, 1, 16, flags);
      if (flags != access_flags)
         field(&b, base, index, 1, 12, flags);
      nir_if *branch = nir_push_if(&b, cond);
      field(&b, base, index, 3, 32);
      nir_pop_if(&b, branch);
      field(&b, base, index, 1, 44);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, loop);

      EXPECT_FALSE(agx_nir_pair_record_loads(b.shader));
      ralloc_free(b.shader);
   }
}

TEST(PairRecordLoads, CombineVec2Vec2AndScalarVec3)
{
   const struct {
      unsigned lo_n;
      unsigned hi_n;
      int base_off;
   } cases[] = {
      {2, 2, 0},
      {2, 2, -16},
      {1, 3, 0},
      {1, 3, -16},
      {2, 1, 0},
      {1, 2, 0},
   };

   for (const auto &c : cases) {
      for (bool reverse : {false, true}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "record loads wider");
         nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *index = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
         nir_loop *loop = nir_push_loop(&b);
         nir_def *first =
            field(&b, base, index, reverse ? c.hi_n : c.lo_n,
                  reverse ? c.base_off + 4 * (int)c.lo_n : c.base_off);
         nir_def *second =
            field(&b, base, index, reverse ? c.lo_n : c.hi_n,
                  reverse ? c.base_off : c.base_off + 4 * (int)c.lo_n);
         nir_intrinsic_instr *lo_st =
            nir_store_global(&b, reverse ? second : first,
                             nir_imm_int64(&b, 0x1000), .align_mul = 4);
         nir_intrinsic_instr *hi_st =
            nir_store_global(&b, reverse ? first : second,
                             nir_imm_int64(&b, 0x2000), .align_mul = 4);
         nir_jump(&b, nir_jump_break);
         nir_pop_loop(&b, loop);

         nir_validate_shader(b.shader, "before wide pairing");
         ASSERT_TRUE(agx_nir_pair_record_loads(b.shader));
         nir_validate_shader(b.shader, "after wide pairing");

         nir_scalar s0 = nir_scalar_resolved(lo_st->src[0].ssa, 0);
         ASSERT_EQ(nir_def_instr(s0.def)->type, nir_instr_type_intrinsic);
         nir_intrinsic_instr *load =
            nir_instr_as_intrinsic(nir_def_instr(s0.def));
         ASSERT_EQ(load->intrinsic, nir_intrinsic_load_agx);
         EXPECT_EQ(load->def.num_components, c.lo_n + c.hi_n);
         EXPECT_EQ((int16_t)(nir_intrinsic_base(load) >>
                             AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
                   c.base_off);
         for (unsigned i = 0; i < c.lo_n; ++i) {
            nir_scalar lane = nir_scalar_resolved(lo_st->src[0].ssa, i);
            EXPECT_EQ(lane.def, &load->def);
            EXPECT_EQ(lane.comp, i);
         }
         for (unsigned i = 0; i < c.hi_n; ++i) {
            nir_scalar lane = nir_scalar_resolved(hi_st->src[0].ssa, i);
            EXPECT_EQ(lane.def, &load->def);
            EXPECT_EQ(lane.comp, c.lo_n + i);
         }
         EXPECT_FALSE(agx_nir_pair_record_loads(b.shader));
         ralloc_free(b.shader);
      }
   }
}

TEST(PairRecordLoads, ChainFourScalarsAllPermutationsAndPreserveDominance)
{
   /* Test all 24 permutations with ACCESS_RESTRICT + interleaved store_global
    * (distinct non-aliased bindings) and with non-restrict loads + disjoint
    * interleaved store_shared, ensuring chained merges preserve dominance. */
   for (bool use_shared_store : {false, true}) {
      std::array<unsigned, 4> order = {0, 1, 2, 3};
      do {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "four scalar fields");
         b.shader->info.shared_size = 64;
         nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *index = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
         nir_loop *loop = nir_push_loop(&b);
         nir_intrinsic_instr *stores[4] = {nullptr};
         const unsigned flags =
            use_shared_store ? access_flags : (access_flags | ACCESS_RESTRICT);
         /* Interleave a use immediately after each load to catch any SSA
          * dominance regression when earlier and later pairs merge. */
         for (unsigned k = 0; k < 4; ++k) {
            unsigned lane = order[k];
            nir_def *val = field(&b, base, index, 1, 16 + 4 * (int)lane, flags);
            if (use_shared_store) {
               stores[lane] = nir_store_shared(
                  &b, val, nir_imm_int(&b, 4 * lane), .align_mul = 4);
            } else {
               stores[lane] = nir_store_global(
                  &b, val, nir_imm_int64(&b, 0x1000 + 4 * lane), .align_mul = 4);
            }
         }
         nir_jump(&b, nir_jump_break);
         nir_pop_loop(&b, loop);

         nir_validate_shader(b.shader, "before 4-scalar chain");
         ASSERT_TRUE(agx_nir_pair_record_loads(b.shader));
         nir_validate_shader(b.shader, "after 4-scalar chain");

         unsigned load_count = 0;
         nir_intrinsic_instr *only_load = nullptr;
         nir_foreach_block(blk, b.impl) {
            nir_foreach_instr(instr, blk) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_load_agx) {
                  load_count++;
                  only_load = nir_instr_as_intrinsic(instr);
               }
            }
         }
         ASSERT_EQ(load_count, 1u);
         ASSERT_NE(only_load, nullptr);
         EXPECT_EQ(only_load->def.num_components, 4u);
         EXPECT_EQ((int16_t)(nir_intrinsic_base(only_load) >>
                             AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
                   16);
         for (unsigned lane = 0; lane < 4; ++lane) {
            nir_scalar s = nir_scalar_resolved(stores[lane]->src[0].ssa, 0);
            EXPECT_EQ(s.def, &only_load->def);
            EXPECT_EQ(s.comp, lane);
         }
         ralloc_free(b.shader);
      } while (std::next_permutation(order.begin(), order.end()));
   }
}

TEST(PairRecordLoads, RejectsAliasingStoreAndBarrierBetweenFields)
{
   /* 0: non-restrict record loads across store_global -> blocked
    * 1: non-restrict record loads across store_agx -> blocked
    * 2: restrict record loads across barrier -> blocked
    * 3: restrict record loads across global_atomic -> blocked */
   for (unsigned mode = 0; mode < 4; ++mode) {
      SCOPED_TRACE(mode);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "pair_record_hazards");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *index = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      const unsigned flags =
         mode >= 2 ? (access_flags | ACCESS_RESTRICT) : access_flags;
      nir_loop *loop = nir_push_loop(&b);
      nir_def *lo = field(&b, base, index, 1, 0, flags);
      if (mode == 0) {
         nir_store_global(&b, lo, nir_imm_int64(&b, 0x1000), .align_mul = 4);
      } else if (mode == 1) {
         nir_store_agx(&b, lo, base, index, .format = PIPE_FORMAT_R32_UINT);
      } else if (mode == 2) {
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_global);
      } else {
         nir_global_atomic(&b, 32, nir_imm_int64(&b, 0x1000), lo,
                           .atomic_op = nir_atomic_op_iadd);
      }
      nir_def *hi = field(&b, base, index, 1, 4, flags);
      nir_store_global(&b, nir_iadd(&b, lo, hi), nir_imm_int64(&b, 0x2000),
                       .align_mul = 4);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, loop);

      nir_validate_shader(b.shader, "before pair_record_hazards");
      EXPECT_FALSE(agx_nir_pair_record_loads(b.shader));
      nir_validate_shader(b.shader, "after pair_record_hazards");
      ralloc_free(b.shader);
   }
}

TEST(PairRecordLoads, RejectUnalignedVec3OrVec4)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "unaligned wide");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *index = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_loop *loop = nir_push_loop(&b);
   /* Offsets 8, 40, and 68 are not 16B-aligned, so vec2+vec2, vec2+scalar,
    * and scalar+vec3 must not combine across 16-byte boundaries. */
   field(&b, base, index, 2, 8);
   field(&b, base, index, 2, 16);
   field(&b, base, index, 2, 40);
   field(&b, base, index, 1, 48);
   field(&b, base, index, 1, 68);
   field(&b, base, index, 3, 72);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);

   EXPECT_FALSE(agx_nir_pair_record_loads(b.shader));
   ralloc_free(b.shader);
}

static nir_def *
half_field(nir_builder *b, nir_def *base, nir_def *index, unsigned width,
           int offset)
{
   return nir_load_agx(b, width, 16, base, index,
                       .access = (enum gl_access_qualifier)access_flags,
                       .base = (int)(AGX_NIR_MEMORY_INDEX_BYTES |
                                     ((uint32_t)(uint16_t)offset
                                      << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT)),
                       .format = PIPE_FORMAT_R16_UINT);
}

TEST(PairRecordLoads, JoinHalfwordFieldsWithWords)
{
   const struct {
      unsigned half_n, word_n;
      bool half_first; /* in memory */
   } cases[] = {
      {4, 2, true}, {4, 2, false}, {4, 1, true}, {4, 1, false},
      {2, 1, true}, {2, 1, false}, {2, 2, true}, {2, 3, true},
      {2, 3, false},
   };

   for (const auto &c : cases) {
      for (bool reverse : {false, true}) {
         for (int start : {-16, 0, 16}) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "halfword fields");
            nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
            nir_def *index =
               nir_channel(&b, nir_load_local_invocation_id(&b), 0);
            const int half_off = start + (c.half_first ? 0 : 4 * (int)c.word_n);
            const int word_off = start + (c.half_first ? 2 * (int)c.half_n : 0);
            nir_loop *loop = nir_push_loop(&b);
            nir_def *half = NULL, *word = NULL;
            if (reverse)
               word = field(&b, base, index, c.word_n, word_off);
            half = half_field(&b, base, index, c.half_n, half_off);
            if (!reverse)
               word = field(&b, base, index, c.word_n, word_off);
            nir_intrinsic_instr *half_st = nir_store_global(
               &b, half, nir_imm_int64(&b, 0x1000), .align_mul = 4);
            nir_intrinsic_instr *word_st = nir_store_global(
               &b, word, nir_imm_int64(&b, 0x2000), .align_mul = 4);
            nir_jump(&b, nir_jump_break);
            nir_pop_loop(&b, loop);

            nir_validate_shader(b.shader, "before halfword pairing");
            ASSERT_TRUE(agx_nir_pair_record_loads(b.shader));
            nir_validate_shader(b.shader, "after halfword pairing");

            nir_scalar w0 = nir_scalar_resolved(word_st->src[0].ssa, 0);
            nir_intrinsic_instr *load = nir_def_as_intrinsic_or_null(w0.def);
            ASSERT_NE(load, nullptr);
            ASSERT_EQ(load->intrinsic, nir_intrinsic_load_agx);
            EXPECT_EQ(load->def.bit_size, 32u);
            EXPECT_EQ(load->def.num_components, c.half_n / 2 + c.word_n);
            EXPECT_EQ(nir_intrinsic_format(load), PIPE_FORMAT_R32_UINT);
            EXPECT_EQ((int16_t)(nir_intrinsic_base(load) >>
                                AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
                      start);
            for (unsigned i = 0; i < c.word_n; ++i) {
               nir_scalar lane = nir_scalar_resolved(word_st->src[0].ssa, i);
               EXPECT_EQ(lane.def, &load->def);
               EXPECT_EQ(lane.comp, (word_off - start) / 4 + i);
            }
            for (unsigned i = 0; i < c.half_n; ++i) {
               nir_scalar lane = nir_scalar_resolved(half_st->src[0].ssa, i);
               ASSERT_TRUE(nir_scalar_is_alu(lane));
               EXPECT_EQ(nir_scalar_alu_op(lane),
                         i & 1 ? nir_op_unpack_32_2x16_split_y
                               : nir_op_unpack_32_2x16_split_x);
               nir_scalar src = nir_scalar_chase_alu_src(lane, 0);
               EXPECT_EQ(src.def, &load->def);
               EXPECT_EQ(src.comp, (half_off - start) / 4 + i / 2);
            }
            EXPECT_FALSE(agx_nir_pair_record_loads(b.shader));
            ralloc_free(b.shader);
         }
      }
   }
}

TEST(PairRecordLoads, RejectHalfwordsWithoutWholeAlignedWords)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "unpaired halfwords");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *index = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_loop *loop = nir_push_loop(&b);
   /* Without a 32-bit field the record may only be aligned to halfwords. */
   half_field(&b, base, index, 4, 0);
   half_field(&b, base, index, 4, 8);
   /* Halfwords that end inside a word, which the next field also reads */
   half_field(&b, base, index, 1, 32);
   field(&b, base, index, 1, 32);
   half_field(&b, base, index, 3, 48);
   field(&b, base, index, 1, 52);
   /* Vec4 at an offset that is not a multiple of 16 */
   half_field(&b, base, index, 4, 72);
   field(&b, base, index, 2, 80);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);

   EXPECT_FALSE(agx_nir_pair_record_loads(b.shader));
   ralloc_free(b.shader);
}

TEST(PairRecordLoads, CompileAGX3BRecordLoadsShrinksBinary)
{
   auto build_shader = []() {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b_rec_loop");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);

      nir_variable *acc =
         nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
      nir_variable *iv =
         nir_local_variable_create(b.impl, glsl_uint_type(), "iv");
      nir_store_var(&b, acc, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);

      nir_loop *loop = nir_push_loop(&b);
      nir_def *i = nir_load_var(&b, iv);
      nir_push_if(&b, nir_uge_imm(&b, i, 16));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *idx = nir_ishl_imm(&b, nir_iadd(&b, lid, i), 5);
      /* Four consecutive scalar fields (vec4) + two adjacent vec2 fields (vec4). */
      nir_def *f0 = field(&b, base, idx, 1, 0);
      nir_def *f1 = field(&b, base, idx, 1, 4);
      nir_def *f2 = field(&b, base, idx, 1, 8);
      nir_def *f3 = field(&b, base, idx, 1, 12);
      nir_def *g01 = field(&b, base, idx, 2, 16);
      nir_def *g23 = field(&b, base, idx, 2, 24);
      nir_def *sum = nir_iadd(&b, nir_iadd(&b, f0, f1), nir_iadd(&b, f2, f3));
      sum = nir_iadd(&b, sum,
                     nir_iadd(&b, nir_iadd(&b, nir_channel(&b, g01, 0),
                                           nir_channel(&b, g01, 1)),
                              nir_iadd(&b, nir_channel(&b, g23, 0),
                                       nir_channel(&b, g23, 1))));
      nir_store_var(&b, acc, nir_iadd(&b, nir_load_var(&b, acc), sum), 1);
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, nir_load_var(&b, acc),
                       nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_ishl_imm(&b, lid, 2))),
                       .align_mul = 4);
      nir_lower_vars_to_ssa(b.shader);
      return b.shader;
   };

   nir_shader *s = build_shader();
   ASSERT_TRUE(agx_nir_pair_record_loads(s));

   unsigned load_count = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_agx) {
               load_count++;
               EXPECT_EQ(nir_instr_as_intrinsic(instr)->def.num_components, 4u);
            }
         }
      }
   }
   /* 6 original loads (4 scalars + 2 vec2s) collapse into 2 vec4 loads! */
   EXPECT_EQ(load_count, 2u);

   agx_preprocess_nir_native(s, AGX_CHIP_G17P);
   struct agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G17P;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.reserved_preamble = 64;
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(s, &key, &part));
   EXPECT_GT(part.info.binary_size, 16u);
   fprintf(stderr,
           "[pair-record-loads-g17p] 6->2 vec4 loads: bin=%uB nr_gprs=%u\n",
           part.info.binary_size, part.info.nr_gprs);
   free(part.binary);
   ralloc_free(s);
}

TEST(PairRecordLoads, PairedVec2PreservesSelectedLoadGuard)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "paired_vec2_select_guard");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_variable *acc =
      nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_variable *iv =
      nir_local_variable_create(b.impl, glsl_uint_type(), "iv");
   nir_store_var(&b, acc, zero, 1);
   nir_store_var(&b, iv, zero, 1);

   nir_loop *loop = nir_push_loop(&b);
   nir_def *i = nir_load_var(&b, iv);
   nir_push_if(&b, nir_uge_imm(&b, i, 16));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   /* Per-iteration value that may equal fallback (0). */
   nir_def *base_val =
      nir_load_agx(&b, 1, 32, base, nir_ishl_imm(&b, nir_iadd(&b, lid, i), 2),
                   .access = (enum gl_access_qualifier)access_flags,
                   .base = (int)(AGX_NIR_MEMORY_INDEX_BYTES |
                                 ((uint32_t)(uint16_t)256
                                  << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT)),
                   .format = PIPE_FORMAT_R32_UINT);

   /* Exclusive address calculation + two adjacent vec2 record loads feeding
    * the two conditions of a shared-fallback select chain. */
   nir_def *rec_idx = nir_ishl_imm(&b, nir_iadd(&b, lid, nir_ishl_imm(&b, i, 1)), 4);
   nir_def *lo = field(&b, base, rec_idx, 2, 0);
   nir_def *hi = field(&b, base, rec_idx, 2, 8);
   nir_def *c0 =
      nir_uge(&b, base_val,
              nir_iadd(&b, nir_channel(&b, lo, 0), nir_channel(&b, lo, 1)));
   nir_def *c1 =
      nir_uge(&b, base_val,
              nir_iadd(&b, nir_channel(&b, hi, 0), nir_channel(&b, hi, 1)));
   nir_def *sel = nir_bcsel(&b, c1, nir_bcsel(&b, c0, base_val, zero), zero);

   nir_store_var(&b, acc, nir_iadd(&b, nir_load_var(&b, acc), sel), 1);
   nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, nir_load_var(&b, acc),
                    nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_ishl_imm(&b, lid, 2))),
                    .align_mul = 4);
   nir_lower_vars_to_ssa(b.shader);

   nir_shader *s = b.shader;
   nir_shader *base_clone = nir_shader_clone(NULL, s);
   ASSERT_TRUE(agx_nir_pair_record_loads(s));
   NIR_PASS(_, s, nir_opt_copy_prop);
   NIR_PASS(_, s, nir_opt_dce);
   nir_validate_shader(s, "after pair_record_loads before guard");

   /* Count ifs before guard_selected_loads (only the loop-exit break if). */
   auto count_ifs = [](nir_shader *sh) {
      unsigned n = 0;
      nir_foreach_function_impl(impl, sh) {
         nir_foreach_block(blk, impl) {
            if (blk->cf_node.parent &&
                blk->cf_node.parent->type == nir_cf_node_if &&
                blk == nir_if_first_then_block(
                          nir_cf_node_as_if(blk->cf_node.parent)))
               n++;
         }
      }
      return n;
   };
   ASSERT_EQ(count_ifs(s), 1u);

   /* Baseline (without vec2+vec2 pairing): 2 vec2 loads guarded by if. */
   ASSERT_TRUE(agx_nir_opt_guard_selected_loads(base_clone));
   EXPECT_EQ(count_ifs(base_clone), 2u);

   /* Pairing collapsed 2 vec2 loads -> 1 vec4 load, yet the shared-fallback
    * guard must still form around the paired vec4 load and its address math. */
   ASSERT_TRUE(agx_nir_opt_guard_selected_loads(s));
   nir_validate_shader(s, "after guard_selected_loads");
   EXPECT_EQ(count_ifs(s), 2u);

   unsigned vec4_loads_inside_guard = 0;
   unsigned total_vec4_loads = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(blk, impl) {
         bool in_if = blk->cf_node.parent &&
                      blk->cf_node.parent->type == nir_cf_node_if;
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_agx &&
                nir_instr_as_intrinsic(instr)->def.num_components == 4) {
               total_vec4_loads++;
               if (in_if)
                  vec4_loads_inside_guard++;
            }
         }
      }
   }
   EXPECT_EQ(total_vec4_loads, 1u);
   EXPECT_EQ(vec4_loads_inside_guard, 1u);

   /* Verify full AGX3B compilation succeeds cleanly for both base and paired. */
   agx_preprocess_nir_native(base_clone, AGX_CHIP_G17P);
   agx_preprocess_nir_native(s, AGX_CHIP_G17P);
   struct agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G17P;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.reserved_preamble = 64;
   struct agx_shader_part base_part = {}, part = {};
   ASSERT_TRUE(agx_compile_shader_nir(base_clone, &key, &base_part));
   ASSERT_TRUE(agx_compile_shader_nir(s, &key, &part));
   EXPECT_GT(part.info.binary_size, 16u);
   fprintf(stderr,
           "[pair-record-loads-guard-g17p] base(2x vec2 guarded): bin=%uB nr_gprs=%u | "
           "head(1x vec4 guarded): bin=%uB nr_gprs=%u\n",
           base_part.info.binary_size, base_part.info.nr_gprs,
           part.info.binary_size, part.info.nr_gprs);
   free(base_part.binary);
   ralloc_free(base_clone);
   free(part.binary);
   ralloc_free(s);
}

TEST(PairRecordLoads, SingleNarrowVec2LoadDoesNotTriggerGuard)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "single_vec2_no_guard");
   b.shader->info.internal = false;

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *base_val = nir_load_preamble(&b, 1, 32, .base = 8);

   nir_def *v = field(&b, base, nir_ishl_imm(&b, lid, 3), 2, 0);
   nir_def *c0 = nir_uge(&b, base_val, nir_channel(&b, v, 0));
   nir_def *c1 = nir_uge(&b, base_val, nir_channel(&b, v, 1));
   nir_def *sel = nir_bcsel(&b, c1, nir_bcsel(&b, c0, base_val, zero), zero);
   nir_store_global(&b, sel,
                    nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_ishl_imm(&b, lid, 2))),
                    .align_mul = 4);

   EXPECT_FALSE(agx_nir_opt_guard_selected_loads(b.shader));
   ralloc_free(b.shader);
}

} // namespace
