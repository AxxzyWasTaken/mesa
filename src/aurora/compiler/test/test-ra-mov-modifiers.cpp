/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <cstdlib>
#include <gtest/gtest.h>
#include "agx3_pack.h"
#include "agx_test.h"
extern "C" {
#include "agx3_compose/agx3_decode.h"
#include "agx_compile.h"
#include "agx_debug.h"
#include "agx_nir.h"
#include "aurora/isa/disasm.h"
#include "aurora/lib/agx_chip.h"
}

namespace {

enum mod_kind {
   MOD_NONE,
   MOD_ABS,
   MOD_NEG,
   MOD_NEG_ABS,
};

agx_index
apply_mod(agx_index idx, enum mod_kind mod)
{
   switch (mod) {
   case MOD_NONE:
      return idx;
   case MOD_ABS:
      return agx_abs(idx);
   case MOD_NEG:
      return agx_neg(idx);
   case MOD_NEG_ABS:
      return agx_neg(agx_abs(idx));
   }
   UNREACHABLE("invalid mod");
}

unsigned
count_agx3_f32add(const struct agx_device_key *dev, const uint8_t *code,
                  size_t size)
{
   const bool m6 = dev->emit_agx3d;
   const bool m5 = dev->encoding == AGX_ISA_ENCODING_AGX3C && !m6;
   const agx3_table *table =
      m6 ? &agx3d_table : (m5 ? &agx3c_table : &agx3b_table);
   auto length_fn =
      m6 ? agx3d_instr_length : (m5 ? agx3c_instr_length : agx3b_instr_length);

   unsigned count = 0;
   for (size_t at = 0; at < size;) {
      int len = length_fn(code + at, size - at, nullptr);
      EXPECT_GT(len, 0) << "failed to decode instruction at byte " << at;
      if (len <= 0)
         break;

      uint64_t f[AGX3_MAX_FIELDS] = {};
      if (agx3_decode(table, code + at, (unsigned)len, AGX3_MN_f32add, f) >= 0)
         count++;
      at += (size_t)len;
   }
   return count;
}

enum sw_vs_id_kind {
   SW_VS_VERTEX_ID_ZERO_BASE,
   SW_VS_VERTEX_ID,
   SW_VS_INSTANCE_ID,
};

nir_def *
emit_sw_vs_id(nir_builder *b, enum sw_vs_id_kind kind)
{
   switch (kind) {
   case SW_VS_VERTEX_ID_ZERO_BASE:
      return nir_load_vertex_id_zero_base(b);
   case SW_VS_VERTEX_ID:
      return nir_load_vertex_id(b);
   case SW_VS_INSTANCE_ID:
      return nir_load_instance_id(b);
   }
   UNREACHABLE("invalid sw_vs_id_kind");
}

} // namespace

/* A coalesced self-MOV whose source carries .abs or .neg must survive RA's
 * coalesced-move elimination, lower to FADD(-0.0) in agx_lower_pseudo(), and
 * pack cleanly across AGX3B, AGX3C, and AGX3D. Plain self-MOVs are still
 * elided. */
TEST(RAMovModifiers, CoalescedSelfMovPreservesModifiersOnAgx3)
{
   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      for (enum mod_kind mod : {MOD_NONE, MOD_ABS, MOD_NEG, MOD_NEG_ABS}) {
         SCOPED_TRACE(testing::Message() << "chip=" << chip << " mod=" << mod);

         void *mem = ralloc_context(NULL);
         agx_builder *b = agx_test_builder(mem);
         agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         agx_shader_info info = {};
         b->shader->key = &key;
         b->shader->out = &info;
         b->shader->stage = MESA_SHADER_COMPUTE;
         b->shader->nir = rzalloc(mem, nir_shader);
         b->shader->nir->info.stage = MESA_SHADER_COMPUTE;

         agx_index x = agx_preload(b, agx_register(4, AGX_SIZE_32));
         agx_index y = agx_mov(b, apply_mod(x, mod));
         agx_unit_test(b, y);

         agx_ra(b->shader);
         ASSERT_FALSE(b->shader->ra_failed);

         unsigned movs = 0;
         agx_instr *mov = nullptr;
         agx_foreach_instr_global(b->shader, I) {
            if (I->op == AGX_OPCODE_MOV) {
               movs++;
               mov = I;
            }
         }

         if (mod == MOD_NONE) {
            EXPECT_EQ(movs, 0u);
         } else {
            ASSERT_EQ(movs, 1u);
            EXPECT_EQ(mov->dest[0].type, AGX_INDEX_REGISTER);
            EXPECT_EQ(mov->src[0].type, AGX_INDEX_REGISTER);
            EXPECT_EQ(mov->dest[0].value, mov->src[0].value);
            EXPECT_EQ(mov->src[0].abs, mod == MOD_ABS || mod == MOD_NEG_ABS);
            EXPECT_EQ(mov->src[0].neg, mod == MOD_NEG || mod == MOD_NEG_ABS);

            /* Remove unit_test and lower + pack to verify the coalesced
             * modified MOV lowers to FADD(x, -0.0) and encodes cleanly. */
            agx_foreach_instr_global_safe(b->shader, I) {
               if (I->op == AGX_OPCODE_UNIT_TEST)
                  agx_remove_instruction(I);
            }
            b->cursor = agx_after_block(agx_start_block(b->shader));
            agx_stop(b);

            agx_lower_pseudo(b->shader);

            unsigned fadds = 0;
            agx_foreach_instr_global(b->shader, I) {
               if (I->op == AGX_OPCODE_FADD) {
                  fadds++;
                  EXPECT_EQ(I->dest[0].value, I->src[0].value);
                  EXPECT_EQ(I->src[0].abs,
                            mod == MOD_ABS || mod == MOD_NEG_ABS);
                  EXPECT_EQ(I->src[0].neg,
                            mod == MOD_NEG || mod == MOD_NEG_ABS);
                  EXPECT_TRUE(agx_is_equiv(I->src[1], agx_negzero()));
               }
            }
            EXPECT_EQ(fadds, 1u);

            struct util_dynarray bin;
            util_dynarray_init(&bin, mem);
            EXPECT_TRUE(agx3_pack_binary(b->shader, &bin));
            EXPECT_GT(bin.size, 0u);
         }

         ralloc_free(mem);
      }
   }
}

/* A phi-edge 2-cycle with modified sources (rA <- -rB, rB <- -rA and
 * rA <- -rB, rB <- rA) lowered via do_swap() emits in-place modifier MOVs
 * (rX = mov -rX) right before agx_ra()'s coalesced-MOV cleanup. Both the swap
 * fixup and the second cycle entry's self-copy modifier must survive agx_ra()
 * intact. */
TEST(RAMovModifiers, PhiSwapCyclePreservesModifiersThroughRA)
{
   for (bool negate_second : {true, false}) {
      SCOPED_TRACE(negate_second ? "both_neg" : "one_neg");

      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G17S);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->nir = rzalloc(mem, nir_shader);
      b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = true;

      /* Force the reserved-prefix parallel-copy path (no free temp GPR) so
       * the 2-cycle lowers through do_swap() + Step 3 self-copy handling. */
      b->shader->force_spill_pcopy_prefix = true;

      agx_block *pre = agx_start_block(b->shader);
      agx_block *hdr = agx_test_block(b->shader);
      agx_block *latch = agx_test_block(b->shader);
      agx_block *exit = agx_test_block(b->shader);
      hdr->loop_header = true;
      agx_block_add_successor(pre, hdr);
      agx_block_add_successor(hdr, latch);
      agx_block_add_successor(hdr, exit);
      agx_block_add_successor(latch, hdr);

      b->cursor = agx_after_block(pre);
      agx_index init_a = agx_preload(b, agx_register(8, AGX_SIZE_32));
      agx_index init_b = agx_preload(b, agx_register(10, AGX_SIZE_32));
      agx_index limit = agx_preload(b, agx_register(12, AGX_SIZE_32));

      b->cursor = agx_after_block(hdr);
      agx_index phi_a = agx_temp(b->shader, AGX_SIZE_32);
      agx_index phi_b = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *pa = agx_phi_to(b, phi_a, 2);
      agx_instr *pb = agx_phi_to(b, phi_b, 2);
      pa->src[0] = init_a;
      pa->src[1] = agx_neg(phi_b);
      pb->src[0] = init_b;
      pb->src[1] = negate_second ? agx_neg(phi_a) : phi_a;
      agx_while_icmp(b, phi_a, limit, 1, AGX_ICOND_ULT, false, exit);

      b->cursor = agx_after_block(exit);
      agx_unit_test(b, phi_a);
      agx_unit_test(b, phi_b);
      agx_stop(b);

      agx_ra(b->shader);
      ASSERT_FALSE(b->shader->ra_failed);

      unsigned swaps = 0;
      unsigned neg_self_movs = 0;
      unsigned seen_regs[2] = {~0u, ~0u};
      agx_foreach_instr_in_block(latch, I) {
         if (I->op == AGX_OPCODE_SWAP) {
            swaps++;
         } else if (I->op == AGX_OPCODE_MOV &&
                    I->dest[0].type == AGX_INDEX_REGISTER &&
                    I->src[0].type == AGX_INDEX_REGISTER &&
                    I->dest[0].value == I->src[0].value && I->src[0].neg &&
                    !I->src[0].abs) {
            if (neg_self_movs < 2)
               seen_regs[neg_self_movs] = I->dest[0].value;
            neg_self_movs++;
         }
      }

      EXPECT_EQ(swaps, 1u);
      EXPECT_EQ(neg_self_movs, negate_second ? 2u : 1u);
      if (negate_second) {
         EXPECT_NE(seen_regs[0], seen_regs[1]);
      }

      ralloc_free(mem);
   }
}

/* Software vertex shaders (compute shaders) reading vertex_id_zero_base,
 * vertex_id, or instance_id must treat the preloaded ID as an integer and
 * never emit FP32 FADD(|id|, -0.0f) on AGX3 -- including when the ID feeds a
 * loop-header phi back-edge so copyprop cannot fold the preload MOV away. */
TEST(RAMovModifiers, Agx3SwVsIdsNeverLowerToFadd)
{
   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      for (enum sw_vs_id_kind kind :
           {SW_VS_VERTEX_ID_ZERO_BASE, SW_VS_VERTEX_ID, SW_VS_INSTANCE_ID}) {
         for (bool in_loop_phi : {false, true}) {
            SCOPED_TRACE(testing::Message()
                         << "chip=" << chip << " kind=" << kind
                         << " loop=" << in_loop_phi);

            for (bool noopt : {false, true}) {
               if (noopt && in_loop_phi)
                  continue;

               nir_builder b = nir_builder_init_simple_shader(
                  MESA_SHADER_COMPUTE, &agx_nir_options, "agx3 sw vs ids");
               b.shader->info.workgroup_size[0] = 64;
               b.shader->info.workgroup_size[1] = 1;
               b.shader->info.workgroup_size[2] = 1;

               nir_def *out_addr = agx_test_load_preamble(&b, 1, 64, 0);
               nir_def *iters = agx_test_load_preamble(&b, 1, 32, 4);

               if (!in_loop_phi) {
                  nir_def *id = emit_sw_vs_id(&b, kind);
                  nir_intrinsic_instr *store =
                     nir_store_global(&b, id, out_addr);
                  nir_intrinsic_set_align(store, 4, 0);
               } else {
                  /* Define the ID inside the loop body and feed it back through
                   * a loop-header phi so forward copyprop cannot eliminate the
                   * preload MOV. */
                  nir_variable *acc_var = nir_local_variable_create(
                     b.impl, glsl_uint_type(), "acc");
                  nir_variable *idx_var = nir_local_variable_create(
                     b.impl, glsl_uint_type(), "idx");
                  nir_store_var(&b, acc_var, nir_imm_int(&b, 0), 1);
                  nir_store_var(&b, idx_var, nir_imm_int(&b, 0), 1);

                  nir_push_loop(&b);
                  {
                     nir_def *idx = nir_load_var(&b, idx_var);
                     nir_push_if(&b, nir_uge(&b, idx, iters));
                     nir_jump(&b, nir_jump_break);
                     nir_pop_if(&b, NULL);

                     nir_def *cur = nir_load_var(&b, acc_var);
                     nir_def *ptr = nir_iadd(
                        &b, out_addr, nir_u2u64(&b, nir_ishl_imm(&b, idx, 2)));
                     nir_intrinsic_instr *store =
                        nir_store_global(&b, cur, ptr);
                     nir_intrinsic_set_align(store, 4, 0);

                     nir_store_var(&b, acc_var, emit_sw_vs_id(&b, kind), 1);
                     nir_store_var(&b, idx_var, nir_iadd_imm(&b, idx, 1), 1);
                  }
                  nir_pop_loop(&b, NULL);
               }

               if (chip == AGX_CHIP_G17S || chip == AGX_CHIP_G18G)
                  agx_preprocess_nir_m5_chip(b.shader, chip);
               else
                  agx_preprocess_nir(b.shader);

               agx_shader_key key = {};
               agx_device_key_set_target(&key.dev, chip);
               key.no_preamble = true;
               key.reserved_preamble = 8;

               const int saved_debug = agx_compiler_debug;
               if (noopt)
                  agx_compiler_debug |= AGX_DBG_NOOPT;
               agx_shader_part part = {};
               const bool ok = agx_compile_shader_nir(b.shader, &key, &part);
               agx_compiler_debug = saved_debug;

               ASSERT_TRUE(ok) << agx_last_compile_refusal();
               ASSERT_NE(part.binary, nullptr);
               ASSERT_GT(part.info.binary_size, 0u);

               EXPECT_EQ(count_agx3_f32add(&key.dev,
                                           (const uint8_t *)part.binary,
                                           part.info.binary_size),
                         0u)
                  << "noopt=" << noopt;

               free(part.binary);
               ralloc_free(b.shader);
            }
         }
      }
   }
}

TEST(RAMovModifiers, Agx2PreloadedIdsCompileCleanly)
{
   for (enum sw_vs_id_kind kind :
        {SW_VS_VERTEX_ID_ZERO_BASE, SW_VS_VERTEX_ID, SW_VS_INSTANCE_ID}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx2 sw vs ids");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *out_addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_intrinsic_instr *store =
         nir_store_global(&b, emit_sw_vs_id(&b, kind), out_addr);
      nir_intrinsic_set_align(store, 4, 0);

      agx_preprocess_nir(b.shader);

      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX2;
      key.dev.chip = AGX_CHIP_G13G;
      key.no_preamble = true;
      key.reserved_preamble = 8;

      agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << agx_last_compile_refusal();
      EXPECT_GT(part.info.binary_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}
