/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <cstdlib>
#include <cstring>
#include <vector>
#include <gtest/gtest.h>
#include "agx3_pack.h"
#include "agx_test.h"

extern "C" {
#include "agx3_compose/agx3_decode.h"
#include "agx3_native_stats.h"
#include "agx_nir.h"
#include "aurora/isa/disasm.h"
#include "compiler/nir/nir_builder.h"
}

namespace {

struct decoded_insn {
   size_t offset;
   size_t length;
   std::string display;
   int64_t branch_target; /* -1 if not a branch */
   bool is_bn;
   bool is_b;
   bool is_cndcf;
   bool is_cndend;
   bool is_cndef;
   bool is_barrier;
   uint64_t levels;     /* cndcf f12 or cndend f10 */
   bool barrier_f29;    /* barrier rendezvous bit */
};

static int64_t
decode_agx3b_branch_disp(const uint8_t *b)
{
   uint64_t d = 0;
   /* Inverse of agx3_cf_patch_branch() for AGX3B:
    * disp[1:7]   = bit 25..31 (byte 3 bits 1..7)
    * disp[8:23]  = bytes 4..5
    * disp[24:39] = bytes 6..7
    * disp[40:47] = byte 8
    */
   d |= (uint64_t)((b[3] >> 1) & 0x7fu) << 1;
   d |= (uint64_t)b[4] << 8;
   d |= (uint64_t)b[5] << 16;
   d |= (uint64_t)b[6] << 24;
   d |= (uint64_t)b[7] << 32;
   d |= (uint64_t)b[8] << 40;
   if (d & (UINT64_C(1) << 47))
      d |= ~((UINT64_C(1) << 48) - 1);
   return (int64_t)d;
}

static std::vector<decoded_insn>
decode_agx3b_main(const agx_shader_part &part)
{
   std::vector<decoded_insn> out;
   const uint8_t *code = static_cast<const uint8_t *>(part.binary);
   const size_t start = part.info.main_offset;
   const size_t end = start + part.info.main_size;

   for (size_t off = start; off < end;) {
      const char *disp = nullptr;
      const signed n = agx3b_instr_length(code + off, end - off, &disp);
      EXPECT_GT(n, 0) << "failed to decode at offset " << off;
      if (n <= 0)
         break;

      decoded_insn ins = {};
      ins.offset = off;
      ins.length = static_cast<size_t>(n);
      ins.display = disp ? disp : "";
      ins.branch_target = -1;

      uint64_t f[AGX3_MAX_FIELDS] = {0};
      if (agx3_decode(&agx3b_table, code + off, static_cast<unsigned>(n),
                      AGX3_MN_bn, f) >= 0) {
         ins.is_bn = true;
         ins.branch_target =
            static_cast<int64_t>(off) + decode_agx3b_branch_disp(code + off);
      } else if (agx3_decode(&agx3b_table, code + off, static_cast<unsigned>(n),
                             AGX3_MN_b, f) >= 0) {
         ins.is_b = true;
         ins.branch_target =
            static_cast<int64_t>(off) + decode_agx3b_branch_disp(code + off);
      } else if (agx3_decode(&agx3b_table, code + off, static_cast<unsigned>(n),
                             AGX3_MN_cndcf, f) >= 0) {
         ins.is_cndcf = true;
         ins.levels = f[12];
      } else if (agx3_decode(&agx3b_table, code + off, static_cast<unsigned>(n),
                             AGX3_MN_cndend, f) >= 0) {
         ins.is_cndend = true;
         ins.levels = f[10];
      } else if (agx3_decode(&agx3b_table, code + off, static_cast<unsigned>(n),
                             AGX3_MN_cndef, f) >= 0) {
         ins.is_cndef = true;
      } else if (agx3_decode(&agx3b_table, code + off, static_cast<unsigned>(n),
                             AGX3_MN_barrier, f) >= 0) {
         ins.is_barrier = true;
         ins.barrier_f29 = f[29] != 0;
      }

      out.push_back(ins);
      off += static_cast<size_t>(n);
   }

   return out;
}

static const decoded_insn *
find_at_offset(const std::vector<decoded_insn> &insns, int64_t offset)
{
   for (const auto &ins : insns) {
      if (static_cast<int64_t>(ins.offset) == offset)
         return &ins;
   }
   return nullptr;
}

} /* namespace */

/* A short if containing a workgroup rendezvous barrier (f29=1 or
 * THREADGROUP_BARRIER) must always emit jmp_exec_none so an inactive subgroup
 * never executes the barrier. Non-rendezvous memory-only fences do not force
 * must_skip on AGX3C non-uniform compute ifs. */
TEST(OptJmpNone, RendezvousBarriersForceEmptyExecSkip)
{
   const enum agx3_barrier_scope rdv_scopes[] = {
      AGX3_BARRIER_SCOPE_EXECUTION,
      AGX3_BARRIER_SCOPE_THREADGROUP,
      AGX3_BARRIER_SCOPE_DEVICE,
      AGX3_BARRIER_SCOPE_TEXTURE,
      AGX3_BARRIER_SCOPE_IMAGEBLOCK,
   };

   for (auto enc : {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      for (auto scope : rdv_scopes) {
         if (enc == AGX_ISA_ENCODING_AGX3C &&
             scope == AGX3_BARRIER_SCOPE_IMAGEBLOCK)
            continue;
         void *mem = ralloc_context(NULL);
         agx_shader_key key = {};
         key.dev.encoding = enc;
         key.dev.chip = enc == AGX_ISA_ENCODING_AGX3B ? AGX_CHIP_G17P : AGX_CHIP_G17S;
         agx_builder *b = agx_test_builder(mem);
         b->shader->key = &key;
         b->shader->stage = MESA_SHADER_COMPUTE;

         agx_block *entry = list_first_entry(&b->shader->blocks, agx_block, link);
         agx_block *body = agx_test_block(b->shader);
         agx_block *end = agx_test_block(b->shader);

         agx_if_icmp(b, agx_register(0, AGX_SIZE_16), agx_zero(), 1,
                     AGX_ICOND_UEQ, true, end);
         agx_builder mb = agx_init_builder(b->shader, agx_after_block(body));
         agx_scoped_barrier_agx3(&mb, scope);
         agx_builder eb = agx_init_builder(b->shader, agx_after_block(end));
         agx_pop_exec(&eb, 1);
         agx_stop(&eb);

         agx_opt_jmp_none(b->shader);
         agx_instr *jump = agx_last_instr(entry);
         EXPECT_EQ(jump->op, AGX_OPCODE_JMP_EXEC_NONE)
            << "enc=" << enc << " scope=" << scope;
         EXPECT_EQ(jump->target, end);
         ralloc_free(mem);
      }
   }

   /* AGX_OPCODE_THREADGROUP_BARRIER forces skip even on AGX2. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX2;
      key.dev.chip = AGX_CHIP_G13G;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_block *entry = list_first_entry(&b->shader->blocks, agx_block, link);
      agx_block *body = agx_test_block(b->shader);
      agx_block *end = agx_test_block(b->shader);
      agx_if_icmp(b, agx_register(0, AGX_SIZE_16), agx_zero(), 1,
                  AGX_ICOND_UEQ, true, end);
      agx_builder mb = agx_init_builder(b->shader, agx_after_block(body));
      agx_threadgroup_barrier(&mb);
      agx_builder eb = agx_init_builder(b->shader, agx_after_block(end));
      agx_pop_exec(&eb, 1);
      agx_stop(&eb);

      agx_opt_jmp_none(b->shader);
      EXPECT_EQ(agx_last_instr(entry)->op, AGX_OPCODE_JMP_EXEC_NONE);
      ralloc_free(mem);
   }

   /* Non-rendezvous memory-only fences do NOT force must_skip on AGX3C
    * divergent compute ifs. */
   for (auto scope : {AGX3_BARRIER_SCOPE_DEVICE_FENCE,
                      AGX3_BARRIER_SCOPE_THREADGROUP_FENCE,
                      AGX3_BARRIER_SCOPE_TEXTURE_FENCE_WAIT}) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17S;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_block *entry = list_first_entry(&b->shader->blocks, agx_block, link);
      agx_block *body = agx_test_block(b->shader);
      agx_block *end = agx_test_block(b->shader);
      agx_if_icmp(b, agx_register(0, AGX_SIZE_16), agx_zero(), 1,
                  AGX_ICOND_UEQ, true, end);
      agx_builder mb = agx_init_builder(b->shader, agx_after_block(body));
      agx_scoped_barrier_agx3(&mb, scope);
      agx_builder eb = agx_init_builder(b->shader, agx_after_block(end));
      agx_pop_exec(&eb, 1);
      agx_stop(&eb);

      agx_opt_jmp_none(b->shader);
      EXPECT_NE(agx_last_instr(entry)->op, AGX_OPCODE_JMP_EXEC_NONE)
         << "scope=" << scope;
      ralloc_free(mem);
   }
}

/* Reproduces the exact UE5 Nanite::PersistentCull (cs-807457cf) control-flow
 * bug: con loop -> con if -> con if { break; } -> div if { store_shared } ->
 * barrier(WORKGROUP, shared) -> con if { break; } -> tail work.
 *
 * Both deep breaks (cndcf levels=3) must emit bn targeting the enclosing if's
 * cndend(1) (skipping the workgroup barrier and the tail) while keeping every
 * enclosing cndend(1) and the loop's cndend(2) intact. */
TEST(OptJmpNone, NanitePersistentCullDeepBreakSkipsWorkgroupBarrier)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "nanite_deep_break");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 64;

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *is_lane0 = nir_ieq_imm(&b, lid, 0);

   nir_variable *iter_var =
      nir_local_variable_create(b.impl, glsl_uint_type(), "iter");
   nir_store_var(&b, iter_var, nir_imm_int(&b, 0), 1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *it = nir_load_var(&b, iter_var);
      nir_def *outer_cond = nir_ult(&b, it, limit);
      nir_if *outer_if = nir_push_if(&b, outer_cond);
      {
         /* First deep uniform break inside outer_if (nest=2 -> cndcf levels=3) */
         nir_def *s0 = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0), .align_mul = 4);
         nir_if *brk1 = nir_push_if(&b, nir_uge(&b, s0, limit));
         {
            nir_jump(&b, nir_jump_break);
         }
         nir_pop_if(&b, brk1);

         /* Divergent lane-0 shared update followed by workgroup barrier */
         nir_if *lane0_if = nir_push_if(&b, is_lane0);
         {
            nir_def *v = nir_load_global(&b, 1, 32, base, .access = ACCESS_COHERENT,
                                         .align_mul = 4);
            nir_store_shared(&b, v, nir_imm_int(&b, 4), .align_mul = 4);
         }
         nir_pop_if(&b, lane0_if);

         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);

         /* Second deep uniform break inside outer_if */
         nir_def *s1 = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 4), .align_mul = 4);
         nir_if *brk2 = nir_push_if(&b, nir_ieq_imm(&b, s1, 0));
         {
            nir_jump(&b, nir_jump_break);
         }
         nir_pop_if(&b, brk2);

         /* Heavy loop tail (well above COST_JMP_AGX3 * 10) */
         nir_def *acc = s1;
         for (unsigned k = 0; k < 20; ++k) {
            nir_def *addr = nir_iadd_imm(&b, base, 16 + k * 4);
            nir_def *ld = nir_load_global(&b, 1, 32, addr, .access = ACCESS_COHERENT,
                                          .align_mul = 4);
            acc = nir_iadd(&b, acc, ld);
         }
         nir_store_global(&b, acc, nir_iadd_imm(&b, base, 256), .access = ACCESS_COHERENT,
                          .align_mul = 4);
         nir_store_var(&b, iter_var, nir_iadd_imm(&b, it, 1), 1);
      }
      nir_pop_if(&b, outer_if);
   }
   nir_pop_loop(&b, loop);

   /* Post-loop write must execute with active lanes after cndend(2). */
   nir_store_global(&b, nir_imm_int(&b, 0x1234), nir_iadd_imm(&b, base, 512),
                    .access = ACCESS_COHERENT, .align_mul = 4);

   agx_preprocess_nir_native(b.shader, AGX_CHIP_G17P);
   agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G17P;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.reserved_preamble = 8;
   key.no_preamble = true;

   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   ASSERT_NE(part.binary, nullptr);

   const auto insns = decode_agx3b_main(part);
   std::vector<size_t> cndcf_idxs;
   size_t barrier_idx = insns.size();
   for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].is_cndcf && insns[i].levels == 3)
         cndcf_idxs.push_back(i);
      if (insns[i].is_barrier && insns[i].barrier_f29)
         barrier_idx = i;
   }

   ASSERT_EQ(cndcf_idxs.size(), 2u);
   ASSERT_LT(barrier_idx, insns.size());
   ASSERT_LT(cndcf_idxs[0], barrier_idx);
   ASSERT_LT(barrier_idx, cndcf_idxs[1]);

   for (size_t k = 0; k < 2; ++k) {
      const size_t idx = cndcf_idxs[k];
      ASSERT_LT(idx + 1, insns.size());
      EXPECT_TRUE(insns[idx + 1].is_bn)
         << "deep break #" << k << " missing bn after cndcf";
      const int64_t tgt = insns[idx + 1].branch_target;
      EXPECT_GT(tgt, static_cast<int64_t>(insns[barrier_idx].offset))
         << "deep break #" << k << " bn must skip past the workgroup barrier";
      const decoded_insn *tgt_ins = find_at_offset(insns, tgt);
      ASSERT_NE(tgt_ins, nullptr);
      EXPECT_TRUE(tgt_ins->is_cndend && tgt_ins->levels == 1)
         << "deep break #" << k << " must land on enclosing if's cndend(1)";
   }

   free(part.binary);
   ralloc_free(b.shader);
}

/* Doubly nested uniform ifs inside a uniform loop with a workgroup barrier at
 * EVERY level after the break:
 *   loop { if (u1) { if (u2) { if (done) break; barrier(); } barrier(); } barrier(); }
 *
 * Verifies cndcf(levels=4) -> bn -> inner cndend(1) -> bn -> outer cndend(1)
 * -> bn -> loop cndend(2), skipping all three barriers without losing any
 * cndend level. */
TEST(OptJmpNone, DoubleNestedIfBreakCascadesPastEveryBarrier)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "double_nested_break_cascade");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 64;

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *u1 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *u2 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 6), 0);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_if *if1 = nir_push_if(&b, u1);
      {
         nir_if *if2 = nir_push_if(&b, u2);
         {
            nir_def *flag =
               nir_load_global(&b, 1, 32, base, .access = ACCESS_COHERENT,
                               .align_mul = 4);
            nir_if *brk = nir_push_if(&b, nir_ine_imm(&b, flag, 0));
            {
               nir_jump(&b, nir_jump_break);
            }
            nir_pop_if(&b, brk);

            nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                        .memory_scope = SCOPE_WORKGROUP,
                        .memory_semantics = NIR_MEMORY_ACQ_REL,
                        .memory_modes = nir_var_mem_shared);
         }
         nir_pop_if(&b, if2);

         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);
      }
      nir_pop_if(&b, if1);

      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
   }
   nir_pop_loop(&b, loop);

   nir_store_global(&b, nir_imm_int(&b, 1), nir_iadd_imm(&b, base, 16),
                    .access = ACCESS_COHERENT, .align_mul = 4);

   agx_preprocess_nir_native(b.shader, AGX_CHIP_G17P);
   agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G17P;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.reserved_preamble = 8;
   key.no_preamble = true;

   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   ASSERT_NE(part.binary, nullptr);

   const auto insns = decode_agx3b_main(part);
   size_t cndcf_idx = insns.size();
   std::vector<size_t> barrier_idxs;
   for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].is_cndcf && insns[i].levels == 4)
         cndcf_idx = i;
      if (insns[i].is_barrier && insns[i].barrier_f29)
         barrier_idxs.push_back(i);
   }

   ASSERT_LT(cndcf_idx, insns.size());
   ASSERT_EQ(barrier_idxs.size(), 3u);

   /* Step 1: cndcf(4) -> bn skips barrier #0 to inner cndend(1). */
   ASSERT_LT(cndcf_idx + 1, insns.size());
   ASSERT_TRUE(insns[cndcf_idx + 1].is_bn);
   const int64_t t1 = insns[cndcf_idx + 1].branch_target;
   EXPECT_GT(t1, static_cast<int64_t>(insns[barrier_idxs[0]].offset));
   EXPECT_LT(t1, static_cast<int64_t>(insns[barrier_idxs[1]].offset));
   const decoded_insn *pop1 = find_at_offset(insns, t1);
   ASSERT_NE(pop1, nullptr);
   EXPECT_TRUE(pop1->is_cndend && pop1->levels == 1);

   /* Step 2: after inner cndend(1), bn skips barrier #1 to outer cndend(1). */
   size_t pop1_idx = static_cast<size_t>(pop1 - insns.data());
   ASSERT_LT(pop1_idx + 1, insns.size());
   ASSERT_TRUE(insns[pop1_idx + 1].is_bn);
   const int64_t t2 = insns[pop1_idx + 1].branch_target;
   EXPECT_GT(t2, static_cast<int64_t>(insns[barrier_idxs[1]].offset));
   EXPECT_LT(t2, static_cast<int64_t>(insns[barrier_idxs[2]].offset));
   const decoded_insn *pop2 = find_at_offset(insns, t2);
   ASSERT_NE(pop2, nullptr);
   EXPECT_TRUE(pop2->is_cndend && pop2->levels == 1);

   /* Step 3: after outer cndend(1), bn skips barrier #2 + backedge directly
    * to the loop's cndend(2) (loop_exit_offset, NOT the outer guard cndend(1)). */
   size_t pop2_idx = static_cast<size_t>(pop2 - insns.data());
   ASSERT_LT(pop2_idx + 1, insns.size());
   ASSERT_TRUE(insns[pop2_idx + 1].is_bn);
   const int64_t t3 = insns[pop2_idx + 1].branch_target;
   EXPECT_GT(t3, static_cast<int64_t>(insns[barrier_idxs[2]].offset));
   const decoded_insn *pop_loop = find_at_offset(insns, t3);
   ASSERT_NE(pop_loop, nullptr);
   EXPECT_TRUE(pop_loop->is_cndend && pop_loop->levels == 2);

   free(part.binary);
   ralloc_free(b.shader);
}

/* Soundness for divergent outer if with non-empty else: a deep break inside
 * the then-arm must jump to cndef (the start of the else-arm), NEVER past the
 * else-arm to the loop footer, so lanes masked by the divergent outer if still
 * execute the else-arm. */
TEST(OptJmpNone, DivergentOuterIfDeepBreakLandsOnElse)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "div_outer_if_else_break");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *div_cond = nir_ult_imm(&b, lid, 16);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_if *outer_if = nir_push_if(&b, div_cond);
      {
         nir_def *flag = nir_load_global(&b, 1, 32, base, .access = ACCESS_COHERENT,
                                         .align_mul = 4);
         nir_if *brk = nir_push_if(&b, nir_ine_imm(&b, flag, 0));
         {
            nir_jump(&b, nir_jump_break);
         }
         nir_pop_if(&b, brk);

         /* Expensive tail inside then-arm to trigger bn after cndcf */
         nir_def *acc = flag;
         for (unsigned k = 0; k < 20; ++k) {
            nir_def *addr = nir_iadd_imm(&b, base, 64 + k * 4);
            acc = nir_iadd(&b, acc,
                           nir_load_global(&b, 1, 32, addr, .access = ACCESS_COHERENT,
                                           .align_mul = 4));
         }
         nir_store_global(&b, acc, nir_iadd_imm(&b, base, 256), .access = ACCESS_COHERENT,
                          .align_mul = 4);
      }
      nir_push_else(&b, outer_if);
      {
         nir_store_global(&b, lid, nir_iadd_imm(&b, base, 320), .access = ACCESS_COHERENT,
                          .align_mul = 4);
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_if(&b, outer_if);
   }
   nir_pop_loop(&b, loop);

   agx_preprocess_nir_native(b.shader, AGX_CHIP_G17P);
   agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G17P;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.reserved_preamble = 8;
   key.no_preamble = true;

   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   ASSERT_NE(part.binary, nullptr);

   const auto insns = decode_agx3b_main(part);
   size_t cndcf_idx = insns.size();
   for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].is_cndcf && insns[i].levels == 3) {
         cndcf_idx = i;
         break;
      }
   }
   ASSERT_LT(cndcf_idx + 1, insns.size());
   ASSERT_TRUE(insns[cndcf_idx + 1].is_bn);

   const decoded_insn *tgt =
      find_at_offset(insns, insns[cndcf_idx + 1].branch_target);
   ASSERT_NE(tgt, nullptr);
   EXPECT_TRUE(tgt->is_cndef)
      << "deep break inside then-arm with non-empty else must land on cndef";

   free(part.binary);
   ralloc_free(b.shader);
}

/* Unfolded unconditional break (`if (cond) { store(); break; } barrier();`)
 * must emit bn after cndend(1) skipping the workgroup barrier directly to the
 * loop's cndend(2). */
TEST(OptJmpNone, UnfoldedBreakCascadesAfterPopExecPastBarrier)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "unfolded_break_barrier");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 64;

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *flag = nir_load_global(&b, 1, 32, base, .access = ACCESS_COHERENT,
                                      .align_mul = 4);
      nir_if *brk = nir_push_if(&b, nir_ine_imm(&b, flag, 0));
      {
         nir_store_global(&b, flag, nir_iadd_imm(&b, base, 16), .access = ACCESS_COHERENT,
                          .align_mul = 4);
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_if(&b, brk);

      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
   }
   nir_pop_loop(&b, loop);

   agx_preprocess_nir_native(b.shader, AGX_CHIP_G17P);
   agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G17P;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.reserved_preamble = 8;
   key.no_preamble = true;

   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   ASSERT_NE(part.binary, nullptr);

   const auto insns = decode_agx3b_main(part);
   size_t barrier_idx = insns.size();
   for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].is_barrier && insns[i].barrier_f29) {
         barrier_idx = i;
         break;
      }
   }
   ASSERT_LT(barrier_idx, insns.size());

   bool found_skip_bn = false;
   for (size_t i = 0; i < barrier_idx; ++i) {
      if (insns[i].is_cndend && insns[i].levels == 1 && i + 1 < barrier_idx &&
          insns[i + 1].is_bn &&
          insns[i + 1].branch_target >
             static_cast<int64_t>(insns[barrier_idx].offset)) {
         const decoded_insn *tgt =
            find_at_offset(insns, insns[i + 1].branch_target);
         ASSERT_NE(tgt, nullptr);
         EXPECT_TRUE(tgt->is_cndend && tgt->levels == 2);
         found_skip_bn = true;
      }
   }
   EXPECT_TRUE(found_skip_bn);

   free(part.binary);
   ralloc_free(b.shader);
}

TEST(OptJmpNone, WeightsImageMemorySpillAndRayQueryOps)
{
   /* Guarded IMAGE_LOAD, IMAGE_WRITE, and ray-query ops (cost 50) skip empty
    * execution on both AGX3B and AGX3C compute. */
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      for (unsigned kind = 0; kind < 3; ++kind) {
         void *mem = ralloc_context(NULL);
         agx_shader_key key = {};
         key.dev.encoding = enc;
         key.dev.chip =
            enc == AGX_ISA_ENCODING_AGX3B ? AGX_CHIP_G16G : AGX_CHIP_G17S;
         agx_builder *b = agx_test_builder(mem);
         b->shader->key = &key;
         b->shader->stage = MESA_SHADER_COMPUTE;

         agx_block *entry =
            list_first_entry(&b->shader->blocks, agx_block, link);
         agx_block *body = agx_test_block(b->shader);
         agx_block *end = agx_test_block(b->shader);

         agx_if_icmp(b, agx_register(0, AGX_SIZE_16), agx_zero(), 1,
                     AGX_ICOND_UEQ, true, end);
         agx_builder mb = agx_init_builder(b->shader, agx_after_block(body));
         if (kind == 0) {
            agx_index dst = agx_register(4, AGX_SIZE_32);
            dst.channels_m1 = 3;
            agx_index coord = agx_register(12, AGX_SIZE_32);
            coord.channels_m1 = 1;
            agx_image_load_to(&mb, dst, coord, agx_immediate(0), agx_zero(),
                              agx_immediate(0), agx_immediate(0), agx_null(),
                              AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false,
                              false, false);
         } else if (kind == 1) {
            agx_index data = agx_register(4, AGX_SIZE_32);
            data.channels_m1 = 3;
            agx_index coord = agx_register(12, AGX_SIZE_32);
            coord.channels_m1 = 1;
            agx_image_write(&mb, data, coord, agx_immediate(0),
                            agx_uniform(20, AGX_SIZE_64), agx_immediate(0),
                            AGX_DIM_2D, false);
         } else {
            agx_enter_query_m5_to(&mb, agx_register(4, AGX_SIZE_32), 0);
         }
         agx_builder eb = agx_init_builder(b->shader, agx_after_block(end));
         agx_pop_exec(&eb, 1);
         agx_stop(&eb);

         agx_opt_jmp_none(b->shader);
         EXPECT_EQ(agx_last_instr(entry)->op, AGX_OPCODE_JMP_EXEC_NONE)
            << "enc=" << enc << " kind=" << kind;
         ralloc_free(mem);
      }
   }

   /* Guarded STACK_LOAD and DEVICE_STORE (cost 10) skip on AGX3B (threshold 10),
    * while a short load+store+5 ALU bounds check (cost 25 < 38) stays jump-free
    * on AGX3C compute. */
   for (bool use_stack : {true, false}) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G16G;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_block *entry = list_first_entry(&b->shader->blocks, agx_block, link);
      agx_block *body = agx_test_block(b->shader);
      agx_block *end = agx_test_block(b->shader);

      agx_if_icmp(b, agx_register(0, AGX_SIZE_16), agx_zero(), 1,
                  AGX_ICOND_UEQ, true, end);
      agx_builder mb = agx_init_builder(b->shader, agx_after_block(body));
      if (use_stack) {
         agx_stack_load_to(&mb, agx_register(4, AGX_SIZE_32), agx_immediate(32),
                           AGX_FORMAT_I32, 1);
      } else {
         agx_device_store(&mb, agx_register(4, AGX_SIZE_32),
                          agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                          AGX_FORMAT_I32, 0x1, 0, false);
      }
      agx_builder eb = agx_init_builder(b->shader, agx_after_block(end));
      agx_pop_exec(&eb, 1);
      agx_stop(&eb);

      agx_opt_jmp_none(b->shader);
      EXPECT_EQ(agx_last_instr(entry)->op, AGX_OPCODE_JMP_EXEC_NONE)
         << "use_stack=" << use_stack;
      ralloc_free(mem);
   }

   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17S;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_block *entry = list_first_entry(&b->shader->blocks, agx_block, link);
      agx_block *body = agx_test_block(b->shader);
      agx_block *end = agx_test_block(b->shader);

      agx_if_icmp(b, agx_register(0, AGX_SIZE_16), agx_zero(), 1,
                  AGX_ICOND_UEQ, true, end);
      agx_builder mb = agx_init_builder(b->shader, agx_after_block(body));
      agx_device_load_to(&mb, agx_register(4, AGX_SIZE_32),
                         agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                         AGX_FORMAT_I32, 0x1, 0, false);
      for (unsigned i = 0; i < 5; ++i)
         agx_iadd_to(&mb, agx_register(4, AGX_SIZE_32),
                     agx_register(4, AGX_SIZE_32), agx_immediate(1), 0);
      agx_device_store(&mb, agx_register(4, AGX_SIZE_32),
                       agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                       AGX_FORMAT_I32, 0x1, 0, false);
      agx_builder eb = agx_init_builder(b->shader, agx_after_block(end));
      agx_pop_exec(&eb, 1);
      agx_stop(&eb);

      agx_opt_jmp_none(b->shader);
      EXPECT_NE(agx_last_instr(entry)->op, AGX_OPCODE_JMP_EXEC_NONE);
      ralloc_free(mem);
   }
}

TEST(OptJmpNone, UnindexedBlocksDeepNestingAndThresholdBoundary)
{
   /* Exact threshold boundary on AGX3C divergent compute (COST_JMP * 2 = 38):
    * 37 ALU ops stay jump-free, while 38 ALU ops emit JMP_EXEC_NONE. */
   for (unsigned alu_ops : {37u, 38u}) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17S;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_block *entry = list_first_entry(&b->shader->blocks, agx_block, link);
      agx_block *body = agx_test_block(b->shader);
      agx_block *end = agx_test_block(b->shader);

      agx_if_icmp(b, agx_register(0, AGX_SIZE_16), agx_zero(), 1,
                  AGX_ICOND_UEQ, true, end);
      agx_builder mb = agx_init_builder(b->shader, agx_after_block(body));
      for (unsigned i = 0; i < alu_ops; ++i)
         agx_iadd_to(&mb, agx_register(4, AGX_SIZE_32),
                     agx_register(4, AGX_SIZE_32), agx_immediate(1), 0);
      agx_builder eb = agx_init_builder(b->shader, agx_after_block(end));
      agx_pop_exec(&eb, 1);
      agx_stop(&eb);

      agx_opt_jmp_none(b->shader);
      if (alu_ops >= 38u)
         EXPECT_EQ(agx_last_instr(entry)->op, AGX_OPCODE_JMP_EXEC_NONE);
      else
         EXPECT_NE(agx_last_instr(entry)->op, AGX_OPCODE_JMP_EXEC_NONE);
      ralloc_free(mem);
   }

   /* Deeply nested (> 32) ifs spill the inline scope stack to heap cleanly and
    * emit forward jumps for every level over a large innermost body. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17S;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;

      const unsigned depth = 40;
      agx_block *if_blocks[depth];
      agx_block *end_blocks[depth];
      if_blocks[0] = list_first_entry(&b->shader->blocks, agx_block, link);
      for (unsigned d = 1; d < depth; ++d)
         if_blocks[d] = agx_test_block(b->shader);
      agx_block *body = agx_test_block(b->shader);
      for (unsigned d = depth; d > 0; --d)
         end_blocks[d - 1] = agx_test_block(b->shader);

      for (unsigned d = 0; d < depth; ++d) {
         agx_builder ib =
            agx_init_builder(b->shader, agx_after_block(if_blocks[d]));
         agx_if_icmp(&ib, agx_register(0, AGX_SIZE_16), agx_zero(), 1,
                     AGX_ICOND_UEQ, true, end_blocks[d]);
      }

      agx_builder mb = agx_init_builder(b->shader, agx_after_block(body));
      for (unsigned i = 0; i < 40; ++i)
         agx_iadd_to(&mb, agx_register(4, AGX_SIZE_32),
                     agx_register(4, AGX_SIZE_32), agx_immediate(1), 0);

      for (unsigned d = depth; d > 0; --d) {
         agx_builder eb =
            agx_init_builder(b->shader, agx_after_block(end_blocks[d - 1]));
         agx_pop_exec(&eb, 1);
         if (d == 1)
            agx_stop(&eb);
      }

      agx_opt_jmp_none(b->shader);
      for (unsigned d = 0; d < depth; ++d) {
         agx_instr *last = agx_last_instr(if_blocks[d]);
         ASSERT_NE(last, nullptr);
         EXPECT_EQ(last->op, AGX_OPCODE_JMP_EXEC_NONE) << "d=" << d;
         EXPECT_EQ(last->target, end_blocks[d]) << "d=" << d;
      }
      ralloc_free(mem);
   }

   /* Non-linear / unindexed blk->index values must still resolve loop spans
    * and forward-vs-backward targets identically via the hash-table fallback. */
   for (bool reversed : {false, true}) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17S;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_block *pre = list_first_entry(&b->shader->blocks, agx_block, link);
      agx_block *header = agx_test_block(b->shader);
      agx_block *inner = agx_test_block(b->shader);
      agx_block *if_end = agx_test_block(b->shader);
      agx_block *footer = agx_test_block(b->shader);
      agx_block *after = agx_test_block(b->shader);

      agx_builder hb = agx_init_builder(b->shader, agx_after_block(header));
      agx_if_icmp(&hb, agx_register(0, AGX_SIZE_16), agx_zero(), 1,
                  AGX_ICOND_UEQ, true, if_end);

      agx_builder ib = agx_init_builder(b->shader, agx_after_block(inner));
      agx_break_if_icmp(&ib, agx_register(2, AGX_SIZE_16), agx_zero(), 2, true,
                        AGX_ICOND_UEQ, after);
      agx_threadgroup_barrier(&ib);

      agx_builder ieb = agx_init_builder(b->shader, agx_after_block(if_end));
      agx_pop_exec(&ieb, 1);

      agx_builder fb = agx_init_builder(b->shader, agx_after_block(footer));
      agx_threadgroup_barrier(&fb);
      agx_jmp_exec_any(&fb, header);
      agx_pop_exec(&fb, 1);

      agx_builder ab = agx_init_builder(b->shader, agx_after_block(after));
      agx_stop(&ab);

      (void)pre;
      unsigned idx = reversed ? 100u : 0u;
      agx_foreach_block(b->shader, blk)
         blk->index = reversed ? idx-- : 0u;

      agx_opt_jmp_none(b->shader);

      /* The deep break inside inner must emit a jump to if_end (skipping the
       * barrier), and the post-if pop_exec must cascade to footer's exit pop
       * (skipping footer's barrier). */
      agx_instr *first_inner = agx_first_instr(inner);
      ASSERT_NE(first_inner, nullptr);
      ASSERT_NE(first_inner->link.next, &inner->instructions);
      agx_instr *after_brk =
         list_entry(first_inner->link.next, agx_instr, link);
      EXPECT_EQ(after_brk->op, AGX_OPCODE_JMP_EXEC_NONE)
         << "reversed=" << reversed;
      EXPECT_EQ(after_brk->target, if_end) << "reversed=" << reversed;

      agx_instr *first_footer = agx_first_instr(footer);
      ASSERT_NE(first_footer, nullptr);
      EXPECT_EQ(first_footer->op, AGX_OPCODE_JMP_EXEC_NONE_AFTER)
         << "reversed=" << reversed;
      EXPECT_EQ(first_footer->target, footer) << "reversed=" << reversed;
      EXPECT_TRUE(first_footer->loop_exit) << "reversed=" << reversed;
      ralloc_free(mem);
   }
}

/* On AGX3, INTERP_AGX3 is weighted at 8 so a lone guarded interpolation stays
 * jump-free (8 < 10) while 1 interp + >= 2 ALU (cost >= 10) or >= 2 interps
 * (cost >= 16) emit jmp_exec_none. */
TEST(OptJmpNone, Agx3InterpWeighting)
{
   for (auto enc : {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      for (unsigned mode = 0; mode < 3; ++mode) {
         void *mem = ralloc_context(NULL);
         agx_shader_key key = {};
         key.dev.encoding = enc;
         key.dev.chip =
            enc == AGX_ISA_ENCODING_AGX3B ? AGX_CHIP_G17P : AGX_CHIP_G17S;
         agx_builder *b = agx_test_builder(mem);
         b->shader->key = &key;
         b->shader->stage = MESA_SHADER_FRAGMENT;

         agx_block *entry =
            list_first_entry(&b->shader->blocks, agx_block, link);
         agx_block *body = agx_test_block(b->shader);
         agx_block *end = agx_test_block(b->shader);

         agx_if_icmp(b, agx_register(0, AGX_SIZE_16), agx_zero(), 1,
                     AGX_ICOND_UEQ, true, end);

         agx_builder mb = agx_init_builder(b->shader, agx_after_block(body));
         agx_interp_agx3_to(&mb, agx_register(4, AGX_SIZE_32), agx_immediate(0),
                            agx_register(8, AGX_SIZE_32),
                            AGX_INTERPOLATION_CENTER, false);
         if (mode == 1) {
            agx_fadd_to(&mb, agx_register(12, AGX_SIZE_32),
                        agx_register(4, AGX_SIZE_32), agx_immediate(0));
            agx_fadd_to(&mb, agx_register(14, AGX_SIZE_32),
                        agx_register(12, AGX_SIZE_32), agx_immediate(0));
         } else if (mode == 2) {
            agx_interp_agx3_to(&mb, agx_register(6, AGX_SIZE_32),
                               agx_immediate(1), agx_register(8, AGX_SIZE_32),
                               AGX_INTERPOLATION_CENTER, false);
         }

         agx_builder eb = agx_init_builder(b->shader, agx_after_block(end));
         agx_pop_exec(&eb, 1);
         agx_stop(&eb);

         agx_opt_jmp_none(b->shader);
         agx_instr *last = agx_last_instr(entry);
         if (mode == 0) {
            EXPECT_NE(last->op, AGX_OPCODE_JMP_EXEC_NONE)
               << "enc=" << enc << " lone interp should stay jump-free";
         } else {
            EXPECT_EQ(last->op, AGX_OPCODE_JMP_EXEC_NONE)
               << "enc=" << enc << " mode=" << mode;
            EXPECT_EQ(last->target, end) << "enc=" << enc << " mode=" << mode;
         }
         ralloc_free(mem);
      }
   }
}

/* Branches marked likely_empty_exec (>= 50% of workgroup subgroups guaranteed
 * inactive) use effective inverse_probability=1 (threshold 19 on AGX2/AGX3C)
 * while ordinary divergent compute branches stay at COST_JMP * 2 = 38. */
TEST(OptJmpNone, LikelyEmptyExecThresholdBoundary)
{
   for (auto enc : {AGX_ISA_ENCODING_AGX2, AGX_ISA_ENCODING_AGX3C}) {
      for (bool likely_empty : {false, true}) {
         for (unsigned alu_ops : {18u, 19u, 25u}) {
            void *mem = ralloc_context(NULL);
            agx_shader_key key = {};
            key.dev.encoding = enc;
            key.dev.chip =
               enc == AGX_ISA_ENCODING_AGX2 ? AGX_CHIP_G13G : AGX_CHIP_G17S;
            agx_builder *b = agx_test_builder(mem);
            b->shader->key = &key;
            b->shader->stage = MESA_SHADER_COMPUTE;

            agx_block *entry =
               list_first_entry(&b->shader->blocks, agx_block, link);
            agx_block *body = agx_test_block(b->shader);
            agx_block *end = agx_test_block(b->shader);

            agx_instr *if_ = agx_if_icmp(b, agx_register(0, AGX_SIZE_16),
                                         agx_zero(), 1, AGX_ICOND_UEQ, true,
                                         end);
            if_->likely_empty_exec = likely_empty;

            agx_builder mb = agx_init_builder(b->shader, agx_after_block(body));
            for (unsigned i = 0; i < alu_ops; ++i) {
               agx_iadd_to(&mb, agx_register(4, AGX_SIZE_32),
                           agx_register(4, AGX_SIZE_32), agx_immediate(1), 0);
            }

            agx_builder eb = agx_init_builder(b->shader, agx_after_block(end));
            agx_pop_exec(&eb, 1);
            agx_stop(&eb);

            agx_opt_jmp_none(b->shader);
            const bool expect_jmp = likely_empty && alu_ops >= 19u;
            EXPECT_EQ(agx_last_instr(entry)->op == AGX_OPCODE_JMP_EXEC_NONE,
                      expect_jmp)
               << "enc=" << enc << " likely_empty=" << likely_empty
               << " alu_ops=" << alu_ops;
            ralloc_free(mem);
         }
      }
   }
}

static unsigned
count_substring(const std::string &haystack, const char *needle)
{
   unsigned count = 0;
   size_t pos = 0;
   const size_t len = strlen(needle);
   while ((pos = haystack.find(needle, pos)) != std::string::npos) {
      count++;
      pos += len;
   }
   return count;
}

static std::string
disassemble_agx2_main(const agx_shader_part &part)
{
   char *buf = nullptr;
   size_t len = 0;
   FILE *fp = open_memstream(&buf, &len);
   EXPECT_NE(fp, nullptr);
   if (!fp)
      return "";
   agx2_disassemble(static_cast<uint8_t *>(part.binary) +
                       part.info.main_offset,
                    part.info.main_size, fp);
   fclose(fp);
   std::string out(buf, len);
   free(buf);
   return out;
}

/* End-to-end verification of:
 * 1) Cooperative tile-load loop `for (uint i = lid; i < 324; i += 256)` in a
 *    16x16 workgroup: post-unroll nir_opt_uub eliminates the tautological
 *    initial `lid < 324` guard and dead 3rd iteration (`lid + 512 < 324`), and
 *    likely_empty_exec emits jmp_none on the 2nd iteration (`lid + 256 < 324`).
 * 2) Reduction tail `if (lid == 0)` (7/8 subgroups empty) emits jmp_none, while
 *    contrasting `if (lid < 200)` (1/8 subgroups empty) and runtime uniform
 *    `if (gid.x < uniform_w)` with the same shared-load + global-store body
 *    stay jump-free on AGX2. */
TEST(OptJmpNone, CooperativeTileLoadUnrollAndReductionTailJump)
{
   /* Part 1: cooperative 18x18 tile-load loop on 16x16 workgroup. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "coop_tile_load");
      b.shader->info.workgroup_size[0] = 16;
      b.shader->info.workgroup_size[1] = 16;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 324 * 4;

      nir_def *src_base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *dst_base = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *lid = nir_load_local_invocation_index(&b);

      nir_variable *iv =
         nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_store_var(&b, iv, lid, 1);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, iv);
         nir_push_if(&b, nir_uge_imm(&b, i, 324));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *off = nir_imul_imm(&b, i, 4);
         nir_def *val = nir_load_global(
            &b, 1, 32, nir_iadd(&b, src_base, nir_u2u64(&b, off)),
            .align_mul = 4);
         nir_store_shared(&b, val, off, .align_mul = 4);
         nir_store_var(&b, iv, nir_iadd_imm(&b, i, 256), 1);
      }
      nir_pop_loop(&b, loop);

      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_def *out =
         nir_load_shared(&b, 1, 32, nir_imul_imm(&b, lid, 4), .align_mul = 4);
      nir_store_global(&b, out,
                       nir_iadd(&b, dst_base,
                                nir_u2u64(&b, nir_imul_imm(&b, lid, 4))),
                       .align_mul = 4);

      agx_preprocess_nir(b.shader);
      agx_shader_key key = {};
      key.dev.chip = AGX_CHIP_G13G;
      key.dev.encoding = AGX_ISA_ENCODING_AGX2;
      key.reserved_preamble = 8;
      key.no_preamble = true;

      agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      ASSERT_NE(part.binary, nullptr);

      const std::string asm_text = disassemble_agx2_main(part);
      /* Dead 3rd iteration eliminated -> exactly 2 device loads (not 3),
       * initial `lid < 324` eliminated -> only 1 `if`, and 2nd iteration
       * (`lid + 256 < 324`) emits `jmp_none`. */
      EXPECT_EQ(count_substring(asm_text, "   load "), 2u) << asm_text;
      EXPECT_EQ(count_substring(asm_text, "   if "), 1u) << asm_text;
      EXPECT_EQ(count_substring(asm_text, "jmp_none"), 1u) << asm_text;

      free(part.binary);
      ralloc_free(b.shader);
   }

   /* Part 2: reduction tail vs high-occupancy lid threshold vs runtime guard. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "reduction_tail_mode");
      b.shader->info.workgroup_size[0] = 16;
      b.shader->info.workgroup_size[1] = 16;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 1024;

      nir_def *dst_base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

      nir_def *cond = nullptr;
      if (mode == 0)
         cond = nir_ieq_imm(&b, lid, 0);          /* 7/8 subgroups empty -> jmp */
      else if (mode == 1)
         cond = nir_ult_imm(&b, lid, 200);        /* 1/8 subgroups empty -> no jmp */
      else
         cond = nir_ult(&b, gid, limit);          /* runtime uniform -> no jmp */

      nir_push_if(&b, cond);
      {
         nir_def *v = nir_load_shared(&b, 1, 32, nir_imul_imm(&b, lid, 4),
                                      .align_mul = 4);
         nir_store_global(&b, nir_iadd_imm(&b, v, 1),
                          nir_iadd(&b, dst_base,
                                   nir_u2u64(&b, nir_imul_imm(&b, lid, 4))),
                          .align_mul = 4);
      }
      nir_pop_if(&b, NULL);

      agx_preprocess_nir(b.shader);
      agx_shader_key key = {};
      key.dev.chip = AGX_CHIP_G13G;
      key.dev.encoding = AGX_ISA_ENCODING_AGX2;
      key.reserved_preamble = 8;
      key.no_preamble = true;

      agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      ASSERT_NE(part.binary, nullptr);

      const std::string asm_text = disassemble_agx2_main(part);
      EXPECT_EQ(count_substring(asm_text, "jmp_none"), mode == 0 ? 1u : 0u)
         << "mode=" << mode << "\n"
         << asm_text;

      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* On AGX3B and AGX3C, when a joined `then` arm leaves an async texture sample
 * or device load pending across `else`, and `else` collides with that pending
 * result (WAW/RAW/WAR), agx_opt_jmp_none inserts `jmp_exec_none_after` right
 * after `else_icmp` so empty-EXEC warps skip the scoreboard wait without
 * draining. If `then` already consumed the result, if `else` touches unrelated
 * registers, if the `if` is not joined (nest > 1), or on AGX2, no extra jump
 * is emitted. */
TEST(OptJmpNone, Agx3PendingAsyncHazardEmitsElseSkipJump)
{
   enum test_case_kind {
      CASE_TEX_WAW = 0,
      CASE_LOAD_WAW,
      CASE_TEX_RETIRED_IN_THEN,
      CASE_TEX_UNRELATED_ELSE,
      CASE_NON_JOINED_NEST2,
   };

   struct target_cfg {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
   };
   const target_cfg cfgs[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S},
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G},
   };

   for (const auto &cfg : cfgs) {
      for (int kind = CASE_TEX_WAW; kind <= CASE_NON_JOINED_NEST2; ++kind) {
         void *mem = ralloc_context(NULL);
         agx_shader_key key = {};
         key.dev.encoding = cfg.enc;
         key.dev.chip = cfg.chip;

         agx_builder *b = agx_test_builder(mem);
         b->shader->key = &key;
         b->shader->stage = MESA_SHADER_FRAGMENT;

         agx_block *entry =
            list_first_entry(&b->shader->blocks, agx_block, link);
         agx_block *then_blk = agx_test_block(b->shader);
         agx_block *else_blk = agx_test_block(b->shader);
         agx_block *merge_blk = agx_test_block(b->shader);

         const unsigned nest = kind == CASE_NON_JOINED_NEST2 ? 2u : 1u;
         agx_if_icmp(b, agx_register(20, AGX_SIZE_32), agx_zero(), nest,
                     AGX_ICOND_UEQ, true, else_blk);

         agx_builder tb =
            agx_init_builder(b->shader, agx_after_block(then_blk));
         agx_index dst = agx_register(0, AGX_SIZE_32);
         if (kind == CASE_LOAD_WAW) {
            agx_device_load_to(&tb, dst, agx_uniform(0, AGX_SIZE_64),
                               agx_immediate(0), AGX_FORMAT_I32, 0x1, 0, 0);
         } else {
            agx_texture_sample_to(
               &tb, dst, agx_register(10, AGX_SIZE_32), agx_immediate(0),
               agx_immediate(0), agx_uniform(2, AGX_SIZE_64),
               agx_uniform(4, AGX_SIZE_64), agx_null(), AGX_DIM_2D,
               AGX_LOD_MODE_LOD_MIN, 0x1, false, false, false, AGX_GATHER_NONE,
               false);
         }
         if (kind == CASE_TEX_RETIRED_IN_THEN) {
            agx_fadd_to(&tb, agx_register(8, AGX_SIZE_32), dst, agx_zero());
         }

         /* In AGX IR, ELSE_ICMP opens `else_blk` and POP_EXEC closes it. */
         agx_builder eb =
            agx_init_builder(b->shader, agx_after_block(else_blk));
         agx_instr *else_I = agx_else_icmp(&eb, agx_zero(), agx_zero(), nest,
                                           AGX_ICOND_UEQ, false, else_blk);
         agx_index else_dst = kind == CASE_TEX_UNRELATED_ELSE
                                 ? agx_register(16, AGX_SIZE_32)
                                 : dst;
         agx_mov_imm_to(&eb, else_dst, 0x3f800000u);
         agx_pop_exec(&eb, nest);

         agx_builder mb =
            agx_init_builder(b->shader, agx_after_block(merge_blk));
         agx_stop(&mb);

         agx_opt_jmp_none(b->shader);

         agx_instr *after_else = list_entry(else_I->link.next, agx_instr, link);
         const bool want_skip =
            cfg.enc != AGX_ISA_ENCODING_AGX2 &&
            (kind == CASE_TEX_WAW || kind == CASE_LOAD_WAW);

         if (want_skip) {
            EXPECT_EQ(after_else->op, AGX_OPCODE_JMP_EXEC_NONE_AFTER)
               << "enc=" << cfg.enc << " kind=" << kind;
            EXPECT_EQ(after_else->target, else_blk)
               << "enc=" << cfg.enc << " kind=" << kind;
         } else {
            EXPECT_NE(after_else->op, AGX_OPCODE_JMP_EXEC_NONE_AFTER)
               << "enc=" << cfg.enc << " kind=" << kind;
            EXPECT_NE(after_else->op, AGX_OPCODE_JMP_EXEC_NONE)
               << "enc=" << cfg.enc << " kind=" << kind;
         }

         (void)entry;
         ralloc_free(mem);
      }
   }
}

/* End-to-end AGX3B fragment compile: consecutive guarded 2D textures with
 * short fallback `else` assignments must emit `cndef` + `bn -> cndend` on
 * every guarded texture without introducing any control-flow drains. */
TEST(OptJmpNone, Agx3ConsecutiveGuardedTexturesSkipElseWaitsZeroDrain)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "guarded_tex_chain");
   b.shader->info.internal = false;
   b.shader->info.io_lowered = true;

   nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *tex_h = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *smp_h = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *pos = nir_load_frag_coord(&b);
   nir_def *uv = nir_channels(&b, pos, 0x3);
   nir_def *lod = nir_imm_float16(&b, 0.0);
   nir_def *one = nir_imm_float16(&b, 1.0);

   nir_def *acc = nir_imm_float16(&b, 0.0);
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, flags, 1u << i), 0);
      nir_push_if(&b, cond);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float16;
      tex->coord_components = 2;
      tex->texture_index = i;
      tex->sampler_index = 0;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, uv);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_offset,
                                        nir_iadd_imm(&b, tex_h, i * 64));
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, smp_h);
      nir_def_init(&tex->instr, &tex->def, 4, 16);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_def *val = nir_channel(&b, &tex->def, 0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *res = nir_if_phi(&b, val, one);
      acc = nir_fadd(&b, acc, res);
   }

   nir_def *out = nir_vec4(&b, acc, acc, acc, one);
   nir_store_local_pixel_agx(&b, out, nir_imm_intN_t(&b, 0xff, 16),
                             nir_undef(&b, 2, 16), .base = 0, .write_mask = 0xf,
                             .format = PIPE_FORMAT_R16_FLOAT);

   agx_preprocess_nir_native(b.shader, AGX_CHIP_G16G);

   agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G16G;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.reserved_preamble = 12;
   key.no_preamble = true;

   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   ASSERT_NE(part.binary, nullptr);
   EXPECT_EQ(agx3_native_stats.cf_drains, 0u);

   const auto insns = decode_agx3b_main(part);
   unsigned cndef_count = 0;
   unsigned cndef_with_bn = 0;
   for (size_t i = 0; i < insns.size(); ++i) {
      if (!insns[i].is_cndef)
         continue;
      cndef_count++;
      if (i + 1 < insns.size() && insns[i + 1].is_bn) {
         const decoded_insn *tgt =
            find_at_offset(insns, insns[i + 1].branch_target);
         ASSERT_NE(tgt, nullptr);
         EXPECT_TRUE(tgt->is_cndend);
         cndef_with_bn++;
      }
   }

   EXPECT_EQ(cndef_count, 4u);
   EXPECT_EQ(cndef_with_bn, 4u);

   free(part.binary);
   ralloc_free(b.shader);
}
