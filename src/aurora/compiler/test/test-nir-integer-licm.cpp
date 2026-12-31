/* SPDX-License-Identifier: MIT */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gtest/gtest.h>
#include "compiler/nir/nir_builder.h"
#include "agx_test_check.h"
extern "C" {
#include "aurora/isa/disasm.h"
#include "agx_compiler.h"
#include "agx_nir.h"
}

TEST(NirIntegerLICM, GuardsMemoryAndBranchLocalWork)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "licm");
   nir_def *x = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *take = nir_ine_imm(&b, x, 0);
   nir_loop *loop = nir_push_loop(&b);
   nir_push_if(&b, take);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *offset = nir_umin(&b, x, limit);
   nir_def *load = nir_load_global(&b, 1, 32, ptr, .access = ACCESS_VOLATILE,
                                   .align_mul = 4);
   nir_block *body = nir_def_instr(load)->block;
   nir_push_if(&b, nir_ine_imm(&b, load, 0));
   nir_def *product = nir_imul(&b, offset, limit);
   nir_intrinsic_instr *store = nir_store_global(&b, product, ptr, .align_mul = 4);
   nir_block *branch = store->instr.block;
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, loop);

   EXPECT_TRUE(agx_nir_opt_licm_agx2_integer(b.shader, 256));
   nir_block *pre = nir_loop_predecessor_block(loop);
   EXPECT_EQ(nir_def_instr(limit)->block, pre);
   EXPECT_EQ(nir_def_instr(offset)->block, pre);
   EXPECT_EQ(nir_def_instr(load)->block, body);
   EXPECT_EQ(nir_def_instr(product)->block, branch);
   EXPECT_EQ(store->instr.block, branch);
   nir_validate_shader(b.shader, "AGX integer LICM");
   ralloc_free(b.shader);
}

TEST(NirIntegerLICM, RespectsRegisterBudget)
{
   for (unsigned budget : {8u, 128u}) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "licm");
      nir_def *x = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *take = nir_ine_imm(&b, x, 0);
      nir_loop *loop = nir_push_loop(&b);
      nir_push_if(&b, take);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      /* Sequential stores reuse registers until their operands are hoisted
       * and become live together in the preheader. */
      nir_def *values[12];
      for (unsigned i = 0; i < ARRAY_SIZE(values); ++i) {
         values[i] = nir_iadd_imm(&b, x, i + 1);
         nir_store_global(&b, values[i], ptr, .access = ACCESS_VOLATILE,
                          .align_mul = 4);
      }
      nir_block *body = nir_def_instr(values[0])->block;
      nir_pop_loop(&b, loop);

      bool fits = budget == 128;
      EXPECT_EQ(agx_nir_opt_licm_agx2_integer(b.shader, budget), fits);
      for (nir_def *value : values)
         EXPECT_EQ(nir_def_instr(value)->block,
                   fits ? nir_loop_predecessor_block(loop) : body);
      nir_validate_shader(b.shader, "AGX integer LICM pressure");
      ralloc_free(b.shader);
   }
}

TEST(NirIntegerLICM, HoistsWorkgroupIntrinsicsAndBitAddressOps)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "licm-ops");
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
   nir_loop *loop = nir_push_loop(&b);
   nir_push_if(&b, cond);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *sg = nir_load_subgroup_invocation(&b);
   nir_def *wg = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *bits = nir_ubitfield_extract_imm(&b, lid, 2, 4);
   nir_def *shifted = nir_ior(&b, nir_ishl_imm(&b, bits, 4),
                              nir_iand_imm(&b, sg, 15));
   nir_def *addr =
      nir_imadshl_agx(&b, wg, nir_imm_int(&b, 64), shifted, nir_imm_int(&b, 2));
   nir_store_global(&b, addr, ptr, .access = ACCESS_VOLATILE, .align_mul = 4);
   nir_pop_loop(&b, loop);

   EXPECT_TRUE(agx_nir_opt_licm_agx2_integer(b.shader, 256));
   nir_block *pre = nir_loop_predecessor_block(loop);
   EXPECT_EQ(nir_def_instr(lid)->block, pre);
   EXPECT_EQ(nir_def_instr(sg)->block, pre);
   EXPECT_EQ(nir_def_instr(wg)->block, pre);
   EXPECT_EQ(nir_def_instr(bits)->block, pre);
   EXPECT_EQ(nir_def_instr(shifted)->block, pre);
   EXPECT_EQ(nir_def_instr(addr)->block, pre);
   nir_validate_shader(b.shader, "AGX integer LICM bit/address ops");
   ralloc_free(b.shader);
}

static unsigned
count_loops(nir_shader *shader)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_cf_node *parent = block->cf_node.parent;
         if (parent->type == nir_cf_node_loop &&
             nir_loop_first_block(nir_cf_node_as_loop(parent)) == block)
            n++;
      }
   }
   return n;
}

static bool
is_memory_load(const nir_instr *instr, unsigned *words_out)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_agx:
   case nir_intrinsic_load_constant_agx:
      *words_out = intr->num_components;
      return true;
   default:
      return false;
   }
}

static bool
block_in_loop(const nir_block *block)
{
   for (const nir_cf_node *node = block->cf_node.parent; node;
        node = node->parent) {
      if (node->type == nir_cf_node_loop)
         return true;
   }
   return false;
}

static void
count_load_words(nir_shader *shader, unsigned *in_loops, unsigned *outside_loops)
{
   *in_loops = 0;
   *outside_loops = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         const bool in_loop = block_in_loop(block);
         nir_foreach_instr(instr, block) {
            unsigned words = 0;
            if (!is_memory_load(instr, &words))
               continue;
            if (in_loop)
               *in_loops += words;
            else
               *outside_loops += words;
         }
      }
   }
}

static nir_shader *
build_runtime_counted_loop(bool ray_queries, nir_loop_control control)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx2-runtime-unroll");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = ray_queries;

   nir_def *src = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *dst = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *n =
      nir_umin_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 1024);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_variable *sum =
      nir_local_variable_create(b.impl, glsl_uint_type(), "sum");
   nir_variable *idx =
      nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
   nir_store_var(&b, sum, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, idx, nir_imm_int(&b, 0), 1);

   nir_loop *loop = nir_push_loop(&b);
   loop->control = control;
   nir_def *i = nir_load_var(&b, idx);
   nir_push_if(&b, nir_uge(&b, i, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *off = nir_ishl_imm(&b, nir_iadd(&b, tid, i), 2);
   nir_def *val = nir_load_global(&b, 1, 32, nir_iadd(&b, src, nir_u2u64(&b, off)),
                                  .access = ACCESS_NON_WRITEABLE,
                                  .align_mul = 4);
   nir_store_var(&b, sum, nir_iadd(&b, nir_load_var(&b, sum), val), 1);
   nir_store_var(&b, idx, nir_iadd_imm(&b, i, 1), 1);
   nir_pop_loop(&b, loop);

   nir_def *out_addr =
      nir_iadd(&b, dst, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2)));
   nir_store_global(&b, nir_load_var(&b, sum), out_addr, .align_mul = 4);
   nir_lower_vars_to_ssa(b.shader);
   return b.shader;
}

TEST(AGX2PureNirOpts, Unrolls64IterAndRuntimeCountedLoops)
{
   for (bool soft_fault : {false, true}) {
      SCOPED_TRACE(soft_fault);

      /* 64-iteration constant loop: should fully unroll on AGX2. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "agx2-unroll64");
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_variable *acc =
            nir_local_variable_create(b.impl, glsl_float_type(), "acc");
         nir_variable *idx =
            nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
         nir_store_var(&b, acc, nir_u2f32(&b, tid), 1);
         nir_store_var(&b, idx, nir_imm_int(&b, 0), 1);

         nir_loop *loop = nir_push_loop(&b);
         nir_def *i = nir_load_var(&b, idx);
         nir_push_if(&b, nir_uge_imm(&b, i, 64));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *v = nir_load_var(&b, acc);
         v = nir_ffma(&b, v, nir_imm_float(&b, 1.0001f), nir_imm_float(&b, 0.5f));
         nir_store_var(&b, acc, v, 1);
         nir_store_var(&b, idx, nir_iadd_imm(&b, i, 1), 1);
         nir_pop_loop(&b, loop);

         nir_def *out_addr =
            nir_iadd(&b, ptr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2)));
         nir_store_global(&b, nir_load_var(&b, acc), out_addr, .align_mul = 4);
         nir_lower_vars_to_ssa(b.shader);

         agx_shader_key key = {};
         key.dev.chip = soft_fault ? AGX_CHIP_G13G : AGX_CHIP_G14G;
         key.dev.encoding = AGX_ISA_ENCODING_AGX2;
         key.dev.soft_fault = soft_fault;
         key.no_preamble = true;

         agx_preprocess_nir_for_encoding(b.shader, AGX_ISA_ENCODING_AGX2);

         agx_shader_part part = {};
         nir_shader *post_opt = NULL;
         ASSERT_TRUE(agx_compile_shader_nir_capture_ex(b.shader, &key, &part,
                                                       NULL, &post_opt));
         ASSERT_NE(post_opt, nullptr);
         EXPECT_GT(part.info.main_size, 0u);
         EXPECT_EQ(count_loops(post_opt), 0u);
         ralloc_free(post_opt);
         free(part.binary);
         ralloc_free(b.shader);
      }

      /* Runtime-bounded counted loop: should unroll into main + tail loops,
       * while staying a single loop when AGX2 compute opts or runtime
       * unrolling are disabled. */
      {
         nir_shader *s =
            build_runtime_counted_loop(false, nir_loop_control_none);
         ASSERT_EQ(count_loops(s), 1u);

         agx_shader_key key = {};
         key.dev.chip = soft_fault ? AGX_CHIP_G13G : AGX_CHIP_G14G;
         key.dev.encoding = AGX_ISA_ENCODING_AGX2;
         key.dev.soft_fault = soft_fault;
         key.no_preamble = true;

         agx_preprocess_nir_for_encoding(s, AGX_ISA_ENCODING_AGX2);

         agx_shader_part part = {};
         nir_shader *post_opt = NULL;
         ASSERT_TRUE(
            agx_compile_shader_nir_capture_ex(s, &key, &part, NULL, &post_opt));
         ASSERT_NE(post_opt, nullptr);
         EXPECT_GT(part.info.main_size, 0u);
         const unsigned loops = count_loops(post_opt);
         unsigned in_loops = 0, outside_loops = 0;
         count_load_words(post_opt, &in_loops, &outside_loops);
         EXPECT_GE(loops, 1u);
         EXPECT_LE(loops, 2u);
         /* Runtime unrolling splits the counted loop into an unrolled main
          * loop (multiple words loaded per iteration) plus either a tail loop
          * or a straight-line remainder tail outside the loop. */
         EXPECT_GE(in_loops, 4u);
         EXPECT_TRUE(loops == 2u || outside_loops >= 1u)
            << "loops=" << loops << " in_loops=" << in_loops
            << " outside_loops=" << outside_loops;

         ralloc_free(post_opt);
         free(part.binary);
         ralloc_free(s);
      }

      /* Controls: stay a single un-unrolled loop when runtime unrolling is
       * disabled (either via loop control or via the ray_queries AGX2 gate). */
      struct {
         bool ray_queries;
         nir_loop_control control;
      } controls[] = {
         {false, nir_loop_control_dont_unroll},
         {true, nir_loop_control_none},
      };
      for (const auto &ctrl : controls) {
         nir_shader *s =
            build_runtime_counted_loop(ctrl.ray_queries, ctrl.control);
         ASSERT_EQ(count_loops(s), 1u);

         agx_shader_key key = {};
         key.dev.chip = soft_fault ? AGX_CHIP_G13G : AGX_CHIP_G14G;
         key.dev.encoding = AGX_ISA_ENCODING_AGX2;
         key.dev.soft_fault = soft_fault;
         key.no_preamble = true;

         agx_preprocess_nir_for_encoding(s, AGX_ISA_ENCODING_AGX2);

         agx_shader_part part = {};
         nir_shader *post_opt = NULL;
         ASSERT_TRUE(
            agx_compile_shader_nir_capture_ex(s, &key, &part, NULL, &post_opt));
         ASSERT_NE(post_opt, nullptr);
         EXPECT_GT(part.info.main_size, 0u);
         unsigned in_loops = 0, outside_loops = 0;
         count_load_words(post_opt, &in_loops, &outside_loops);
         EXPECT_EQ(count_loops(post_opt), 1u);
         EXPECT_EQ(in_loops, 1u);
         EXPECT_EQ(outside_loops, 0u);

         ralloc_free(post_opt);
         free(part.binary);
         ralloc_free(s);
      }
   }
}

static unsigned
count_substring(const char *haystack, const char *needle)
{
   unsigned count = 0;
   size_t nlen = strlen(needle);
   for (const char *p = haystack; (p = strstr(p, needle)) != nullptr; p += nlen)
      count++;
   return count;
}

static char *
disassemble_agx2_main(const agx_shader_part *part)
{
   char *disasm = nullptr;
   size_t disasm_len = 0;
   FILE *fp = open_memstream(&disasm, &disasm_len);
   if (!fp)
      return nullptr;
   bool err = agx2_disassemble(
      static_cast<uint8_t *>(part->binary) + part->info.main_offset,
      part->info.main_size, fp);
   fclose(fp);
   EXPECT_FALSE(err);
   return disasm;
}

static nir_shader *
build_agx2_single_lane_select_shader(bool ray_queries)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx2-single-lane-select");
   b.shader->info.internal = false;
   b.shader->info.ray_queries = ray_queries;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *y = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);

   nir_def *acc = x;
   for (unsigned i = 0; i < 16; i++)
      acc = nir_ffma(&b, acc, y, nir_imm_float(&b, (float)(i + 1) * 0.25f));

   nir_def *sel =
      nir_bcsel(&b, nir_ieq_imm(&b, tid, 0), acc, nir_imm_float(&b, 0.0f));
   nir_store_global(&b, sel,
                    nir_iadd(&b, out_addr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
                    .align_mul = 4);
   return b.shader;
}

static nir_shader *
build_agx2_shared_flat_phase_cse_shader(bool ray_queries, bool closing_barrier)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx2-shared-flat-cse");
   b.shader->info.internal = false;
   b.shader->info.ray_queries = ray_queries;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 256;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *bounded = nir_iand_imm(&b, tid, 0x1f);
   nir_def *base_off = nir_ishl_imm(&b, bounded, 2);
   /* Distinct expressions during nir_opt_load_store_vectorize(), then both
    * fold to (bounded << 2) in agx_nir_opt_bitfield_slices() before
    * agx_nir_opt_shared_flat_phase_cse(). */
   nir_def *off1 = nir_ushr_imm(&b, nir_ishl_imm(&b, bounded, 5), 3);
   nir_def *off2 = nir_ushr_imm(&b, nir_ishl_imm(&b, bounded, 4), 2);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);

   nir_store_shared(&b, tid, base_off, .base = 0, .write_mask = 0x1, .align_mul = 4);
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);

   nir_def *a = nir_load_shared(&b, 1, 32, off1, .base = 0, .align_mul = 4);
   nir_def *dup = nir_load_shared(&b, 1, 32, off2, .base = 0, .align_mul = 4);
   nir_def *res = nir_ffma(&b, a, nir_imm_float(&b, 1.5f), dup);

   if (closing_barrier) {
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
   }

   /* Keep the closing barrier live so barrier-elimination cannot drop it. */
   nir_store_shared(&b, res, base_off, .base = 128, .write_mask = 0x1, .align_mul = 4);
   nir_store_global(&b, res, nir_iadd(&b, out_addr, nir_u2u64(&b, base_off)),
                    .align_mul = 4);
   return b.shader;
}

TEST(AGX2PureNirOpts, ComputeSelectSinkAndSharedCseSkipRayQueries)
{
   for (bool soft_fault : {false, true}) {
      agx_shader_key key = {};
      key.dev.chip = soft_fault ? AGX_CHIP_G13G : AGX_CHIP_G14G;
      key.dev.encoding = AGX_ISA_ENCODING_AGX2;
      key.dev.soft_fault = soft_fault;
      key.no_preamble = true;

      /* Single-lane select sinking runs on non-ray-query AGX2 compute shaders
       * (introducing an if/pop_exec branch) and is skipped when ray_queries is
       * set. */
      for (bool ray_queries : {false, true}) {
         nir_shader *s = build_agx2_single_lane_select_shader(ray_queries);
         agx_preprocess_nir_for_encoding(s, AGX_ISA_ENCODING_AGX2);

         agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(s, &key, &part));
         ASSERT_GT(part.info.main_size, 0u);

         char *disasm = disassemble_agx2_main(&part);
         ASSERT_NE(disasm, nullptr);
         bool has_branch = strstr(disasm, " if ") != nullptr &&
                           strstr(disasm, "pop_exec") != nullptr;
         if (!ray_queries)
            EXPECT_TRUE(has_branch) << disasm;
         else
            EXPECT_FALSE(has_branch) << disasm;

         free(disasm);
         free(part.binary);
         ralloc_free(s);
      }

      /* Shared flat-phase CSE matches plain access==0 scalar shared loads
       * (soft_fault sets ACCESS_CAN_SPECULATE on loads). On soft_fault=false
       * AGX2 compute shaders it deduplicates matching loads between workgroup
       * shared barriers, refuses without a closing barrier, and is skipped
       * when ray_queries is set. */
      if (!soft_fault) {
         struct {
            bool ray_queries;
            bool closing_barrier;
            unsigned expect_lloads;
         } cse_cases[] = {
            {false, true, 1u},
            {false, false, 2u},
            {true, true, 2u},
         };
         for (const auto &c : cse_cases) {
            nir_shader *s = build_agx2_shared_flat_phase_cse_shader(
               c.ray_queries, c.closing_barrier);
            agx_preprocess_nir_for_encoding(s, AGX_ISA_ENCODING_AGX2);

            agx_shader_part part = {};
            ASSERT_TRUE(agx_compile_shader_nir(s, &key, &part));
            ASSERT_GT(part.info.main_size, 0u);

            char *disasm = disassemble_agx2_main(&part);
            ASSERT_NE(disasm, nullptr);
            EXPECT_EQ(count_substring(disasm, "lload"), c.expect_lloads)
               << "soft_fault=" << soft_fault << " ray_queries=" << c.ray_queries
               << " closing_barrier=" << c.closing_barrier << "\n"
               << disasm;

            free(disasm);
            free(part.binary);
            ralloc_free(s);
         }
      }
   }
}

TEST(NirIntegerLICM, SinkPastLoopsNestedIf)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sink-past-loops-nested-if");

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *in0 = nir_load_global(&b, 1, 32, ptr, .align_mul = 4);

   nir_push_if(&b, cond);
   nir_def *epilogue_only = nir_iadd_imm(&b, in0, 42);
   nir_block *pre_blk = nir_def_instr(epilogue_only)->block;

   nir_loop *loop = nir_push_loop(&b);
   /* Create >= 96 halves of live register demand inside the nested loop. */
   nir_def *live[52];
   for (unsigned i = 0; i < 52; ++i) {
      live[i] = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, ptr, (i + 1) * 4),
                                .access = ACCESS_VOLATILE, .align_mul = 4);
   }
   nir_def *acc = live[0];
   for (unsigned i = 1; i < 52; ++i)
      acc = nir_iadd(&b, acc, live[i]);
   nir_push_if(&b, nir_ine_imm(&b, acc, 0));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, loop);

   nir_def *final_v = nir_iadd(&b, acc, epilogue_only);
   nir_block *after_blk = nir_def_instr(final_v)->block;
   nir_store_global(&b, final_v, ptr, .align_mul = 4);
   nir_pop_if(&b, NULL);

   EXPECT_TRUE(agx_nir_opt_sink_past_loops(b.shader));
   EXPECT_NE(nir_def_instr(epilogue_only)->block, pre_blk);
   EXPECT_EQ(nir_def_instr(epilogue_only)->block, after_blk);
   nir_validate_shader(b.shader, "sink-past-loops-nested-if");
   ralloc_free(b.shader);
}

TEST(NirIntegerLICM, SinkToLcaSinksAcrossHotRegionAndAvoidsDeeperLoop)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sink-to-lca");

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *in0 = nir_load_global(&b, 1, 32, ptr, .align_mul = 4);

   /* Pure ALU + uniform constant load only used in the post-if epilogue. */
   nir_def *ubo = nir_load_constant_agx(
      &b, 1, 32, ptr, nir_imm_int(&b, 8),
      .access = (gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE),
      .base = 0, .format = PIPE_FORMAT_R32_UINT);
   nir_def *epilogue_val = nir_fadd(&b, ubo, in0);
   /* Pure ALU used inside a deeper loop must NOT be sunk into that loop. */
   nir_def *loop_val = nir_fmul_imm(&b, in0, 3.0f);
   nir_block *entry_blk = nir_def_instr(epilogue_val)->block;

   /* Create a high-pressure intervening block (>= 152 halves) before epilogue. */
   nir_push_if(&b, cond);
   nir_def *live[80];
   for (unsigned i = 0; i < 80; ++i) {
      live[i] = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, ptr, (i + 4) * 4),
                                .access = ACCESS_VOLATILE, .align_mul = 4);
   }
   nir_def *acc = live[0];
   for (unsigned i = 1; i < 80; ++i)
      acc = nir_fadd(&b, acc, live[i]);
   nir_store_global(&b, acc, nir_iadd_imm(&b, ptr, 4), .align_mul = 4);
   nir_pop_if(&b, NULL);

   nir_push_if(&b, cond);
   nir_def *post = nir_fadd_imm(&b, epilogue_val, 1.0f);
   nir_block *epilogue_blk = nir_def_instr(post)->block;
   nir_store_global(&b, post, nir_iadd_imm(&b, ptr, 8), .align_mul = 4);
   nir_pop_if(&b, NULL);

   nir_loop *loop = nir_push_loop(&b);
   nir_store_global(&b, nir_fadd(&b, loop_val, in0), nir_iadd_imm(&b, ptr, 12),
                    .align_mul = 4);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);

   nir_divergence_analysis(b.shader);
   EXPECT_TRUE(agx_nir_opt_sink_to_lca(b.shader));
   EXPECT_EQ(nir_def_instr(epilogue_val)->block, epilogue_blk);
   EXPECT_EQ(nir_def_instr(ubo)->block, epilogue_blk);
   EXPECT_EQ(nir_def_instr(loop_val)->block, entry_blk);
   nir_validate_shader(b.shader, "sink-to-lca");
   ralloc_free(b.shader);
}

TEST(NirSampleSetup, RepeatedConstantLoadsStayInsideEntryGuard)
{
   enum Case {
      Uniform, Volatile, Coherent, Mutable, Varying, Conditional, Short,
      NonzeroHigh, CoherentIndex, VolatileIndex, VaryingIndex, MutableIndex,
   };
   for (Case c : {Uniform, Volatile, Coherent, Mutable, Varying, Conditional,
                  Short, NonzeroHigh, CoherentIndex, VolatileIndex,
                  VaryingIndex, MutableIndex}) {
      SCOPED_TRACE(c);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "setup");
      b.shader->info.num_textures = 1;
      nir_def *id = nir_load_local_invocation_index(&b);
      nir_def *take = nir_ine_imm(&b, id, 0);
      nir_def *table = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_push_if(&b, take);
      nir_loop *loop = nir_push_loop(&b);
      if (c == Conditional)
         nir_push_if(&b, take);
      nir_def *index = c == Varying ? id : nir_imm_int(&b, 8);
      gl_access_qualifier access = (gl_access_qualifier)(
         ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
         (c == Volatile ? ACCESS_VOLATILE : c == Coherent ? ACCESS_COHERENT : 0));
      nir_def *scale = c == Mutable
         ? nir_load_agx(&b, 4, 32, table, index, .base = 2,
                        .format = PIPE_FORMAT_R32_UINT)
         : nir_load_constant_agx(&b, 4, 32, table, index, .access = access,
                                 .base = 2, .format = PIPE_FORMAT_R32_UINT);
      nir_def *factor = nir_fmul(&b, nir_channel(&b, scale, 2),
                                 nir_load_preamble(&b, 1, 32, .base = 4));
      nir_def *offset = c == VaryingIndex ? id : nir_load_preamble(&b, 1, 32,
                                                                   .base = 6);
      gl_access_qualifier flags = (gl_access_qualifier)(
         c == CoherentIndex ? ACCESS_COHERENT :
         c == VolatileIndex ? ACCESS_VOLATILE : 0);
      nir_def *lo = c == MutableIndex
         ? nir_load_agx(&b, 1, 32, table, offset, .base = 2,
                        .format = PIPE_FORMAT_R32_UINT)
         : nir_load_constant_agx(&b, 1, 32, table, offset, .access = flags,
                                 .base = 2, .format = PIPE_FORMAT_R32_UINT);
      nir_def *handle = nir_pack_64_2x32_split(&b, lo,
                                               nir_imm_int(&b, c == NonzeroHigh));
      nir_block *body = nir_def_block(handle);
      for (int i = 0; i < (c == Short ? 2 : 4); ++i) {
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
         tex->op = nir_texop_txl;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_float32;
         tex->coord_components = 2;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                           nir_vec2(&b, factor, nir_imm_float(&b, i)));
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0));
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, handle);
         tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, table);
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
      }
      if (c == Conditional)
         nir_pop_if(&b, NULL);
      nir_push_if(&b, take);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, loop);
      nir_pop_if(&b, NULL);
      nir_opt_copy_prop(b.shader);
      nir_validate_shader(b.shader, "before sample setup");
      bool hoist_scale = c == Uniform || c == NonzeroHigh;
      EXPECT_EQ(agx_nir_opt_sample_setup(b.shader), hoist_scale);
      nir_validate_shader(b.shader, "after sample setup");
      nir_block *expected = hoist_scale ? nir_loop_predecessor_block(loop) : body;
      EXPECT_EQ(nir_def_block(lo), c == Uniform ? expected : body);
      EXPECT_EQ(nir_def_block(offset), c == VaryingIndex ? nir_def_block(id) :
                c == Uniform ? expected : body);
      EXPECT_EQ(nir_def_block(handle), body);
      EXPECT_EQ(nir_def_block(scale), expected);
      EXPECT_EQ(nir_def_block(factor), expected);
      EXPECT_FALSE(agx_nir_opt_sample_setup(b.shader));
      ralloc_free(b.shader);
   }
}

static nir_def *
emit_test_tex(nir_builder *b, nir_texop op, nir_def *coord, nir_def *lod,
              nir_def *tex_offset, nir_def *sampler_handle)
{
   unsigned num_srcs = 2 + (lod ? 1 : 0) + (sampler_handle ? 1 : 0);
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, num_srcs);
   tex->op = op;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   unsigned s = 0;
   tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   if (lod)
      tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, tex_offset);
   if (sampler_handle)
      tex->src[s++] =
         nir_tex_src_for_ssa(nir_tex_src_sampler_handle, sampler_handle);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

/* Build a side-effect-free high-pressure block (>= 96 halves) from
 * read-only non-volatile loads so texture sinking is not blocked by
 * volatile/memory barriers. */
static nir_def *
emit_readonly_pressure_chain(nir_builder *b, nir_def *base_ptr, nir_def *idx,
                             unsigned count)
{
   nir_def *vals[64];
   CHECK(count <= ARRAY_SIZE(vals));
   for (unsigned i = 0; i < count; ++i) {
      nir_def *off = nir_iadd_imm(b, idx, i * 4);
      vals[i] = nir_load_agx(b, 1, 32, base_ptr, off,
                             .access = (enum gl_access_qualifier)(
                                ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                             .base = 2, .format = PIPE_FORMAT_R32_UINT);
   }
   nir_def *acc = vals[0];
   for (unsigned i = 1; i < count; ++i)
      acc = nir_fadd(b, acc, vals[i]);
   return acc;
}

TEST(NirIntegerLICM, SinkToLcaSinksAcrossPeak96AndAvoidsDeeperLoop)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sink-to-lca-peak96");

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *in0 = nir_load_agx(&b, 1, 32, ptr, lid,
                               .access = (enum gl_access_qualifier)(
                                  ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                               .base = 2, .format = PIPE_FORMAT_R32_UINT);

   /* Pure ALU + uniform constant load only used in the post-if epilogue. */
   nir_def *ubo = nir_load_constant_agx(
      &b, 1, 32, ptr, nir_imm_int(&b, 8),
      .access = (enum gl_access_qualifier)(ACCESS_CAN_REORDER |
                                           ACCESS_CAN_SPECULATE),
      .base = 0, .format = PIPE_FORMAT_R32_UINT);
   nir_def *epilogue_val = nir_fadd(&b, ubo, in0);
   /* Pure ALU used inside a deeper loop must NOT be sunk into that loop. */
   nir_def *loop_val = nir_fmul_imm(&b, in0, 3.0f);
   nir_block *entry_blk = nir_def_instr(epilogue_val)->block;

   /* Create a >= 96-half (and < 120-half) hot intervening block (~104 halves). */
   nir_push_if(&b, cond);
   nir_def *acc = emit_readonly_pressure_chain(&b, ptr, lid, 50);
   nir_store_global(&b, acc, nir_iadd_imm(&b, ptr, 4), .align_mul = 4);
   nir_pop_if(&b, NULL);

   nir_push_if(&b, cond);
   nir_def *post = nir_fadd_imm(&b, epilogue_val, 1.0f);
   nir_block *epilogue_blk = nir_def_instr(post)->block;
   nir_store_global(&b, post, nir_iadd_imm(&b, ptr, 8), .align_mul = 4);
   nir_pop_if(&b, NULL);

   nir_loop *loop = nir_push_loop(&b);
   nir_store_global(&b, nir_fadd(&b, loop_val, in0), nir_iadd_imm(&b, ptr, 12),
                    .align_mul = 4);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);

   nir_divergence_analysis(b.shader);
   EXPECT_TRUE(agx_nir_opt_sink_to_lca(b.shader));
   EXPECT_EQ(nir_def_instr(epilogue_val)->block, epilogue_blk);
   EXPECT_EQ(nir_def_instr(ubo)->block, epilogue_blk);
   EXPECT_EQ(nir_def_instr(loop_val)->block, entry_blk);
   nir_validate_shader(b.shader, "sink-to-lca");
   ralloc_free(b.shader);
}

TEST(NirIntegerLICM, SinkToLcaAdmitsExplicitLodTexAcrossPeak96)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sink-to-lca-tex");
   b.shader->info.num_textures = 1;

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *samp = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x = nir_channel(&b, lid, 0);
   nir_def *y = nir_channel(&b, lid, 1);

   nir_def *txf_coord = nir_vec2(&b, x, y);
   nir_def *txf_val = emit_test_tex(&b, nir_texop_txf, txf_coord,
                                    nir_imm_int(&b, 0), ptr, NULL);
   nir_def *txl_coord = nir_vec2(&b, nir_u2f32(&b, x), nir_u2f32(&b, y));
   nir_def *txl_val = emit_test_tex(&b, nir_texop_txl, txl_coord,
                                    nir_imm_float(&b, 0.0f), ptr, samp);
   nir_block *entry_blk = nir_def_instr(txf_val)->block;

   /* Side-effect-free hot block with peak ~104 halves (>= 96, < 120). */
   nir_push_if(&b, cond);
   nir_def *hot_acc = emit_readonly_pressure_chain(&b, ptr, x, 50);
   nir_push_else(&b, NULL);
   nir_def *cold_acc = nir_imm_float(&b, 0.0f);
   nir_pop_if(&b, NULL);
   nir_def *merged = nir_if_phi(&b, hot_acc, cold_acc);

   /* LCA block consuming both explicit-LOD texture results. */
   nir_def *sum = nir_fadd(&b, merged,
                           nir_fadd(&b, nir_channel(&b, txf_val, 0),
                                    nir_channel(&b, txl_val, 0)));
   nir_block *lca_blk = nir_def_instr(sum)->block;
   nir_store_global(&b, sum, ptr, .align_mul = 4);

   nir_validate_shader(b.shader, "sink-to-lca-tex pre");
   EXPECT_TRUE(agx_nir_opt_sink_to_lca(b.shader));
   EXPECT_NE(nir_def_instr(txf_val)->block, entry_blk);
   EXPECT_EQ(nir_def_instr(txf_val)->block, lca_blk);
   EXPECT_NE(nir_def_instr(txl_val)->block, entry_blk);
   EXPECT_EQ(nir_def_instr(txl_val)->block, lca_blk);
   nir_validate_shader(b.shader, "sink-to-lca-tex post");
   ralloc_free(b.shader);
}

TEST(NirIntegerLICM, SinkToLcaRejectsImplicitLodTexAndSideEffects)
{
   enum Case {
      ImplicitLodTex,
      InterveningBarrier,
      InterveningImageStore,
      SameBlockStoreBeforeAlu,
   };

   for (Case c : {ImplicitLodTex, InterveningBarrier, InterveningImageStore,
                  SameBlockStoreBeforeAlu}) {
      SCOPED_TRACE(c);
      mesa_shader_stage stage =
         c == ImplicitLodTex ? MESA_SHADER_FRAGMENT : MESA_SHADER_COMPUTE;
      nir_builder b = nir_builder_init_simple_shader(stage, &agx_nir_options,
                                                     "sink-to-lca-tex-guard");
      b.shader->info.num_textures = 1;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *samp = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *cond =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
      nir_def *idx =
         stage == MESA_SHADER_COMPUTE
            ? nir_channel(&b, nir_load_local_invocation_id(&b), 0)
            : nir_f2u32(&b, nir_channel(&b, nir_load_frag_coord(&b), 0));

      nir_def *coord = nir_vec2(&b, nir_u2f32(&b, idx), nir_imm_float(&b, 0.5f));
      nir_def *tex_val =
         c == ImplicitLodTex
            ? emit_test_tex(&b, nir_texop_tex, coord, NULL, ptr, samp)
            : emit_test_tex(&b, nir_texop_txl, coord, nir_imm_float(&b, 0.0f),
                            ptr, samp);
      nir_block *entry_blk = nir_def_instr(tex_val)->block;

      nir_def *used_val = nir_channel(&b, tex_val, 0);
      if (c == SameBlockStoreBeforeAlu) {
         /* A store in the same block AFTER tex_val must block tex_val even
          * when a downstream pure ALU instruction after the store is sunk. */
         nir_store_global(&b, nir_imm_float(&b, 1.0f), ptr, .align_mul = 4);
         used_val = nir_fadd_imm(&b, used_val, 2.0f);
      }

      nir_push_if(&b, cond);
      nir_def *hot_acc = emit_readonly_pressure_chain(&b, ptr, idx, 50);
      if (c == InterveningBarrier) {
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_global);
      } else if (c == InterveningImageStore) {
         nir_image_store(&b, nir_imm_int(&b, 0),
                         nir_vec4(&b, idx, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), nir_imm_int(&b, 0)),
                         nir_imm_int(&b, 0),
                         nir_vec4(&b, hot_acc, hot_acc, hot_acc, hot_acc),
                         nir_imm_int(&b, 0),
                         .image_dim = GLSL_SAMPLER_DIM_2D,
                         .src_type = nir_type_float32);
      }
      nir_push_else(&b, NULL);
      nir_def *cold_acc = nir_imm_float(&b, 0.0f);
      nir_pop_if(&b, NULL);
      nir_def *merged = nir_if_phi(&b, hot_acc, cold_acc);

      nir_def *sum = nir_fadd(&b, merged, used_val);
      nir_store_global(&b, sum, nir_iadd_imm(&b, ptr, 16), .align_mul = 4);

      nir_validate_shader(b.shader, "sink-to-lca-tex-guard pre");
      (void)agx_nir_opt_sink_to_lca(b.shader);
      EXPECT_EQ(nir_def_instr(tex_val)->block, entry_blk);
      nir_validate_shader(b.shader, "sink-to-lca-tex-guard post");
      ralloc_free(b.shader);
   }
}

TEST(NirIntegerLICM, SinkToLcaRejectsSiblingLoop)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sink-to-lca-sibling-loop");
   b.shader->info.num_textures = 1;

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *cond2 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x = nir_channel(&b, lid, 0);
   nir_def *y = nir_channel(&b, lid, 1);
   nir_def *in0 = nir_load_agx(&b, 1, 32, ptr, x,
                               .access = (enum gl_access_qualifier)(
                                  ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                               .base = 2, .format = PIPE_FORMAT_R32_UINT);

   /* First loop L1 (depth 1): defines both an explicit-LOD txf and a pure ALU
    * value in its header block (which dominates sibling loop L2), followed by
    * a side-effect-free >= 96-half hot block before exiting L1. */
   nir_loop *loop1 = nir_push_loop(&b);
   nir_def *txf_coord = nir_vec2(&b, x, y);
   nir_def *txf_val = emit_test_tex(&b, nir_texop_txf, txf_coord,
                                    nir_imm_int(&b, 0), ptr, NULL);
   nir_def *alu_val = nir_fmul_imm(&b, in0, 3.0f);
   nir_block *l1_header = nir_def_instr(txf_val)->block;

   nir_push_if(&b, cond);
   nir_def *hot_acc = emit_readonly_pressure_chain(&b, ptr, x, 50);
   nir_push_else(&b, NULL);
   nir_def *cold_acc = nir_imm_float(&b, 0.0f);
   nir_pop_if(&b, NULL);
   nir_def *l1_merged = nir_if_phi(&b, hot_acc, cold_acc);

   nir_push_if(&b, nir_fneu_imm(&b, l1_merged, 0.0f));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, loop1);

   /* Sibling loop L2 (also depth 1): consumes both txf_val and alu_val and
    * performs an image_store. Neither txf_val nor alu_val may sink from L1
    * into sibling L2. */
   nir_loop *loop2 = nir_push_loop(&b);
   nir_def *use = nir_fadd(&b, nir_fadd(&b, l1_merged, in0),
                           nir_fadd(&b, alu_val, nir_channel(&b, txf_val, 0)));
   nir_image_store(&b, nir_imm_int(&b, 0),
                   nir_vec4(&b, x, y, nir_imm_int(&b, 0), nir_imm_int(&b, 0)),
                   nir_imm_int(&b, 0),
                   nir_vec4(&b, use, use, use, use),
                   nir_imm_int(&b, 0),
                   .image_dim = GLSL_SAMPLER_DIM_2D,
                   .src_type = nir_type_float32);
   nir_push_if(&b, cond2);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, loop2);

   nir_validate_shader(b.shader, "sink-to-lca-sibling-loop pre");
   EXPECT_FALSE(agx_nir_opt_sink_to_lca(b.shader));
   EXPECT_EQ(nir_def_instr(txf_val)->block, l1_header);
   EXPECT_EQ(nir_def_instr(alu_val)->block, l1_header);
   nir_validate_shader(b.shader, "sink-to-lca-sibling-loop post");
   ralloc_free(b.shader);
}

static nir_shader *
build_agx3b_mid_high_occ_compute(bool add_blocking_barrier)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b-occ104-txl");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_textures = 1;
   b.shader->info.io_lowered = true;

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *samp = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
   nir_def *cond2 =
      nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 10), 0);
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x = nir_channel(&b, lid, 0);
   nir_def *y = nir_channel(&b, lid, 1);

   /* Emit 4 explicit-LOD txl fetches (32 halves total live-through) in the
    * entry block that are only consumed after a high-pressure (~100-half)
    * conditional diamond. Without LCA sinking, peak lands in ~128..144 halves
    * (704/768 threads, < 152 halves). With the lowered > 104 high_gpr_occ
    * trial + peak >= 96 txl LCA sinking, the 4 txl fetches sink past the hot
    * region and lift the AGX3B occupancy tier! */
   nir_def *txls[4];
   for (unsigned t = 0; t < 4; ++t) {
      nir_def *coord = nir_vec2(
         &b, nir_fadd_imm(&b, nir_u2f32(&b, x), (float)t * 0.25f),
         nir_u2f32(&b, y));
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, coord);
      tex->src[1] = nir_tex_src_for_ssa(
         nir_tex_src_lod, nir_f2f16(&b, nir_imm_float(&b, (float)t)));
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, ptr);
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      txls[t] = &tex->def;
   }

   /* Build a side-effect-free hot diamond where 54 32-bit values (108 halves)
    * are live across an inner branch point, preventing local scheduling from
    * collapsing live ranges while leaving the region barrier-free unless
    * add_blocking_barrier is set. Omit ACCESS_NON_WRITEABLE so split-remat
    * does not rematerialize these loads across cond2 after byte-offset folding
    * collapses their address expressions. */
   nir_push_if(&b, cond);
   nir_def *vals[54];
   for (unsigned i = 0; i < ARRAY_SIZE(vals); ++i) {
      nir_def *off = nir_iadd_imm(&b, x, i * 4);
      vals[i] = nir_load_agx(&b, 1, 32, ptr, off,
                             .access = ACCESS_CAN_REORDER,
                             .base = 2, .format = PIPE_FORMAT_R32_UINT);
   }
   if (add_blocking_barrier) {
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_global);
   }
   nir_push_if(&b, cond2);
   nir_def *then_acc = vals[0];
   for (unsigned i = 1; i < ARRAY_SIZE(vals); ++i)
      then_acc = nir_ffma(&b, then_acc, nir_imm_float(&b, 1.01f), vals[i]);
   nir_push_else(&b, NULL);
   nir_def *else_acc = vals[ARRAY_SIZE(vals) - 1];
   for (unsigned i = ARRAY_SIZE(vals) - 1; i-- > 0;)
      else_acc = nir_fsub(&b, else_acc, vals[i]);
   nir_pop_if(&b, NULL);
   nir_def *hot_acc = nir_if_phi(&b, then_acc, else_acc);
   nir_push_else(&b, NULL);
   nir_def *cold_acc = nir_imm_float(&b, 0.0f);
   nir_pop_if(&b, NULL);
   nir_def *merged = nir_if_phi(&b, hot_acc, cold_acc);

   nir_def *ep = merged;
   for (unsigned t = 0; t < 4; ++t) {
      for (unsigned c = 0; c < 4; ++c)
         ep = nir_fadd(&b, ep, nir_channel(&b, txls[t], c));
   }
   nir_store_global(&b, ep, nir_iadd_imm(&b, ptr, 512), .align_mul = 4);

   nir_validate_shader(b.shader, "agx3b-occ104-txl");
   return b.shader;
}

TEST(NirIntegerLICM, Agx3bMidHighGprOccTrialLiftsOccupancyTier)
{
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;

   nir_shader *ctrl_nir = build_agx3b_mid_high_occ_compute(true);
   struct agx_shader_part ctrl = {};
   struct agx_shader_key ctrl_key = key;
   ASSERT_TRUE(agx_compile_shader_nir(ctrl_nir, &ctrl_key, &ctrl));

   nir_shader *opt_nir = build_agx3b_mid_high_occ_compute(false);
   struct agx_shader_part opt = {};
   struct agx_shader_key opt_key = key;
   ASSERT_TRUE(agx_compile_shader_nir(opt_nir, &opt_key, &opt));

   /* Control shader sits in the mid-high AGX3B GPR band (104 < g < 152) where
    * the old >= 152 gate skipped trials; sinking the explicit-LOD txl fetches
    * under the > 104 gate strictly reduces nr_gprs and lifts occupancy with
    * zero spills. */
   EXPECT_GT(ctrl.info.nr_gprs, 104u);
   EXPECT_LT(ctrl.info.nr_gprs, 152u);
   EXPECT_EQ(ctrl.info.stats.spills + ctrl.info.stats.fills, 0u);
   EXPECT_EQ(opt.info.stats.spills + opt.info.stats.fills, 0u);
   EXPECT_LT(opt.info.nr_gprs, ctrl.info.nr_gprs);
   EXPECT_GT(opt.info.stats.threads, ctrl.info.stats.threads);

   free(ctrl.binary);
   free(opt.binary);
   ralloc_free(ctrl_nir);
   ralloc_free(opt_nir);
}

TEST(NirIntegerLICM, Agx3bAggressiveSinkPastLoopsSinksSysvalAndTxlInMidHighBand)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b-agg-loop-sink");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_textures = 1;
   b.shader->info.io_lowered = true;

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *samp = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);

   /* Derived from global_invocation_id (only remat-eligible in aggressive=true)
    * plus an explicit-LOD txl (only sinkable past loops in aggressive=true). */
   nir_def *ep_alu = nir_iadd(&b, nir_imul_imm(&b, gx, 7), gy);
   nir_def *coord = nir_vec2(&b, nir_u2f32(&b, gx), nir_u2f32(&b, gy));
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, coord);
   tex->src[1] =
      nir_tex_src_for_ssa(nir_tex_src_lod, nir_f2f16(&b, nir_imm_float(&b, 0.0f)));
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, ptr);
   tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_def *txl_val = &tex->def;
   nir_block *pre_blk = nir_def_instr(txl_val)->block;

   /* Wrap the high-pressure loop inside a depth-0 if (only recursed into in
    * aggressive=true mode) with >= 96 halves of live demand. */
   nir_push_if(&b, cond);
   nir_loop *loop = nir_push_loop(&b);
   nir_def *hot = emit_readonly_pressure_chain(&b, ptr, gx, 50);
   nir_push_if(&b, nir_fneu_imm(&b, hot, 0.0f));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, loop);

   nir_def *post = nir_fadd(&b, hot,
                            nir_fadd(&b, nir_u2f32(&b, ep_alu),
                                     nir_channel(&b, txl_val, 0)));
   nir_block *after_blk = nir_def_instr(post)->block;
   nir_store_global(&b, post, nir_iadd_imm(&b, ptr, 512), .align_mul = 4);
   nir_pop_if(&b, NULL);

   nir_validate_shader(b.shader, "agx3b-agg-loop-sink pre");
   /* Non-aggressive pass must leave the nested-if txl in pre_blk. */
   EXPECT_FALSE(agx_nir_opt_sink_past_loops_ex(b.shader, AGX_ISA_ENCODING_AGX3B,
                                               false));
   EXPECT_EQ(nir_def_instr(txl_val)->block, pre_blk);

   /* Aggressive AGX3B pass sinks the txl past the high-pressure nested loop. */
   EXPECT_TRUE(agx_nir_opt_sink_past_loops_ex(b.shader, AGX_ISA_ENCODING_AGX3B,
                                              true));
   EXPECT_EQ(nir_def_instr(txl_val)->block, after_blk);
   nir_validate_shader(b.shader, "agx3b-agg-loop-sink post");
   ralloc_free(b.shader);
}

TEST(NirSampleSetup, AGX3BComputeHoistsSampleSetupInCompile)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b sample setup");
   b.shader->info.internal = false;
   b.shader->info.io_lowered = true;
   b.shader->info.num_textures = 1;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *id = nir_load_local_invocation_index(&b);
   nir_def *take = nir_ine_imm(&b, id, 0);
   nir_def *table = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *k = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *off = nir_load_preamble(&b, 1, 32, .base = 6);

   nir_push_if(&b, take);
   nir_loop *loop = nir_push_loop(&b);
   nir_def *scale = nir_load_constant_agx(
      &b, 4, 32, table, nir_imm_int(&b, 8),
      .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
      .base = 2, .format = PIPE_FORMAT_R32_UINT);
   nir_def *factor = nir_fmul(&b, nir_channel(&b, scale, 2), k);
   nir_def *lo = nir_load_constant_agx(&b, 1, 32, table, off, .base = 2,
                                       .format = PIPE_FORMAT_R32_UINT);
   nir_def *handle = nir_pack_64_2x32_split(&b, lo, nir_imm_int(&b, 0));
   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (int i = 0; i < 4; ++i) {
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(
         nir_tex_src_backend1, nir_vec2(&b, factor, nir_imm_float(&b, i)));
      tex->src[1] = nir_tex_src_for_ssa(
         nir_tex_src_lod, nir_imm_float16(&b, 0.0f));
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, handle);
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, table);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      acc = nir_fadd(&b, acc, nir_channel(&b, &tex->def, 0));
   }
   nir_push_if(&b, nir_fneu_imm(&b, acc, 0.0f));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, loop);
   nir_store_global(&b, acc, out_ptr, .write_mask = 1, .align_mul = 4);
   nir_pop_if(&b, NULL);

   struct agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G17P;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.reserved_preamble = 16;
   key.no_preamble = true;

   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);

   /* Verify the loop header no longer contains the 4-component scale load_constant_agx
    * (hoisted into the loop preheader by agx_nir_opt_sample_setup on AGX3B). */
   unsigned header_vec4_const_loads = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_loop *l = nir_get_loop_from_first_loop_block(block);
      if (!l)
         continue;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_constant_agx &&
             intr->def.num_components == 4)
            header_vec4_const_loads++;
      }
   }
   EXPECT_EQ(header_vec4_const_loads, 0u);

   free(part.binary);
   ralloc_free(b.shader);
}

TEST(NirIntegerLicm, Agx3SinkToLcaPeakBlockEarlyDef)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx3-sink-lca-peak-early");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.io_lowered = true;

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *x = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *in0 = nir_load_agx(&b, 1, 32, ptr, x,
                               .access = (enum gl_access_qualifier)(
                                  ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                               .base = 2, .format = PIPE_FORMAT_R32_UINT);

   /* Early pure ALU in the >= 96-half peak block itself whose operand is
    * already live-out, used only in the dominated then-branch block directly
    * following it. */
   nir_def *early = nir_imul_imm(&b, in0, 17);
   nir_block *peak_blk = nir_def_instr(early)->block;
   nir_def *hot = emit_readonly_pressure_chain(&b, ptr, x, 54);

   nir_push_if(&b, cond);
   nir_def *then_use = nir_iadd(&b, early, nir_f2u32(&b, hot));
   nir_block *then_blk = nir_def_instr(then_use)->block;
   nir_store_global(&b, then_use, ptr, .align_mul = 4);
   nir_push_else(&b, NULL);
   nir_store_global(&b, nir_iadd(&b, in0, nir_f2u32(&b, hot)), ptr,
                    .align_mul = 4);
   nir_pop_if(&b, NULL);

   nir_divergence_analysis(b.shader);
   nir_validate_shader(b.shader, "agx3-sink-lca-peak-early pre");
   EXPECT_TRUE(agx_nir_opt_sink_to_lca_for_encoding(b.shader,
                                                    AGX_ISA_ENCODING_AGX3C));
   EXPECT_NE(nir_def_instr(early)->block, peak_blk);
   EXPECT_EQ(nir_def_instr(early)->block, then_blk);
   nir_validate_shader(b.shader, "agx3-sink-lca-peak-early post");
   ralloc_free(b.shader);
}

/* A spilling shader loads next to the use, unless something may write what it
 * loads or the use is in a loop that the load is not in.
 */
TEST(NirIntegerLicm, Agx3SinkToLcaSinksReorderableLoads)
{
   const auto reorder =
      (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
   const auto coherent =
      (enum gl_access_qualifier)(reorder | ACCESS_COHERENT);

   const struct {
      const char *name;
      enum gl_access_qualifier access;
      bool constant_memory, use_in_loop, sink_loads, sinks;
   } cases[] = {
      {"buffer load", reorder, false, false, true, true},
      {"divergent constant load", reorder, true, false, true, true},
      {"buffer load without spills", reorder, false, false, false, false},
      {"divergent constant load without spills", reorder, true, false, false,
       false},
      {"writable buffer", (enum gl_access_qualifier)0, false, false, true,
       false},
      {"coherent buffer", coherent, false, false, true, false},
      {"use in a deeper loop", reorder, false, true, true, false},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(c.name);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3-sink-lca-loads");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.io_lowered = true;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *cond =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
      nir_def *x = nir_channel(&b, nir_load_local_invocation_id(&b), 0);

      /* A row of a matrix, held across the block below. */
      nir_def *row =
         c.constant_memory
            ? nir_load_constant_agx(&b, 4, 32, ptr, x, .access = c.access,
                                    .base = 2, .format = PIPE_FORMAT_R32_UINT)
            : nir_load_agx(&b, 4, 32, ptr, x, .access = c.access, .base = 2,
                           .format = PIPE_FORMAT_R32_UINT);
      nir_block *entry = nir_def_instr(row)->block;

      nir_push_if(&b, cond);
      nir_store_global(
         &b, nir_f2u32(&b, emit_readonly_pressure_chain(&b, ptr, x, 54)), ptr,
         .align_mul = 4);
      nir_pop_if(&b, NULL);

      nir_loop *loop = c.use_in_loop ? nir_push_loop(&b) : NULL;
      if (!loop)
         nir_push_if(&b, cond);
      nir_def *use = nir_iadd(&b, nir_channel(&b, row, 0), x);
      nir_block *use_block = nir_def_instr(use)->block;
      nir_store_global(&b, use, nir_iadd_imm(&b, ptr, 4), .align_mul = 4);
      if (loop) {
         nir_jump(&b, nir_jump_break);
         nir_pop_loop(&b, loop);
      } else {
         nir_pop_if(&b, NULL);
      }

      nir_divergence_analysis(b.shader);
      nir_validate_shader(b.shader, "agx3-sink-lca-loads pre");
      agx_nir_opt_sink_to_lca_ex(b.shader, AGX_ISA_ENCODING_AGX3B,
                                 c.sink_loads);
      nir_validate_shader(b.shader, "agx3-sink-lca-loads post");
      EXPECT_EQ(nir_def_instr(row)->block, c.sinks ? use_block : entry);
      ralloc_free(b.shader);
   }
}

TEST(NirIntegerLicm, Agx3SinkConvIfConstLoads)
{
   for (bool divergent_cond : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3-sink-conv-if-ldc");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.io_lowered = true;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *cond = divergent_cond
         ? nir_ine_imm(&b, x, 0)
         : nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);

      /* Emit 6 convergent vec4 constant loads (48h) live across a 100-half
       * pressure chain in pre_blk (peak >= 148h >= 128h), used exclusively
       * inside the two arms of the immediately following if. */
      nir_def *ldcs[6];
      for (unsigned i = 0; i < 6; ++i) {
         ldcs[i] = nir_load_constant_agx(
            &b, 4, 32, ptr, nir_imm_int(&b, i * 4),
            .access = (enum gl_access_qualifier)(
               ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
               ACCESS_CAN_SPECULATE),
            .base = 2, .format = PIPE_FORMAT_R32_UINT);
      }
      nir_def *hot = emit_readonly_pressure_chain(&b, ptr, x, 50);
      nir_block *pre_blk = nir_def_instr(ldcs[0])->block;

      nir_push_if(&b, cond);
      nir_def *t_acc = hot;
      for (unsigned i = 0; i < 6; ++i)
         t_acc = nir_fadd(&b, t_acc, nir_channel(&b, ldcs[i], 0));
      nir_block *then_blk = nir_def_instr(t_acc)->block;
      nir_store_global(&b, t_acc, ptr, .align_mul = 4);
      nir_push_else(&b, NULL);
      nir_def *e_acc = hot;
      for (unsigned i = 0; i < 6; ++i)
         e_acc = nir_fadd(&b, e_acc, nir_channel(&b, ldcs[i], 1));
      nir_block *else_blk = nir_def_instr(e_acc)->block;
      nir_store_global(&b, e_acc, ptr, .align_mul = 4);
      nir_pop_if(&b, NULL);

      nir_divergence_analysis(b.shader);
      nir_validate_shader(b.shader, "agx3-sink-conv-if-ldc pre");
      bool changed = agx_nir_opt_sink_to_lca_for_encoding(
         b.shader, AGX_ISA_ENCODING_AGX3C);
      nir_validate_shader(b.shader, "agx3-sink-conv-if-ldc post");

      auto count_ldc = [](nir_block *blk) {
         unsigned n = 0;
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_constant_agx)
               n++;
         }
         return n;
      };

      if (!divergent_cond) {
         EXPECT_TRUE(changed);
         EXPECT_EQ(count_ldc(pre_blk), 0u);
         EXPECT_EQ(count_ldc(then_blk), 6u);
         EXPECT_EQ(count_ldc(else_blk), 6u);
      } else {
         EXPECT_EQ(count_ldc(pre_blk), 6u);
         EXPECT_EQ(count_ldc(then_blk), 0u);
         EXPECT_EQ(count_ldc(else_blk), 0u);
      }
      ralloc_free(b.shader);
   }
}

/* An if before a loop whose results are only read after the loop moves there
 * as a whole, with what is computed from its results. It stays when the loop
 * reads a result, when the if or the loop writes memory, or when its inputs
 * would fill more registers in the loop than its results.
 */
enum sink_if_case {
   SINK_IF_MOVES,
   SINK_IF_READ_IN_LOOP,
   SINK_IF_STORES,
   SINK_IF_LOOP_STORES,
   SINK_IF_NO_GAIN,
   NUM_SINK_IF_CASES,
};

TEST(NirIntegerLICM, SinksWholeIfPastLoop)
{
   for (unsigned c = 0; c < NUM_SINK_IF_CASES; ++c) {
      SCOPED_TRACE(c);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "sink-if-past-loop");

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *in = nir_load_global(&b, 4, 32, ptr, .align_mul = 16);
      nir_def *x = nir_channel(&b, in, 0);

      nir_if *nif = nir_push_if(&b, nir_flt_imm(&b, x, 1.0));
      nir_def *lit = c == SINK_IF_NO_GAIN
                        ? nir_fdot4(&b, in, in)
                        : nir_fmul(&b, in, nir_replicate(&b, x, 4));
      if (c == SINK_IF_STORES)
         nir_store_global(&b, x, nir_iadd_imm(&b, ptr, 64), .align_mul = 4);
      nir_push_else(&b, NULL);
      nir_def *unlit = nir_imm_zero(&b, lit->num_components, 32);
      nir_pop_if(&b, NULL);
      nir_def *scaled = nir_fmul_imm(&b, nir_if_phi(&b, lit, unlit), 0.5);

      nir_loop *loop = nir_push_loop(&b);
      nir_def *hot[52];
      for (unsigned i = 0; i < ARRAY_SIZE(hot); ++i) {
         hot[i] = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, ptr, 128 + i * 4),
                                  .align_mul = 4);
      }
      nir_def *acc = hot[0];
      for (unsigned i = 1; i < ARRAY_SIZE(hot); ++i)
         acc = nir_fadd(&b, acc, hot[i]);
      if (c == SINK_IF_READ_IN_LOOP)
         acc = nir_fadd(&b, acc, nir_channel(&b, scaled, 0));
      if (c == SINK_IF_LOOP_STORES)
         nir_store_global(&b, acc, nir_iadd_imm(&b, ptr, 64), .align_mul = 4);
      nir_break_if(&b, nir_flt_imm(&b, acc, 0.0));
      nir_pop_loop(&b, loop);

      nir_def *sum =
         nir_fadd(&b, scaled, nir_replicate(&b, acc, lit->num_components));
      if (c != SINK_IF_NO_GAIN)
         sum = nir_fmul(&b, sum, in);
      nir_store_global(&b, sum, ptr, .align_mul = 16);
      nir_validate_shader(b.shader, "before");

      auto after_loop = [&]() {
         for (nir_cf_node *n = &nif->cf_node; n; n = nir_cf_node_prev(n)) {
            if (n->type == nir_cf_node_loop)
               return true;
         }
         return false;
      };

      agx_nir_opt_sink_past_loops_ex(b.shader, AGX_ISA_ENCODING_AGX3B, false);
      EXPECT_FALSE(after_loop());
      agx_nir_opt_sink_past_loops_ex(b.shader, AGX_ISA_ENCODING_AGX3B, true);
      EXPECT_EQ(after_loop(), c == SINK_IF_MOVES);
      nir_validate_shader(b.shader, "after");

      if (c == SINK_IF_MOVES) {
         EXPECT_EQ(nir_def_block(scaled),
                   nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node)));
      }
      ralloc_free(b.shader);
   }
}

enum sink_if_prod_case {
   SINK_IF_PROD_MOVES,
   SINK_IF_PROD_BLOCKED_BY_STORE,
   SINK_IF_PROD_USED_IN_LOOP,
   NUM_SINK_IF_PROD_CASES,
};

TEST(NirIntegerLICM, SinksWholeIfWithSoleUseProducers)
{
   for (unsigned c = 0; c < NUM_SINK_IF_PROD_CASES; ++c) {
      SCOPED_TRACE(c);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "sink-if-producers");
      b.shader->info.io_lowered = true;
      b.shader->info.num_textures = 1;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *samp = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *px = nir_load_pixel_coord(&b);
      nir_def *px0 = nir_u2u32(&b, nir_channel(&b, px, 0));
      nir_def *coord = nir_vec3(&b, px0,
                                nir_u2u32(&b, nir_channel(&b, px, 1)),
                                nir_imm_int(&b, 0));

      nir_def *cf = nir_load_coefficients_agx(
         &b, nir_imm_int(&b, 0), .component = 0,
         .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1},
         .interp_mode = INTERP_MODE_SMOOTH);

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, coord);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, ptr);
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_def *fetched = &tex->def;
      nir_block *entry_blk = nir_def_block(fetched);

      if (c == SINK_IF_PROD_BLOCKED_BY_STORE) {
         nir_store_global(&b, nir_imm_int(&b, 1),
                          nir_iadd_imm(&b, ptr, 1024), .align_mul = 4);
      }

      nir_def *cond = nir_fgt_imm(&b, nir_channel(&b, fetched, 3), 0.0f);
      nir_if *nif = nir_push_if(&b, cond);
      nir_def *tval = nir_fmul(
         &b, nir_trim_vector(&b, fetched, 3), cf);
      nir_push_else(&b, NULL);
      nir_def *eval = nir_imm_zero(&b, 3, 32);
      nir_pop_if(&b, NULL);
      nir_def *res = nir_if_phi(&b, tval, eval);

      nir_loop *loop = nir_push_loop(&b);
      nir_def *hot = emit_readonly_pressure_chain(&b, ptr, px0, 50);
      if (c == SINK_IF_PROD_USED_IN_LOOP)
         hot = nir_fadd(&b, hot, nir_channel(&b, fetched, 0));
      nir_break_if(&b, nir_flt_imm(&b, hot, 0.0f));
      nir_pop_loop(&b, loop);

      nir_def *out = nir_fadd(&b, res, nir_replicate(&b, hot, 3));
      nir_store_global(&b, out, ptr, .align_mul = 16);
      nir_validate_shader(b.shader, "before");

      auto after_loop = [&](nir_cf_node *node) {
         for (nir_cf_node *n = node; n; n = nir_cf_node_prev(n)) {
            if (n->type == nir_cf_node_loop)
               return true;
         }
         return false;
      };

      agx_nir_opt_sink_past_loops_ex(b.shader, AGX_ISA_ENCODING_AGX3B, false);
      EXPECT_FALSE(after_loop(&nif->cf_node));

      agx_nir_opt_sink_past_loops_ex(b.shader, AGX_ISA_ENCODING_AGX3B, true);
      nir_validate_shader(b.shader, "after");

      if (c == SINK_IF_PROD_MOVES) {
         EXPECT_TRUE(after_loop(&nif->cf_node));
         /* Both sole-use producers (txf + load_coefficients_agx) were pulled
          * past the loop and placed before the moved if. */
         EXPECT_NE(nir_def_block(fetched), entry_blk);
         EXPECT_NE(nir_def_block(cf), entry_blk);
         EXPECT_TRUE(after_loop(&nir_def_block(fetched)->cf_node));
         EXPECT_TRUE(after_loop(&nir_def_block(cf)->cf_node));
      } else if (c == SINK_IF_PROD_BLOCKED_BY_STORE) {
         /* The store between txf and nif prevents pulling txf past the store. */
         EXPECT_EQ(nir_def_block(fetched), entry_blk);
      } else {
         /* txf is read in the loop, so it must stay before the loop. */
         EXPECT_EQ(nir_def_block(fetched), entry_blk);
      }
      ralloc_free(b.shader);
   }
}

TEST(NirIntegerLICM, SinksWholeIfIgnoresZeroRematAndUnreadVectorChannels)
{
   for (bool reads_two_channels : {false, true}) {
      SCOPED_TRACE(reads_two_channels);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "sink-if-remat-comp-mask");
      b.shader->info.io_lowered = true;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *px = nir_load_pixel_coord(&b);
      nir_def *px0 = nir_u2u32(&b, nir_channel(&b, px, 0));
      nir_def *zero_remat =
         nir_vec3(&b, px0,
                  nir_u2u32(&b, nir_channel(&b, px, 1)), nir_imm_int(&b, 0));
      /* Load vec4 (8 halves) that is NOT live after the loop; the if reads
       * either 1 component (2 halves) or 2 components (4 halves) while
       * producing a vec2 (4 halves). */
      nir_def *v4 = nir_load_global(&b, 4, 32, ptr, .align_mul = 16);
      nir_def *cond = nir_ine_imm(&b, nir_channel(&b, zero_remat, 0), 0);

      nir_if *nif = nir_push_if(&b, cond);
      nir_def *c1 = nir_channel(&b, v4, 1);
      nir_def *c_other = reads_two_channels ? nir_channel(&b, v4, 2)
                                            : nir_u2f32(&b, nir_channel(&b, zero_remat, 1));
      nir_def *tval = nir_vec2(&b, c1, c_other);
      nir_push_else(&b, NULL);
      nir_def *eval = nir_imm_zero(&b, 2, 32);
      nir_pop_if(&b, NULL);
      nir_def *res = nir_if_phi(&b, tval, eval);

      nir_loop *loop = nir_push_loop(&b);
      nir_def *hot = emit_readonly_pressure_chain(&b, ptr, px0, 50);
      nir_break_if(&b, nir_flt_imm(&b, hot, 0.0f));
      nir_pop_loop(&b, loop);

      nir_def *out = nir_fadd(&b, res, nir_replicate(&b, hot, 2));
      nir_store_global(&b, out, ptr, .align_mul = 8);
      nir_validate_shader(b.shader, "before");

      auto after_loop = [&]() {
         for (nir_cf_node *n = &nif->cf_node; n; n = nir_cf_node_prev(n)) {
            if (n->type == nir_cf_node_loop)
               return true;
         }
         return false;
      };

      agx_nir_opt_sink_past_loops_ex(b.shader, AGX_ISA_ENCODING_AGX3B, true);
      nir_validate_shader(b.shader, "after");
      /* With 1 read channel + zero-reg-remat input: saved(4) > added(2) -> sinks.
       * With 2 read channels: saved(4) == added(4) -> stays. */
      EXPECT_EQ(after_loop(), !reads_two_channels);
      ralloc_free(b.shader);
   }
}

static nir_def *
emit_high_vec4_pressure_chain(nir_builder *b, nir_def *base_ptr, nir_def *idx,
                              unsigned count)
{
   nir_def *vals[32];
   CHECK(count <= ARRAY_SIZE(vals));
   for (unsigned i = 0; i < count; ++i) {
      nir_def *off = nir_iadd_imm(b, idx, i * 16);
      vals[i] = nir_load_agx(b, 4, 32, base_ptr, off,
                             .access = (enum gl_access_qualifier)(
                                ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                             .base = 2, .format = PIPE_FORMAT_R32_UINT);
   }
   nir_def *acc = nir_channel(b, vals[0], 0);
   for (unsigned i = 0; i < count; ++i) {
      for (unsigned c = 0; c < 4; ++c)
         acc = nir_fadd(b, acc, nir_channel(b, vals[i], c));
   }
   return acc;
}

TEST(NirIntegerLICM, SinksLowerPressureIfPastHighPressureIf)
{
   for (bool equal_pressure : {false, true}) {
      SCOPED_TRACE(equal_pressure);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "sink-if-past-high-if");
      b.shader->info.io_lowered = true;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *in = nir_load_global(&b, 4, 32, ptr, .align_mul = 16);
      nir_def *x = nir_channel(&b, in, 0);
      nir_def *px0 = nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0));

      /* An earlier loop so agx_nir_opt_sink_past_loops_ex is active. */
      nir_loop *loop = nir_push_loop(&b);
      nir_def *lval = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, ptr, 64),
                                      .align_mul = 4);
      nir_break_if(&b, nir_flt_imm(&b, lval, 0.0f));
      nir_pop_loop(&b, loop);

      /* First loop-free if: produces a vec4 only read after high_if. */
      nir_if *first_if = nir_push_if(&b, nir_flt_imm(&b, x, 1.0f));
      nir_def *f_then = nir_fmul(&b, in, nir_replicate(&b, x, 4));
      if (equal_pressure) {
         nir_def *f_hot = emit_high_vec4_pressure_chain(&b, ptr, px0, 22);
         f_then = nir_fadd(&b, f_then, nir_replicate(&b, f_hot, 4));
      }
      nir_push_else(&b, NULL);
      nir_def *f_else = nir_imm_zero(&b, 4, 32);
      nir_pop_if(&b, NULL);
      nir_def *f_res = nir_if_phi(&b, f_then, f_else);

      /* Second loop-free high-pressure if (>= 144 halves peak). */
      nir_if *high_if = nir_push_if(&b, nir_fgt_imm(&b, lval, 0.5f));
      nir_def *h_then = emit_high_vec4_pressure_chain(&b, ptr, px0, 22);
      nir_push_else(&b, NULL);
      nir_def *h_else = nir_imm_float(&b, 0.0f);
      nir_pop_if(&b, NULL);
      nir_def *h_res = nir_if_phi(&b, h_then, h_else);

      nir_def *out =
         nir_fmul(&b, nir_fadd(&b, f_res, nir_replicate(&b, h_res, 4)), in);
      nir_store_global(&b, out, ptr, .align_mul = 16);
      nir_validate_shader(b.shader, "before");

      auto first_after_high = [&]() {
         for (nir_cf_node *n = &first_if->cf_node; n; n = nir_cf_node_prev(n)) {
            if (n == &high_if->cf_node)
               return true;
         }
         return false;
      };

      agx_nir_opt_sink_past_loops_ex(b.shader, AGX_ISA_ENCODING_AGX3B, true);
      nir_validate_shader(b.shader, "after");
      EXPECT_EQ(first_after_high(), !equal_pressure);

      /* Must be idempotent (no oscillation on repeated calls). */
      bool moved_again = first_after_high();
      agx_nir_opt_sink_past_loops_ex(b.shader, AGX_ISA_ENCODING_AGX3B, true);
      EXPECT_EQ(first_after_high(), moved_again);
      nir_validate_shader(b.shader, "after-second");
      ralloc_free(b.shader);
   }
}

enum sink_lca_coeff_case {
   SINK_LCA_COEFF_TOP_LEVEL,
   SINK_LCA_COEFF_NESTED_SOLE,
   SINK_LCA_COEFF_NESTED_PIXEL_COORD_ONLY,
   SINK_LCA_COEFF_NESTED_WITH_SECOND_COEFF,
   NUM_SINK_LCA_COEFF_CASES,
};

TEST(NirIntegerLICM, SinkToLcaSinksLoadCoefficients)
{
   for (unsigned c = 0; c < NUM_SINK_LCA_COEFF_CASES; ++c) {
      SCOPED_TRACE(c);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "sink-lca-load-coeff");
      b.shader->info.io_lowered = true;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *cond =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
      /* load_pixel_coord does not set AGX3's fragment_input_started marker, so
       * it must not satisfy the block-0 entry-input guard on its own. */
      nir_def *idx =
         c == SINK_LCA_COEFF_NESTED_SOLE
            ? nir_load_preamble(&b, 1, 32, .base = 6)
            : nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0));

      nir_def *cf = nir_load_coefficients_agx(
         &b, nir_imm_int(&b, 0), .component = 0,
         .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1},
         .interp_mode = INTERP_MODE_SMOOTH);
      nir_block *entry_blk = nir_def_block(cf);

      nir_def *cf2 = NULL;
      if (c == SINK_LCA_COEFF_NESTED_WITH_SECOND_COEFF) {
         cf2 = nir_load_coefficients_agx(
            &b, nir_imm_int(&b, 0), .component = 1,
            .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1},
            .interp_mode = INTERP_MODE_FLAT);
      }

      nir_block *target_blk = NULL;
      if (c != SINK_LCA_COEFF_TOP_LEVEL) {
         /* High-pressure entry block so sink_to_lca considers moving cf into
          * the conditional branch. */
         nir_def *hot = emit_readonly_pressure_chain(&b, ptr, idx, 50);
         if (cf2)
            hot = nir_fadd(&b, hot, nir_channel(&b, cf2, 2));
         nir_push_if(&b, cond);
         nir_def *res = nir_fadd(&b, cf, nir_replicate(&b, hot, 3));
         target_blk = nir_def_block(res);
         nir_store_global(&b, res, ptr, .align_mul = 16);
         nir_pop_if(&b, NULL);
         if (cf2) {
            nir_store_global(&b, hot, nir_iadd_imm(&b, ptr, 64),
                             .align_mul = 4);
         }
      } else {
         /* Intervening high-pressure conditional diamond between entry_blk and
          * the unconditional consumer block after the diamond. */
         nir_push_if(&b, cond);
         nir_def *hot = emit_readonly_pressure_chain(&b, ptr, idx, 50);
         nir_push_else(&b, NULL);
         nir_def *cold = nir_imm_float(&b, 0.0f);
         nir_pop_if(&b, NULL);
         nir_def *merged = nir_if_phi(&b, hot, cold);

         nir_def *res = nir_fadd(&b, cf, nir_replicate(&b, merged, 3));
         target_blk = nir_def_block(res);
         nir_store_global(&b, res, ptr, .align_mul = 16);
      }

      nir_validate_shader(b.shader, "before");
      agx_nir_opt_sink_to_lca_for_encoding(b.shader, AGX_ISA_ENCODING_AGX3B);
      if (c == SINK_LCA_COEFF_NESTED_SOLE ||
          c == SINK_LCA_COEFF_NESTED_PIXEL_COORD_ONLY) {
         EXPECT_EQ(nir_def_block(cf), entry_blk);
         EXPECT_NE(nir_def_block(cf), target_blk);
      } else {
         EXPECT_EQ(nir_def_block(cf), target_blk);
         EXPECT_NE(nir_def_block(cf), entry_blk);
         if (cf2) {
            EXPECT_EQ(nir_def_block(cf2), entry_blk);
         }
      }
      nir_validate_shader(b.shader, "after");
      ralloc_free(b.shader);
   }
}

TEST(NirIntegerLICM, SinkPastLoopsPreservesSoleLoadCoefficientsInStart)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "sink-past-loops-sole-coeff");
   b.shader->info.io_lowered = true;

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *px0 = nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0));

   /* Sole AGX3 fragment-input entry op in block 0 (load_pixel_coord does not
    * set fragment_input_started). Its use is nested inside an if after a loop
    * inside that if, so neither Pass A, Pass B, nor Pass C may move or
    * clone+DCE it out of block 0. */
   nir_def *cf = nir_load_coefficients_agx(
      &b, nir_imm_int(&b, 0), .component = 0,
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1},
      .interp_mode = INTERP_MODE_FLAT);
   nir_def *derived = nir_fadd_imm(&b, nir_channel(&b, cf, 2), 1.0f);
   nir_block *entry_blk = nir_def_block(cf);

   nir_push_if(&b, cond);
   nir_loop *loop = nir_push_loop(&b);
   nir_def *hot = emit_readonly_pressure_chain(&b, ptr, px0, 50);
   nir_break_if(&b, nir_flt_imm(&b, hot, 0.0f));
   nir_pop_loop(&b, loop);
   nir_def *out = nir_fadd(&b, derived, hot);
   nir_store_global(&b, out, ptr, .align_mul = 4);
   nir_pop_if(&b, NULL);

   nir_validate_shader(b.shader, "before");
   agx_nir_opt_sink_past_loops_ex(b.shader, AGX_ISA_ENCODING_AGX3B, true);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after");

   bool entry_has_coeff = false;
   nir_foreach_instr(instr, entry_blk) {
      if (instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_load_coefficients_agx)
         entry_has_coeff = true;
   }
   EXPECT_TRUE(entry_has_coeff);
   ralloc_free(b.shader);
}

TEST(NirIntegerLICM, SplitRematWideReadonlyLoadsAcrossHotRegion)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "split-remat-wide-readonly");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *idx = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, idx, 1), 0);

   nir_def *wto = nir_load_agx(
      &b, 4, 32, ptr, nir_imm_int(&b, 16),
      .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                           ACCESS_CAN_REORDER |
                                           ACCESS_CAN_SPECULATE),
      .base = 2, .format = PIPE_FORMAT_R32_UINT);
   nir_def *sbt = nir_load_constant_agx(
      &b, 4, 32, ptr, nir_imm_int(&b, 0),
      .access = (enum gl_access_qualifier)(ACCESS_CAN_REORDER |
                                           ACCESS_CAN_SPECULATE),
      .base = 2, .format = PIPE_FORMAT_R32_UINT);
   nir_block *entry_blk = nir_def_block(wto);

   /* Early uses in entry_blk pin the LCA at entry_blk so single-LCA sinking
    * cannot move wto or sbt past the intervening high-pressure region. */
   nir_store_global(&b, nir_fadd(&b, wto, sbt), ptr, .align_mul = 16);

   nir_push_if(&b, cond);
   nir_def *hot = emit_readonly_pressure_chain(&b, ptr, idx, 50);
   nir_push_else(&b, NULL);
   nir_def *cold = nir_imm_float(&b, 0.0f);
   nir_pop_if(&b, NULL);
   nir_def *merged = nir_if_phi(&b, hot, cold);

   nir_def *late = nir_fadd(&b, nir_fadd(&b, wto, sbt),
                            nir_replicate(&b, merged, 4));
   nir_block *late_blk = nir_def_block(late);
   nir_store_global(&b, late, nir_iadd_imm(&b, ptr, 64), .align_mul = 16);

   nir_validate_shader(b.shader, "before");
   EXPECT_TRUE(
      agx_nir_opt_sink_to_lca_ex(b.shader, AGX_ISA_ENCODING_AGX3B, true));
   nir_validate_shader(b.shader, "after");

   unsigned late_agx_loads = 0, late_const_loads = 0;
   nir_foreach_instr(instr, late_blk) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_agx)
         late_agx_loads++;
      else if (intr->intrinsic == nir_intrinsic_load_constant_agx)
         late_const_loads++;
   }
   EXPECT_EQ(late_agx_loads, 1u);
   EXPECT_EQ(late_const_loads, 1u);

   nir_metadata_require(b.impl, nir_metadata_live_defs);
   EXPECT_FALSE(u_sparse_bitset_test(&entry_blk->live_out, wto->index));
   EXPECT_FALSE(u_sparse_bitset_test(&entry_blk->live_out, sbt->index));
   ralloc_free(b.shader);
}

TEST(NirIntegerLICM, SplitRematRespectsSpillAccessAndLoopGuards)
{
   enum {
      GUARD_NO_SPILL = 0,
      GUARD_WRITABLE_LOAD,
      GUARD_VOLATILE_LOAD,
      GUARD_DEEPER_LOOP,
      GUARD_COUNT,
   };

   for (unsigned mode = 0; mode < GUARD_COUNT; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "split-remat-guards");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *idx = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, idx, 1), 0);

      unsigned acc = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;
      if (mode == GUARD_WRITABLE_LOAD)
         acc = ACCESS_CAN_REORDER;
      else if (mode == GUARD_VOLATILE_LOAD)
         acc = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_VOLATILE;

      nir_def *wide = nir_load_agx(&b, 4, 32, ptr, nir_imm_int(&b, 16),
                                   .access = (enum gl_access_qualifier)acc,
                                   .base = 2, .format = PIPE_FORMAT_R32_UINT);
      nir_store_global(&b, wide, ptr, .align_mul = 16);

      nir_push_if(&b, cond);
      nir_def *hot = emit_readonly_pressure_chain(&b, ptr, idx, 50);
      nir_push_else(&b, NULL);
      nir_def *cold = nir_imm_float(&b, 0.0f);
      nir_pop_if(&b, NULL);
      nir_def *merged = nir_if_phi(&b, hot, cold);

      nir_block *late_blk = NULL;
      if (mode == GUARD_DEEPER_LOOP) {
         nir_loop *loop = nir_push_loop(&b);
         nir_def *late = nir_fadd(&b, wide, nir_replicate(&b, merged, 4));
         late_blk = nir_def_block(late);
         nir_store_global(&b, late, nir_iadd_imm(&b, ptr, 64), .align_mul = 16);
         nir_break_if(&b, cond);
         nir_pop_loop(&b, loop);
      } else {
         nir_def *late = nir_fadd(&b, wide, nir_replicate(&b, merged, 4));
         late_blk = nir_def_block(late);
         nir_store_global(&b, late, nir_iadd_imm(&b, ptr, 64), .align_mul = 16);
      }

      nir_validate_shader(b.shader, "before");
      agx_nir_opt_sink_to_lca_ex(b.shader, AGX_ISA_ENCODING_AGX3B,
                                 mode != GUARD_NO_SPILL);
      nir_validate_shader(b.shader, "after");

      unsigned late_loads = 0;
      nir_foreach_instr(instr, late_blk) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_agx)
            late_loads++;
      }
      EXPECT_EQ(late_loads, 0u) << "mode=" << mode;
      ralloc_free(b.shader);
   }
}

TEST(NirIntegerLICM, AggressivePassBSinksOriginalLeafToSurviveCSE)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "pass-b-leaf-survives-cse");
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *c0 = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 4));
   nir_def *bary = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *v0 = nir_load_interpolated_input(
      &b, 1, 32, bary, nir_imm_int(&b, 0), .base = 0, .component = 0,
      .dest_type = nir_type_float32,
      .io_semantics = { .location = VARYING_SLOT_VAR0, .num_slots = 1 });

   /* Flat coefficient load in b0 with one branch-local early use and one
    * post-loop late use. Because v0 is a live load_interpolated_input in b0,
    * coeff does not need to stay anchored in b0. */
   nir_def *coeff = nir_load_coefficients_agx(
      &b, nir_imm_int(&b, 0), .component = 1,
      .io_semantics = { .location = VARYING_SLOT_VAR5, .num_slots = 1 },
      .interp_mode = INTERP_MODE_FLAT);

   nir_if *early_if = nir_push_if(&b, c0);
   nir_def *early_val = nir_fadd(&b, v0, nir_channel(&b, coeff, 2));
   nir_push_else(&b, early_if);
   nir_def *else_val = v0;
   nir_pop_if(&b, early_if);
   nir_def *early_phi = nir_if_phi(&b, early_val, else_val);

   /* High-pressure loop (>= 96 halves) separating early_if and late use. */
   nir_loop *loop = nir_push_loop(&b);
   nir_def *hot = emit_readonly_pressure_chain(&b, ptr, nir_f2u32(&b, early_phi), 50);
   nir_store_global(&b, hot, ptr, .align_mul = 4);
   nir_break_if(&b, c0);
   nir_pop_loop(&b, loop);

   nir_def *late_out = nir_fadd(&b, early_phi, nir_channel(&b, coeff, 2));
   nir_block *late_blk = nir_def_block(late_out);
   nir_store_output(&b, late_out, nir_imm_int(&b, 0));

   nir_validate_shader(b.shader, "before");
   ASSERT_TRUE(agx_nir_opt_sink_past_loops_ex(b.shader, AGX_ISA_ENCODING_AGX3C,
                                              true));
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after");

   auto count_coeffs = [](nir_block *blk) {
      unsigned n = 0;
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_coefficients_agx)
            n++;
      }
      return n;
   };

   EXPECT_EQ(count_coeffs(nir_start_block(b.impl)), 0u);
   EXPECT_EQ(count_coeffs(nir_if_first_then_block(early_if)), 1u);
   EXPECT_EQ(count_coeffs(late_blk), 1u);
   ralloc_free(b.shader);
}

TEST(NirIntegerLICM, HoistBeforeLoopsIndependentIfAndPassthrough)
{
   /* Case 1: strictly independent post-loop if (Form 0) kills pre-loop live-throughs. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "hoist-indep-if");
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *c_loop = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 4));
      nir_def *c_post = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 6));
      nir_def *bary = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);

      nir_def *v[4];
      for (int i = 0; i < 4; ++i) {
         v[i] = nir_load_interpolated_input(
            &b, 1, 32, bary, nir_imm_int(&b, 0), .base = i, .component = 0,
            .dest_type = nir_type_float32,
            .io_semantics = { .location = (unsigned)(VARYING_SLOT_VAR0 + i), .num_slots = 1 });
      }

      /* Loop-containing if (side-effect-free) */
      nir_if *loop_if = nir_push_if(&b, c_loop);
      nir_loop *loop = nir_push_loop(&b);
      nir_def *hot = emit_readonly_pressure_chain(&b, ptr, nir_f2u32(&b, v[0]), 4);
      nir_break_if(&b, c_loop);
      nir_pop_loop(&b, loop);
      nir_push_else(&b, loop_if);
      nir_def *zero = nir_imm_float(&b, 0.0f);
      nir_pop_if(&b, loop_if);
      nir_def *loop_out = nir_if_phi(&b, hot, zero);

      /* Post-loop strictly independent if consuming v[1], v[2], v[3] (6h -> 2h). */
      nir_if *post_if = nir_push_if(&b, c_post);
      nir_def *s = nir_ffma(&b, v[1], v[2], v[3]);
      nir_push_else(&b, post_if);
      nir_def *z2 = nir_imm_float(&b, 0.0f);
      nir_pop_if(&b, post_if);
      nir_def *post_phi = nir_if_phi(&b, s, z2);

      nir_store_output(&b, nir_fadd(&b, loop_out, post_phi), nir_imm_int(&b, 0));

      nir_validate_shader(b.shader, "before");
      ASSERT_TRUE(agx_nir_has_hoist_before_loops_candidate(b.shader));
      unsigned saved_halves = 0;
      ASSERT_TRUE(agx_nir_opt_hoist_before_loops_ex(
         b.shader, AGX_ISA_ENCODING_AGX3C, &saved_halves));
      EXPECT_GE(saved_halves, 4u);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after");

      /* post_if must now precede loop_if in impl->body. */
      nir_metadata_require(b.impl, nir_metadata_block_index);
      EXPECT_LT(nir_if_first_then_block(post_if)->index,
                nir_if_first_then_block(loop_if)->index);
      ralloc_free(b.shader);
   }

   /* Case 2: additive passthrough block + if commutes before loop-if (Form 1). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "hoist-passthrough");
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *c_loop = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 4));
      nir_def *c_spec = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 6));
      nir_def *bary = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);

      nir_def *init = nir_load_interpolated_input(
         &b, 1, 32, bary, nir_imm_int(&b, 0), .base = 0, .component = 0,
         .dest_type = nir_type_float32,
         .io_semantics = { .location = VARYING_SLOT_VAR0, .num_slots = 1 });
      nir_def *a = nir_load_interpolated_input(
         &b, 1, 32, bary, nir_imm_int(&b, 0), .base = 1, .component = 0,
         .dest_type = nir_type_float32,
         .io_semantics = { .location = VARYING_SLOT_VAR1, .num_slots = 1 });
      nir_def *c = nir_load_interpolated_input(
         &b, 1, 32, bary, nir_imm_int(&b, 0), .base = 2, .component = 0,
         .dest_type = nir_type_float32,
         .io_semantics = { .location = VARYING_SLOT_VAR2, .num_slots = 1 });
      nir_def *d = nir_load_interpolated_input(
         &b, 1, 32, bary, nir_imm_int(&b, 0), .base = 3, .component = 0,
         .dest_type = nir_type_float32,
         .io_semantics = { .location = VARYING_SLOT_VAR3, .num_slots = 1 });
      nir_def *idx_in = nir_load_interpolated_input(
         &b, 1, 32, bary, nir_imm_int(&b, 0), .base = 4, .component = 0,
         .dest_type = nir_type_float32,
         .io_semantics = { .location = VARYING_SLOT_VAR4, .num_slots = 1 });

      nir_if *loop_if = nir_push_if(&b, c_loop);
      nir_loop *loop = nir_push_loop(&b);
      nir_def *hot = emit_readonly_pressure_chain(&b, ptr, nir_f2u32(&b, idx_in), 4);
      nir_break_if(&b, c_loop);
      nir_pop_loop(&b, loop);
      nir_def *loop_sum = nir_fadd(&b, hot, init);
      nir_push_else(&b, loop_if);
      nir_pop_if(&b, loop_if);
      nir_def *after_loop = nir_if_phi(&b, loop_sum, init);

      /* Post-loop additive block (a*c) + additive if (d*d) onto after_loop. */
      nir_def *with_diff = nir_ffma(&b, a, c, after_loop);
      nir_if *spec_if = nir_push_if(&b, c_spec);
      nir_def *with_spec = nir_ffma(&b, d, d, with_diff);
      nir_push_else(&b, spec_if);
      nir_pop_if(&b, spec_if);
      nir_def *final_v = nir_if_phi(&b, with_spec, with_diff);
      nir_store_output(&b, final_v, nir_imm_int(&b, 0));

      nir_validate_shader(b.shader, "before");
      ASSERT_TRUE(agx_nir_opt_hoist_before_loops(b.shader, AGX_ISA_ENCODING_AGX3C));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after");

      nir_metadata_require(b.impl, nir_metadata_block_index);
      EXPECT_LT(nir_if_first_then_block(spec_if)->index,
                nir_if_first_then_block(loop_if)->index);
      ralloc_free(b.shader);
   }

   /* Case 3: Step 5C non-exact fadd/ffma chain splits pre-loop terms (Form 2). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "hoist-reassoc-fadd");
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *c_loop = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 4));
      nir_def *bary = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);

      nir_def *v[5];
      for (int i = 0; i < 5; ++i) {
         v[i] = nir_load_interpolated_input(
            &b, 1, 32, bary, nir_imm_int(&b, 0), .base = i, .component = 0,
            .dest_type = nir_type_float32,
            .io_semantics = { .location = (unsigned)(VARYING_SLOT_VAR0 + i), .num_slots = 1 });
      }

      nir_loop *loop = nir_push_loop(&b);
      nir_def *hot = emit_readonly_pressure_chain(&b, ptr, nir_f2u32(&b, v[0]), 4);
      nir_break_if(&b, c_loop);
      nir_pop_loop(&b, loop);

      /* Post-loop chain: hot + v[1]*v[2] + v[3]*v[4] kills 8h -> 2h pre_sum. */
      nir_def *s1 = nir_ffma(&b, v[1], v[2], hot);
      nir_def *s2 = nir_ffma(&b, v[3], v[4], s1);
      nir_store_output(&b, s2, nir_imm_int(&b, 0));

      nir_validate_shader(b.shader, "before");
      ASSERT_TRUE(agx_nir_opt_hoist_before_loops(b.shader, AGX_ISA_ENCODING_AGX3C));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after");

      /* v[1]..v[4] must now all be dead before the loop (only used in entry block). */
      nir_block *entry = nir_start_block(b.impl);
      for (unsigned i = 1; i < 5; ++i) {
         nir_foreach_use(u, v[i]) {
            EXPECT_EQ(nir_src_use_instr(u)->block, entry);
         }
      }
      ralloc_free(b.shader);
   }
}

TEST(NirIntegerLICM, HoistBeforeLoopsGuardsSideEffectsAndExact)
{
   enum guard_mode {
      GUARD_DEMOTE_IN_LOOP = 0,
      GUARD_STORE_IN_LOOP,
      GUARD_EXACT_PASSTHROUGH,
      GUARD_FLOAT_CONTROLS_RTZ,
      GUARD_STORE_IN_AFTER_NODE,
      GUARD_HALT_IN_LOOP_IF,
      GUARD_COUNT,
   };

   for (unsigned mode = 0; mode < GUARD_COUNT; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "hoist-guards");
      if (mode == GUARD_FLOAT_CONTROLS_RTZ)
         b.shader->info.float_controls_execution_mode =
            FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *c_loop = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 4));
      nir_def *c_post = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 6));
      nir_def *bary = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);

      nir_def *v0 = nir_load_interpolated_input(
         &b, 1, 32, bary, nir_imm_int(&b, 0), .base = 0, .component = 0,
         .dest_type = nir_type_float32,
         .io_semantics = { .location = VARYING_SLOT_VAR0, .num_slots = 1 });
      nir_def *v1 = nir_load_interpolated_input(
         &b, 1, 32, bary, nir_imm_int(&b, 0), .base = 1, .component = 0,
         .dest_type = nir_type_float32,
         .io_semantics = { .location = VARYING_SLOT_VAR1, .num_slots = 1 });
      nir_def *v2 = nir_load_interpolated_input(
         &b, 1, 32, bary, nir_imm_int(&b, 0), .base = 2, .component = 0,
         .dest_type = nir_type_float32,
         .io_semantics = { .location = VARYING_SLOT_VAR2, .num_slots = 1 });

      nir_if *loop_if = nir_push_if(&b, c_loop);
      nir_loop *loop = nir_push_loop(&b);
      nir_def *hot = emit_readonly_pressure_chain(&b, ptr, nir_f2u32(&b, v0), 4);
      if (mode == GUARD_DEMOTE_IN_LOOP)
         nir_demote_if(&b, c_post);
      else if (mode == GUARD_STORE_IN_LOOP)
         nir_store_global(&b, hot, ptr, .align_mul = 4);
      nir_break_if(&b, c_loop);
      nir_pop_loop(&b, loop);
      nir_def *loop_sum = nir_fadd(&b, hot, v0);
      if (mode == GUARD_EXACT_PASSTHROUGH)
         nir_instr_as_alu(nir_def_instr(loop_sum))->fp_math_ctrl = nir_fp_exact;
      if (mode == GUARD_HALT_IN_LOOP_IF) {
         nir_if *halt_if = nir_push_if(&b, c_post);
         nir_jump(&b, nir_jump_halt);
         nir_pop_if(&b, halt_if);
      }
      nir_push_else(&b, loop_if);
      nir_pop_if(&b, loop_if);
      nir_def *after_loop = nir_if_phi(&b, loop_sum, v0);

      if (mode == GUARD_STORE_IN_AFTER_NODE)
         nir_store_global(&b, after_loop, ptr, .align_mul = 4);

      nir_if *post_if = nir_push_if(&b, c_post);
      nir_def *res =
         (mode == GUARD_EXACT_PASSTHROUGH || mode == GUARD_FLOAT_CONTROLS_RTZ)
            ? nir_ffma(&b, v1, v2, after_loop)
            : nir_fmul(&b, v1, v2);
      nir_push_else(&b, post_if);
      nir_def *alt =
         (mode == GUARD_EXACT_PASSTHROUGH || mode == GUARD_FLOAT_CONTROLS_RTZ)
            ? after_loop
            : nir_imm_float(&b, 0.0f);
      nir_pop_if(&b, post_if);
      nir_def *post_phi = nir_if_phi(&b, res, alt);

      nir_store_output(&b, nir_fadd(&b, after_loop, post_phi), nir_imm_int(&b, 0));

      nir_validate_shader(b.shader, "before");
      EXPECT_FALSE(agx_nir_opt_hoist_before_loops(b.shader, AGX_ISA_ENCODING_AGX3C))
         << "mode=" << mode;
      nir_validate_shader(b.shader, "after");
      ralloc_free(b.shader);
   }
}

TEST(NirIntegerLICM, HoistBeforeLoopsGuardsEscapingJumpsMultiUseAndChannelCollision)
{
   /* Case 1: escaping break inside loop-containing if (nested in outer loop)
    * must block hoisting post-loop memory loads/ifs across it. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hoist-escaping-break");
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *c_loop = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 4));
      nir_def *c_brk = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 6));
      nir_def *c_post = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 8));
      nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);

      nir_loop *outer = nir_push_loop(&b);
      nir_def *v1 = nir_u2f32(&b, nir_iadd_imm(&b, lid, 1));
      nir_def *v2 = nir_u2f32(&b, nir_iadd_imm(&b, lid, 2));
      nir_def *v3 = nir_u2f32(&b, nir_iadd_imm(&b, lid, 3));

      nir_if *loop_if = nir_push_if(&b, c_loop);
      nir_loop *inner = nir_push_loop(&b);
      nir_def *hot = emit_readonly_pressure_chain(&b, ptr, lid, 4);
      nir_break_if(&b, c_loop);
      nir_pop_loop(&b, inner);
      if (mode == 0) {
         /* Break targeting outer loop inside loop_if. */
         nir_break_if(&b, c_brk);
      }
      nir_push_else(&b, loop_if);
      nir_def *zero = nir_imm_float(&b, 0.0f);
      nir_pop_if(&b, loop_if);
      nir_def *loop_out = nir_if_phi(&b, hot, zero);

      if (mode == 1) {
         /* Intervening escaping break between loop_if and post_if. */
         nir_break_if(&b, c_brk);
      }

      nir_if *post_if = nir_push_if(&b, c_post);
      nir_def *s = nir_ffma(&b, v1, v2, v3);
      nir_push_else(&b, post_if);
      nir_def *z2 = nir_imm_float(&b, 0.0f);
      nir_pop_if(&b, post_if);
      nir_def *post_phi = nir_if_phi(&b, s, z2);

      nir_store_global(&b, nir_fadd(&b, loop_out, post_phi), ptr, .align_mul = 4);
      nir_break_if(&b, c_post);
      nir_pop_loop(&b, outer);

      nir_validate_shader(b.shader, "before");
      /* Mode 0 has escaping break inside loop_if; mode 1 has escaping break
       * between loop_if and post_if. Neither may hoist post_if before loop_if. */
      if (mode == 0)
         EXPECT_FALSE(agx_nir_opt_hoist_before_loops(b.shader, AGX_ISA_ENCODING_AGX3C));
      else {
         (void)agx_nir_opt_hoist_before_loops(b.shader, AGX_ISA_ENCODING_AGX3C);
         nir_metadata_require(b.impl, nir_metadata_block_index);
         EXPECT_GT(nir_if_first_then_block(post_if)->index,
                   nir_if_first_then_block(loop_if)->index);
      }
      nir_validate_shader(b.shader, "after");
      ralloc_free(b.shader);
   }

   /* Case 2: multi-use chain head in loop_if or post_if must block passthrough
    * commutation so secondary readers do not observe altered sums. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "hoist-multiuse-chain");
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *c_loop = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 4));
      nir_def *c_spec = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 6));
      nir_def *bary = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);

      nir_def *v[5];
      for (int i = 0; i < 5; ++i) {
         v[i] = nir_load_interpolated_input(
            &b, 1, 32, bary, nir_imm_int(&b, 0), .base = i, .component = 0,
            .dest_type = nir_type_float32,
            .io_semantics = { .location = (unsigned)(VARYING_SLOT_VAR0 + i), .num_slots = 1 });
      }

      nir_if *loop_if = nir_push_if(&b, c_loop);
      nir_loop *loop = nir_push_loop(&b);
      nir_def *hot = emit_readonly_pressure_chain(&b, ptr, nir_f2u32(&b, v[4]), 4);
      nir_break_if(&b, c_loop);
      nir_pop_loop(&b, loop);
      nir_def *loop_sum = nir_fadd(&b, hot, v[0]);
      nir_def *extra_loop = (mode == 0) ? nir_fmul_imm(&b, loop_sum, 2.0f)
                                        : nir_imm_float(&b, 0.0f);
      nir_push_else(&b, loop_if);
      nir_def *zero_l = nir_imm_float(&b, 0.0f);
      nir_pop_if(&b, loop_if);
      nir_def *after_loop = nir_if_phi(&b, loop_sum, v[0]);
      nir_def *extra_l_phi = nir_if_phi(&b, extra_loop, zero_l);

      nir_if *spec_if = nir_push_if(&b, c_spec);
      nir_def *with_spec = nir_ffma(&b, v[1], v[2], after_loop);
      nir_def *extra_spec = (mode == 1) ? nir_fmul_imm(&b, with_spec, 3.0f)
                                        : nir_imm_float(&b, 0.0f);
      nir_push_else(&b, spec_if);
      nir_def *zero_s = nir_imm_float(&b, 0.0f);
      nir_pop_if(&b, spec_if);
      nir_def *final_v = nir_if_phi(&b, with_spec, after_loop);
      nir_def *extra_s_phi = nir_if_phi(&b, extra_spec, zero_s);

      nir_store_output(&b, nir_fadd(&b, final_v, nir_fadd(&b, extra_l_phi, extra_s_phi)),
                       nir_imm_int(&b, 0));

      nir_validate_shader(b.shader, "before");
      EXPECT_FALSE(agx_nir_opt_hoist_before_loops(b.shader, AGX_ISA_ENCODING_AGX3C))
         << "mode=" << mode;
      nir_validate_shader(b.shader, "after");
      ralloc_free(b.shader);
   }

   /* Case 3: two passthrough channels merging into a single fadd in after_node
    * must not duplicate instructions or corrupt IR in Step 5A. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "hoist-channel-collision");
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *c_loop = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 4));
      nir_def *bary = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);

      nir_def *v[6];
      for (int i = 0; i < 6; ++i) {
         v[i] = nir_load_interpolated_input(
            &b, 1, 32, bary, nir_imm_int(&b, 0), .base = i, .component = 0,
            .dest_type = nir_type_float32,
            .io_semantics = { .location = (unsigned)(VARYING_SLOT_VAR0 + i), .num_slots = 1 });
      }

      nir_if *loop_if = nir_push_if(&b, c_loop);
      nir_loop *loop = nir_push_loop(&b);
      nir_def *hot = emit_readonly_pressure_chain(&b, ptr, nir_f2u32(&b, v[5]), 4);
      nir_break_if(&b, c_loop);
      nir_pop_loop(&b, loop);
      nir_def *sum0 = nir_fadd(&b, hot, v[0]);
      nir_def *sum1 = nir_fadd(&b, hot, v[1]);
      nir_push_else(&b, loop_if);
      nir_pop_if(&b, loop_if);
      nir_def *out0 = nir_if_phi(&b, sum0, v[0]);
      nir_def *out1 = nir_if_phi(&b, sum1, v[1]);

      /* Both channels feed the same fadd(out0, out1), then add v[2]*v[3]+v[4]. */
      nir_def *merged = nir_fadd(&b, out0, out1);
      nir_def *res = nir_ffma(&b, v[2], v[3], nir_fadd(&b, merged, v[4]));
      nir_store_output(&b, res, nir_imm_int(&b, 0));

      nir_validate_shader(b.shader, "before");
      /* Step 5A must reject the colliding passthrough channels; Step 5C may
       * still hoist v[2]*v[3]+v[4], and the result must validate cleanly. */
      (void)agx_nir_opt_hoist_before_loops(b.shader, AGX_ISA_ENCODING_AGX3C);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after");
      ralloc_free(b.shader);
   }
}

/* On loopless multi-if vertex shaders, aggressive sink_past_loops lowers
 * single-block pass-through / tiny pure-ALU if phis into bcsels after
 * sink_ifs_past_loops and sinks read-only load_constant_agx / non-writeable
 * reorderable load_agx past high-pressure (>= 104 halves) ifs, while leaving
 * coherent/writable loads and shared branch ops untouched. */
TEST(NirIntegerLICM, VertexLowerPassthroughIfPhisAndSinkReadonlyLoads)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vtx-passthrough-phi-readonly-sink");
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cbase = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *cond0 = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 8));
   nir_def *cond1 = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 10));

   /* Coherent load emitted first (must NOT sink past high_if), followed by
    * read-only constant and non-writeable reorderable loads before high_if. */
   nir_def *coh_agx = nir_load_agx(
      &b, 4, 32, ptr, nir_iadd_imm(&b, vid, 32),
      .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                           ACCESS_COHERENT),
      .base = 2, .format = PIPE_FORMAT_R32_UINT);
   nir_def *ro_const = nir_load_constant_agx(
      &b, 4, 32, cbase, vid,
      .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                           ACCESS_CAN_REORDER),
      .base = 2, .format = PIPE_FORMAT_R32_UINT);
   nir_def *ro_agx = nir_load_agx(
      &b, 4, 32, ptr, nir_iadd_imm(&b, vid, 16),
      .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                           ACCESS_CAN_REORDER),
      .base = 2, .format = PIPE_FORMAT_R32_UINT);
   nir_block *entry_blk = nir_def_block(coh_agx);

   /* Early single-block if with one branch output consumed inside high_if (so
    * sink_ifs_past_loops cannot move the whole if) and a second tiny pure-ALU
    * phi only consumed after high_if (which lower_passthrough_if_phis converts
    * to bcsel so it and its read-only load producers sink past high_if). */
   nir_if *early_if = nir_push_if(&b, cond0);
   nir_def *t_val = nir_fadd(&b, ro_const, ro_agx);
   nir_def *t_idx = nir_iadd_imm(&b, vid, 4);
   nir_push_else(&b, early_if);
   nir_def *e_val = ro_const;
   nir_def *e_idx = vid;
   nir_pop_if(&b, early_if);
   nir_def *early_phi = nir_if_phi(&b, t_val, e_val);
   nir_def *idx_phi = nir_if_phi(&b, t_idx, e_idx);

   /* High-pressure vertex if (>= 104 halves, < 144 halves): 16 live vec4s. */
   nir_if *high_if = nir_push_if(&b, cond1);
   nir_def *hot = emit_high_vec4_pressure_chain(&b, ptr, idx_phi, 16);
   nir_push_else(&b, high_if);
   nir_def *cold = nir_imm_float(&b, 0.0f);
   nir_pop_if(&b, high_if);
   nir_def *h_res = nir_if_phi(&b, hot, cold);

   nir_def *out = nir_fadd(&b, nir_fadd(&b, early_phi, coh_agx),
                           nir_replicate(&b, h_res, 4));
   nir_block *after_high = nir_def_block(out);
   nir_store_global(&b, out, ptr, .align_mul = 16);
   nir_validate_shader(b.shader, "before");

   EXPECT_TRUE(agx_nir_opt_sink_past_loops_ex(b.shader, AGX_ISA_ENCODING_AGX3B,
                                              true));
   nir_validate_shader(b.shader, "after");

   /* Both phis in early_if's merge block were lowered to bcsels, and both
    * read-only loads sunk past high_if while the coherent load stayed put. */
   nir_block *after_early = nir_cf_node_as_block(nir_cf_node_next(&early_if->cf_node));
   unsigned remaining_phis = 0;
   nir_foreach_phi(phi, after_early)
      remaining_phis++;
   EXPECT_EQ(remaining_phis, 0u);
   EXPECT_EQ(nir_def_block(ro_const), after_high);
   EXPECT_EQ(nir_def_block(ro_agx), after_high);
   EXPECT_EQ(nir_def_block(coh_agx), entry_blk);

   ralloc_free(b.shader);
}

/* End-to-end AGX2 (M1/M2) fragment loop optimization: verify loop-invariant
 * floating-point / SFU math is hoisted out of non-RT fragment loops while
 * preserving 1024-thread occupancy and zero spills, and that ray-query
 * fragment shaders skip LICM to keep traversal register budgets untouched. */
TEST(NirIntegerLICM, Agx2FragmentLoopHoistsInvariants)
{
   for (enum agx_chip chip : {AGX_CHIP_G13G, AGX_CHIP_G14G}) {
      for (bool ray_query : {false, true}) {
         SCOPED_TRACE(::testing::Message()
                      << "chip=" << chip << " ray_query=" << ray_query);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "agx2-frag-licm");
         b.shader->info.internal = false;
         b.shader->info.ray_queries = ray_query ? 1 : 0;
         nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *steps = nir_load_preamble(&b, 1, 32, .base = 4);
         nir_def *param = nir_load_preamble(&b, 1, 32, .base = 6);
         nir_def *coord = nir_load_frag_coord(&b);
         nir_def *x = nir_channel(&b, coord, 0);

         nir_variable *acc =
            nir_local_variable_create(b.impl, glsl_float_type(), "acc");
         nir_variable *idx =
            nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
         nir_store_var(&b, acc, nir_imm_float(&b, 0.0f), 1);
         nir_store_var(&b, idx, nir_imm_int(&b, 0), 1);

         nir_loop *loop = nir_push_loop(&b);
         nir_def *i = nir_load_var(&b, idx);
         nir_push_if(&b, nir_uge(&b, i, steps));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         /* Loop-invariant SFU + FP expression inside the loop body. */
         nir_def *inv_exp = nir_fexp2(&b, nir_fadd(&b, x, param));
         nir_def *inv_log = nir_flog2(&b, nir_fmax(&b, nir_fmul(&b, x, param),
                                                   nir_imm_float(&b, 1.0f)));
         nir_def *inv_prod = nir_fmul(&b, inv_exp, inv_log);
         nir_def *step_f = nir_u2f32(&b, i);
         nir_def *v = nir_fadd(&b, nir_load_var(&b, acc),
                               nir_fmul(&b, inv_prod, step_f));
         nir_store_var(&b, acc, v, 1);
         nir_store_var(&b, idx, nir_iadd_imm(&b, i, 1), 1);
         nir_pop_loop(&b, loop);

         nir_store_global(&b, nir_load_var(&b, acc), ptr, .align_mul = 4);
         nir_lower_vars_to_ssa(b.shader);

         agx_shader_key key = {};
         key.dev.chip = chip;
         key.dev.encoding = AGX_ISA_ENCODING_AGX2;
         key.no_preamble = true;

         agx_preprocess_nir_for_encoding(b.shader, AGX_ISA_ENCODING_AGX2);

         agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
         EXPECT_GT(part.info.main_size, 0u);
         EXPECT_EQ(part.info.stats.spills, 0u);
         EXPECT_EQ(
            agx_occupancy_for_register_count(part.info.nr_gprs).max_threads,
            1024u);

         unsigned sfu_in_loop = 0, sfu_outside_loop = 0;
         nir_foreach_function_impl(impl, b.shader) {
            nir_foreach_block(block, impl) {
               bool in_loop = false;
               for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
                  if (n->type == nir_cf_node_loop) {
                     in_loop = true;
                     break;
                  }
               }
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_alu)
                     continue;
                  nir_op op = nir_instr_as_alu(instr)->op;
                  if (op == nir_op_fexp2 || op == nir_op_flog2) {
                     if (in_loop)
                        sfu_in_loop++;
                     else
                        sfu_outside_loop++;
                  }
               }
            }
         }
         if (ray_query) {
            EXPECT_EQ(sfu_in_loop, 2u);
            EXPECT_EQ(sfu_outside_loop, 0u);
         } else {
            EXPECT_EQ(sfu_in_loop, 0u);
            EXPECT_EQ(sfu_outside_loop, 2u);
         }

         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

/* End-to-end AGX2 (M1/M2) vertex loop optimization: non-RT vertex shaders
 * hoist loop-invariant SFU/FP math within the 1024-thread register cap (with
 * 16-half RA expansion headroom), while ray-query vertex shaders skip LICM. */
TEST(NirIntegerLICM, Agx2VertexLoopHoistsInvariantsWithin1024Cap)
{
   for (enum agx_chip chip : {AGX_CHIP_G13G, AGX_CHIP_G14G}) {
      for (bool ray_query : {false, true}) {
         SCOPED_TRACE(::testing::Message()
                      << "chip=" << chip << " ray_query=" << ray_query);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, &agx_nir_options, "agx2-vert-licm");
         b.shader->info.internal = false;
         b.shader->info.ray_queries = ray_query ? 1 : 0;
         nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *steps = nir_load_preamble(&b, 1, 32, .base = 4);
         nir_def *param = nir_load_preamble(&b, 1, 32, .base = 6);
         nir_def *vid = nir_u2f32(&b, nir_load_vertex_id(&b));

         nir_variable *acc =
            nir_local_variable_create(b.impl, glsl_float_type(), "acc");
         nir_variable *idx =
            nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
         nir_store_var(&b, acc, nir_imm_float(&b, 0.0f), 1);
         nir_store_var(&b, idx, nir_imm_int(&b, 0), 1);

         nir_loop *loop = nir_push_loop(&b);
         nir_def *i = nir_load_var(&b, idx);
         nir_push_if(&b, nir_uge(&b, i, steps));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *inv_exp = nir_fexp2(&b, nir_fadd(&b, vid, param));
         nir_def *inv_log = nir_flog2(&b, nir_fmax(&b, nir_fmul(&b, vid, param),
                                                   nir_imm_float(&b, 1.0f)));
         nir_def *v = nir_fadd(&b, nir_load_var(&b, acc),
                               nir_fmul(&b, nir_fmul(&b, inv_exp, inv_log),
                                        nir_u2f32(&b, i)));
         nir_store_var(&b, acc, v, 1);
         nir_store_var(&b, idx, nir_iadd_imm(&b, i, 1), 1);
         nir_pop_loop(&b, loop);

         nir_store_global(&b, nir_load_var(&b, acc), ptr, .align_mul = 4);
         nir_lower_vars_to_ssa(b.shader);

         agx_shader_key key = {};
         key.dev.chip = chip;
         key.dev.encoding = AGX_ISA_ENCODING_AGX2;
         key.no_preamble = true;

         agx_preprocess_nir_for_encoding(b.shader, AGX_ISA_ENCODING_AGX2);

         agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
         EXPECT_GT(part.info.main_size, 0u);
         EXPECT_EQ(part.info.stats.spills, 0u);
         EXPECT_LE(part.info.nr_gprs, agx_max_registers_for_occupancy(1024));
         EXPECT_EQ(
            agx_occupancy_for_register_count(part.info.nr_gprs).max_threads,
            1024u);

         unsigned sfu_in_loop = 0, sfu_outside_loop = 0;
         nir_foreach_function_impl(impl, b.shader) {
            nir_foreach_block(block, impl) {
               bool in_loop = false;
               for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
                  if (n->type == nir_cf_node_loop) {
                     in_loop = true;
                     break;
                  }
               }
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_alu)
                     continue;
                  nir_op op = nir_instr_as_alu(instr)->op;
                  if (op == nir_op_fexp2 || op == nir_op_flog2) {
                     if (in_loop)
                        sfu_in_loop++;
                     else
                        sfu_outside_loop++;
                  }
               }
            }
         }
         if (ray_query) {
            EXPECT_EQ(sfu_in_loop, 2u);
            EXPECT_EQ(sfu_outside_loop, 0u);
         } else {
            EXPECT_EQ(sfu_in_loop, 0u);
            EXPECT_EQ(sfu_outside_loop, 2u);
         }

         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

/* High-pressure AGX2 boundary guard: a loop sitting inside the 16-half RA
 * expansion headroom below the 104-half (1024-thread) tier must not hoist
 * pressure-increasing invariants across the cliff or induce spills. */
TEST(NirIntegerLICM, Agx2HighPressureBoundaryAvoidsTierDropAndSpill)
{
   for (enum agx_chip chip : {AGX_CHIP_G13G, AGX_CHIP_G14G}) {
      SCOPED_TRACE(chip);
      auto compile_boundary = [chip](bool disable_licm) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "agx2-frag-boundary");
         b.shader->info.internal = false;
         b.shader->info.ray_queries = disable_licm ? 1 : 0;
         nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *steps = nir_load_preamble(&b, 1, 32, .base = 4);
         nir_def *coord = nir_load_frag_coord(&b);
         nir_def *x = nir_channel(&b, coord, 0);

         /* 10 live vec4 state variables (~84 NIR halves -> inside the 16-half
          * margin below the 104-half 1024-thread static tier). */
         const unsigned nstate = 10;
         nir_variable *st[10];
         for (unsigned k = 0; k < nstate; ++k) {
            st[k] = nir_local_variable_create(b.impl, glsl_vec4_type(), "st");
            nir_def *init = nir_load_global(
               &b, 4, 32, nir_iadd_imm(&b, ptr, (uint64_t)k * 16),
               .align_mul = 16);
            nir_store_var(&b, st[k], init, 0xf);
         }
         nir_variable *idx =
            nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
         nir_store_var(&b, idx, nir_imm_int(&b, 0), 1);

         nir_loop *loop = nir_push_loop(&b);
         nir_def *i = nir_load_var(&b, idx);
         nir_push_if(&b, nir_uge(&b, i, steps));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         /* 8 distinct loop-invariant SFU values (16 halves if hoisted) that
          * would push RA over the 104-half cliff without the 16-half AGX2
          * headroom. */
         nir_def *inv[8];
         for (unsigned k = 0; k < 8; ++k)
            inv[k] =
               nir_fexp2(&b, nir_fadd_imm(&b, x, 0.125f * (float)(k + 1)));

         for (unsigned k = 0; k < nstate; ++k) {
            nir_def *cur = nir_load_var(&b, st[k]);
            nir_def *nxt = nir_load_var(&b, st[(k + 1) % nstate]);
            nir_def *bias = inv[k % 8];
            nir_def *upd = nir_fadd(&b, nir_fmul_imm(&b, cur, 0.95f),
                                    nir_fadd(&b, nir_fmul_imm(&b, nxt, 0.04f),
                                             nir_replicate(&b, bias, 4)));
            nir_store_var(&b, st[k], upd, 0xf);
         }
         nir_store_var(&b, idx, nir_iadd_imm(&b, i, 1), 1);
         nir_pop_loop(&b, loop);

         nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
         for (unsigned k = 0; k < nstate; ++k)
            acc = nir_fadd(&b, acc, nir_load_var(&b, st[k]));
         nir_store_global(&b, acc, ptr, .align_mul = 16);
         nir_lower_vars_to_ssa(b.shader);

         agx_shader_key key = {};
         key.dev.chip = chip;
         key.dev.encoding = AGX_ISA_ENCODING_AGX2;
         key.no_preamble = true;
         key.has_scratch = true;

         agx_preprocess_nir_for_encoding(b.shader, AGX_ISA_ENCODING_AGX2);

         agx_shader_part part = {};
         EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
         agx_shader_info info = part.info;
         free(part.binary);
         ralloc_free(b.shader);
         return info;
      };

      const agx_shader_info base_info = compile_boundary(true);
      const agx_shader_info opt_info = compile_boundary(false);
      EXPECT_EQ(
         agx_occupancy_for_register_count(base_info.nr_gprs).max_threads,
         1024u);
      EXPECT_GT(opt_info.main_size, 0u);
      EXPECT_EQ(opt_info.stats.spills, 0u);
      EXPECT_EQ(opt_info.scratch_size, 0u);
      EXPECT_GE(agx_occupancy_for_register_count(opt_info.nr_gprs).max_threads,
                agx_occupancy_for_register_count(base_info.nr_gprs).max_threads);
   }
}

/* End-to-end AGX2 (M1/M2) compute loop optimization: non-RT compute shaders
 * hoist non-SFU floating-point loop invariants (previously missed by
 * agx_nir_opt_licm_agx2_integer), while ray-query compute stays on integer
 * LICM. */
TEST(NirIntegerLICM, Agx2ComputeLoopHoistsFloatingPointInvariants)
{
   for (enum agx_chip chip : {AGX_CHIP_G13G, AGX_CHIP_G14G}) {
      SCOPED_TRACE(chip);
      auto run = [chip](bool ray_query) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "agx2-cs-fp-licm");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         b.shader->info.ray_queries = ray_query ? 1 : 0;

         nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *steps = nir_load_preamble(&b, 1, 32, .base = 4);
         nir_def *p0 = nir_load_preamble(&b, 1, 32, .base = 6);
         nir_def *p1 = nir_load_preamble(&b, 1, 32, .base = 8);
         nir_def *tid =
            nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *addr =
            nir_iadd(&b, ptr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2)));
         nir_def *v = nir_load_global(&b, 1, 32, addr, .align_mul = 4);

         nir_variable *acc =
            nir_local_variable_create(b.impl, glsl_float_type(), "acc");
         nir_variable *idx =
            nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
         nir_store_var(&b, acc, nir_imm_float(&b, 0.0f), 1);
         nir_store_var(&b, idx, nir_imm_int(&b, 0), 1);

         nir_loop *loop = nir_push_loop(&b);
         nir_def *i = nir_load_var(&b, idx);
         nir_push_if(&b, nir_uge(&b, i, steps));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         /* Pure non-SFU FP invariant chain with an early-exit break so runtime
          * unrolling leaves the loop intact. */
         nir_def *m0 = nir_fadd(&b, nir_fmul(&b, v, p0), p1);
         nir_def *m1 = nir_fadd(&b, nir_fmul(&b, m0, m0), nir_fmul(&b, m0, p1));
         nir_def *m2 = nir_fsub(&b, nir_fmul(&b, m1, p0), m0);
         nir_def *cur = nir_fadd(&b, nir_load_var(&b, acc),
                                 nir_fmul(&b, m2, nir_u2f32(&b, i)));
         nir_store_var(&b, acc, cur, 1);
         nir_push_if(&b, nir_flt(&b, nir_imm_float(&b, 1000.0f), cur));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
         nir_store_var(&b, idx, nir_iadd_imm(&b, i, 1), 1);
         nir_pop_loop(&b, loop);

         nir_store_global(&b, nir_load_var(&b, acc), addr, .align_mul = 4);
         nir_lower_vars_to_ssa(b.shader);

         agx_shader_key key = {};
         key.dev.chip = chip;
         key.dev.encoding = AGX_ISA_ENCODING_AGX2;
         key.no_preamble = true;

         agx_preprocess_nir_for_encoding(b.shader, AGX_ISA_ENCODING_AGX2);

         agx_shader_part part = {};
         EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
         EXPECT_GT(part.info.main_size, 0u);
         EXPECT_EQ(part.info.stats.spills, 0u);

         unsigned loop_fp_alu = 0;
         nir_foreach_function_impl(impl, b.shader) {
            nir_foreach_block(block, impl) {
               bool in_loop = false;
               for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
                  if (n->type == nir_cf_node_loop) {
                     in_loop = true;
                     break;
                  }
               }
               if (!in_loop)
                  continue;
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_alu)
                     continue;
                  nir_op op = nir_instr_as_alu(instr)->op;
                  if (op == nir_op_fmul || op == nir_op_ffma ||
                      op == nir_op_fadd || op == nir_op_fsub)
                     loop_fp_alu++;
               }
            }
         }
         free(part.binary);
         ralloc_free(b.shader);
         return loop_fp_alu;
      };

      const unsigned non_rt_fp = run(false);
      const unsigned rt_fp = run(true);
      EXPECT_LT(non_rt_fp, rt_fp);
      EXPECT_LE(non_rt_fp, 2u);
   }
}

/* When baseline demand already exceeds a reduced stage budget (`occ_max == 0`),
 * AGX2 vertex and MESA_SHADER_KERNEL shaders must skip high-ROI cutset
 * hoisting instead of perturbing register allocation. */
TEST(NirIntegerLICM, Agx2OccMaxZeroSkipsReducedBudgetCutsets)
{
   for (mesa_shader_stage stage : {MESA_SHADER_VERTEX, MESA_SHADER_KERNEL}) {
      SCOPED_TRACE(stage);
      auto run_with_budget = [stage](unsigned budget) {
         nir_builder b = nir_builder_init_simple_shader(
            stage, &agx_nir_options, "agx2-occ-max-zero");
         b.shader->info.internal = false;
         if (stage == MESA_SHADER_KERNEL) {
            b.shader->info.workgroup_size[0] = 1024;
            b.shader->info.workgroup_size[1] = 1;
            b.shader->info.workgroup_size[2] = 1;
         }

         nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *tid =
            stage == MESA_SHADER_VERTEX
               ? nir_load_vertex_id(&b)
               : nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *x = nir_u2f32(&b, tid);

         /* 70 live 32-bit pads = 140 halves -> base_demand (~148 halves)
          * exceeds the 88-half reduced AGX2 vertex/kernel budget (occ_max == 0)
          * while leaving headroom under the 176-half tier (tier_cap = 160)
          * when given the full 256-half file budget. */
         const unsigned nr_pads = 70;
         nir_def *pads[nr_pads];
         for (unsigned k = 0; k < nr_pads; ++k)
            pads[k] = nir_fadd_imm(&b, x, (float)(k + 1) * 0.01f);

         nir_def *zero_i = nir_imm_int(&b, 0);
         nir_def *zero_f = nir_imm_float(&b, 0.0f);
         nir_block *pre = nir_cursor_current_block(b.cursor);
         nir_loop *loop = nir_push_loop(&b);
         nir_block *header = nir_loop_first_block(loop);

         nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
         nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
         nir_phi_instr_add_src(i_phi, pre, zero_i);
         nir_def *idx = &i_phi->def;

         nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
         nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
         nir_phi_instr_add_src(acc_phi, pre, zero_f);
         nir_def *acc = &acc_phi->def;

         nir_push_if(&b, nir_uge_imm(&b, idx, 8));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         /* Direct-body speculatable AGX constant load (high-ROI cutset). */
         nir_def *c0 = nir_load_constant_agx(
            &b, 1, 32, ptr, nir_imm_int(&b, 5),
            .access = (enum gl_access_qualifier)(ACCESS_CAN_SPECULATE |
                                                 ACCESS_NON_WRITEABLE),
            .base = 0, .format = PIPE_FORMAT_R32_UINT);

         nir_def *next_acc = nir_fmin(&b, acc, c0);
         for (unsigned k = 0; k < nr_pads; ++k)
            next_acc = nir_fadd(&b, next_acc, pads[k]);
         nir_def *i_next = nir_iadd_imm(&b, idx, 1);

         nir_block *latch = nir_cursor_current_block(b.cursor);
         nir_phi_instr_add_src(i_phi, latch, i_next);
         nir_phi_instr_add_src(acc_phi, latch, next_acc);
         nir_instr_insert(nir_before_block(header), &i_phi->instr);
         nir_instr_insert(nir_before_block(header), &acc_phi->instr);
         nir_pop_loop(&b, loop);

         nir_store_global(&b, acc, ptr, .align_mul = 4);
         nir_validate_shader(b.shader, "agx2-occ-max-zero pre");

         agx_nir_opt_licm_for_encoding(b.shader, AGX_ISA_ENCODING_AGX2, budget,
                                       false);

         unsigned loop_const_loads = 0;
         nir_foreach_function_impl(impl, b.shader) {
            nir_foreach_block(block, impl) {
               bool in_loop = false;
               for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
                  if (n->type == nir_cf_node_loop) {
                     in_loop = true;
                     break;
                  }
               }
               if (!in_loop)
                  continue;
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  if (nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_load_constant_agx)
                     loop_const_loads++;
               }
            }
         }
         ralloc_free(b.shader);
         return loop_const_loads;
      };

      const unsigned reduced_budget = agx_max_registers_for_occupancy(1024) - 16u;
      EXPECT_EQ(run_with_budget(reduced_budget), 1u);
      EXPECT_EQ(run_with_budget(256u), 0u);
   }
}

TEST(NirIntegerLICM, SinkFanoutAcrossHighPressureLoopIf)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sink-fanout-high-loop-if");
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *ptr =
      nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x10000), .align_mul = 8);
   nir_def *packed = nir_load_global(
      &b, 1, 32, nir_iadd(&b, ptr, nir_u2u64(&b, gid)), .align_mul = 4);
   nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, packed, 1), 0);

   /* Pure-ALU fan-out from one 32-bit packed value (2 halves -> 16 halves)
    * consumed in BOTH the if-tail after a high-pressure loop and the merge
    * block after the if, so LCA sinking cannot move it. */
   nir_def *f0 = nir_u2f32(&b, nir_iand_imm(&b, packed, 0xff));
   nir_def *f1 = nir_u2f32(&b, nir_iand_imm(&b, nir_ushr_imm(&b, packed, 8), 0xff));
   nir_def *f2 = nir_u2f32(&b, nir_iand_imm(&b, nir_ushr_imm(&b, packed, 16), 0xff));
   nir_def *f3 = nir_u2f32(&b, nir_ushr_imm(&b, packed, 24));
   nir_def *s0 = nir_fmul_imm(&b, f0, 1.0f / 255.0f);
   nir_def *s1 = nir_fmul_imm(&b, f1, 1.0f / 255.0f);
   nir_def *s2 = nir_fmul_imm(&b, f2, 1.0f / 255.0f);
   nir_def *s3 = nir_fmul_imm(&b, f3, 1.0f / 255.0f);
   nir_def *t0 = nir_fadd(&b, s0, s1);
   nir_def *t1 = nir_fadd(&b, s2, s3);
   nir_block *before_blk = nir_def_block(t1);

   nir_if *nif = nir_push_if(&b, cond);
   nir_loop *loop = nir_push_loop(&b);
   nir_def *hot = emit_high_vec4_pressure_chain(&b, ptr, gid, 18);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);
   nir_def *tail_val = nir_fadd(&b, nir_fadd(&b, hot, s0), nir_fadd(&b, t0, t1));
   nir_block *tail_blk = nir_def_block(tail_val);
   nir_push_else(&b, nif);
   nir_def *cold_val = nir_imm_float(&b, 0.0f);
   nir_pop_if(&b, nif);
   nir_def *res = nir_if_phi(&b, tail_val, cold_val);

   /* Merge also reads the unpacked fan-out. */
   nir_def *final_v = nir_fadd(&b, nir_fadd(&b, res, s1), nir_fadd(&b, s2, s3));
   nir_store_global(&b, final_v, ptr, .align_mul = 4);
   nir_validate_shader(b.shader, "before");

   EXPECT_TRUE(agx_nir_opt_sink_fanout_across_ifs(b.shader, AGX_ISA_ENCODING_AGX3B));
   nir_validate_shader(b.shader, "after");

   /* The unpacked fan-out ops must have been sunk out of `before_blk` into
    * `tail_blk` (with cold clones + merge PHIs) rather than staying live
    * across the high-pressure loop. */
   EXPECT_EQ(nir_def_block(s0), tail_blk);
   EXPECT_EQ(nir_def_block(s1), tail_blk);
   EXPECT_EQ(nir_def_block(s2), tail_blk);
   EXPECT_EQ(nir_def_block(s3), tail_blk);
   EXPECT_NE(nir_def_block(s0), before_blk);

   ralloc_free(b.shader);
}

TEST(NirIntegerLICM, ComplementaryFfmaReducesCrossBlockLiveRange)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "complementary-ffma-cross-block");
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *ptr =
      nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x10000), .align_mul = 8);
   nir_def *a = nir_load_global(
      &b, 1, 32, nir_iadd(&b, ptr, nir_u2u64(&b, gid)), .align_mul = 4);
   nir_def *x = nir_load_global(
      &b, 1, 32, nir_iadd_imm(&b, nir_iadd(&b, ptr, nir_u2u64(&b, gid)), 4),
      .align_mul = 4);
   nir_def *neg_a = nir_fneg(&b, a);

   /* Dominating Y = ffma(a, x, 0.04) used after the loop alongside:
    * - Z_ok = ffma(-a, x, 0.96) -> rewritten to fadd(1.0, -Y)
    * - Z_exact = exact ffma(-a, x, 0.96) -> kept untouched
    * - Y_big = ffma(a, big_x, 1e7) + Z_lossy = ffma(-a, big_x, 0.25) where
    *   (float)((1e7 + 0.25) - 1e7) != 0.25 -> kept untouched
    * - Y_dead = ffma(a, dead_x, 0.04) only used before the loop -> Z_dead kept. */
   nir_def *y_ok = nir_ffma(&b, a, x, nir_imm_float(&b, 0.04f));
   nir_def *big_x = nir_fadd_imm(&b, x, 2.0f);
   nir_def *y_big = nir_ffma(&b, a, big_x, nir_imm_float(&b, 1e7f));
   nir_def *dead_x = nir_fadd_imm(&b, x, 3.0f);
   nir_def *y_dead = nir_ffma(&b, a, dead_x, nir_imm_float(&b, 0.04f));
   nir_store_global(&b, y_dead, nir_iadd_imm(&b, ptr, 64), .align_mul = 4);

   nir_loop *loop = nir_push_loop(&b);
   nir_def *hot = nir_fadd(&b, y_ok, nir_imm_float(&b, 1.0f));
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);

   nir_def *z_ok = nir_ffma(&b, neg_a, x, nir_imm_float(&b, 0.96f));
   nir_def *z_exact = nir_ffma(&b, neg_a, x, nir_imm_float(&b, 0.96f));
   nir_def_as_alu(z_exact)->fp_math_ctrl |= nir_fp_exact;
   nir_def *z_lossy = nir_ffma(&b, neg_a, big_x, nir_imm_float(&b, 0.25f));
   nir_def *z_dead = nir_ffma(&b, neg_a, dead_x, nir_imm_float(&b, 0.96f));

   nir_def *out0 = nir_fadd(&b, nir_fadd(&b, y_ok, z_ok), hot);
   nir_def *out1 = nir_fadd(&b, nir_fadd(&b, y_big, z_lossy),
                            nir_fadd(&b, z_exact, z_dead));
   nir_store_global(&b, nir_fadd(&b, out0, out1), ptr, .align_mul = 4);
   nir_validate_shader(b.shader, "before");

   EXPECT_TRUE(agx_nir_opt_sink_fanout_across_ifs(b.shader, AGX_ISA_ENCODING_AGX3B));
   nir_validate_shader(b.shader, "after");

   /* Exactly one complementary ffma (z_ok) was rewritten to fadd(1.0, -y_ok),
    * leaving z_exact, z_lossy, z_dead, and the three dominating ffmas intact. */
   unsigned ffma_count = 0;
   unsigned fadd_one_neg_y = 0;
   nir_foreach_block(blk, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, blk) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_ffma)
            ffma_count++;
         if (alu->op == nir_op_fadd &&
             nir_src_is_const(alu->src[0].src) &&
             nir_src_as_float(alu->src[0].src) == 1.0f &&
             nir_def_is_alu(alu->src[1].src.ssa) &&
             nir_def_as_alu(alu->src[1].src.ssa)->op == nir_op_fneg &&
             nir_def_as_alu(alu->src[1].src.ssa)->src[0].src.ssa == y_ok)
            fadd_one_neg_y++;
      }
   }
   EXPECT_EQ(fadd_one_neg_y, 1u);
   EXPECT_EQ(ffma_count, 6u);

   ralloc_free(b.shader);
}

TEST(NirIntegerLICM, SinkFanoutIntoLoopsScalarAndTwoStepCone)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sink-fanout-into-loops-2step");
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *ptr =
      nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x10000), .align_mul = 8);
   nir_def *uv = nir_load_global(
      &b, 1, 32, nir_iadd(&b, ptr, nir_u2u64(&b, gid)), .align_mul = 4);

   /* 3 derived 2-step cones from one scalar parent `uv`: 6 halves live-in vs
    * 2 halves for `uv` (net -4 halves across the high-pressure loop). */
   nir_def *d0 = nir_f2i32(&b, nir_fmul_imm(&b, uv, 16.0f));
   nir_def *d1 = nir_f2i32(&b, nir_fmul_imm(&b, uv, 32.0f));
   nir_def *d2 = nir_f2i32(&b, nir_fmul_imm(&b, uv, 64.0f));

   nir_loop *loop = nir_push_loop(&b);
   nir_block *hdr = nir_loop_first_block(loop);
   nir_def *hot = emit_high_vec4_pressure_chain(&b, ptr, gid, 20);
   nir_def *sum = nir_iadd(&b, nir_iadd(&b, d0, d1), d2);
   nir_def *res = nir_fadd(&b, hot, nir_i2f32(&b, sum));
   nir_store_global(&b, res, ptr, .align_mul = 4);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before");

   EXPECT_TRUE(agx_nir_opt_sink_fanout_into_loops(b.shader, AGX_ISA_ENCODING_AGX3B));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after");

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_metadata_require(impl, nir_metadata_live_defs);
   EXPECT_TRUE(u_sparse_bitset_test(&hdr->live_in, uv->index));

   /* Preheader must have zero f2i32 ops left; all 3 moved inside the loop. */
   unsigned pre_f2i = 0, loop_f2i = 0;
   nir_foreach_block(blk, impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_f2i32) {
            if (blk->index < hdr->index)
               pre_f2i++;
            else
               loop_f2i++;
         }
      }
   }
   EXPECT_EQ(pre_f2i, 0u);
   EXPECT_EQ(loop_f2i, 3u);

   ralloc_free(b.shader);
}

TEST(NirIntegerLICM, SinkFanoutIntoLoopsVectorSingleChannelAndMargin)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sink-fanout-into-loops-vec");
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *ptr =
      nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x10000), .align_mul = 8);
   nir_def *v_sink = nir_load_global(
      &b, 4, 32, nir_iadd(&b, ptr, nir_u2u64(&b, gid)), .align_mul = 16);
   nir_def *v_keep = nir_load_global(
      &b, 4, 32, nir_iadd_imm(&b, nir_iadd(&b, ptr, nir_u2u64(&b, gid)), 16),
      .align_mul = 16);

   /* 3 masks of v_sink.y -> saved=6, added=2 (margin=4 >= 4) -> must sink. */
   nir_def *m0 = nir_iand_imm(&b, nir_channel(&b, v_sink, 1), 0x7);
   nir_def *m1 = nir_iand_imm(&b, nir_channel(&b, v_sink, 1), 0x3);
   nir_def *m2 = nir_iand_imm(&b, nir_channel(&b, v_sink, 1), 0x6);

   /* Only 2 masks of v_keep.x -> saved=4, added=2 (margin=2 < 4) -> must stay. */
   nir_def *k0 = nir_iand_imm(&b, nir_channel(&b, v_keep, 0), 0x7);
   nir_def *k1 = nir_iand_imm(&b, nir_channel(&b, v_keep, 0), 0x3);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *hdr = nir_loop_first_block(loop);
   nir_def *hot = emit_high_vec4_pressure_chain(&b, ptr, gid, 20);
   nir_def *acc = nir_iadd(&b, nir_iadd(&b, m0, m1),
                           nir_iadd(&b, m2, nir_iadd(&b, k0, k1)));
   nir_store_global(&b, nir_fadd(&b, hot, nir_u2f32(&b, acc)), ptr, .align_mul = 4);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before");

   EXPECT_TRUE(agx_nir_opt_sink_fanout_into_loops(b.shader, AGX_ISA_ENCODING_AGX3B));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after");

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_metadata_require(impl, nir_metadata_live_defs);
   EXPECT_TRUE(u_sparse_bitset_test(&hdr->live_in, v_sink->index));
   EXPECT_FALSE(u_sparse_bitset_test(&hdr->live_in, v_keep->index));
   EXPECT_TRUE(u_sparse_bitset_test(&hdr->live_in, k0->index));
   EXPECT_TRUE(u_sparse_bitset_test(&hdr->live_in, k1->index));

   ralloc_free(b.shader);
}

TEST(NirIntegerLICM, SinkFanoutIntoLoopsSkipsSfu)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sink-fanout-into-loops-sfu");
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *ptr =
      nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x10000), .align_mul = 8);
   nir_def *x = nir_load_global(
      &b, 1, 32, nir_iadd(&b, ptr, nir_u2u64(&b, gid)), .align_mul = 4);

   /* Expensive SFU ops (including lowered AGX trig ops) must never be cloned
    * into loops. */
   nir_def *r0 = nir_frcp(&b, x);
   nir_def *r1 = nir_frsq(&b, x);
   nir_def *r2 = nir_flog2(&b, x);
   nir_def *r3 = nir_fsin_agx(&b, x);
   nir_def *r4 = nir_fsinc_agx3(&b, x);

   nir_loop *loop = nir_push_loop(&b);
   nir_def *hot = emit_high_vec4_pressure_chain(&b, ptr, gid, 20);
   nir_def *res =
      nir_fadd(&b, hot,
               nir_fadd(&b, nir_fadd(&b, nir_fadd(&b, r0, r1), r2),
                        nir_fadd(&b, r3, r4)));
   nir_store_global(&b, res, ptr, .align_mul = 4);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before");
   EXPECT_FALSE(agx_nir_opt_sink_fanout_into_loops(b.shader, AGX_ISA_ENCODING_AGX3B));
   nir_validate_shader(b.shader, "after");

   ralloc_free(b.shader);
}

TEST(NirIntegerLICM, SinkFanoutIntoLoopsUniformConstLoad)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sink-fanout-into-loops-const");
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);

   const enum gl_access_qualifier ro_acc =
      (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                                 ACCESS_CAN_SPECULATE);
   const enum gl_access_qualifier coh_acc =
      (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                                 ACCESS_CAN_SPECULATE | ACCESS_COHERENT);

   /* Uniform readonly|reorderable|speculatable load_constant_agx (zero-reg
    * preamble+imm inputs) must sink when sink_const_loads=true, not false. */
   nir_def *u_ok = nir_load_constant_agx(&b, 2, 32, base, nir_imm_int(&b, 4),
                                         .access = ro_acc, .base = 0,
                                         .format = PIPE_FORMAT_R32_UINT);
   /* Divergent or coherent load_constant_agx must stay hoisted. */
   nir_def *d_bad = nir_load_constant_agx(&b, 2, 32, base, gid,
                                          .access = ro_acc, .base = 0,
                                          .format = PIPE_FORMAT_R32_UINT);
   nir_def *c_bad = nir_load_constant_agx(&b, 2, 32, base, nir_imm_int(&b, 8),
                                          .access = coh_acc, .base = 0,
                                          .format = PIPE_FORMAT_R32_UINT);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *hdr = nir_loop_first_block(loop);
   nir_def *hot = emit_high_vec4_pressure_chain(&b, base, gid, 20);
   nir_def *sum = nir_iadd(
      &b, nir_iadd(&b, nir_channel(&b, u_ok, 0), nir_channel(&b, u_ok, 1)),
      nir_iadd(&b, nir_channel(&b, d_bad, 0), nir_channel(&b, c_bad, 0)));
   nir_store_global(&b, nir_fadd(&b, hot, nir_u2f32(&b, sum)), base,
                    .align_mul = 4);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before");

   /* Clone without running nir_divergence_analysis() beforehand to mirror
    * agx_compile_function_core()'s cand_nir = nir_shader_clone() path, where
    * cloned defs start divergent with valid_metadata == 0. */
   nir_shader *cloned = nir_shader_clone(NULL, b.shader);
   ASSERT_NE(cloned, nullptr);
   cloned->options = b.shader->options;

   bool sunk_const = false;
   EXPECT_FALSE(agx_nir_opt_sink_fanout_into_loops_ex(
      cloned, AGX_ISA_ENCODING_AGX3B, false, &sunk_const));
   EXPECT_FALSE(sunk_const);
   EXPECT_TRUE(agx_nir_opt_sink_fanout_into_loops_ex(
      cloned, AGX_ISA_ENCODING_AGX3B, true, &sunk_const));
   EXPECT_TRUE(sunk_const);
   nir_opt_dce(cloned);
   nir_validate_shader(cloned, "after");

   nir_function_impl *impl = nir_shader_get_entrypoint(cloned);
   nir_metadata_require(impl, nir_metadata_block_index);
   nir_block *cloned_hdr = NULL;
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_loop) {
         cloned_hdr = nir_loop_first_block(nir_cf_node_as_loop(node));
         break;
      }
   }
   ASSERT_NE(cloned_hdr, nullptr);

   unsigned pre_const = 0, loop_const = 0;
   nir_foreach_block(blk, impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_constant_agx) {
            if (blk->index < cloned_hdr->index)
               pre_const++;
            else
               loop_const++;
         }
      }
   }
   /* Only u_ok moved into the loop; d_bad and c_bad stayed in the preheader. */
   EXPECT_EQ(pre_const, 2u);
   EXPECT_EQ(loop_const, 1u);

   ralloc_free(cloned);
   ralloc_free(b.shader);
}
