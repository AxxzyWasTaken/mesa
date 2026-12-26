/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include <vector>
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_nir.h"
}

namespace {

unsigned
count_bcsels(const nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_bcsel)
               n++;
         }
      }
   }
   return n;
}

unsigned
count_phis(const nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_phi(phi, block)
            n++;
      }
   }
   return n;
}

/* Build a shader with `count` contiguous independent scalar `bcsel`s sharing
 * one 1-bit predicate, selecting between external (preamble-loaded) operands
 * defined in a dominating block and operands defined in the select block.
 */
nir_shader *
build_wide_select_shader(unsigned count, unsigned bit_size,
                         unsigned num_components, bool intra_dep)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "unflatten_wide_selects");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *pred = nir_ine_imm(&b, nir_channel(&b, gid, 0), 0);
   nir_def *guard = nir_ine_imm(&b, nir_channel(&b, gid, 1), 0);

   const unsigned load_bits = bit_size == 1 ? 32 : bit_size;
   std::vector<nir_def *> ext_vals(count);
   for (unsigned i = 0; i < count; ++i) {
      nir_def *v = nir_load_preamble(&b, num_components, load_bits,
                                     .base = static_cast<int>(i * 4));
      ext_vals[i] = bit_size == 1 ? nir_ine_imm(&b, v, 0) : v;
   }

   /* Put the bcsel run inside a child block so ext_vals come from outside. */
   nir_if *outer = nir_push_if(&b, guard);

   std::vector<nir_def *> local_vals(count);
   for (unsigned i = 0; i < count; ++i) {
      nir_def *v = nir_load_preamble(&b, num_components, load_bits,
                                     .base = static_cast<int>((count + i) * 4));
      local_vals[i] = bit_size == 1 ? nir_ine_imm(&b, v, 0) : v;
   }

   std::vector<nir_def *> sels(count);
   for (unsigned i = 0; i < count; ++i) {
      nir_def *t_src = (intra_dep && i == count / 2) ? sels[i - 1] : local_vals[i];
      sels[i] = nir_bcsel(&b, pred, t_src, ext_vals[i]);
   }

   nir_def *acc = sels[0];
   for (unsigned i = 1; i < count; ++i)
      acc = nir_ixor(&b, acc, sels[i]);

   if (bit_size == 1)
      acc = nir_b2i32(&b, acc);

   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 256);
   nir_store_global(&b, acc, out_addr);

   nir_pop_if(&b, outer);
   nir_validate_shader(b.shader, "initial wide select shader");
   return b.shader;
}

TEST(UnflattenWideSelects, UnflattensContiguousRunOfSixteen)
{
   nir_shader *s = build_wide_select_shader(16, 32, 1, false);
   ASSERT_EQ(count_bcsels(s), 16u);

   bool progress = agx_nir_unflatten_wide_selects(s);
   nir_validate_shader(s, "after unflatten 16");

   EXPECT_TRUE(progress);
   EXPECT_EQ(count_bcsels(s), 0u);
   EXPECT_EQ(count_phis(s), 16u);

   /* Verify the new inner if has empty then/else blocks and 16 merge phis. */
   unsigned inner_ifs = 0;
   nir_foreach_function_impl(impl, s) {
      foreach_list_typed(nir_cf_node, node, node, &impl->body) {
         if (node->type != nir_cf_node_if)
            continue;
         nir_if *outer = nir_cf_node_as_if(node);
         foreach_list_typed(nir_cf_node, child, node, &outer->then_list) {
            if (child->type == nir_cf_node_if) {
               nir_if *inner = nir_cf_node_as_if(child);
               EXPECT_TRUE(exec_list_is_empty(
                  &nir_if_first_then_block(inner)->instr_list));
               EXPECT_TRUE(exec_list_is_empty(
                  &nir_if_first_else_block(inner)->instr_list));
               inner_ifs++;
            }
         }
      }
   }
   EXPECT_EQ(inner_ifs, 1u);

   ralloc_free(s);
}

TEST(UnflattenWideSelects, SkipsRunsBelowThreshold)
{
   nir_shader *s = build_wide_select_shader(15, 32, 1, false);
   ASSERT_EQ(count_bcsels(s), 15u);

   bool progress = agx_nir_unflatten_wide_selects(s);
   nir_validate_shader(s, "after short run");

   EXPECT_FALSE(progress);
   EXPECT_EQ(count_bcsels(s), 15u);
   EXPECT_EQ(count_phis(s), 0u);

   ralloc_free(s);
}

TEST(UnflattenWideSelects, SplitsRunOnIntraRunDependency)
{
   /* Sixteen selects split into two 8-element runs by an intra-run read. */
   nir_shader *s = build_wide_select_shader(16, 32, 1, true);
   ASSERT_EQ(count_bcsels(s), 16u);

   bool progress = agx_nir_unflatten_wide_selects(s);
   nir_validate_shader(s, "after intra-run dep");

   EXPECT_FALSE(progress);
   EXPECT_EQ(count_bcsels(s), 16u);
   EXPECT_EQ(count_phis(s), 0u);

   ralloc_free(s);
}

TEST(UnflattenWideSelects, SkipsSingleBitAndVectorSelects)
{
   nir_shader *s_bool = build_wide_select_shader(16, 1, 1, false);
   EXPECT_FALSE(agx_nir_unflatten_wide_selects(s_bool));
   nir_validate_shader(s_bool, "after 1-bit run");
   EXPECT_EQ(count_bcsels(s_bool), 16u);
   ralloc_free(s_bool);

   nir_shader *s_vec2 = build_wide_select_shader(16, 32, 2, false);
   EXPECT_FALSE(agx_nir_unflatten_wide_selects(s_vec2));
   nir_validate_shader(s_vec2, "after vec2 run");
   EXPECT_EQ(count_bcsels(s_vec2), 16u);
   ralloc_free(s_vec2);
}

} // namespace
