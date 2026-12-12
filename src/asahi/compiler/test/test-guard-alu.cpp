/* SPDX-License-Identifier: MIT */

#include <gtest/gtest.h>
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_compiler.h"
#include "agx_nir.h"
}

static void
check_guard(bool true_arm, bool divergent, unsigned depth, bool shared)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "guard");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   nir_def *id = nir_load_local_invocation_index(&b);
   nir_def *flag = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *address = nir_load_preamble(&b, 1, 64, .base = 2);
   nir_def *cond = nir_ine_imm(&b, divergent ? id : flag, 0);
   nir_def *x = nir_u2f32(&b, id);
   nir_def *y = x;
   for (unsigned i = 0; i < depth; ++i)
      y = nir_ffma(&b, y, y, x);
   nir_def *rcp = nir_frcp(&b, y);
   nir_def *expensive = nir_fmul(&b, rcp, y);
   nir_def *yes = true_arm ? expensive : x;
   nir_def *no = true_arm ? x : expensive;
   nir_def *value = nir_bcsel(&b, cond, yes, no);
   nir_store_global(&b, shared ? nir_fadd(&b, value, y) : value, address,
                    .align_mul = 4);

   bool changed = agx_nir_opt_guard_alu(b.shader);
   nir_validate_shader(b.shader, "guard alu");
   EXPECT_EQ(changed, !divergent && depth >= 16 && !shared);
   if (changed) {
      nir_if *nif = nir_block_get_following_if(nir_def_block(x));
      ASSERT_NE(nif, nullptr);
      EXPECT_EQ(nif->condition.ssa, cond);
      nir_block *t = nir_if_first_then_block(nif);
      nir_block *f = nir_if_first_else_block(nif);
      EXPECT_EQ(nir_def_block(rcp), true_arm ? t : f);
      EXPECT_EQ(nir_def_block(y), true_arm ? t : f);
      nir_instr *first = nir_block_first_instr(nir_cf_node_as_block(
         nir_cf_node_next(&nif->cf_node)));
      ASSERT_EQ(first->type, nir_instr_type_phi);
      nir_phi_instr *phi = nir_instr_as_phi(first);
      EXPECT_EQ(nir_phi_get_src_from_block(phi, t)->src.ssa, yes);
      EXPECT_EQ(nir_phi_get_src_from_block(phi, f)->src.ssa, no);
   }
   ralloc_free(b.shader);
}

TEST(GuardAlu, TrueAndFalse)
{
   check_guard(true, false, 20, false);
   check_guard(false, false, 20, false);
}

TEST(GuardAlu, RejectDivergentCheapOrShared)
{
   check_guard(true, true, 20, false);
   check_guard(true, false, 4, false);
   check_guard(true, false, 20, true);
}

TEST(GuardAlu, G18GComputeGuardsExpensiveUniformSelect)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "guard_g18g");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   nir_def *id = nir_load_local_invocation_index(&b);
   nir_def *flag = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *address = nir_load_preamble(&b, 1, 64, .base = 2);
   nir_def *cond = nir_ine_imm(&b, flag, 0);
   nir_def *x = nir_u2f32(&b, id);
   nir_def *y = x;
   for (unsigned i = 0; i < 20; ++i)
      y = nir_ffma(&b, y, y, x);
   nir_def *rcp = nir_frcp(&b, y);
   nir_def *expensive = nir_fmul(&b, rcp, x);
   nir_def *value = nir_bcsel(&b, cond, expensive, x);
   nir_store_global(&b, value, address, .align_mul = 4);

   agx_preprocess_nir(b.shader);

   struct agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G18G;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.emit_agx3d = true;
   key.no_preamble = true;

   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   ASSERT_NE(part.binary, nullptr);
   EXPECT_GT(part.info.binary_size, 0u);

   /* Confirm agx_nir_opt_guard_alu() actually ran during G18G compilation by
    * checking that the NIR now contains an if-statement guarding the FP chain. */
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   bool has_if = false;
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if)
         has_if = true;
   }
   EXPECT_TRUE(has_if);

   free(part.binary);
   ralloc_free(b.shader);
}
