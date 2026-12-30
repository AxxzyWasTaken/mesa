/* SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
}

/* local_invocation_id.{y,z} are uniform within a subgroup when whole rows or
 * slices of the workgroup fill it. */
namespace {

nir_builder
compute_shader(unsigned x, unsigned y, unsigned z)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "subgroup uniform ids");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = x;
   b.shader->info.workgroup_size[1] = y;
   b.shader->info.workgroup_size[2] = z;
   b.shader->info.min_subgroup_size = 32;
   b.shader->info.max_subgroup_size = 32;
   return b;
}

struct lid_divergence {
   bool x, y, z, y16, yz, xy, cond, then_block;
};

lid_divergence
analyse(nir_builder *b, nir_divergence_options options)
{
   nir_def *lid = nir_load_local_invocation_id(b);
   nir_def *x = nir_iadd_imm(b, nir_channel(b, lid, 0), 1);
   nir_def *y = nir_iadd_imm(b, nir_channel(b, lid, 1), 1);
   nir_def *z = nir_iadd_imm(b, nir_channel(b, lid, 2), 1);
   nir_def *y16 = nir_u2u16(b, nir_channel(b, lid, 1));
   nir_def *yz = nir_channels(b, lid, 0x6);
   nir_def *xy = nir_channels(b, lid, 0x3);
   nir_def *cond = nir_ieq_imm(b, nir_channel(b, lid, 1), 0);
   nir_push_if(b, cond);
   nir_block *then_block = nir_cursor_current_block(b->cursor);
   nir_store_global(b, nir_iadd(b, x, nir_iadd(b, y, z)),
                    nir_imm_int64(b, 0x1000));
   nir_pop_if(b, NULL);

   nir_divergence_analysis_impl(b->impl, options);
   return {x->divergent, y->divergent, z->divergent, y16->divergent,
           yz->divergent, xy->divergent, cond->divergent,
           then_block->divergent};
}

void
expect_lid(nir_builder b, bool y_uniform, bool z_uniform,
           nir_divergence_options options =
              agx_nir_options.divergence_analysis_options)
{
   const lid_divergence d = analyse(&b, options);
   EXPECT_TRUE(d.x);
   EXPECT_TRUE(d.xy);
   EXPECT_EQ(d.y, !y_uniform);
   EXPECT_EQ(d.y16, !y_uniform);
   EXPECT_EQ(d.cond, !y_uniform);
   EXPECT_EQ(d.then_block, !y_uniform);
   EXPECT_EQ(d.z, !z_uniform);
   EXPECT_EQ(d.yz, !(y_uniform && z_uniform));
   ralloc_free(b.shader);
}

} // namespace

TEST(SubgroupUniformIds, WholeRowsFillTheSubgroup)
{
   expect_lid(compute_shader(32, 2, 1), true, true);
   expect_lid(compute_shader(64, 2, 1), true, true);
   expect_lid(compute_shader(32, 4, 2), true, true);
}

TEST(SubgroupUniformIds, OnlyWholeSlicesFillTheSubgroup)
{
   expect_lid(compute_shader(16, 2, 1), false, true);
   expect_lid(compute_shader(8, 8, 4), false, true);
   expect_lid(compute_shader(48, 2, 2), false, true);
}

TEST(SubgroupUniformIds, NeitherFillsTheSubgroup)
{
   expect_lid(compute_shader(4, 4, 4), false, false);
   expect_lid(compute_shader(16, 1, 4), false, false);
   expect_lid(compute_shader(33, 1, 2), false, false);
}

TEST(SubgroupUniformIds, UnknownLaneOrderIsRefused)
{
   nir_builder b = compute_shader(32, 2, 1);
   b.shader->info.derivative_group = DERIVATIVE_GROUP_QUADS;
   expect_lid(b, false, false);

   /* Linear derivative groups are the plain order. */
   b = compute_shader(32, 2, 1);
   b.shader->info.derivative_group = DERIVATIVE_GROUP_LINEAR;
   expect_lid(b, true, true);

   b = compute_shader(32, 32, 1);
   b.shader->info.cs.image_block_size_per_thread_agx = 4;
   expect_lid(b, false, false);

   /* API subgroup sizes other than the one of the hardware. */
   b = compute_shader(32, 2, 1);
   b.shader->info.max_subgroup_size = 128;
   expect_lid(b, false, false);
}

TEST(SubgroupUniformIds, PartialWorkgroupsAreRefused)
{
   nir_builder b = compute_shader(32, 2, 1);
   b.shader->info.workgroup_size_variable = true;
   expect_lid(b, false, false);

   b = compute_shader(32, 2, 1);
   b.shader->info.cs.ptr_size = 64;
   expect_lid(b, false, false);

   b = compute_shader(32, 2, 1);
   b.shader->info.internal = true;
   expect_lid(b, false, false);
}

/* The ids still tell the subgroups of a workgroup apart. */
TEST(SubgroupUniformIds, DivergentAcrossSubgroups)
{
   expect_lid(compute_shader(32, 2, 1), false, false,
              (nir_divergence_options)(
                 agx_nir_options.divergence_analysis_options |
                 nir_divergence_across_subgroups));
}

/* The per-shader options work without the static one. */
TEST(SubgroupUniformIds, ExplicitOptions)
{
   expect_lid(compute_shader(8, 8, 1), true, false,
              nir_divergence_uniform_local_invocation_id_y);
   expect_lid(compute_shader(8, 8, 1), false, true,
              nir_divergence_uniform_local_invocation_id_z);
   expect_lid(compute_shader(32, 2, 1), false, false,
              (nir_divergence_options)0);
}

/* A comparison of the linear index with a constant already leaves at most one
 * lane of the subgroup, whether or not its Y term is uniform. */
TEST(SubgroupUniformIds, SingleInvocationAtomicIsNotReduced)
{
   for (bool first_only : {true, false}) {
      SCOPED_TRACE(first_only);
      nir_builder b = compute_shader(32, 2, 1);
      b.shader->info.shared_size = 4;
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *index =
         nir_iadd(&b, nir_channel(&b, lid, 0),
                  nir_ishl_imm(&b, nir_channel(&b, lid, 1), 5));
      nir_push_if(&b, first_only ? nir_ieq_imm(&b, index, 0)
                                 : nir_ult_imm(&b, index, 40));
      nir_shared_atomic(&b, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                        .atomic_op = nir_atomic_op_iadd);
      nir_pop_if(&b, NULL);
      nir_divergence_analysis(b.shader);
      EXPECT_EQ(nir_opt_uniform_atomics(b.shader, false), !first_only);
      ralloc_free(b.shader);
   }
}
