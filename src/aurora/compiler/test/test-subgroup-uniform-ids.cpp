/* SPDX-License-Identifier: MIT */
#include <functional>
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "agx_debug.h"
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
}

/* local_invocation_id.{y,z} are uniform within a subgroup when whole rows or
 * slices of the workgroup fill it, and a shuffle by any subgroup-uniform index
 * is one read_invocation.
 */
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

unsigned
count(nir_shader *s, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         n += instr->type == nir_instr_type_intrinsic &&
              nir_instr_as_intrinsic(instr)->intrinsic == op;
      }
   }
   return n;
}

unsigned
count_alu(nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block)
         n += instr->type == nir_instr_type_alu &&
              nir_instr_as_alu(instr)->op == op;
   }
   return n;
}

nir_phi_instr *
loop_phi(nir_builder *b, nir_loop *loop, nir_def *init)
{
   nir_phi_instr *phi = nir_phi_instr_create(b->shader);
   nir_def_init(&phi->instr, &phi->def, 1, init->bit_size);
   nir_phi_instr_add_src(phi, nir_loop_predecessor_block(loop), init);
   return phi;
}

/* Close a loop: feed `next` back into `phi` and leave the loop. */
void
close_loop(nir_builder *b, nir_loop *loop, nir_phi_instr *phi, nir_def *next)
{
   nir_phi_instr_add_src(phi, nir_cursor_current_block(b->cursor), next);
   nir_instr_insert(nir_before_block(nir_loop_first_block(loop)), &phi->instr);
   nir_pop_loop(b, loop);
}

struct target {
   const char *name;
   std::function<void(nir_shader *)> lower;
};

const target targets[] = {
   {"AGX2", [](nir_shader *s) { agx_nir_lower_subgroups(s); }},
   {"G17P", [](nir_shader *s) { agx_nir_lower_subgroups_g17p(s); }},
   {"M5", [](nir_shader *s) { agx_nir_lower_subgroups_m5(s, true, true); }},
   {"G18G", [](nir_shader *s) {
       agx_nir_lower_subgroups_for_target(s, false, true, true); }},
};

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

/* while (mask) { l = ufind_msb(mask & -mask); mask &= mask - 1;
 *                sum += shuffle(val, l); } */
TEST(ShuffleUniformPhi, BallotBitWalkReadsOneLane)
{
   for (const target &t : targets) {
      SCOPED_TRACE(t.name);
      nir_builder b = compute_shader(32, 2, 1);
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *val = nir_load_shared(&b, 1, 32, nir_ishl_imm(&b, lane, 2),
                                     .align_mul = 4);
      nir_def *todo = nir_ballot(&b, 1, 32, nir_ine_imm(&b, val, 0));

      nir_loop *loop = nir_push_loop(&b);
      nir_phi_instr *mask = loop_phi(&b, loop, todo);
      nir_break_if(&b, nir_ieq_imm(&b, &mask->def, 0));
      nir_def *lowest =
         nir_iand(&b, &mask->def, nir_ineg(&b, &mask->def));
      nir_def *index = nir_ufind_msb(&b, lowest);
      nir_def *read = nir_shuffle(&b, val, index);
      nir_store_global(&b, nir_iadd(&b, read, lane),
                       nir_u2u64(&b, nir_ishl_imm(&b, read, 2)));
      nir_def *next =
         nir_iand(&b, &mask->def, nir_iadd_imm(&b, &mask->def, -1));
      close_loop(&b, loop, mask, next);
      nir_validate_shader(b.shader, "bit walk");

      t.lower(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "bit walk lowered");
      EXPECT_EQ(count(b.shader, nir_intrinsic_shuffle), 0u);
      EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 1u);
      EXPECT_EQ(count_alu(b.shader, nir_op_bcsel), 0u);

      /* The pass is run again later and must find nothing to do. */
      t.lower(b.shader);
      EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 1u);
      ralloc_free(b.shader);
   }
}

/* Indices is_subgroup_uniform() cannot see through. */
TEST(ShuffleUniformPhi, UniformSources)
{
   enum { Preamble, Ubo, LocalIdY, ReadOfRead };
   for (const target &t : targets) {
      SCOPED_TRACE(t.name);
      for (int source : {Preamble, Ubo, LocalIdY, ReadOfRead}) {
         SCOPED_TRACE(source);
         nir_builder b = compute_shader(32, 2, 1);
         nir_def *lane = nir_load_subgroup_invocation(&b);
         nir_def *val = nir_load_shared(&b, 1, 32, nir_ishl_imm(&b, lane, 2),
                                        .align_mul = 4);
         nir_def *index = NULL;
         switch (source) {
         case Ubo:
            index = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                 nir_imm_int(&b, 16), .align_mul = 4,
                                 .range = ~0u);
            break;
         case LocalIdY:
            index = nir_iadd_imm(
               &b, nir_channel(&b, nir_load_local_invocation_id(&b), 1), 3);
            break;
         default:
            index = nir_load_preamble(&b, 1, 32, .base = 4);
            break;
         }
         /* An index that is itself a uniform shuffle. */
         if (source == ReadOfRead)
            index = nir_iand_imm(&b, nir_shuffle(&b, val, index), 31);
         nir_store_global(&b, nir_shuffle(&b, val, index),
                          nir_imm_int64(&b, 0x1000));
         t.lower(b.shader);
         nir_opt_dce(b.shader);
         nir_validate_shader(b.shader, "uniform source");
         EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation),
                   source == ReadOfRead ? 2u : 1u);
         EXPECT_EQ(count_alu(b.shader, nir_op_bcsel), 0u);
         ralloc_free(b.shader);
      }
   }
}

/* Each of these indices differs between lanes that execute the shuffle. */
TEST(ShuffleUniformPhi, DivergentIndexKeepsFourReads)
{
   enum { IfPhi, LocalIdY16, Rotate, QuadVaryingRead, LoopCounter, LoopExit };
   for (const target &t : targets) {
      SCOPED_TRACE(t.name);
      for (int source :
           {IfPhi, LocalIdY16, Rotate, QuadVaryingRead, LoopCounter, LoopExit}) {
         SCOPED_TRACE(source);
         nir_builder b = source == LocalIdY16 ? compute_shader(16, 4, 1)
                                              : compute_shader(32, 2, 1);
         nir_def *lane = nir_load_subgroup_invocation(&b);
         nir_def *val = nir_load_shared(&b, 1, 32, nir_ishl_imm(&b, lane, 2),
                                        .align_mul = 4);
         nir_def *u0 = nir_load_preamble(&b, 1, 32, .base = 4);
         nir_def *u1 = nir_load_preamble(&b, 1, 32, .base = 6);
         nir_def *index = NULL;
         unsigned reads = 4;
         switch (source) {
         case IfPhi:
            /* Uniform values merged from a divergent if. */
            nir_push_if(&b, nir_ine_imm(&b, val, 0));
            {
               nir_def *a = nir_iadd_imm(&b, u0, 1);
               nir_push_else(&b, NULL);
               nir_def *c = nir_iadd_imm(&b, u1, 2);
               nir_pop_if(&b, NULL);
               index = nir_if_phi(&b, a, c);
            }
            break;
         case LocalIdY16:
            index = nir_channel(&b, nir_load_local_invocation_id(&b), 1);
            break;
         case Rotate:
            index = nir_iand_imm(&b, nir_iadd(&b, lane, u0), 31);
            break;
         case QuadVaryingRead:
            /* What the general lowering leaves behind: the analysis calls the
             * read uniform, and it is not. */
            index = nir_iand_imm(
               &b, nir_read_invocation(&b, val, nir_iand_imm(&b, val, 0x1c)),
               31);
            reads = 5;
            break;
         case LoopCounter:
         case LoopExit: {
            /* Lanes leave the loop in different iterations. The counter is
             * uniform inside it and not after it. */
            nir_def *zero = nir_imm_int(&b, 0);
            nir_loop *loop = nir_push_loop(&b);
            nir_phi_instr *i = loop_phi(&b, loop, zero);
            nir_def *exit = NULL;
            if (source == LoopExit) {
               exit = nir_ballot(&b, 1, 32, nir_imm_true(&b));
               exit = nir_ufind_msb(&b, exit);
            }
            nir_break_if(&b, nir_uge(&b, &i->def, nir_iand_imm(&b, val, 7)));
            close_loop(&b, loop, i, nir_iadd_imm(&b, &i->def, 1));
            index = exit ? exit : &i->def;
            break;
         }
         }
         nir_store_global(&b, nir_shuffle(&b, val, index),
                          nir_imm_int64(&b, 0x1000));
         nir_validate_shader(b.shader, "divergent index");
         t.lower(b.shader);
         nir_opt_dce(b.shader);
         nir_validate_shader(b.shader, "divergent index lowered");
         EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), reads);
         EXPECT_EQ(count_alu(b.shader, nir_op_bcsel), 3u);
         ralloc_free(b.shader);
      }
   }
}

/* The waterfall of a non-uniform index: inside, the elected index is uniform.
 * The value each subset leaves the loop with is not. */
TEST(ShuffleUniformPhi, WaterfallSubsets)
{
   for (const target &t : targets) {
      SCOPED_TRACE(t.name);
      nir_builder b = compute_shader(32, 2, 1);
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *val = nir_load_shared(&b, 1, 32, nir_ishl_imm(&b, lane, 2),
                                     .align_mul = 4);
      nir_def *key = nir_iand_imm(&b, val, 3);

      nir_loop *loop = nir_push_loop(&b);
      nir_def *active = nir_ballot(&b, 1, 32, nir_imm_true(&b));
      nir_def *leader = nir_ufind_msb(&b, active);
      nir_def *inside = nir_shuffle(&b, val, leader);
      nir_push_if(&b, nir_ieq(&b, key, nir_iand_imm(&b, inside, 3)));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, nir_shuffle(&b, val, leader),
                       nir_imm_int64(&b, 0x1000));
      t.lower(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "waterfall");
      EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 5u);
      ralloc_free(b.shader);
   }
}

/* A lane index in a register encodes on every chip, for both data widths, in
 * uniform and in divergent control flow. */
TEST(ShuffleUniformPhi, RegisterLaneCompilesEverywhere)
{
   glsl_type_singleton_init_or_ref();
   for (enum agx_chip chip :
        {AGX_CHIP_G13G, AGX_CHIP_G15S, AGX_CHIP_G16G,
         AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G17G, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      for (unsigned bits : {16u, 32u}) {
         for (bool divergent : {false, true}) {
            SCOPED_TRACE(bits);
            SCOPED_TRACE(divergent);
            nir_builder b = compute_shader(32, 2, 1);
            b.shader->info.shared_size = 256;
            nir_def *lane = nir_load_local_invocation_index(&b);
            nir_def *lid = nir_load_local_invocation_id(&b);
            nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
            nir_def *val = nir_load_global(
               &b, 1, 32,
               nir_iadd(&b, addr, nir_u2u64(&b, nir_ishl_imm(&b, lane, 2))));
            nir_push_if(&b, divergent
                               ? nir_ine_imm(&b, nir_iand_imm(&b, lane, 3), 0)
                               : nir_ieq_imm(&b, nir_channel(&b, lid, 1), 0));
            nir_def *todo = nir_ballot(&b, 1, 32, nir_ine_imm(&b, val, 0));
            nir_loop *loop = nir_push_loop(&b);
            nir_phi_instr *mask = loop_phi(&b, loop, todo);
            nir_break_if(&b, nir_ieq_imm(&b, &mask->def, 0));
            nir_def *index = nir_ufind_msb(
               &b, nir_iand(&b, &mask->def, nir_ineg(&b, &mask->def)));
            nir_def *read = nir_shuffle(&b, nir_u2uN(&b, val, bits), index);
            nir_store_global(
               &b, nir_u2u32(&b, read),
               nir_iadd(&b, nir_iadd_imm(&b, addr, 256),
                        nir_u2u64(&b, nir_ishl_imm(&b, lane, 2))));
            nir_def *next =
               nir_iand(&b, &mask->def, nir_iadd_imm(&b, &mask->def, -1));
            close_loop(&b, loop, mask, next);
            nir_pop_if(&b, NULL);

            const enum agx_isa_encoding enc = agx_chip_isa_encoding(chip);
            if (enc == AGX_ISA_ENCODING_AGX2)
               agx_preprocess_nir(b.shader);
            else if (enc == AGX_ISA_ENCODING_AGX3B)
               agx_preprocess_nir_native(b.shader, chip);
            else if (enc == AGX_ISA_ENCODING_AGX3C)
               agx_preprocess_nir_m5_chip(b.shader, chip);
            else
               agx_preprocess_nir_g18g(b.shader);
            EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 1u);

            struct agx_shader_key key = {};
            agx_device_key_set_target(&key.dev, chip);
            key.reserved_preamble = 16;
            key.no_preamble = true;
            struct agx_shader_part part = {};
            EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
               << agx_last_compile_refusal();
            EXPECT_NE(part.binary, nullptr);
            free(part.binary);
            ralloc_free(b.shader);
         }
      }
   }
   glsl_type_singleton_decref();
}
