/* Copyright 2026 Jonathan Goyvaerts
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

enum target_kind {
   QUAD_PERM_B1,   /* DPP quad_perm [1,0,3,2]: (l & ~3) | ubfe(0xb1, 2(l & 3), 2) */
   XOR_2,          /* l ^ 2 */
   QUAD_LANE_3,    /* (l & ~3) | 3 */
   IDENTITY,       /* l */
   XOR_4,          /* l ^ 4: not a quad operation, a native shuffle_xor */
   UNIFORM,        /* ufind_msb(ballot(true)) */
   LOADED,         /* an index read from memory */
   BROADCAST_LANE, /* read_invocation(loaded, l): a per-lane broadcast index */
   FIRST_OR_OWN,   /* ballot != 0 ? ufind_msb(ballot) : l (waterfall read) */
   LOADED_OR_OWN,  /* loaded != 0 ? loaded : l: one arm needs the quad reads */
};

/* store(shuffle(data, target)) */
nir_shader *
shuffle_shader(target_kind kind)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "shuffle");
   nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
   nir_def *data = nir_load_global(&b, 1, 32, addr);
   nir_def *l = nir_load_subgroup_invocation(&b);
   nir_def *t;
   switch (kind) {
   case QUAD_PERM_B1:
      t = nir_ior(&b, nir_iand_imm(&b, l, ~3u),
                  nir_ubitfield_extract(&b, nir_imm_int(&b, 0xb1),
                                        nir_imul_imm(&b, nir_iand_imm(&b, l, 3), 2),
                                        nir_imm_int(&b, 2)));
      break;
   case XOR_2: t = nir_ixor(&b, l, nir_imm_int(&b, 2)); break;
   case QUAD_LANE_3: t = nir_ior_imm(&b, nir_iand_imm(&b, l, ~3u), 3); break;
   case IDENTITY: t = l; break;
   case XOR_4: t = nir_ixor(&b, l, nir_imm_int(&b, 4)); break;
   case UNIFORM: t = nir_ufind_msb(&b, nir_ballot(&b, 1, 32, nir_imm_true(&b))); break;
   case BROADCAST_LANE:
      t = nir_read_invocation(&b, nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4)), l);
      break;
   case FIRST_OR_OWN: {
      nir_def *ballot = nir_ballot(&b, 1, 32, nir_ieq_imm(&b, data, 7));
      t = nir_bcsel(&b, nir_ine_imm(&b, ballot, 0), nir_ufind_msb(&b, ballot), l);
      break;
   }
   case LOADED_OR_OWN: {
      nir_def *x = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4));
      t = nir_bcsel(&b, nir_ine_imm(&b, x, 0), x, l);
      break;
   }
   default: t = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4)); break;
   }
   nir_store_global(&b, nir_shuffle(&b, data, t), addr);
   return b.shader;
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

nir_shader *
lowered(target_kind kind)
{
   nir_shader *s = shuffle_shader(kind);
   agx_nir_lower_subgroups_g17p(s);
   nir_opt_dce(s);
   nir_validate_shader(s, "after subgroup lowering");
   EXPECT_EQ(count(s, nir_intrinsic_shuffle), 0u);
   return s;
}

} // namespace

TEST(LaneFunctionShuffle, QuadPermutationsBecomeQuadOperations)
{
   nir_shader *s = lowered(QUAD_PERM_B1);
   EXPECT_EQ(count(s, nir_intrinsic_quad_swap_horizontal), 1u);
   EXPECT_EQ(count(s, nir_intrinsic_read_invocation), 0u);
   ralloc_free(s);

   s = lowered(QUAD_LANE_3);
   EXPECT_EQ(count(s, nir_intrinsic_quad_broadcast), 1u);
   EXPECT_EQ(count(s, nir_intrinsic_read_invocation), 0u);
   ralloc_free(s);

   s = lowered(IDENTITY);
   EXPECT_EQ(count(s, nir_intrinsic_read_invocation), 0u);
   ralloc_free(s);
}

/* G17P compute has a native shuffle_xor, which takes every constant XOR
 * before the quad lowering does. */
TEST(LaneFunctionShuffle, XorBecomesNativeShuffleXor)
{
   for (target_kind kind : {XOR_2, XOR_4}) {
      nir_shader *s = lowered(kind);
      EXPECT_EQ(count(s, nir_intrinsic_shuffle_xor), 1u);
      EXPECT_EQ(count(s, nir_intrinsic_read_invocation), 0u);
      ralloc_free(s);
   }
}

TEST(LaneFunctionShuffle, UniformIndexReadsOneInvocation)
{
   nir_shader *s = lowered(UNIFORM);
   EXPECT_EQ(count(s, nir_intrinsic_read_invocation), 1u);
   ralloc_free(s);
}

/* A select between indices that each take one operation selects between
 * the two shuffles: the own-lane arm is the data itself. */
TEST(LaneFunctionShuffle, SelectedIndexSelectsTheShuffles)
{
   nir_shader *s = lowered(FIRST_OR_OWN);
   EXPECT_EQ(count(s, nir_intrinsic_read_invocation), 1u);
   EXPECT_EQ(count(s, nir_intrinsic_quad_broadcast), 0u);
   ralloc_free(s);
}

TEST(LaneFunctionShuffle, OtherIndicesKeepThePerQuadReads)
{
   for (target_kind kind : {LOADED, BROADCAST_LANE, LOADED_OR_OWN}) {
      nir_shader *s = lowered(kind);
      EXPECT_EQ(count(s, nir_intrinsic_read_invocation),
                kind == BROADCAST_LANE ? 5u : 4u);
      EXPECT_EQ(count(s, nir_intrinsic_quad_swap_horizontal) +
                   count(s, nir_intrinsic_quad_broadcast),
                0u);
      ralloc_free(s);
   }
}

namespace {

enum sg_target {
   SG_AGX2,
   SG_G17P,
   SG_M5,
   SG_G18G,
};

static void
lower_for_sg_target(nir_shader *s, enum sg_target t)
{
   switch (t) {
   case SG_AGX2:
      agx_nir_lower_subgroups(s);
      break;
   case SG_G17P:
      agx_nir_lower_subgroups_g17p(s);
      break;
   case SG_M5:
      agx_nir_lower_subgroups_for_target(s, false, true, false);
      break;
   case SG_G18G:
      agx_nir_lower_subgroups_for_target(s, false, false, true);
      break;
   }
   nir_opt_dce(s);
   nir_validate_shader(s, "after subgroup lowering");
}

static unsigned
count_ifs_in_list(struct exec_list *list)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         n += 1 + count_ifs_in_list(&nif->then_list) +
              count_ifs_in_list(&nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         n += count_ifs_in_list(&nir_cf_node_as_loop(node)->body);
      }
   }
   return n;
}

static unsigned
count_reduce_cluster(nir_shader *s, unsigned cluster)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_reduce &&
             nir_intrinsic_cluster_size(intr) == cluster)
            n++;
      }
   }
   return n;
}

static void
compile_across_all_isas(nir_shader *(*build)(void))
{
   for (enum agx_chip chip :
        {AGX_CHIP_G13G, AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      nir_shader *s = build();
      const enum agx_isa_encoding isa = agx_chip_isa_encoding(chip);
      if (isa == AGX_ISA_ENCODING_AGX2)
         agx_preprocess_nir(s);
      else if (isa == AGX_ISA_ENCODING_AGX3B)
         agx_preprocess_nir_native(s, chip);
      else if (isa == AGX_ISA_ENCODING_AGX3C)
         agx_preprocess_nir_m5_chip(s, chip);
      else
         agx_preprocess_nir_g18g(s);

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.reserved_preamble = 16;
      key.no_preamble = true;
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(s, &key, &part));
      ASSERT_NE(part.binary, nullptr);
      EXPECT_GT(part.info.main_size, 0u);
      free(part.binary);
      ralloc_free(s);
   }
}

} // namespace

TEST(LaneFunctionShuffle, ClusteredReduce2_8_16AcrossAllTargets)
{
   for (enum sg_target t : {SG_AGX2, SG_G17P, SG_M5, SG_G18G}) {
      SCOPED_TRACE(t);

      /* cluster_size == 2: branchless quad_swap_horizontal, zero read_invocation. */
      for (unsigned bits : {16u, 32u}) {
         for (nir_op op : {nir_op_iadd, nir_op_fadd, nir_op_fmin, nir_op_imul}) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "cluster2");
            nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
            nir_def *x = nir_load_global(&b, 1, bits, addr);
            nir_def *r =
               nir_reduce(&b, x, .reduction_op = op, .cluster_size = 2);
            nir_store_global(&b, r, addr);

            lower_for_sg_target(b.shader, t);
            EXPECT_EQ(count(b.shader, nir_intrinsic_reduce), 0u);
            EXPECT_EQ(count(b.shader, nir_intrinsic_quad_swap_horizontal), 1u);
            EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 0u);
            EXPECT_EQ(count_ifs_in_list(&nir_shader_get_entrypoint(b.shader)->body),
                      0u);
            ralloc_free(b.shader);
         }
      }

      /* cluster_size == 8 and 16: 1 native quad_reduce + 1 or 2 read_invocations,
       * zero branches, across both 16-bit and 32-bit. */
      for (unsigned cluster : {8u, 16u}) {
         for (unsigned bits : {16u, 32u}) {
            for (nir_op op : {nir_op_iadd, nir_op_fadd, nir_op_imax}) {
               nir_builder b = nir_builder_init_simple_shader(
                  MESA_SHADER_COMPUTE, &agx_nir_options, "cluster8_16");
               nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
               nir_def *x = nir_load_global(&b, 1, bits, addr);
               nir_def *r =
                  nir_reduce(&b, x, .reduction_op = op, .cluster_size = cluster);
               nir_store_global(&b, r, addr);

               lower_for_sg_target(b.shader, t);
               EXPECT_EQ(count_reduce_cluster(b.shader, 4), 1u);
               EXPECT_EQ(count_reduce_cluster(b.shader, cluster), 0u);
               EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation),
                         cluster == 8u ? 1u : 2u);
               EXPECT_EQ(count_ifs_in_list(
                            &nir_shader_get_entrypoint(b.shader)->body),
                         0u);
               ralloc_free(b.shader);
            }
         }
      }

      /* cluster_size == 8 float min/max respects target capability and
       * DenormPreserve(32) constraints. */
      for (bool preserve32 : {false, true}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "cluster8_fmin");
         if (preserve32)
            b.shader->info.float_controls_execution_mode =
               FLOAT_CONTROLS_DENORM_PRESERVE_FP32;
         nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
         nir_def *x = nir_load_global(&b, 1, 32, addr);
         nir_def *r =
            nir_reduce(&b, x, .reduction_op = nir_op_fmin, .cluster_size = 8);
         nir_store_global(&b, r, addr);

         lower_for_sg_target(b.shader, t);
         const bool expect_native_qred = (t != SG_AGX2) && !preserve32;
         EXPECT_EQ(count_reduce_cluster(b.shader, 4),
                   expect_native_qred ? 1u : 0u);
         EXPECT_EQ(count_reduce_cluster(b.shader, 8), 0u);
         ralloc_free(b.shader);
      }

      /* cluster_size == 8 FP32 fadd lowers away native quad_reduce under
       * DenormPreserve(32) on pre-G18G, keeps it on G18G. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "cluster8_fadd_preserve");
         b.shader->info.float_controls_execution_mode =
            FLOAT_CONTROLS_DENORM_PRESERVE_FP32;
         nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
         nir_def *x = nir_load_global(&b, 1, 32, addr);
         nir_def *r =
            nir_reduce(&b, x, .reduction_op = nir_op_fadd, .cluster_size = 8);
         nir_store_global(&b, r, addr);

         lower_for_sg_target(b.shader, t);
         EXPECT_EQ(count_reduce_cluster(b.shader, 4),
                   t == SG_G18G ? 1u : 0u);
         ralloc_free(b.shader);
      }
   }

   /* End-to-end compile of cluster 2, 8, and 16 reductions across all 4 ISAs. */
   compile_across_all_isas([]() {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "e2e_clustered_reduce");
      b.shader->info.workgroup_size[0] = 32;
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_load_global(&b, 1, 32, addr);
      nir_def *r2 =
         nir_reduce(&b, x, .reduction_op = nir_op_iadd, .cluster_size = 2);
      nir_def *r8 =
         nir_reduce(&b, r2, .reduction_op = nir_op_iadd, .cluster_size = 8);
      nir_def *r16 =
         nir_reduce(&b, r8, .reduction_op = nir_op_fadd, .cluster_size = 16);
      nir_store_global(&b, r16, addr);
      return b.shader;
   });
}

TEST(LaneFunctionShuffle, ConstantRotateUsesNativeQuadAndShuffleOps)
{
   for (enum sg_target t : {SG_AGX2, SG_G17P, SG_M5, SG_G18G}) {
      SCOPED_TRACE(t);
      const bool has_shuf = (t != SG_AGX2);

      for (unsigned bits : {16u, 32u}) {
         /* cluster 2, delta 1 -> quad_swap_horizontal, zero read_invocation. */
         {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "rot_c2");
            nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
            nir_def *x = nir_load_global(&b, 1, bits, addr);
            nir_store_global(
               &b, nir_rotate(&b, x, nir_imm_int(&b, 1), .cluster_size = 2),
               addr);
            lower_for_sg_target(b.shader, t);
            EXPECT_EQ(count(b.shader, nir_intrinsic_rotate), 0u);
            EXPECT_EQ(count(b.shader, nir_intrinsic_quad_swap_horizontal), 1u);
            EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 0u);
            ralloc_free(b.shader);
         }

         /* cluster 4, delta 2 -> quad_swap_vertical; delta 1/3 -> 2 quad swaps. */
         for (unsigned d : {1u, 2u, 3u}) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "rot_c4");
            nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
            nir_def *x = nir_load_global(&b, 1, bits, addr);
            nir_store_global(
               &b, nir_rotate(&b, x, nir_imm_int(&b, d), .cluster_size = 4),
               addr);
            lower_for_sg_target(b.shader, t);
            EXPECT_EQ(count(b.shader, nir_intrinsic_rotate), 0u);
            EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 0u);
            if (d == 2u) {
               EXPECT_EQ(count(b.shader, nir_intrinsic_quad_swap_vertical), 1u);
            } else {
               EXPECT_EQ(count(b.shader, nir_intrinsic_quad_swap_horizontal) +
                            count(b.shader, nir_intrinsic_quad_swap_diagonal),
                         2u);
            }
            ralloc_free(b.shader);
         }

         if (has_shuf) {
            /* Half-cluster rotate (delta == cluster/2) -> 1 shuffle_xor. */
            for (unsigned c : {8u, 16u, 32u}) {
               nir_builder b = nir_builder_init_simple_shader(
                  MESA_SHADER_COMPUTE, &agx_nir_options, "rot_half");
               nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
               nir_def *x = nir_load_global(&b, 1, bits, addr);
               nir_store_global(
                  &b, nir_rotate(&b, x, nir_imm_int(&b, c / 2), .cluster_size = c),
                  addr);
               lower_for_sg_target(b.shader, t);
               EXPECT_EQ(count(b.shader, nir_intrinsic_shuffle_xor), 1u);
               EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 0u);
               ralloc_free(b.shader);
            }

            /* General constant rotate (delta = 3) -> shuffle_down + shuffle_up. */
            for (unsigned c : {8u, 16u, 32u}) {
               nir_builder b = nir_builder_init_simple_shader(
                  MESA_SHADER_COMPUTE, &agx_nir_options, "rot_gen");
               nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
               nir_def *x = nir_load_global(&b, 1, bits, addr);
               nir_store_global(
                  &b, nir_rotate(&b, x, nir_imm_int(&b, 3), .cluster_size = c),
                  addr);
               lower_for_sg_target(b.shader, t);
               EXPECT_EQ(count(b.shader, nir_intrinsic_shuffle_down), 1u);
               EXPECT_EQ(count(b.shader, nir_intrinsic_shuffle_up), 1u);
               EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 0u);
               ralloc_free(b.shader);
            }
         }
      }
   }

   /* End-to-end compile of constant rotates across all 4 ISAs. */
   compile_across_all_isas([]() {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "e2e_const_rotate");
      b.shader->info.workgroup_size[0] = 32;
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_load_global(&b, 1, 32, addr);
      nir_def *r1 = nir_rotate(&b, x, nir_imm_int(&b, 1), .cluster_size = 4);
      nir_def *r2 = nir_rotate(&b, r1, nir_imm_int(&b, 3), .cluster_size = 16);
      nir_def *r3 = nir_rotate(&b, r2, nir_imm_int(&b, 16), .cluster_size = 32);
      nir_store_global(&b, r3, addr);
      return b.shader;
   });
}

TEST(LaneFunctionShuffle, ExtendedLaneFunctions16And32Bit)
{
   for (unsigned bits : {16u, 32u}) {
      SCOPED_TRACE(bits);

      /* Constant lane: t = 7 -> 1 immediate read_invocation. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "const_lane");
         nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
         nir_def *x = nir_load_global(&b, 1, bits, addr);
         nir_store_global(&b, nir_shuffle(&b, x, nir_imm_int(&b, 7)), addr);
         lower_for_sg_target(b.shader, SG_G17P);
         EXPECT_EQ(count(b.shader, nir_intrinsic_shuffle), 0u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 1u);
         ralloc_free(b.shader);
      }

      /* (l + 16) & 31 is cross-quad XOR 16 -> 1 shuffle_xor. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "add16_xor");
         nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
         nir_def *x = nir_load_global(&b, 1, bits, addr);
         nir_def *l = nir_load_subgroup_invocation(&b);
         nir_def *t = nir_iand_imm(&b, nir_iadd_imm(&b, l, 16), 31);
         nir_store_global(&b, nir_shuffle(&b, x, t), addr);
         lower_for_sg_target(b.shader, SG_M5);
         EXPECT_EQ(count(b.shader, nir_intrinsic_shuffle_xor), 1u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 0u);
         ralloc_free(b.shader);
      }

      /* Periodic 2-XOR within-quad permutation [1,2,3,0] -> 2 quad swaps, 0 read_inv. */
      for (enum sg_target tgt : {SG_AGX2, SG_G17P, SG_M5, SG_G18G}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "quad_rot1");
         nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
         nir_def *x = nir_load_global(&b, 1, bits, addr);
         nir_def *l = nir_load_subgroup_invocation(&b);
         nir_def *t = nir_ior(&b, nir_iand_imm(&b, l, ~3u),
                              nir_iand_imm(&b, nir_iadd_imm(&b, l, 1), 3));
         nir_store_global(&b, nir_shuffle(&b, x, t), addr);
         lower_for_sg_target(b.shader, tgt);
         EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 0u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_quad_swap_horizontal) +
                      count(b.shader, nir_intrinsic_quad_swap_diagonal),
                   2u);
         ralloc_free(b.shader);
      }

      /* Wrapped shift (l + 3) & 31 -> shuffle_down + shuffle_up, 0 read_inv. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "wrap_shift3");
         nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
         nir_def *x = nir_load_global(&b, 1, bits, addr);
         nir_def *l = nir_load_subgroup_invocation(&b);
         nir_def *t = nir_iand_imm(&b, nir_iadd_imm(&b, l, 3), 31);
         nir_store_global(&b, nir_shuffle(&b, x, t), addr);
         lower_for_sg_target(b.shader, SG_G18G);
         EXPECT_EQ(count(b.shader, nir_intrinsic_shuffle_down), 1u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_shuffle_up), 1u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 0u);
         ralloc_free(b.shader);
      }

      /* Quad-uniform lane function ((l & ~3) ^ 4) | 1 -> 1 read_invocation (not 4). */
      for (enum sg_target tgt : {SG_AGX2, SG_G17P, SG_M5, SG_G18G}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "quad_uniform_fn");
         nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
         nir_def *x = nir_load_global(&b, 1, bits, addr);
         nir_def *l = nir_load_subgroup_invocation(&b);
         nir_def *t = nir_ior_imm(&b, nir_ixor(&b, nir_iand_imm(&b, l, ~3u), nir_imm_int(&b, 4)), 1);
         nir_store_global(&b, nir_shuffle(&b, x, t), addr);
         lower_for_sg_target(b.shader, tgt);
         EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 1u);
         ralloc_free(b.shader);
      }
   }
}
