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
   LOADED_UNIFORM, /* an index every lane reads from one address */
   LOADED,         /* an index each lane reads from its own address */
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
   nir_def *lane_addr =
      nir_iadd(&b, addr, nir_u2u64(&b, nir_imul_imm(&b, l, 4)));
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
      nir_def *x = nir_load_global(&b, 1, 32, lane_addr);
      t = nir_bcsel(&b, nir_ine_imm(&b, x, 0), x, l);
      break;
   }
   case LOADED_UNIFORM:
      t = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4));
      break;
   default: t = nir_load_global(&b, 1, 32, lane_addr); break;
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
   for (target_kind kind : {UNIFORM, LOADED_UNIFORM}) {
      nir_shader *s = lowered(kind);
      EXPECT_EQ(count(s, nir_intrinsic_read_invocation), 1u);
      ralloc_free(s);
   }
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

TEST(LaneFunctionShuffle, ClusteredReduce2AndQuadFloatMinMaxAcrossAllTargets)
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

      /* cluster_size == 4 float min/max respects target capability and
       * DenormPreserve(32) constraints (native qRedfmin/qRedfmax on G17P/M5/G18G). */
      for (bool preserve32 : {false, true}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "cluster4_fmin");
         if (preserve32)
            b.shader->info.float_controls_execution_mode =
               FLOAT_CONTROLS_DENORM_PRESERVE_FP32;
         nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
         nir_def *x = nir_load_global(&b, 1, 32, addr);
         nir_def *r =
            nir_reduce(&b, x, .reduction_op = nir_op_fmin, .cluster_size = 4);
         nir_store_global(&b, r, addr);

         lower_for_sg_target(b.shader, t);
         const bool expect_native_qred = (t != SG_AGX2) && !preserve32;
         EXPECT_EQ(count_reduce_cluster(b.shader, 4),
                   expect_native_qred ? 1u : 0u);
         ralloc_free(b.shader);
      }

      /* cluster_size == 8/16 must remain divergent across clusters under
       * nir_divergence_analysis (never emit a bare non-subgroup-uniform
       * nir_read_invocation that falsely marks cluster values uniform). */
      for (unsigned cluster : {8u, 16u}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "cluster8_16_safe");
         nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
         nir_def *l = nir_load_subgroup_invocation(&b);
         nir_def *x = nir_iadd(&b, nir_load_global(&b, 1, 32, addr), l);
         nir_def *r =
            nir_reduce(&b, x, .reduction_op = nir_op_iadd, .cluster_size = cluster);
         nir_intrinsic_instr *store = nir_store_global(&b, r, addr);

         lower_for_sg_target(b.shader, t);
         EXPECT_EQ(count_reduce_cluster(b.shader, cluster), 0u);
         nir_divergence_analysis(b.shader);
         EXPECT_TRUE(nir_src_is_divergent(&store->src[0]));
         ralloc_free(b.shader);
      }
   }

   /* End-to-end compile of cluster 2, 4 (fmin), 8, and 16 reductions across all 4 ISAs. */
   compile_across_all_isas([]() {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "e2e_clustered_reduce");
      b.shader->info.workgroup_size[0] = 32;
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_load_global(&b, 1, 32, addr);
      nir_def *r2 =
         nir_reduce(&b, x, .reduction_op = nir_op_iadd, .cluster_size = 2);
      nir_def *r4 =
         nir_reduce(&b, r2, .reduction_op = nir_op_fmin, .cluster_size = 4);
      nir_def *r8 =
         nir_reduce(&b, r4, .reduction_op = nir_op_iadd, .cluster_size = 8);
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

      /* Non-subgroup-uniform quad-uniform lane functions (such as the BVH
       * direct-refit pattern `l & ~7u` or `((l & ~3) ^ 4) | 1`) must NOT be
       * collapsed to a single bare nir_read_invocation, whose result NIR
       * divergence analysis unconditionally marks subgroup-uniform. */
      for (enum sg_target tgt : {SG_AGX2, SG_G17P, SG_M5, SG_G18G}) {
         for (bool is_group8 : {true, false}) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "quad_uniform_non_sg_uniform");
            nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
            nir_def *l = nir_load_subgroup_invocation(&b);
            nir_def *l_sized = bits == 16 ? nir_u2u16(&b, l) : l;
            nir_def *x = nir_iadd(&b, nir_load_global(&b, 1, bits, addr), l_sized);
            nir_def *t =
               is_group8
                  ? nir_iand_imm(&b, l, ~7u)
                  : nir_ior_imm(
                       &b, nir_ixor(&b, nir_iand_imm(&b, l, ~3u), nir_imm_int(&b, 4)),
                       1);
            nir_intrinsic_instr *store =
               nir_store_global(&b, nir_shuffle(&b, x, t), addr);
            lower_for_sg_target(b.shader, tgt);
            EXPECT_EQ(count(b.shader, nir_intrinsic_shuffle), 0u);
            EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 4u);
            nir_divergence_analysis(b.shader);
            EXPECT_TRUE(nir_src_is_divergent(&store->src[0]));
            ralloc_free(b.shader);
         }
      }
   }
}

TEST(LaneFunctionShuffle, PackedSubwordVectorRotateAndRelativeShuffles)
{
   for (enum sg_target t : {SG_AGX2, SG_G17P, SG_M5, SG_G18G}) {
      SCOPED_TRACE(t);
      const bool has_shuf = (t != SG_AGX2);

      /* f16vec4 rotate(cluster=4, delta=1) packs to 2 words -> 4 quad swaps,
       * zero read_invocation on every target (including AGX2). */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "f16v4_rot_c4");
         nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
         nir_def *x = nir_load_global(&b, 4, 16, addr);
         nir_store_global(
            &b, nir_rotate(&b, x, nir_imm_int(&b, 1), .cluster_size = 4),
            addr);
         lower_for_sg_target(b.shader, t);
         EXPECT_EQ(count(b.shader, nir_intrinsic_rotate), 0u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_quad_swap_horizontal) +
                      count(b.shader, nir_intrinsic_quad_swap_diagonal),
                   4u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 0u);
         ralloc_free(b.shader);
      }

      /* f16vec4 quad_swap_horizontal and read_invocation scalarize and pair
       * back into 2x 32-bit transfers on every target. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "f16v4_quad_and_read");
         nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
         nir_def *x = nir_load_global(&b, 4, 16, addr);
         nir_def *lane = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 16));
         nir_def *q = nir_quad_swap_horizontal(&b, x);
         nir_def *r = nir_read_invocation(&b, q, lane);
         nir_store_global(&b, r, addr);
         lower_for_sg_target(b.shader, t);
         EXPECT_EQ(count(b.shader, nir_intrinsic_quad_swap_horizontal), 2u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 2u);
         ralloc_free(b.shader);
      }

      /* Zero-delta relative shuffles fold to identity on every target. */
      for (nir_intrinsic_op op :
           {nir_intrinsic_shuffle_xor, nir_intrinsic_shuffle_up,
            nir_intrinsic_shuffle_down}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "shuf_delta0");
         nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
         nir_def *x = nir_load_global(&b, 4, 16, addr);
         nir_def *z = nir_imm_int(&b, 0);
         nir_def *r = op == nir_intrinsic_shuffle_xor  ? nir_shuffle_xor(&b, x, z)
                    : op == nir_intrinsic_shuffle_up   ? nir_shuffle_up(&b, x, z)
                                                       : nir_shuffle_down(&b, x, z);
         nir_store_global(&b, r, addr);
         lower_for_sg_target(b.shader, t);
         EXPECT_EQ(count(b.shader, op), 0u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_shuffle), 0u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 0u);
         ralloc_free(b.shader);
      }

      if (!has_shuf)
         continue;

      /* f16vec4 rotate(cluster=32, delta=3) -> 2 shuffle_down + 2 shuffle_up. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "f16v4_rot_c32_d3");
         nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
         nir_def *x = nir_load_global(&b, 4, 16, addr);
         nir_store_global(
            &b, nir_rotate(&b, x, nir_imm_int(&b, 3), .cluster_size = 32),
            addr);
         lower_for_sg_target(b.shader, t);
         EXPECT_EQ(count(b.shader, nir_intrinsic_rotate), 0u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_shuffle_down), 2u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_shuffle_up), 2u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 0u);
         ralloc_free(b.shader);
      }

      /* f16vec3 rotate(cluster=32, delta=16) pads to 2 words -> 2 shuffle_xor. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "f16v3_rot_c32_d16");
         nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
         nir_def *x = nir_load_global(&b, 3, 16, addr);
         nir_store_global(
            &b, nir_rotate(&b, x, nir_imm_int(&b, 16), .cluster_size = 32),
            addr);
         lower_for_sg_target(b.shader, t);
         EXPECT_EQ(count(b.shader, nir_intrinsic_rotate), 0u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_shuffle_xor), 2u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 0u);
         ralloc_free(b.shader);
      }

      /* u8vec4 rotate(cluster=32, delta=16) packs into 1 word -> 1 shuffle_xor. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "u8v4_rot_c32_d16");
         nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
         nir_def *x = nir_load_global(&b, 4, 8, addr);
         nir_store_global(
            &b, nir_rotate(&b, x, nir_imm_int(&b, 16), .cluster_size = 32),
            addr);
         lower_for_sg_target(b.shader, t);
         EXPECT_EQ(count(b.shader, nir_intrinsic_rotate), 0u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_shuffle_xor), 1u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 0u);
         ralloc_free(b.shader);
      }

      /* f16vec4 and vec4 shuffle_{xor,up,down} keep native relative shuffles. */
      for (nir_intrinsic_op op :
           {nir_intrinsic_shuffle_xor, nir_intrinsic_shuffle_up,
            nir_intrinsic_shuffle_down}) {
         for (unsigned bits : {16u, 32u}) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "vec4_rel_shuf");
            nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
            nir_def *x = nir_load_global(&b, 4, bits, addr);
            nir_def *d = nir_imm_int(&b, op == nir_intrinsic_shuffle_xor ? 4 : 1);
            nir_def *r =
               op == nir_intrinsic_shuffle_xor  ? nir_shuffle_xor(&b, x, d)
             : op == nir_intrinsic_shuffle_up   ? nir_shuffle_up(&b, x, d)
                                                : nir_shuffle_down(&b, x, d);
            nir_store_global(&b, r, addr);
            lower_for_sg_target(b.shader, t);
            EXPECT_EQ(count(b.shader, op), bits == 16 ? 2u : 4u);
            EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 0u);
            ralloc_free(b.shader);
         }
      }

      /* Lone scalar 16-bit shuffle_up/down widens to 32-bit native op instead
       * of expanding to 4x read_invocation. */
      for (nir_intrinsic_op op :
           {nir_intrinsic_shuffle_up, nir_intrinsic_shuffle_down}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "scalar16_rel_shuf");
         nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
         nir_def *x = nir_load_global(&b, 1, 16, addr);
         nir_def *d = nir_imm_int(&b, 2);
         nir_def *r = op == nir_intrinsic_shuffle_up ? nir_shuffle_up(&b, x, d)
                                                   : nir_shuffle_down(&b, x, d);
         nir_store_global(&b, r, addr);
         lower_for_sg_target(b.shader, t);
         EXPECT_EQ(count(b.shader, op), 1u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 0u);
         ralloc_free(b.shader);
      }
   }

   compile_across_all_isas([]() {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "e2e_packed_subword_sg");
      b.shader->info.workgroup_size[0] = 32;
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_load_global(&b, 4, 16, addr);
      nir_def *r1 = nir_rotate(&b, x, nir_imm_int(&b, 3), .cluster_size = 32);
      nir_def *r2 = nir_shuffle_down(&b, r1, nir_imm_int(&b, 1));
      nir_def *r3 = nir_shuffle_xor(&b, r2, nir_imm_int(&b, 4));
      nir_store_global(&b, r3, addr);
      return b.shader;
   });
}

TEST(LaneFunctionShuffle, PairScalar16BitSubgroupLaneTransfers)
{
   for (enum sg_target t : {SG_AGX2, SG_G17P, SG_M5, SG_G18G}) {
      SCOPED_TRACE(t);
      const bool has_shuf = (t != SG_AGX2);

      /* DXIL-style scalarized 4x f16 quad swaps, quad_broadcast,
       * read_invocation, and read_first_invocation each halve to 2x 32-bit. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "dxil_scalar_f16_quad");
         nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
         nir_def *lane = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 32));
         nir_def *in[4], *out[4];
         for (unsigned i = 0; i < 4; ++i)
            in[i] = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, addr, i * 2));

         for (unsigned i = 0; i < 4; ++i)
            out[i] = nir_quad_swap_horizontal(&b, in[i]);
         for (unsigned i = 0; i < 4; ++i)
            out[i] = nir_quad_swap_vertical(&b, out[i]);
         for (unsigned i = 0; i < 4; ++i)
            out[i] = nir_quad_swap_diagonal(&b, out[i]);
         for (unsigned i = 0; i < 4; ++i)
            out[i] = nir_quad_broadcast(&b, out[i], nir_imm_int(&b, 2));
         for (unsigned i = 0; i < 4; ++i)
            out[i] = nir_read_invocation(&b, out[i], lane);
         for (unsigned i = 0; i < 4; ++i)
            out[i] = nir_read_first_invocation(&b, out[i]);

         nir_store_global(&b, nir_vec(&b, out, 4), addr);
         lower_for_sg_target(b.shader, t);
         EXPECT_EQ(count(b.shader, nir_intrinsic_quad_swap_horizontal), 2u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_quad_swap_vertical), 2u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_quad_swap_diagonal), 2u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_quad_broadcast), 2u);
         /* 2 from read_invocation + 2 from lowered read_first_invocation. */
         EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 4u);
         ralloc_free(b.shader);
      }

      /* Sink-to-B placement: B's input is computed after A, while A's result
       * is not used until after B -> still pairs into 1x 32-bit transfer. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "pair_sink_to_b");
         nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
         nir_def *x = nir_load_global(&b, 1, 16, addr);
         nir_def *qa = nir_quad_swap_horizontal(&b, x);
         nir_def *y = nir_fadd(&b, x, nir_imm_float16(&b, 1.0f));
         nir_def *qb = nir_quad_swap_horizontal(&b, y);
         nir_store_global(&b, nir_vec2(&b, qa, qb), addr);
         lower_for_sg_target(b.shader, t);
         EXPECT_EQ(count(b.shader, nir_intrinsic_quad_swap_horizontal), 1u);
         ralloc_free(b.shader);
      }

      /* Post-lower() pairing: shuffle(h0, l ^ 1) lowers to quad_swap_h and
       * pairs with an explicit quad_swap_horizontal(h1). */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "pair_post_lower");
         nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
         nir_def *x = nir_load_global(&b, 1, 16, addr);
         nir_def *y = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, addr, 2));
         nir_def *l = nir_load_subgroup_invocation(&b);
         nir_def *qa = nir_shuffle(&b, x, nir_ixor(&b, l, nir_imm_int(&b, 1)));
         nir_def *qb = nir_quad_swap_horizontal(&b, y);
         nir_store_global(&b, nir_vec2(&b, qa, qb), addr);
         lower_for_sg_target(b.shader, t);
         if (!has_shuf) {
            EXPECT_EQ(count(b.shader, nir_intrinsic_quad_swap_horizontal), 1u);
            EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 0u);
         }
         ralloc_free(b.shader);
      }

      /* Safety: intervening demote_if, barrier, data dependency, intervening
       * use blocking sink, and mismatched control must NOT pair. */
      for (unsigned kind = 0; kind < 5; ++kind) {
         SCOPED_TRACE(kind);
         nir_builder b = nir_builder_init_simple_shader(
            kind == 0 ? MESA_SHADER_FRAGMENT : MESA_SHADER_COMPUTE,
            &agx_nir_options, "pair_safety");
         nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
         nir_def *x = nir_load_global(&b, 1, 16, addr);
         nir_def *y = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, addr, 2));
         nir_def *qa, *qb;
         if (kind == 0) {
            qa = nir_quad_swap_horizontal(&b, x);
            nir_demote_if(&b, nir_ieq_imm(&b, x, 0));
            qb = nir_quad_swap_horizontal(&b, y);
         } else if (kind == 1) {
            qa = nir_quad_swap_horizontal(&b, x);
            nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                        .memory_scope = SCOPE_WORKGROUP,
                        .memory_semantics = NIR_MEMORY_ACQ_REL,
                        .memory_modes = nir_var_mem_shared);
            qb = nir_quad_swap_horizontal(&b, y);
         } else if (kind == 2) {
            qa = nir_quad_swap_horizontal(&b, x);
            qb = nir_quad_swap_horizontal(&b, qa);
         } else if (kind == 3) {
            qa = nir_quad_swap_horizontal(&b, x);
            nir_def *mid = nir_fadd(&b, qa, y);
            qb = nir_quad_swap_horizontal(&b, mid);
         } else {
            qa = nir_quad_broadcast(&b, x, nir_imm_int(&b, 1));
            qb = nir_quad_broadcast(&b, y, nir_imm_int(&b, 2));
         }
         nir_store_global(&b, nir_vec2(&b, qa, qb), addr);
         lower_for_sg_target(b.shader, t);
         if (kind == 4)
            EXPECT_EQ(count(b.shader, nir_intrinsic_quad_broadcast), 2u);
         else
            EXPECT_EQ(count(b.shader, nir_intrinsic_quad_swap_horizontal), 2u);
         ralloc_free(b.shader);
      }

      if (has_shuf) {
         /* DXIL scalarized 4x f16 shuffle_xor and shuffle_down -> 2 each. */
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "dxil_scalar_f16_shuf");
         nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
         nir_def *v[4];
         for (unsigned i = 0; i < 4; ++i)
            v[i] = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, addr, i * 2));
         for (unsigned i = 0; i < 4; ++i)
            v[i] = nir_shuffle_xor(&b, v[i], nir_imm_int(&b, 4));
         for (unsigned i = 0; i < 4; ++i)
            v[i] = nir_shuffle_down(&b, v[i], nir_imm_int(&b, 1));
         nir_store_global(&b, nir_vec(&b, v, 4), addr);
         lower_for_sg_target(b.shader, t);
         EXPECT_EQ(count(b.shader, nir_intrinsic_shuffle_xor), 2u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_shuffle_down), 2u);
         EXPECT_EQ(count(b.shader, nir_intrinsic_read_invocation), 0u);
         ralloc_free(b.shader);
      }
   }

   compile_across_all_isas([]() {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "e2e_paired_scalar_f16");
      b.shader->info.workgroup_size[0] = 32;
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lane = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 32));
      nir_def *v[4];
      for (unsigned i = 0; i < 4; ++i)
         v[i] = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, addr, i * 2));
      for (unsigned i = 0; i < 4; ++i)
         v[i] = nir_quad_swap_horizontal(&b, v[i]);
      for (unsigned i = 0; i < 4; ++i)
         v[i] = nir_quad_swap_vertical(&b, v[i]);
      for (unsigned i = 0; i < 4; ++i)
         v[i] = nir_read_invocation(&b, v[i], lane);
      nir_store_global(&b, nir_vec(&b, v, 4), addr);
      return b.shader;
   });
}
