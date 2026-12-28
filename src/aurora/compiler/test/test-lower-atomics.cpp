/* Copyright 2026 Aurora Silicon; SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

static unsigned
count_intrinsics(nir_shader *s, nir_intrinsic_op op, unsigned bit_size)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != op)
               continue;
            if (bit_size && intr->def.bit_size != bit_size)
               continue;
            count++;
         }
      }
   }
   return count;
}

static bool
all_32bit_shifts_have_32bit_count(nir_shader *s)
{
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if ((alu->op == nir_op_ishl || alu->op == nir_op_ushr) &&
                alu->def.bit_size == 32 &&
                nir_src_bit_size(alu->src[1].src) != 32)
               return false;
         }
      }
   }
   return true;
}

TEST(LowerAtomics, GlobalFloat16Ops)
{
   const nir_atomic_op ops[] = {
      nir_atomic_op_fadd,
      nir_atomic_op_fmin,
      nir_atomic_op_fmax,
      nir_atomic_op_xchg,
   };

   for (nir_atomic_op op : ops) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "global-f16-atomic");
      nir_def *addr =
         nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0), .range = 8);
      nir_def *val = nir_imm_float16(&b, 1.5f);
      nir_def *res = nir_global_atomic(&b, 16, addr, val, .atomic_op = op);
      nir_store_global(&b, res, addr, .align_mul = 2);

      EXPECT_TRUE(agx_nir_lower_atomics(b.shader, true));
      EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_global_atomic, 0), 0u);
      EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_global_atomic_swap, 32), 1u);
      EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_global, 32), 1u);
      EXPECT_TRUE(all_32bit_shifts_have_32bit_count(b.shader));
      nir_validate_shader(b.shader, "global-f16-atomic");
      ralloc_free(b.shader);
   }
}

TEST(LowerAtomics, SharedFloat16AlignsBaseSizeAndShift)
{
   const unsigned addr_bits_list[] = {16, 32};
   const nir_atomic_op ops[] = {
      nir_atomic_op_fadd,
      nir_atomic_op_fmin,
      nir_atomic_op_fmax,
      nir_atomic_op_xchg,
   };

   for (unsigned addr_bits : addr_bits_list) {
      for (nir_atomic_op op : ops) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "shared-f16-atomic");
         b.shader->info.shared_size = 6;
         b.shader->info.shared_element_index_agx = true;

         nir_def *addr = nir_load_push_constant(
            &b, 1, addr_bits, nir_imm_int(&b, 0), .range = 4);
         nir_def *val = nir_imm_float16(&b, 2.0f);
         nir_def *res = nir_shared_atomic(&b, 16, addr, val, .base = 2,
                                          .atomic_op = op);
         nir_store_global(&b, res, nir_imm_int64(&b, 0), .align_mul = 2);

         EXPECT_TRUE(agx_nir_lower_atomics(b.shader, true));
         EXPECT_EQ(b.shader->info.shared_size, 8u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_shared_atomic, 0), 0u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_shared_atomic_swap, 32), 1u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_shared, 32), 1u);
         EXPECT_TRUE(all_32bit_shifts_have_32bit_count(b.shader));

         /* With shared_element_index_agx set, the initial 32-bit load_shared
          * must scale its byte offset by >> 2 while shared_atomic_swap stays
          * byte-addressed with base == 0. */
         bool saw_scaled_load = false;
         bool saw_byte_swap = false;
         nir_foreach_function_impl(impl, b.shader) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_load_shared) {
                     EXPECT_EQ(nir_intrinsic_base(intr), 0u);
                     nir_scalar off = nir_scalar_resolved(intr->src[0].ssa, 0);
                     if (nir_scalar_is_alu(off) &&
                         nir_scalar_alu_op(off) == nir_op_ushr) {
                        nir_scalar amt = nir_scalar_chase_alu_src(off, 1);
                        if (nir_scalar_is_const(amt) &&
                            nir_scalar_as_uint(amt) == 2)
                           saw_scaled_load = true;
                     }
                  } else if (intr->intrinsic == nir_intrinsic_shared_atomic_swap) {
                     EXPECT_EQ(nir_intrinsic_base(intr), 0u);
                     saw_byte_swap = true;
                  }
               }
            }
         }
         EXPECT_TRUE(saw_scaled_load);
         EXPECT_TRUE(saw_byte_swap);
         nir_validate_shader(b.shader, "shared-f16-atomic");
         ralloc_free(b.shader);
      }
   }
}

TEST(LowerAtomics, GlobalFloat32NativeFaddPreserved)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "global-f32-fadd");
   nir_def *addr =
      nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0), .range = 8);
   nir_def *res = nir_global_atomic(&b, 32, addr, nir_imm_float(&b, 1.0f),
                                    .atomic_op = nir_atomic_op_fadd);
   nir_store_global(&b, res, addr, .align_mul = 4);

   EXPECT_FALSE(agx_nir_lower_atomics(b.shader, true));
   EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_global_atomic, 32), 1u);
   EXPECT_TRUE(agx_nir_lower_atomics(b.shader, false));
   EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_global_atomic_swap, 32), 1u);
   nir_validate_shader(b.shader, "global-f32-fadd");
   ralloc_free(b.shader);
}

static unsigned
count_alu_op(nir_shader *s, nir_op op)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               count++;
         }
      }
   }
   return count;
}

TEST(LowerAtomics, GlobalAndShared16BitSwapOps)
{
   const nir_atomic_op ops[] = {
      nir_atomic_op_cmpxchg,
      nir_atomic_op_fcmpxchg,
   };

   for (nir_atomic_op op : ops) {
      /* Global 16-bit swap */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "global-16bit-swap");
         nir_def *addr =
            nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0), .range = 8);
         nir_def *cmp = nir_imm_intN_t(&b, 0x3c00, 16);
         nir_def *rep = nir_imm_intN_t(&b, 0x4000, 16);
         nir_def *res =
            nir_global_atomic_swap(&b, 16, addr, cmp, rep, .atomic_op = op);
         nir_store_global(&b, res, addr, .align_mul = 2);

         ASSERT_TRUE(agx_nir_lower_atomics(b.shader, true));
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_global_atomic_swap, 16), 0u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_global_atomic_swap, 32), 1u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_global, 32), 1u);
         EXPECT_TRUE(all_32bit_shifts_have_32bit_count(b.shader));
         EXPECT_EQ(count_alu_op(b.shader, nir_op_feq),
                   op == nir_atomic_op_fcmpxchg ? 1u : 0u);
         EXPECT_FALSE(agx_nir_lower_atomics(b.shader, true));
         nir_validate_shader(b.shader, "global-16bit-swap");
         ralloc_free(b.shader);
      }

      /* Shared 16-bit swap with nonzero base */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "shared-16bit-swap");
         b.shader->info.shared_size = 6;
         b.shader->info.shared_element_index_agx = true;

         nir_def *addr =
            nir_load_push_constant(&b, 1, 16, nir_imm_int(&b, 0), .range = 4);
         nir_def *cmp = nir_imm_intN_t(&b, 0x3c00, 16);
         nir_def *rep = nir_imm_intN_t(&b, 0x4000, 16);
         nir_def *res = nir_shared_atomic_swap(
            &b, 16, addr, cmp, rep, .base = 2, .atomic_op = op);
         nir_store_global(&b, res, nir_imm_int64(&b, 0), .align_mul = 2);

         ASSERT_TRUE(agx_nir_lower_atomics(b.shader, true));
         EXPECT_EQ(b.shader->info.shared_size, 8u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_shared_atomic_swap, 16), 0u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_shared_atomic_swap, 32), 1u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_shared, 32), 1u);
         EXPECT_TRUE(all_32bit_shifts_have_32bit_count(b.shader));
         EXPECT_EQ(count_alu_op(b.shader, nir_op_feq),
                   op == nir_atomic_op_fcmpxchg ? 1u : 0u);

         nir_foreach_function_impl(impl, b.shader) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_load_shared ||
                      intr->intrinsic == nir_intrinsic_shared_atomic_swap) {
                     EXPECT_EQ(nir_intrinsic_base(intr), 0u);
                  }
                  if (intr->intrinsic == nir_intrinsic_shared_atomic_swap) {
                     EXPECT_EQ(nir_intrinsic_atomic_op(intr),
                               nir_atomic_op_cmpxchg);
                  }
               }
            }
         }
         EXPECT_FALSE(agx_nir_lower_atomics(b.shader, true));
         nir_validate_shader(b.shader, "shared-16bit-swap");
         ralloc_free(b.shader);
      }
   }
}

TEST(LowerAtomics, Float32FcmpxchgLowersAndCompiles)
{
   for (bool is_shared : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "f32-fcmpxchg");
      b.shader->info.shared_size = is_shared ? 16 : 0;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.io_lowered = true;

      nir_def *cmp = nir_imm_float(&b, 0.0f);
      nir_def *rep = nir_imm_float(&b, 1.0f);
      nir_def *res;
      if (is_shared) {
         nir_def *off = nir_imm_int(&b, 0);
         res = nir_shared_atomic_swap(&b, 32, off, cmp, rep, .base = 4,
                                      .atomic_op = nir_atomic_op_fcmpxchg);
      } else {
         nir_def *addr = nir_imm_int64(&b, 0x10000);
         res = nir_global_atomic_swap(&b, 32, addr, cmp, rep,
                                      .atomic_op = nir_atomic_op_fcmpxchg);
      }
      nir_store_global(&b, res, nir_imm_int64(&b, 0x20000), .align_mul = 4);

      ASSERT_TRUE(agx_nir_lower_atomics(b.shader, true));
      EXPECT_EQ(count_alu_op(b.shader, nir_op_feq), 1u);
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_global_atomic_swap ||
                   intr->intrinsic == nir_intrinsic_shared_atomic_swap) {
                  EXPECT_EQ(nir_intrinsic_atomic_op(intr),
                            nir_atomic_op_cmpxchg);
               }
               if (is_shared &&
                   (intr->intrinsic == nir_intrinsic_load_shared ||
                    intr->intrinsic == nir_intrinsic_shared_atomic_swap)) {
                  EXPECT_EQ(nir_intrinsic_base(intr), 0u);
               }
            }
         }
      }
      EXPECT_FALSE(agx_nir_lower_atomics(b.shader, true));
      nir_validate_shader(b.shader, "f32-fcmpxchg");

      struct agx_shader_key key = {};
      key.dev.chip = AGX_CHIP_G17P;
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.no_preamble = true;
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      ASSERT_NE(part.binary, nullptr);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(LowerAtomics, Shared32BitFloatFoldsNonzeroBase)
{
   const nir_atomic_op ops[] = {
      nir_atomic_op_fadd,
      nir_atomic_op_fmin,
      nir_atomic_op_fmax,
   };

   for (nir_atomic_op op : ops) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "shared-f32-base");
      b.shader->info.shared_size = 32;
      b.shader->info.shared_element_index_agx = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.io_lowered = true;

      nir_def *off =
         nir_ishl_imm(&b, nir_iand_imm(&b, nir_load_local_invocation_index(&b), 3), 2);
      nir_def *res = nir_shared_atomic(&b, 32, off, nir_imm_float(&b, 1.0f),
                                       .base = 4, .atomic_op = op);
      nir_store_global(&b, res, nir_imm_int64(&b, 0x20000), .align_mul = 4);

      ASSERT_TRUE(agx_nir_lower_atomics(b.shader, true));
      EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_shared_atomic, 32), 0u);
      EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_shared_atomic_swap, 32), 1u);
      EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_shared, 32), 1u);

      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_shared ||
                   intr->intrinsic == nir_intrinsic_shared_atomic_swap) {
                  EXPECT_EQ(nir_intrinsic_base(intr), 0u);
               }
            }
         }
      }
      nir_validate_shader(b.shader, "shared-f32-base");
      ralloc_free(b.shader);
   }
}

TEST(LowerAtomics, Skips64BitFloatAtomicsAndSwaps)
{
   for (bool is_shared : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fp64-atomic-skip");
      b.shader->info.shared_size = is_shared ? 32 : 0;

      nir_def *cmp = nir_imm_double(&b, 1.0);
      nir_def *rep = nir_imm_double(&b, 2.0);
      nir_def *res;
      if (is_shared) {
         nir_def *off = nir_imm_int(&b, 0);
         nir_def *a = nir_shared_atomic(&b, 64, off, rep,
                                        .atomic_op = nir_atomic_op_fadd);
         nir_def *m = nir_shared_atomic(&b, 64, off, a,
                                        .atomic_op = nir_atomic_op_fmin);
         res = nir_shared_atomic_swap(&b, 64, off, m, cmp,
                                      .atomic_op = nir_atomic_op_fcmpxchg);
      } else {
         nir_def *addr = nir_imm_int64(&b, 0x10000);
         nir_def *a = nir_global_atomic(&b, 64, addr, rep,
                                        .atomic_op = nir_atomic_op_fadd);
         nir_def *m = nir_global_atomic(&b, 64, addr, a,
                                        .atomic_op = nir_atomic_op_fmax);
         res = nir_global_atomic_swap(&b, 64, addr, m, cmp,
                                      .atomic_op = nir_atomic_op_fcmpxchg);
      }
      nir_store_global(&b, res, nir_imm_int64(&b, 0x20000), .align_mul = 8);

      EXPECT_FALSE(agx_nir_lower_atomics(b.shader, false));
      EXPECT_FALSE(agx_nir_lower_atomics(b.shader, true));
      nir_validate_shader(b.shader, "fp64-atomic-skip");
      ralloc_free(b.shader);
   }
}

TEST(LowerAtomics, Float32FcmpxchgDenormPreserveBitwiseEq)
{
   for (bool is_shared : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "f32-fcmpxchg-denorm-pres");
      b.shader->info.shared_size = is_shared ? 16 : 0;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.io_lowered = true;
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_PRESERVE_FP32;

      nir_def *cmp = nir_imm_int(&b, 0x00000001u); /* +min FP32 denorm */
      nir_def *rep = nir_imm_float(&b, 1.0f);
      nir_def *res;
      if (is_shared) {
         res = nir_shared_atomic_swap(&b, 32, nir_imm_int(&b, 0), cmp, rep,
                                      .base = 4,
                                      .atomic_op = nir_atomic_op_fcmpxchg);
      } else {
         res = nir_global_atomic_swap(&b, 32, nir_imm_int64(&b, 0x10000), cmp,
                                      rep, .atomic_op = nir_atomic_op_fcmpxchg);
      }
      nir_store_global(&b, res, nir_imm_int64(&b, 0x20000), .align_mul = 4);

      ASSERT_TRUE(agx_nir_lower_atomics(b.shader, true));
      EXPECT_EQ(count_alu_op(b.shader, nir_op_feq), 0u);
      EXPECT_FALSE(agx_nir_lower_atomics(b.shader, true));
      nir_validate_shader(b.shader, "f32-fcmpxchg-denorm-pres");

      struct agx_shader_key key = {};
      key.dev.chip = AGX_CHIP_G17P;
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.no_preamble = true;
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      ASSERT_NE(part.binary, nullptr);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* Constant-fold the lowered bitwise FP32 equality predicate across IEEE-754
    * edge cases under FLOAT_CONTROLS_DENORM_PRESERVE_FP32. */
   struct EqCase {
      const char *name;
      uint32_t old_bits;
      uint32_t cmp_bits;
      bool expect_equal;
   } cases[] = {
      {"neg_zero_pos_zero", 0x80000000u, 0x00000000u, true},
      {"pos_zero_neg_zero", 0x00000000u, 0x80000000u, true},
      {"qnan_qnan", 0x7fc00000u, 0x7fc00000u, false},
      {"snan_snan", 0x7f800001u, 0x7f800001u, false},
      {"neg_qnan_neg_qnan", 0xffc00000u, 0xffc00000u, false},
      {"pos_zero_min_denorm", 0x00000000u, 0x00000001u, false},
      {"neg_zero_neg_min_denorm", 0x80000000u, 0x80000001u, false},
      {"pos_denorm_neg_denorm", 0x00000001u, 0x80000001u, false},
      {"distinct_denorms", 0x00000001u, 0x00000002u, false},
      {"equal_min_denorms", 0x00000001u, 0x00000001u, true},
      {"equal_neg_max_denorms", 0x807fffffu, 0x807fffffu, true},
      {"pos_inf_pos_inf", 0x7f800000u, 0x7f800000u, true},
      {"pos_inf_neg_inf", 0x7f800000u, 0xff800000u, false},
   };

   for (const auto &tc : cases) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "%s", tc.name);
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_PRESERVE_FP32;

      nir_def *addr = nir_imm_int64(&b, 0x10000);
      nir_def *cmp = nir_imm_int(&b, tc.cmp_bits);
      nir_def *rep = nir_imm_int(&b, 0x3f800000u);
      nir_def *res = nir_global_atomic_swap(
         &b, 32, addr, cmp, rep, .atomic_op = nir_atomic_op_fcmpxchg);
      nir_store_global(&b, res, nir_imm_int64(&b, 0x20000), .align_mul = 4);

      ASSERT_TRUE(agx_nir_lower_atomics(b.shader, true)) << tc.name;
      EXPECT_EQ(count_alu_op(b.shader, nir_op_feq), 0u) << tc.name;

      /* Substitute the CAS loop phi (old value) with tc.old_bits and constant
       * fold the first break-if condition (!match). */
      nir_phi_instr *loop_phi = nullptr;
      nir_if *first_if = nullptr;
      nir_foreach_function_impl(impl, b.shader) {
         foreach_list_typed(nir_cf_node, node, node, &impl->body) {
            if (node->type != nir_cf_node_loop)
               continue;
            nir_loop *loop = nir_cf_node_as_loop(node);
            nir_block *header = nir_loop_first_block(loop);
            nir_foreach_phi(phi, header) {
               loop_phi = phi;
               break;
            }
            foreach_list_typed(nir_cf_node, lnode, node, &loop->body) {
               if (lnode->type == nir_cf_node_if) {
                  first_if = nir_cf_node_as_if(lnode);
                  break;
               }
            }
         }
      }
      ASSERT_NE(loop_phi, nullptr) << tc.name;
      ASSERT_NE(first_if, nullptr) << tc.name;

      nir_builder b2 = nir_builder_at(
         nir_after_phis(nir_loop_first_block(nir_cf_node_as_loop(
            loop_phi->instr.block->cf_node.parent))));
      nir_def *old_imm = nir_imm_int(&b2, tc.old_bits);
      nir_def_rewrite_uses(&loop_phi->def, old_imm);

      NIR_PASS(_, b.shader, nir_opt_constant_folding);
      ASSERT_TRUE(nir_src_is_const(first_if->condition)) << tc.name;
      /* Break-if fires when !match. */
      EXPECT_EQ(nir_src_as_bool(first_if->condition), !tc.expect_equal)
         << tc.name;

      ralloc_free(b.shader);
   }
}

static nir_intrinsic_instr *
find_first_swap(nir_shader *s)
{
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_global_atomic_swap ||
                intr->intrinsic == nir_intrinsic_shared_atomic_swap)
               return intr;
         }
      }
   }
   return nullptr;
}

static nir_phi_instr *
find_loop_phi(nir_shader *s)
{
   nir_foreach_function_impl(impl, s) {
      foreach_list_typed(nir_cf_node, node, node, &impl->body) {
         if (node->type != nir_cf_node_loop)
            continue;
         nir_loop *loop = nir_cf_node_as_loop(node);
         nir_block *header = nir_loop_first_block(loop);
         nir_foreach_phi(phi, header)
            return phi;
      }
   }
   return nullptr;
}

TEST(LowerAtomics, Float32FminmaxDenormPreserve)
{
   const nir_atomic_op ops[] = {nir_atomic_op_fmin, nir_atomic_op_fmax};
   for (bool is_shared : {false, true}) {
      for (nir_atomic_op op : ops) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "f32-fminmax-denorm-pres");
         b.shader->info.shared_size = is_shared ? 16 : 0;
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         b.shader->info.io_lowered = true;
         b.shader->info.float_controls_execution_mode =
            FLOAT_CONTROLS_DENORM_PRESERVE_FP32;

         nir_def *val = nir_imm_int(&b, 0x00000001u);
         nir_def *res;
         if (is_shared) {
            res = nir_shared_atomic(&b, 32, nir_imm_int(&b, 0), val, .base = 4,
                                    .atomic_op = op);
         } else {
            res = nir_global_atomic(&b, 32, nir_imm_int64(&b, 0x10000), val,
                                    .atomic_op = op);
         }
         nir_store_global(&b, res, nir_imm_int64(&b, 0x20000), .align_mul = 4);

         ASSERT_TRUE(agx_nir_lower_atomics(b.shader, true));
         EXPECT_EQ(count_alu_op(b.shader, nir_op_fmin), 0u);
         EXPECT_EQ(count_alu_op(b.shader, nir_op_fmax), 0u);
         EXPECT_FALSE(agx_nir_lower_atomics(b.shader, true));
         nir_validate_shader(b.shader, "f32-fminmax-denorm-pres");

         struct agx_shader_key key = {};
         key.dev.chip = AGX_CHIP_G17P;
         key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
         key.no_preamble = true;
         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
         ASSERT_NE(part.binary, nullptr);
         free(part.binary);
         ralloc_free(b.shader);
      }
   }

   struct MinMaxCase {
      const char *name;
      uint32_t old_bits;
      uint32_t val_bits;
      uint32_t expect_min;
      uint32_t expect_max;
   } cases[] = {
      {"pos_denorms", 0x00000001u, 0x00000002u, 0x00000001u, 0x00000002u},
      {"neg_pos_denorm", 0x80000001u, 0x00000001u, 0x80000001u, 0x00000001u},
      {"neg_denorms", 0x80000001u, 0x80000002u, 0x80000002u, 0x80000001u},
      {"neg_zero_pos_zero", 0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u},
      {"pos_zero_neg_zero", 0x00000000u, 0x80000000u, 0x80000000u, 0x00000000u},
      {"qnan_denorm", 0x7fc00000u, 0x00000001u, 0x00000001u, 0x00000001u},
      {"denorm_qnan", 0x00000001u, 0x7fc00000u, 0x00000001u, 0x00000001u},
      {"neginf_denorm", 0xff800000u, 0x00000001u, 0xff800000u, 0x00000001u},
   };

   for (nir_atomic_op op : ops) {
      for (const auto &tc : cases) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "%s", tc.name);
         b.shader->info.float_controls_execution_mode =
            FLOAT_CONTROLS_DENORM_PRESERVE_FP32;

         nir_def *res = nir_global_atomic(&b, 32, nir_imm_int64(&b, 0x10000),
                                          nir_imm_int(&b, tc.val_bits),
                                          .atomic_op = op);
         nir_store_global(&b, res, nir_imm_int64(&b, 0x20000), .align_mul = 4);

         ASSERT_TRUE(agx_nir_lower_atomics(b.shader, false)) << tc.name;
         EXPECT_EQ(count_alu_op(b.shader, nir_op_fmin), 0u) << tc.name;
         EXPECT_EQ(count_alu_op(b.shader, nir_op_fmax), 0u) << tc.name;

         nir_phi_instr *loop_phi = find_loop_phi(b.shader);
         nir_intrinsic_instr *swap = find_first_swap(b.shader);
         ASSERT_NE(loop_phi, nullptr) << tc.name;
         ASSERT_NE(swap, nullptr) << tc.name;

         nir_builder b2 = nir_builder_at(
            nir_after_phis(loop_phi->instr.block));
         nir_def_rewrite_uses(&loop_phi->def, nir_imm_int(&b2, tc.old_bits));

         NIR_PASS(_, b.shader, nir_opt_constant_folding);
         ASSERT_TRUE(nir_src_is_const(swap->src[2])) << tc.name;
         const uint32_t expected =
            op == nir_atomic_op_fmax ? tc.expect_max : tc.expect_min;
         EXPECT_EQ(nir_src_as_uint(swap->src[2]), expected) << tc.name;
         ralloc_free(b.shader);
      }
   }
}

TEST(LowerAtomics, Float32FaddDenormPreserve)
{
   const struct {
      enum agx_chip chip;
      enum agx_isa_encoding enc;
   } targets[] = {
      {AGX_CHIP_G13G, AGX_ISA_ENCODING_AGX2},
      {AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B},
      {AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C},
   };

   for (const auto &t : targets) {
      for (bool is_shared : {false, true}) {
         for (bool rtz : {false, true}) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "f32-fadd-denorm-pres");
            b.shader->info.shared_size = is_shared ? 16 : 0;
            b.shader->info.workgroup_size[0] = 32;
            b.shader->info.workgroup_size[1] = 1;
            b.shader->info.workgroup_size[2] = 1;
            b.shader->info.io_lowered = true;
            b.shader->info.float_controls_execution_mode =
               FLOAT_CONTROLS_DENORM_PRESERVE_FP32 |
               (rtz ? FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32 : 0u);

            nir_def *val = nir_imm_int(&b, 0x00000001u);
            nir_def *res;
            if (is_shared) {
               res = nir_shared_atomic(&b, 32, nir_imm_int(&b, 0), val,
                                       .base = 4,
                                       .atomic_op = nir_atomic_op_fadd);
            } else {
               res = nir_global_atomic(&b, 32, nir_imm_int64(&b, 0x10000), val,
                                       .atomic_op = nir_atomic_op_fadd);
            }
            nir_store_global(&b, res, nir_imm_int64(&b, 0x20000),
                             .align_mul = 4);

            ASSERT_TRUE(agx_nir_lower_atomics(b.shader, false));
            EXPECT_GT(count_alu_op(b.shader, nir_op_ufind_msb), 0u);
            nir_validate_shader(b.shader, "f32-fadd-denorm-pres");

            struct agx_shader_key key = {};
            key.dev.chip = t.chip;
            key.dev.encoding = t.enc;
            key.dev.needs_g13x_coherency = U_TRISTATE_NO;
            key.no_preamble = true;
            struct agx_shader_part part = {};
            ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
            ASSERT_NE(part.binary, nullptr);
            free(part.binary);
            ralloc_free(b.shader);
         }
      }
   }

   struct AddCase {
      const char *name;
      uint32_t old_bits;
      uint32_t val_bits;
      bool rtz;
      uint32_t expect_bits;
   } cases[] = {
      {"denorm_plus_denorm", 0x00000001u, 0x00000001u, false, 0x00000002u},
      {"denorm_carry_to_normal", 0x007fffffu, 0x00000001u, false, 0x00800000u},
      {"normal_sub_to_denorm", 0x00800001u, 0x80800000u, false, 0x00000001u},
      {"fltmin_sub_denorm", 0x00800000u, 0x80000001u, false, 0x007fffffu},
      {"denorm_cancel_pos_zero", 0x00000001u, 0x80000001u, false, 0x00000000u},
      {"denorm_plus_neg_zero", 0x00000001u, 0x80000000u, false, 0x00000001u},
      {"neg_zero_plus_neg_zero", 0x80000000u, 0x80000000u, false, 0x80000000u},
      {"far_sub_rtne", 0x3f800000u, 0x80000001u, false, 0x3f800000u},
      {"far_sub_rtz", 0x3f800000u, 0x80000001u, true, 0x3f7fffffu},
      {"far_add_rtz", 0x3f800000u, 0x00000001u, true, 0x3f800000u},
   };

   for (const auto &tc : cases) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "%s", tc.name);
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_PRESERVE_FP32 |
         (tc.rtz ? FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32 : 0u);

      nir_def *res = nir_global_atomic(&b, 32, nir_imm_int64(&b, 0x10000),
                                       nir_imm_int(&b, tc.val_bits),
                                       .atomic_op = nir_atomic_op_fadd);
      nir_store_global(&b, res, nir_imm_int64(&b, 0x20000), .align_mul = 4);

      ASSERT_TRUE(agx_nir_lower_atomics(b.shader, false)) << tc.name;

      nir_phi_instr *loop_phi = find_loop_phi(b.shader);
      ASSERT_NE(loop_phi, nullptr) << tc.name;
      nir_builder b2 = nir_builder_at(nir_after_phis(loop_phi->instr.block));
      nir_def_rewrite_uses(&loop_phi->def, nir_imm_int(&b2, tc.old_bits));

      NIR_PASS(_, b.shader, nir_opt_constant_folding);
      NIR_PASS(_, b.shader, nir_opt_dead_cf);
      NIR_PASS(_, b.shader, nir_opt_constant_folding);

      nir_intrinsic_instr *swap = find_first_swap(b.shader);
      ASSERT_NE(swap, nullptr) << tc.name;
      ASSERT_TRUE(nir_src_is_const(swap->src[2])) << tc.name;
      EXPECT_EQ(nir_src_as_uint(swap->src[2]), tc.expect_bits) << tc.name;
      ralloc_free(b.shader);
   }
}

TEST(LowerAtomics, G18GDenormPreserveUsesNativeFp32)
{
   const struct {
      const char *name;
      nir_atomic_op op;
      bool is_swap;
      nir_op expected_alu;
   } ops[] = {
      {"fadd", nir_atomic_op_fadd, false, nir_op_fadd},
      {"fmin", nir_atomic_op_fmin, false, nir_op_fmin},
      {"fmax", nir_atomic_op_fmax, false, nir_op_fmax},
      {"fcmpxchg", nir_atomic_op_fcmpxchg, true, nir_op_feq},
   };

   auto make_shader = [&](bool is_shared, const auto &tc, unsigned fmode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "g18g-%s-%s",
         is_shared ? "shared" : "global", tc.name);
      b.shader->info.shared_size = is_shared ? 16 : 0;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.io_lowered = true;
      b.shader->info.float_controls_execution_mode = fmode;

      nir_def *val = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x30000),
                                     .align_mul = 4);
      nir_def *res;
      if (tc.is_swap) {
         nir_def *rep = nir_imm_int(&b, 0x3f800000u);
         if (is_shared) {
            res = nir_shared_atomic_swap(&b, 32, nir_imm_int(&b, 0), val, rep,
                                         .base = 4, .atomic_op = tc.op);
         } else {
            res = nir_global_atomic_swap(&b, 32, nir_imm_int64(&b, 0x10000),
                                         val, rep, .atomic_op = tc.op);
         }
      } else {
         if (is_shared) {
            res = nir_shared_atomic(&b, 32, nir_imm_int(&b, 0), val, .base = 4,
                                    .atomic_op = tc.op);
         } else {
            res = nir_global_atomic(&b, 32, nir_imm_int64(&b, 0x10000), val,
                                    .atomic_op = tc.op);
         }
      }
      nir_store_global(&b, res, nir_imm_int64(&b, 0x20000), .align_mul = 4);
      return b.shader;
   };

   for (bool is_shared : {false, true}) {
      for (const auto &tc : ops) {
         nir_shader *s_nir = make_shader(is_shared, tc,
                                         FLOAT_CONTROLS_DENORM_PRESERVE_FP32);
         ASSERT_TRUE(agx_nir_lower_atomics_ex(s_nir, false, false))
            << tc.name;
         EXPECT_EQ(count_alu_op(s_nir, nir_op_ufind_msb), 0u) << tc.name;
         EXPECT_EQ(count_alu_op(s_nir, tc.expected_alu), 1u) << tc.name;
         EXPECT_FALSE(agx_nir_lower_atomics_ex(s_nir, false, false))
            << tc.name;
         nir_validate_shader(s_nir, "g18g-denorm-pres-nir");
         ralloc_free(s_nir);

         /* End-to-end compile on G18G: DenormPreserve(32) must produce
          * identical post-RA codegen to the default (non-denorm-preserve) path
          * because G18G preserves FP32 denorms natively in hardware. */
         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
         key.no_preamble = true;
         ASSERT_TRUE(agx_is_agx3d(&key.dev));

         nir_shader *s_base = make_shader(is_shared, tc, 0u);
         nir_shader *s_pres = make_shader(is_shared, tc,
                                          FLOAT_CONTROLS_DENORM_PRESERVE_FP32);
         struct agx_shader_part part_base = {};
         struct agx_shader_part part_pres = {};
         ASSERT_TRUE(agx_compile_shader_nir(s_base, &key, &part_base))
            << tc.name;
         ASSERT_TRUE(agx_compile_shader_nir(s_pres, &key, &part_pres))
            << tc.name;
         ASSERT_NE(part_base.binary, nullptr);
         ASSERT_NE(part_pres.binary, nullptr);

         EXPECT_EQ(part_pres.info.nr_gprs, part_base.info.nr_gprs) << tc.name;
         EXPECT_EQ(part_pres.info.stats.instrs, part_base.info.stats.instrs)
            << tc.name;
         EXPECT_EQ(part_pres.info.stats.threads, part_base.info.stats.threads)
            << tc.name;
         EXPECT_EQ(part_pres.info.ra_spill_ops, part_base.info.ra_spill_ops)
            << tc.name;
         EXPECT_EQ(part_pres.info.binary_size, part_base.info.binary_size)
            << tc.name;

         free(part_base.binary);
         free(part_pres.binary);
         ralloc_free(s_base);
         ralloc_free(s_pres);
      }
   }
}

static unsigned
count_atomic_ops(nir_shader *s, nir_atomic_op op)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!nir_intrinsic_has_atomic_op(intr))
               continue;
            if (nir_intrinsic_atomic_op(intr) == op)
               count++;
         }
      }
   }
   return count;
}

TEST(LowerAtomics, G16GlobalFaddRespectsDenormPreserveAndRtz)
{
   auto make_global_fadd = [&](unsigned fmode, const char *name) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "%s", name);
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.io_lowered = true;
      b.shader->info.float_controls_execution_mode = fmode;

      nir_def *val = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x30000),
                                     .align_mul = 4);
      nir_def *res = nir_global_atomic(&b, 32, nir_imm_int64(&b, 0x10000), val,
                                       .atomic_op = nir_atomic_op_fadd);
      nir_store_global(&b, res, nir_imm_int64(&b, 0x20000), .align_mul = 4);
      return b.shader;
   };

   for (enum agx_chip chip : {AGX_CHIP_G16G, AGX_CHIP_G16S}) {
      struct agx_shader_key key = {};
      key.dev.chip = chip;
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.no_preamble = true;

      /* Contrasting fast-path check: without DenormPreserve(32) or RTZ(32),
       * G16 global FP32 atomicAdd must stay on native hardware atomic_fadd. */
      nir_shader *s_def = make_global_fadd(0u, "g16-fadd-default");
      nir_shader *s_ftz = make_global_fadd(FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32,
                                           "g16-fadd-ftz");
      struct agx_shader_part part_def = {};
      struct agx_shader_part part_ftz = {};
      ASSERT_TRUE(agx_compile_shader_nir(s_def, &key, &part_def));
      ASSERT_TRUE(agx_compile_shader_nir(s_ftz, &key, &part_ftz));
      ASSERT_NE(part_def.binary, nullptr);
      ASSERT_NE(part_ftz.binary, nullptr);

      EXPECT_EQ(count_atomic_ops(s_def, nir_atomic_op_fadd), 1u);
      EXPECT_EQ(count_atomic_ops(s_def, nir_atomic_op_cmpxchg), 0u);
      EXPECT_EQ(count_atomic_ops(s_ftz, nir_atomic_op_fadd), 1u);
      EXPECT_EQ(count_atomic_ops(s_ftz, nir_atomic_op_cmpxchg), 0u);
      EXPECT_EQ(part_ftz.info.nr_gprs, part_def.info.nr_gprs);
      EXPECT_EQ(part_ftz.info.stats.instrs, part_def.info.stats.instrs);
      EXPECT_EQ(part_ftz.info.stats.threads, part_def.info.stats.threads);
      EXPECT_EQ(part_ftz.info.ra_spill_ops, part_def.info.ra_spill_ops);
      EXPECT_EQ(part_ftz.info.binary_size, part_def.info.binary_size);

      /* Under DenormPreserve(32), RTZ(32), or both, G16 global FP32 atomicAdd
       * must route through the CAS lowering instead of hardware atomic_fadd. */
      const struct {
         const char *name;
         unsigned fmode;
      } cas_cases[] = {
         {"g16-fadd-denorm-pres", FLOAT_CONTROLS_DENORM_PRESERVE_FP32},
         {"g16-fadd-rtz", FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32},
         {"g16-fadd-denorm-pres-rtz",
          FLOAT_CONTROLS_DENORM_PRESERVE_FP32 |
             FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32},
      };

      for (const auto &tc : cas_cases) {
         nir_shader *s_cas = make_global_fadd(tc.fmode, tc.name);
         struct agx_shader_part part_cas = {};
         ASSERT_TRUE(agx_compile_shader_nir(s_cas, &key, &part_cas)) << tc.name;
         ASSERT_NE(part_cas.binary, nullptr) << tc.name;

         EXPECT_EQ(count_atomic_ops(s_cas, nir_atomic_op_fadd), 0u) << tc.name;
         EXPECT_EQ(count_atomic_ops(s_cas, nir_atomic_op_cmpxchg), 1u)
            << tc.name;
         EXPECT_GT(part_cas.info.stats.instrs, part_def.info.stats.instrs)
            << tc.name;
         EXPECT_GT(part_cas.info.binary_size, part_def.info.binary_size)
            << tc.name;

         free(part_cas.binary);
         ralloc_free(s_cas);
      }

      free(part_def.binary);
      free(part_ftz.binary);
      ralloc_free(s_def);
      ralloc_free(s_ftz);
   }
}

TEST(LowerAtomics, G18GGlobalFaddUsesNativeAndRespectsFtzAndRtz)
{
   auto make_global_fadd = [&](unsigned fmode, bool uniform_addr,
                               const char *name) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "%s", name);
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.io_lowered = true;
      b.shader->info.float_controls_execution_mode = fmode;

      nir_def *lane = nir_u2u64(&b, nir_load_local_invocation_index(&b));
      nir_def *val_addr =
         nir_iadd(&b, nir_imm_int64(&b, 0x30000), nir_ishl_imm(&b, lane, 2));
      nir_def *val = nir_load_global(&b, 1, 32, val_addr, .align_mul = 4);
      nir_def *dst_addr =
         uniform_addr
            ? nir_imm_int64(&b, 0x10000)
            : nir_iadd(&b, nir_imm_int64(&b, 0x10000),
                       nir_ishl_imm(&b, lane, 2));
      nir_def *res = nir_global_atomic(&b, 32, dst_addr, val,
                                       .atomic_op = nir_atomic_op_fadd);
      nir_def *out_addr =
         nir_iadd(&b, nir_imm_int64(&b, 0x20000), nir_ishl_imm(&b, lane, 2));
      nir_store_global(&b, res, out_addr, .align_mul = 4);
      return b.shader;
   };

   struct agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   key.no_preamble = true;

   /* G18G hardware atomic_fadd preserves fp32 denormals and rounds RTNE, so
    * both default and DenormPreserve(32) stay on native atomic_fadd (0 loops),
    * both for divergent addresses and for uniform addresses reduced via
    * nir_opt_uniform_atomics. */
   for (bool uniform_addr : {false, true}) {
      SCOPED_TRACE(uniform_addr ? "uniform" : "divergent");
      nir_shader *s_def =
         make_global_fadd(0u, uniform_addr, "g18g-fadd-default");
      nir_shader *s_dp = make_global_fadd(FLOAT_CONTROLS_DENORM_PRESERVE_FP32,
                                          uniform_addr, "g18g-fadd-denorm-pres");
      struct agx_shader_part part_def = {};
      struct agx_shader_part part_dp = {};
      ASSERT_TRUE(agx_compile_shader_nir(s_def, &key, &part_def));
      ASSERT_TRUE(agx_compile_shader_nir(s_dp, &key, &part_dp));
      ASSERT_NE(part_def.binary, nullptr);
      ASSERT_NE(part_dp.binary, nullptr);

      EXPECT_EQ(count_atomic_ops(s_def, nir_atomic_op_fadd), 1u);
      EXPECT_EQ(count_atomic_ops(s_def, nir_atomic_op_cmpxchg), 0u);
      EXPECT_EQ(count_atomic_ops(s_dp, nir_atomic_op_fadd), 1u);
      EXPECT_EQ(count_atomic_ops(s_dp, nir_atomic_op_cmpxchg), 0u);
      EXPECT_EQ(part_def.info.stats.loops, 0u);
      EXPECT_EQ(part_dp.info.stats.loops, 0u);
      EXPECT_EQ(part_dp.info.nr_gprs, part_def.info.nr_gprs);
      EXPECT_EQ(part_dp.info.stats.instrs, part_def.info.stats.instrs);
      EXPECT_EQ(part_dp.info.binary_size, part_def.info.binary_size);

      /* Under DenormFlushToZero(32) or RoundingModeRTZ(32), G18G routes
       * through the CAS loop so agx_nir_lower_g18_ftz() / RTZ lowering apply. */
      const struct {
         const char *name;
         unsigned fmode;
      } cas_cases[] = {
         {"g18g-fadd-ftz", FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32},
         {"g18g-fadd-rtz", FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32},
         {"g18g-fadd-ftz-rtz",
          FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32 |
             FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32},
      };

      for (const auto &tc : cas_cases) {
         nir_shader *s_cas = make_global_fadd(tc.fmode, uniform_addr, tc.name);
         struct agx_shader_part part_cas = {};
         ASSERT_TRUE(agx_compile_shader_nir(s_cas, &key, &part_cas)) << tc.name;
         ASSERT_NE(part_cas.binary, nullptr) << tc.name;

         EXPECT_EQ(count_atomic_ops(s_cas, nir_atomic_op_fadd), 0u) << tc.name;
         EXPECT_EQ(count_atomic_ops(s_cas, nir_atomic_op_cmpxchg), 1u)
            << tc.name;
         EXPECT_EQ(part_cas.info.stats.loops, 1u) << tc.name;
         if (!uniform_addr) {
            EXPECT_GT(part_cas.info.stats.instrs, part_def.info.stats.instrs)
               << tc.name;
            EXPECT_GT(part_cas.info.binary_size, part_def.info.binary_size)
               << tc.name;
         }

         free(part_cas.binary);
         ralloc_free(s_cas);
      }

      free(part_def.binary);
      free(part_dp.binary);
      ralloc_free(s_def);
      ralloc_free(s_dp);
   }
}

static nir_if *
find_first_loop_if(nir_shader *s)
{
   nir_foreach_function_impl(impl, s) {
      foreach_list_typed(nir_cf_node, node, node, &impl->body) {
         if (node->type != nir_cf_node_loop)
            continue;
         nir_loop *loop = nir_cf_node_as_loop(node);
         foreach_list_typed(nir_cf_node, lnode, node, &loop->body) {
            if (lnode->type == nir_cf_node_if)
               return nir_cf_node_as_if(lnode);
         }
      }
   }
   return nullptr;
}

TEST(LowerAtomics, GlobalAndShared16BitBitwiseLockFree)
{
   const nir_atomic_op ops[] = {
      nir_atomic_op_iand,
      nir_atomic_op_ior,
      nir_atomic_op_ixor,
   };
   const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };

   /* 1. Verify exact 32-bit operand encoding for low (offset 0) and high
    *    (offset 2) halfwords, zero CAS loops, zero initial loads, and
    *    idempotence for both global and shared memory. */
   for (bool is_shared : {false, true}) {
      for (nir_atomic_op op : ops) {
         for (int half_off : {0, 2}) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "bitwise-16bit");
            b.shader->info.shared_size = is_shared ? 6 : 0;
            b.shader->info.shared_element_index_agx = is_shared;

            nir_def *val = nir_imm_intN_t(&b, 0x1234u, 16);
            nir_def *res;
            if (is_shared) {
               res = nir_shared_atomic(&b, 16, nir_imm_int(&b, 4), val,
                                       .base = half_off, .atomic_op = op);
            } else {
               res = nir_global_atomic(
                  &b, 16, nir_imm_int64(&b, 0x10000 + (uint64_t)half_off), val,
                  .atomic_op = op);
            }
            nir_store_global(&b, res, nir_imm_int64(&b, 0x20000),
                             .align_mul = 2);

            ASSERT_TRUE(agx_nir_lower_atomics(b.shader, true));
            if (is_shared) {
               EXPECT_EQ(b.shader->info.shared_size, 8u);
               EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_shared_atomic,
                                          32),
                         1u);
               EXPECT_EQ(count_intrinsics(b.shader,
                                          nir_intrinsic_shared_atomic_swap, 0),
                         0u);
               EXPECT_EQ(
                  count_intrinsics(b.shader, nir_intrinsic_load_shared, 0), 0u);
            } else {
               EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_global_atomic,
                                          32),
                         1u);
               EXPECT_EQ(count_intrinsics(b.shader,
                                          nir_intrinsic_global_atomic_swap, 0),
                         0u);
               EXPECT_EQ(
                  count_intrinsics(b.shader, nir_intrinsic_load_global, 0), 0u);
            }
            EXPECT_EQ(find_loop_phi(b.shader), nullptr);
            EXPECT_TRUE(all_32bit_shifts_have_32bit_count(b.shader));
            EXPECT_FALSE(agx_nir_lower_atomics(b.shader, true));
            nir_validate_shader(b.shader, "bitwise-16bit");

            NIR_PASS(_, b.shader, nir_opt_constant_folding);

            const uint32_t expected_op32 =
               op == nir_atomic_op_iand
                  ? (half_off == 0 ? 0xffff1234u : 0x1234ffffu)
                  : (half_off == 0 ? 0x00001234u : 0x12340000u);
            const uint64_t expected_addr = is_shared ? 4u : 0x10000u;

            bool checked = false;
            nir_foreach_function_impl(impl, b.shader) {
               nir_foreach_block(block, impl) {
                  nir_foreach_instr(instr, block) {
                     if (instr->type != nir_instr_type_intrinsic)
                        continue;
                     nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                     if (intr->intrinsic != nir_intrinsic_global_atomic &&
                         intr->intrinsic != nir_intrinsic_shared_atomic)
                        continue;
                     EXPECT_EQ(nir_intrinsic_atomic_op(intr), op);
                     if (is_shared) {
                        EXPECT_EQ(nir_intrinsic_base(intr), 0u);
                     }
                     ASSERT_TRUE(nir_src_is_const(intr->src[0]));
                     ASSERT_TRUE(nir_src_is_const(intr->src[1]));
                     EXPECT_EQ(nir_src_as_uint(intr->src[0]), expected_addr);
                     EXPECT_EQ(nir_src_as_uint(intr->src[1]), expected_op32);
                     checked = true;
                  }
               }
            }
            EXPECT_TRUE(checked);
            ralloc_free(b.shader);
         }
      }
   }

   /* 2. End-to-end compile across all GPU families with dynamic offsets:
    *    verify 0 hardware loops emitted. */
   for (enum agx_chip chip : chips) {
      for (bool is_shared : {false, true}) {
         for (nir_atomic_op op : ops) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "bitwise-16bit-e2e");
            b.shader->info.shared_size = is_shared ? 64 : 0;
            b.shader->info.workgroup_size[0] = 32;
            b.shader->info.workgroup_size[1] = 1;
            b.shader->info.workgroup_size[2] = 1;
            b.shader->info.io_lowered = true;

            nir_def *lane = nir_load_local_invocation_index(&b);
            nir_def *val = nir_u2u16(&b, lane);
            nir_def *res;
            if (is_shared) {
               nir_def *off = nir_ishl_imm(&b, nir_iand_imm(&b, lane, 15), 1);
               res = nir_shared_atomic(&b, 16, off, val, .base = 2,
                                       .atomic_op = op);
            } else {
               nir_def *addr =
                  nir_iadd(&b, nir_imm_int64(&b, 0x10000),
                           nir_u2u64(&b, nir_ishl_imm(&b, lane, 1)));
               res = nir_global_atomic(&b, 16, addr, val, .atomic_op = op);
            }
            nir_store_global(&b, res, nir_imm_int64(&b, 0x20000),
                             .align_mul = 2);

            struct agx_shader_key key = {};
            agx_device_key_set_target(&key.dev, chip);
            key.dev.needs_g13x_coherency = U_TRISTATE_NO;
            key.no_preamble = true;
            struct agx_shader_part part = {};
            ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
            ASSERT_NE(part.binary, nullptr);
            EXPECT_EQ(part.info.stats.loops, 0u);
            free(part.binary);
            ralloc_free(b.shader);
         }
      }
   }
}

TEST(LowerAtomics, MinMaxNoOpEarlyExitBeforeCompareSwap)
{
   /* 1. 32-bit float fmin/fmax bitwise no-op early-out under DenormPreserve:
    *    verifies -0.0/+0.0, NaN, and losing/winning values. */
   struct F32Case {
      const char *name;
      nir_atomic_op op;
      uint32_t old_bits;
      uint32_t val_bits;
      bool expect_early_break;
   } f32_cases[] = {
      {"fmin_lose", nir_atomic_op_fmin, 0x3f800000u, 0x40000000u, true},
      {"fmin_win", nir_atomic_op_fmin, 0x40000000u, 0x3f800000u, false},
      {"fmin_neg0_pos0", nir_atomic_op_fmin, 0x80000000u, 0x00000000u, true},
      {"fmin_pos0_neg0", nir_atomic_op_fmin, 0x00000000u, 0x80000000u, false},
      {"fmin_val_nan", nir_atomic_op_fmin, 0x3f800000u, 0x7fc00000u, true},
      {"fmin_old_nan", nir_atomic_op_fmin, 0x7fc00000u, 0x3f800000u, false},
      {"fmax_lose", nir_atomic_op_fmax, 0x40000000u, 0x3f800000u, true},
      {"fmax_win", nir_atomic_op_fmax, 0x3f800000u, 0x40000000u, false},
      {"fmax_pos0_neg0", nir_atomic_op_fmax, 0x00000000u, 0x80000000u, true},
      {"fmax_neg0_pos0", nir_atomic_op_fmax, 0x80000000u, 0x00000000u, false},
   };

   for (const auto &tc : f32_cases) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "%s", tc.name);
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_PRESERVE_FP32;

      nir_def *res = nir_global_atomic(&b, 32, nir_imm_int64(&b, 0x10000),
                                       nir_imm_int(&b, tc.val_bits),
                                       .atomic_op = tc.op);
      nir_store_global(&b, res, nir_imm_int64(&b, 0x20000), .align_mul = 4);

      ASSERT_TRUE(agx_nir_lower_atomics(b.shader, true)) << tc.name;
      nir_validate_shader(b.shader, tc.name);

      nir_phi_instr *loop_phi = find_loop_phi(b.shader);
      nir_if *first_if = find_first_loop_if(b.shader);
      ASSERT_NE(loop_phi, nullptr) << tc.name;
      ASSERT_NE(first_if, nullptr) << tc.name;

      nir_builder b2 = nir_builder_at(nir_after_phis(loop_phi->instr.block));
      nir_def_rewrite_uses(&loop_phi->def, nir_imm_int(&b2, tc.old_bits));
      NIR_PASS(_, b.shader, nir_opt_constant_folding);

      ASSERT_TRUE(nir_src_is_const(first_if->condition)) << tc.name;
      EXPECT_EQ(nir_src_as_bool(first_if->condition), tc.expect_early_break)
         << tc.name;
      ralloc_free(b.shader);
   }

   /* 2. 16-bit integer and float min/max no-op early-out before CAS. */
   struct U16Case {
      const char *name;
      nir_atomic_op op;
      uint32_t old_word;
      uint16_t val16;
      unsigned half_off;
      bool expect_early_break;
   } u16_cases[] = {
      {"umax16_lo_lose", nir_atomic_op_umax, 0x00010010u, 0x0008u, 0, true},
      {"umax16_lo_win", nir_atomic_op_umax, 0x00010010u, 0x0020u, 0, false},
      {"umin16_hi_lose", nir_atomic_op_umin, 0x0005ffffu, 0x0009u, 2, true},
      {"umin16_hi_win", nir_atomic_op_umin, 0x0005ffffu, 0x0002u, 2, false},
      {"imin16_lo_lose", nir_atomic_op_imin, 0x0000fff0u, 0x0001u, 0, true},
      {"imax16_hi_win", nir_atomic_op_imax, 0xfff00000u, 0x0001u, 2, false},
   };

   for (const auto &tc : u16_cases) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "%s", tc.name);
      nir_def *res = nir_global_atomic(&b, 16,
                                       nir_imm_int64(&b, 0x10000 + tc.half_off),
                                       nir_imm_intN_t(&b, tc.val16, 16),
                                       .atomic_op = tc.op);
      nir_store_global(&b, res, nir_imm_int64(&b, 0x20000), .align_mul = 2);

      ASSERT_TRUE(agx_nir_lower_atomics(b.shader, true)) << tc.name;
      nir_validate_shader(b.shader, tc.name);

      nir_phi_instr *loop_phi = find_loop_phi(b.shader);
      nir_if *first_if = find_first_loop_if(b.shader);
      ASSERT_NE(loop_phi, nullptr) << tc.name;
      ASSERT_NE(first_if, nullptr) << tc.name;

      nir_builder b2 = nir_builder_at(nir_after_phis(loop_phi->instr.block));
      nir_def_rewrite_uses(&loop_phi->def, nir_imm_int(&b2, tc.old_word));
      NIR_PASS(_, b.shader, nir_opt_constant_folding);

      ASSERT_TRUE(nir_src_is_const(first_if->condition)) << tc.name;
      EXPECT_EQ(nir_src_as_bool(first_if->condition), tc.expect_early_break)
         << tc.name;
      ralloc_free(b.shader);
   }
}
