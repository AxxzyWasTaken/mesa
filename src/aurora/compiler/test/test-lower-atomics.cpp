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
