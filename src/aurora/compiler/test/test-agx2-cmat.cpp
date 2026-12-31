/*
 * Copyright 2026 Joshua Warren
 * SPDX-License-Identifier: MIT
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gtest/gtest.h>

#include "agx_compiler.h"
#include "agx_test.h"

extern "C" {
#include "aurora/isa/disasm.h"
#include "compiler/nir/nir_builder.h"
#include "agx3_matrix_core.h"
#include "agx_nir.h"
}

namespace {

static const struct glsl_type *
make_cmat_type(enum glsl_base_type base, enum glsl_cmat_use use)
{
   struct glsl_cmat_description desc = {};
   desc.rows = 8;
   desc.cols = 8;
   desc.element_type = base;
   desc.scope = SCOPE_SUBGROUP;
   desc.use = use;
   return glsl_cmat_type(&desc);
}

static nir_shader *
build_cmat_muladd_shader(enum glsl_base_type a_type,
                         enum glsl_base_type c_type,
                         unsigned local_x,
                         nir_deref_instr **ptr_out = nullptr)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx2_cmat_test");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = local_x;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.workgroup_size_variable = false;

   nir_variable *va = nir_local_variable_create(
      b.impl, make_cmat_type(a_type, GLSL_CMAT_USE_A), "a");
   nir_variable *vb = nir_local_variable_create(
      b.impl, make_cmat_type(a_type, GLSL_CMAT_USE_B), "b");
   nir_variable *vc = nir_local_variable_create(
      b.impl, make_cmat_type(c_type, GLSL_CMAT_USE_ACCUMULATOR), "c");
   nir_variable *vd = nir_local_variable_create(
      b.impl, make_cmat_type(c_type, GLSL_CMAT_USE_ACCUMULATOR), "d");

   nir_deref_instr *da = nir_build_deref_var(&b, va);
   nir_deref_instr *db = nir_build_deref_var(&b, vb);
   nir_deref_instr *dc = nir_build_deref_var(&b, vc);
   nir_deref_instr *dd = nir_build_deref_var(&b, vd);

   nir_def *addr = nir_pack_64_2x32(
      &b, nir_load_preamble(&b, 2, 32));
   nir_deref_instr *ptr_a = nir_build_deref_cast(
      &b, addr, nir_var_mem_global, glsl_scalar_type(a_type),
      glsl_base_type_bit_size(a_type) / 8);
   nir_deref_instr *ptr_b = nir_build_deref_cast(
      &b, nir_iadd_imm(&b, addr, 256), nir_var_mem_global,
      glsl_scalar_type(a_type), glsl_base_type_bit_size(a_type) / 8);
   nir_deref_instr *ptr_c = nir_build_deref_cast(
      &b, nir_iadd_imm(&b, addr, 512), nir_var_mem_global,
      glsl_scalar_type(c_type), glsl_base_type_bit_size(c_type) / 8);
   nir_deref_instr *ptr_d = nir_build_deref_cast(
      &b, nir_iadd_imm(&b, addr, 1024), nir_var_mem_global,
      glsl_scalar_type(c_type), glsl_base_type_bit_size(c_type) / 8);
   if (ptr_out)
      *ptr_out = ptr_d;

   nir_def *stride = nir_imm_int(&b, 8);
   nir_cmat_load(&b, &da->def, &ptr_a->def, stride,
                 GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_load(&b, &db->def, &ptr_b->def, stride,
                 GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_load(&b, &dc->def, &ptr_c->def, stride,
                 GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_muladd(&b, &dd->def, &da->def, &db->def, &dc->def);
   nir_cmat_store(&b, &ptr_d->def, &dd->def, stride,
                  GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   return b.shader;
}

static bool
ranges_overlap(unsigned start_a, unsigned len_a, unsigned start_b, unsigned len_b)
{
   return start_a < start_b + len_b && start_b < start_a + len_a;
}

} /* namespace */

TEST(AGX2Cmat, LowerWidensBf16AndKeepsF16Accum)
{
   glsl_type_singleton_init_or_ref();

   struct Case {
      enum glsl_base_type ab;
      enum glsl_base_type c;
      nir_alu_type expect_src_type;
      unsigned expect_def_bits;
   } cases[] = {
      {GLSL_TYPE_FLOAT, GLSL_TYPE_FLOAT, nir_type_float32, 32},
      {GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT, nir_type_float16, 32},
      {GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT16, nir_type_float16, 16},
      {GLSL_TYPE_BFLOAT16, GLSL_TYPE_FLOAT, nir_type_float32, 32},
      {GLSL_TYPE_BFLOAT16, GLSL_TYPE_BFLOAT16, nir_type_float32, 32},
   };

   for (const auto &tc : cases) {
      nir_shader *nir = build_cmat_muladd_shader(tc.ab, tc.c, 32);
      ASSERT_TRUE(agx_nir_lower_cmat(nir, true, true, false, false));
      nir_validate_shader(nir, "after agx_nir_lower_cmat");

      unsigned muladds = 0;
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_cmat_muladd_agx)
                  continue;
               ++muladds;
               EXPECT_EQ(nir_intrinsic_src_type(intr), tc.expect_src_type);
               EXPECT_EQ(nir_intrinsic_src_type2(intr), tc.expect_src_type);
               EXPECT_EQ(intr->def.bit_size, tc.expect_def_bits);
               EXPECT_EQ(intr->def.num_components, 2u);
            }
         }
      }
      EXPECT_EQ(muladds, 1u);
      ralloc_free(nir);
   }

   glsl_type_singleton_decref();
}

TEST(AGX2Cmat, CompileAllAdvertised8x8Shapes)
{
   glsl_type_singleton_init_or_ref();

   struct Shape {
      enum glsl_base_type ab;
      enum glsl_base_type c;
      const char *expect_mnemonic;
   } shapes[] = {
      {GLSL_TYPE_FLOAT, GLSL_TYPE_FLOAT, "simd_matrix_fmadd32"},
      {GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT, "simd_matrix_fmadd32"},
      {GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT16, "simd_matrix_fmadd16"},
      {GLSL_TYPE_BFLOAT16, GLSL_TYPE_FLOAT, "simd_matrix_fmadd32"},
      {GLSL_TYPE_BFLOAT16, GLSL_TYPE_BFLOAT16, "simd_matrix_fmadd32"},
   };

   for (const auto &shape : shapes) {
      nir_shader *nir = build_cmat_muladd_shader(shape.ab, shape.c, 32);
      ASSERT_TRUE(agx_nir_lower_cmat(nir, true, true, false, false));
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
               nir_address_format_64bit_global);
      agx_preprocess_nir(nir);

      agx_shader_key key = {};
      key.dev.chip = AGX_CHIP_G13G;
      key.dev.encoding = AGX_ISA_ENCODING_AGX2;
      key.no_preamble = true;

      agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part));
      ASSERT_GT(part.info.main_size, 0u);

      char *disasm = nullptr;
      size_t disasm_len = 0;
      FILE *fp = open_memstream(&disasm, &disasm_len);
      ASSERT_NE(fp, nullptr);
      bool disasm_err = agx2_disassemble(
         static_cast<uint8_t *>(part.binary) + part.info.main_offset,
         part.info.main_size, fp);
      fclose(fp);
      EXPECT_FALSE(disasm_err);
      ASSERT_NE(disasm, nullptr);
      EXPECT_NE(strstr(disasm, shape.expect_mnemonic), nullptr) << disasm;

      free(disasm);
      free(part.binary);
      ralloc_free(nir);
   }

   glsl_type_singleton_decref();
}

TEST(AGX2Cmat, RANeverAliasesDestWithAOrB)
{
   for (enum agx_size size : {AGX_SIZE_32, AGX_SIZE_16}) {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX2;
      key.dev.chip = AGX_CHIP_G13G;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->nir = rzalloc(mem, nir_shader);
      b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
      b->shader->nir->info.workgroup_size[0] = 32;
      b->shader->nir->info.workgroup_size[1] = 1;
      b->shader->nir->info.workgroup_size[2] = 1;

      const unsigned step = size == AGX_SIZE_32 ? 4 : 2;
      agx_index phys_a = agx_register(0, size);
      phys_a.channels_m1 = 1;
      agx_index phys_b = agx_register(step, size);
      phys_b.channels_m1 = 1;
      agx_index phys_c = agx_register(2 * step, size);
      phys_c.channels_m1 = 1;

      agx_index va = agx_vec_temp(b->shader, size, 2);
      agx_index vb = agx_vec_temp(b->shader, size, 2);
      agx_index vc = agx_vec_temp(b->shader, size, 2);
      agx_preload_to(b, va, phys_a);
      agx_preload_to(b, vb, phys_b);
      agx_preload_to(b, vc, phys_c);

      agx_index dst = agx_vec_temp(b->shader, size, 2);
      if (size == AGX_SIZE_16)
         agx_simd_matrix_fmadd16_to(b, dst, va, vb, vc);
      else
         agx_simd_matrix_fmadd32_to(b, dst, va, vb, vc);
      agx_unit_test(b, dst);

      agx_ra(b->shader);
      ASSERT_FALSE(b->shader->ra_failed);

      unsigned found = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op != AGX_OPCODE_SIMD_MATRIX_FMADD32 &&
             I->op != AGX_OPCODE_SIMD_MATRIX_FMADD16)
            continue;
         ++found;
         unsigned d_start = I->dest[0].value;
         unsigned d_len = agx_index_size_16(I->dest[0]);
         unsigned a_start = I->src[0].value;
         unsigned a_len = agx_index_size_16(I->src[0]);
         unsigned b_start = I->src[1].value;
         unsigned b_len = agx_index_size_16(I->src[1]);
         EXPECT_FALSE(ranges_overlap(d_start, d_len, a_start, a_len));
         EXPECT_FALSE(ranges_overlap(d_start, d_len, b_start, b_len));
      }
      EXPECT_EQ(found, 1u);
      ralloc_free(mem);
   }
}

TEST(AGX2Cmat, SoftwareFallbackPartialSubgroupPSBAndBf16)
{
   glsl_type_singleton_init_or_ref();

   nir_shader *nir = build_cmat_muladd_shader(
      GLSL_TYPE_BFLOAT16, GLSL_TYPE_BFLOAT16, 16);
   ASSERT_TRUE(agx_nir_lower_cmat_sw(nir, false));
   nir_validate_shader(nir, "after agx_nir_lower_cmat_sw");

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);
   NIR_PASS(_, nir, nir_lower_compute_system_values, NULL);
   agx_preprocess_nir(nir);

   agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G13G;
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.no_preamble = true;
   key.has_scratch = true;

   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part));
   ASSERT_GT(part.info.main_size, 0u);

   char *disasm = nullptr;
   size_t disasm_len = 0;
   FILE *fp = open_memstream(&disasm, &disasm_len);
   ASSERT_NE(fp, nullptr);
   bool disasm_err = agx2_disassemble(
      static_cast<uint8_t *>(part.binary) + part.info.main_offset,
      part.info.main_size, fp);
   fclose(fp);
   EXPECT_FALSE(disasm_err);
   ASSERT_NE(disasm, nullptr);
   EXPECT_EQ(strstr(disasm, "simd_matrix_fmadd"), nullptr) << disasm;

   free(disasm);
   free(part.binary);
   ralloc_free(nir);
   glsl_type_singleton_decref();
}

static nir_shader *
build_cmat_ssbo_load_store_shader(unsigned rows, unsigned cols,
                                  enum glsl_base_type base,
                                  enum glsl_cmat_use use,
                                  unsigned local_x)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cmat_ssbo_robust_test");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = local_x;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.workgroup_size_variable = false;

   struct glsl_cmat_description desc = {};
   desc.rows = rows;
   desc.cols = cols;
   desc.element_type = base;
   desc.scope = SCOPE_SUBGROUP;
   desc.use = use;

   nir_variable *mat =
      nir_local_variable_create(b.impl, glsl_cmat_type(&desc), "mat");
   nir_deref_instr *dmat = nir_build_deref_var(&b, mat);

   /* 64bit_bounded_global SSBO addresses (base_lo, base_hi, size, offset). */
   nir_def *in_addr = nir_load_preamble(&b, 4, 32, .base = 0);
   nir_def *out_addr = nir_load_preamble(&b, 4, 32, .base = 4);
   nir_def *stride = nir_load_preamble(&b, 1, 32, .base = 8);

   /* Use a 4-byte-aligned element pointer so the non-robust 16x16 FP16 row-major
    * A load takes the 32-bit word-packing fast path. */
   nir_deref_instr *in_ptr = nir_build_deref_cast_with_alignment(
      &b, in_addr, nir_var_mem_ssbo, glsl_vector_type(base, 2),
      2 * (glsl_base_type_bit_size(base) / 8), 4, 0);
   nir_deref_instr *out_ptr = nir_build_deref_cast_with_alignment(
      &b, out_addr, nir_var_mem_ssbo, glsl_scalar_type(base),
      glsl_base_type_bit_size(base) / 8, glsl_base_type_bit_size(base) / 8, 0);

   nir_cmat_load(&b, &dmat->def, &in_ptr->def, stride,
                 .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_store(&b, &out_ptr->def, &dmat->def, stride,
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   return b.shader;
}

TEST(AGX2Cmat, RobustSSBOSkipsWordPackingAndGuardsOverflow)
{
   glsl_type_singleton_init_or_ref();

   /* Robust mode: scalar 16-bit element loads + 64-bit offset overflow guard. */
   nir_shader *robust = build_cmat_ssbo_load_store_shader(
      16, 16, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_A, 32);
   ASSERT_TRUE(agx_nir_lower_cmat(robust, false, false, true, true));
   nir_validate_shader(robust, "after agx_nir_lower_cmat robust");

   unsigned deref_offsets = 0;
   nir_foreach_function_impl(impl, robust) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_deref_buffer_offset)
               ++deref_offsets;
            if (intr->intrinsic == nir_intrinsic_load_deref) {
               nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
               if (nir_deref_mode_is(d, nir_var_mem_ssbo)) {
                  EXPECT_EQ(intr->def.num_components, 1u);
                  EXPECT_EQ(intr->def.bit_size, 16u);
               }
            }
         }
      }
   }
   EXPECT_GT(deref_offsets, 0u);

   NIR_PASS(_, robust, nir_lower_explicit_io, nir_var_mem_ssbo,
            nir_address_format_64bit_bounded_global);
   nir_validate_shader(robust, "after explicit io robust");

   unsigned bounded_loads = 0;
   nir_foreach_function_impl(impl, robust) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global_bounded) {
               ++bounded_loads;
               EXPECT_EQ(intr->def.num_components, 1u);
               EXPECT_EQ(intr->def.bit_size, 16u);
            }
         }
      }
   }
   EXPECT_EQ(bounded_loads, 8u);
   ralloc_free(robust);

   /* Pipeline storage-buffer robustness active (64bit_bounded_global SSBO),
    * but cooperativeMatrixRobustBufferAccess feature off (robust_ssbo=false):
    * keeps the 32-bit word-packing fast path with zero deref_buffer_offset
    * overhead and lowers cleanly through bounded explicit IO. */
   nir_shader *fast = build_cmat_ssbo_load_store_shader(
      16, 16, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_A, 32);
   ASSERT_TRUE(agx_nir_lower_cmat(fast, false, false, true, false));
   nir_validate_shader(fast, "after agx_nir_lower_cmat fast");

   unsigned fast_deref_offsets = 0;
   unsigned packed_word_loads = 0;
   nir_foreach_function_impl(impl, fast) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_deref_buffer_offset)
               ++fast_deref_offsets;
            if (intr->intrinsic == nir_intrinsic_load_deref) {
               nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
               if (nir_deref_mode_is(d, nir_var_mem_ssbo) &&
                   intr->def.bit_size == 32 &&
                   intr->def.num_components == 4)
                  ++packed_word_loads;
            }
         }
      }
   }
   EXPECT_EQ(fast_deref_offsets, 0u);
   EXPECT_EQ(packed_word_loads, 2u);

   NIR_PASS(_, fast, nir_lower_explicit_io, nir_var_mem_ssbo,
            nir_address_format_64bit_bounded_global);
   nir_validate_shader(fast, "after explicit io robust-but-feature-off");

   unsigned fast_bounded_u32_loads = 0;
   nir_foreach_function_impl(impl, fast) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global_bounded) {
               EXPECT_EQ(intr->def.bit_size, 32u);
               ++fast_bounded_u32_loads;
            }
         }
      }
   }
   EXPECT_GT(fast_bounded_u32_loads, 0u);
   ralloc_free(fast);

   glsl_type_singleton_decref();
}

/* Without the 16x16 GEMM (four 8x8 tiles), robust access still bounds-checks
 * each element: scalar 16-bit loads and stores behind the overflow guard. */
TEST(AGX2Cmat, RobustSSBOTiled16LoadsScalar)
{
   glsl_type_singleton_init_or_ref();

   nir_shader *nir = build_cmat_ssbo_load_store_shader(
      16, 16, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_A, 32);
   ASSERT_TRUE(agx_nir_lower_cmat(nir, true, false, false, true));
   nir_validate_shader(nir, "after agx_nir_lower_cmat robust tiled16");

   unsigned deref_offsets = 0, stores = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_deref_buffer_offset)
               ++deref_offsets;
            if (intr->intrinsic == nir_intrinsic_store_deref &&
                nir_deref_mode_is(nir_src_as_deref(intr->src[0]),
                                  nir_var_mem_ssbo)) {
               ++stores;
               EXPECT_EQ(intr->src[1].ssa->num_components, 1u);
            }
         }
      }
   }
   EXPECT_EQ(deref_offsets, 16u);
   EXPECT_EQ(stores, 8u);

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo,
            nir_address_format_64bit_bounded_global);
   nir_validate_shader(nir, "after explicit io robust tiled16");

   unsigned loads = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_global_bounded) {
               ++loads;
               EXPECT_EQ(nir_instr_as_intrinsic(instr)->def.num_components, 1u);
               EXPECT_EQ(nir_instr_as_intrinsic(instr)->def.bit_size, 16u);
            }
         }
      }
   }
   EXPECT_EQ(loads, 8u);
   ralloc_free(nir);

   glsl_type_singleton_decref();
}

TEST(AGX2Cmat, SoftwareFallbackRobustSSBOGuardsOverflow)
{
   glsl_type_singleton_init_or_ref();

   nir_shader *nir = build_cmat_ssbo_load_store_shader(
      8, 8, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_ACCUMULATOR, 16);
   ASSERT_TRUE(agx_nir_lower_cmat_sw(nir, true));
   nir_validate_shader(nir, "after agx_nir_lower_cmat_sw robust");

   unsigned deref_offsets = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_deref_buffer_offset)
               ++deref_offsets;
         }
      }
   }
   EXPECT_GT(deref_offsets, 0u);

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo,
            nir_address_format_64bit_bounded_global);
   nir_validate_shader(nir, "after explicit io cmat_sw robust");

   unsigned bounded_loads = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global_bounded) {
               ++bounded_loads;
               EXPECT_EQ(intr->def.num_components, 1u);
               EXPECT_EQ(intr->def.bit_size, 16u);
            }
         }
      }
   }
   EXPECT_EQ(bounded_loads, 64u);

   ralloc_free(nir);
   glsl_type_singleton_decref();
}

static unsigned
count_alu_op(const nir_shader *nir, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               ++n;
         }
      }
   }
   return n;
}

TEST(AGX2Cmat, SoftwareConvertHonorsSignedMask)
{
   glsl_type_singleton_init_or_ref();

   struct Case {
      enum glsl_base_type src_base;
      enum glsl_base_type dst_base;
      nir_cmat_signed signed_mask;
      nir_op expect_op;
      nir_op forbid_op;
   } cases[] = {
      /* OpConvertSToF on signless uint matrix */
      {GLSL_TYPE_UINT, GLSL_TYPE_FLOAT, NIR_CMAT_A_SIGNED, nir_op_i2f32,
       nir_op_u2f32},
      /* OpConvertUToF on signless int matrix */
      {GLSL_TYPE_INT, GLSL_TYPE_FLOAT, (nir_cmat_signed)0, nir_op_u2f32,
       nir_op_i2f32},
      /* OpConvertFToS into signless uint matrix */
      {GLSL_TYPE_FLOAT, GLSL_TYPE_UINT, NIR_CMAT_RESULT_SIGNED, nir_op_f2i32,
       nir_op_f2u32},
      /* OpConvertFToU into signless int matrix */
      {GLSL_TYPE_FLOAT, GLSL_TYPE_INT, (nir_cmat_signed)0, nir_op_f2u32,
       nir_op_f2i32},
      /* OpSConvert widening signless uint8 -> uint32 */
      {GLSL_TYPE_UINT8, GLSL_TYPE_UINT,
       (nir_cmat_signed)(NIR_CMAT_A_SIGNED | NIR_CMAT_RESULT_SIGNED),
       nir_op_i2i32, nir_op_u2u32},
      /* OpUConvert widening signless int8 -> int32 */
      {GLSL_TYPE_INT8, GLSL_TYPE_INT, (nir_cmat_signed)0, nir_op_u2u32,
       nir_op_i2i32},
   };

   for (const auto &tc : cases) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cmat_sw_convert_signed");
      b.shader->info.cs.has_cooperative_matrix = true;
      b.shader->info.workgroup_size[0] = 16;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_variable *vs = nir_local_variable_create(
         b.impl, make_cmat_type(tc.src_base, GLSL_CMAT_USE_ACCUMULATOR), "s");
      nir_variable *vd = nir_local_variable_create(
         b.impl, make_cmat_type(tc.dst_base, GLSL_CMAT_USE_ACCUMULATOR), "d");
      nir_deref_instr *ds = nir_build_deref_var(&b, vs);
      nir_deref_instr *dd = nir_build_deref_var(&b, vd);

      nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
      nir_deref_instr *ptr_s = nir_build_deref_cast(
         &b, addr, nir_var_mem_global, glsl_scalar_type(tc.src_base),
         glsl_base_type_bit_size(tc.src_base) / 8);
      nir_deref_instr *ptr_d = nir_build_deref_cast(
         &b, nir_iadd_imm(&b, addr, 512), nir_var_mem_global,
         glsl_scalar_type(tc.dst_base),
         glsl_base_type_bit_size(tc.dst_base) / 8);

      nir_def *stride = nir_imm_int(&b, 8);
      nir_cmat_load(&b, &ds->def, &ptr_s->def, stride,
                    GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_convert(&b, &dd->def, &ds->def, .saturate = false,
                       .cmat_signed_mask = tc.signed_mask);
      nir_cmat_store(&b, &ptr_d->def, &dd->def, stride,
                     GLSL_MATRIX_LAYOUT_ROW_MAJOR);

      ASSERT_TRUE(agx_nir_lower_cmat_sw(b.shader, false));
      nir_validate_shader(b.shader, "cmat_sw_convert_signed");

      EXPECT_EQ(count_alu_op(b.shader, tc.expect_op), 64u);
      EXPECT_EQ(count_alu_op(b.shader, tc.forbid_op), 0u);
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}

TEST(AGX2Cmat, SoftwareMulAddHonorsSignedMaskAndSaturate)
{
   glsl_type_singleton_init_or_ref();

   /* 1. Mixed signed A (int8 via signless uint8 + NIR_CMAT_A_SIGNED),
    * unsigned B (uint8), signed saturating int32 accumulator. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cmat_sw_muladd_mixed_sat");
      b.shader->info.cs.has_cooperative_matrix = true;
      b.shader->info.workgroup_size[0] = 16;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_variable *va = nir_local_variable_create(
         b.impl, make_cmat_type(GLSL_TYPE_UINT8, GLSL_CMAT_USE_A), "a");
      nir_variable *vb = nir_local_variable_create(
         b.impl, make_cmat_type(GLSL_TYPE_UINT8, GLSL_CMAT_USE_B), "b");
      nir_variable *vc = nir_local_variable_create(
         b.impl, make_cmat_type(GLSL_TYPE_UINT, GLSL_CMAT_USE_ACCUMULATOR), "c");
      nir_variable *vd = nir_local_variable_create(
         b.impl, make_cmat_type(GLSL_TYPE_UINT, GLSL_CMAT_USE_ACCUMULATOR), "d");

      nir_deref_instr *da = nir_build_deref_var(&b, va);
      nir_deref_instr *db = nir_build_deref_var(&b, vb);
      nir_deref_instr *dc = nir_build_deref_var(&b, vc);
      nir_deref_instr *dd = nir_build_deref_var(&b, vd);

      nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
      nir_deref_instr *ptr_a = nir_build_deref_cast(
         &b, addr, nir_var_mem_global, glsl_uint8_t_type(), 1);
      nir_deref_instr *ptr_b = nir_build_deref_cast(
         &b, nir_iadd_imm(&b, addr, 256), nir_var_mem_global,
         glsl_uint8_t_type(), 1);
      nir_deref_instr *ptr_c = nir_build_deref_cast(
         &b, nir_iadd_imm(&b, addr, 512), nir_var_mem_global,
         glsl_uint_type(), 4);
      nir_deref_instr *ptr_d = nir_build_deref_cast(
         &b, nir_iadd_imm(&b, addr, 1024), nir_var_mem_global,
         glsl_uint_type(), 4);

      nir_def *stride = nir_imm_int(&b, 8);
      nir_cmat_load(&b, &da->def, &ptr_a->def, stride,
                    GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_load(&b, &db->def, &ptr_b->def, stride,
                    GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_load(&b, &dc->def, &ptr_c->def, stride,
                    GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_muladd(
         &b, &dd->def, &da->def, &db->def, &dc->def, .saturate = true,
         .cmat_signed_mask = (nir_cmat_signed)(NIR_CMAT_A_SIGNED |
                                               NIR_CMAT_C_SIGNED |
                                               NIR_CMAT_RESULT_SIGNED));
      nir_cmat_store(&b, &ptr_d->def, &dd->def, stride,
                     GLSL_MATRIX_LAYOUT_ROW_MAJOR);

      ASSERT_TRUE(agx_nir_lower_cmat_sw(b.shader, false));
      nir_validate_shader(b.shader, "cmat_sw_muladd_mixed_sat");

      /* 64 elements of A sign-extended (i2i32), 64 elements of B zero-extended
       * (u2u32), and 8*8*8 = 512 signed saturating accumulations (iadd_sat). */
      EXPECT_EQ(count_alu_op(b.shader, nir_op_i2i32), 64u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_u2u32), 64u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_iadd_sat), 512u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_uadd_sat), 0u);
      ralloc_free(b.shader);
   }

   /* 2. Unsigned saturating uint8 * uint8 + uint32 -> uint32 (using signless
    * int8/int32 matrices with (nir_cmat_signed)0) must zero-extend both
    * inputs and emit uadd_sat. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cmat_sw_muladd_unsig_sat");
      b.shader->info.cs.has_cooperative_matrix = true;
      b.shader->info.workgroup_size[0] = 16;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_variable *va = nir_local_variable_create(
         b.impl, make_cmat_type(GLSL_TYPE_INT8, GLSL_CMAT_USE_A), "a");
      nir_variable *vb = nir_local_variable_create(
         b.impl, make_cmat_type(GLSL_TYPE_INT8, GLSL_CMAT_USE_B), "b");
      nir_variable *vc = nir_local_variable_create(
         b.impl, make_cmat_type(GLSL_TYPE_INT, GLSL_CMAT_USE_ACCUMULATOR), "c");
      nir_variable *vd = nir_local_variable_create(
         b.impl, make_cmat_type(GLSL_TYPE_INT, GLSL_CMAT_USE_ACCUMULATOR), "d");

      nir_deref_instr *da = nir_build_deref_var(&b, va);
      nir_deref_instr *db = nir_build_deref_var(&b, vb);
      nir_deref_instr *dc = nir_build_deref_var(&b, vc);
      nir_deref_instr *dd = nir_build_deref_var(&b, vd);

      nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
      nir_deref_instr *ptr_a = nir_build_deref_cast(
         &b, addr, nir_var_mem_global, glsl_int8_t_type(), 1);
      nir_deref_instr *ptr_b = nir_build_deref_cast(
         &b, nir_iadd_imm(&b, addr, 256), nir_var_mem_global,
         glsl_int8_t_type(), 1);
      nir_deref_instr *ptr_c = nir_build_deref_cast(
         &b, nir_iadd_imm(&b, addr, 512), nir_var_mem_global,
         glsl_int_type(), 4);
      nir_deref_instr *ptr_d = nir_build_deref_cast(
         &b, nir_iadd_imm(&b, addr, 1024), nir_var_mem_global,
         glsl_int_type(), 4);

      nir_def *stride = nir_imm_int(&b, 8);
      nir_cmat_load(&b, &da->def, &ptr_a->def, stride,
                    GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_load(&b, &db->def, &ptr_b->def, stride,
                    GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_load(&b, &dc->def, &ptr_c->def, stride,
                    GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_muladd(&b, &dd->def, &da->def, &db->def, &dc->def,
                      .saturate = true,
                      .cmat_signed_mask = (nir_cmat_signed)0);
      nir_cmat_store(&b, &ptr_d->def, &dd->def, stride,
                     GLSL_MATRIX_LAYOUT_ROW_MAJOR);

      ASSERT_TRUE(agx_nir_lower_cmat_sw(b.shader, false));
      nir_validate_shader(b.shader, "cmat_sw_muladd_unsig_sat");

      EXPECT_EQ(count_alu_op(b.shader, nir_op_i2i32), 0u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_u2u32), 128u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_uadd_sat), 512u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_iadd_sat), 0u);
      ralloc_free(b.shader);
   }

   /* 3. Non-saturating signed muladd still honors signedness without emitting
    * saturating adds. */
   {
      nir_shader *nir = build_cmat_muladd_shader(GLSL_TYPE_UINT8,
                                                 GLSL_TYPE_UINT, 16);
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_cmat_muladd) {
                  nir_intrinsic_set_cmat_signed_mask(
                     nir_instr_as_intrinsic(instr),
                     (nir_cmat_signed)(NIR_CMAT_A_SIGNED | NIR_CMAT_B_SIGNED |
                                       NIR_CMAT_C_SIGNED |
                                       NIR_CMAT_RESULT_SIGNED));
               }
            }
         }
      }

      ASSERT_TRUE(agx_nir_lower_cmat_sw(nir, false));
      nir_validate_shader(nir, "cmat_sw_muladd_signed_wrap");

      EXPECT_EQ(count_alu_op(nir, nir_op_i2i32), 128u);
      EXPECT_EQ(count_alu_op(nir, nir_op_u2u32), 0u);
      EXPECT_EQ(count_alu_op(nir, nir_op_iadd_sat), 0u);
      EXPECT_EQ(count_alu_op(nir, nir_op_uadd_sat), 0u);
      ralloc_free(nir);
   }

   glsl_type_singleton_decref();
}

static uint64_t
eval_cmat_sw_muladd_1x1(enum glsl_base_type a_base,
                        enum glsl_base_type b_base,
                        enum glsl_base_type c_base,
                        enum glsl_base_type d_base,
                        nir_cmat_signed signed_mask,
                        bool sat,
                        unsigned k,
                        uint64_t a_raw,
                        uint64_t b_raw,
                        uint64_t c_raw,
                        nir_shader **out_shader = nullptr)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cmat_sw_muladd_eval");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = 16;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   struct glsl_cmat_description da_desc = {};
   da_desc.rows = 1;
   da_desc.cols = k;
   da_desc.element_type = a_base;
   da_desc.scope = SCOPE_SUBGROUP;
   da_desc.use = GLSL_CMAT_USE_A;

   struct glsl_cmat_description db_desc = {};
   db_desc.rows = k;
   db_desc.cols = 1;
   db_desc.element_type = b_base;
   db_desc.scope = SCOPE_SUBGROUP;
   db_desc.use = GLSL_CMAT_USE_B;

   struct glsl_cmat_description dc_desc = {};
   dc_desc.rows = 1;
   dc_desc.cols = 1;
   dc_desc.element_type = c_base;
   dc_desc.scope = SCOPE_SUBGROUP;
   dc_desc.use = GLSL_CMAT_USE_ACCUMULATOR;

   struct glsl_cmat_description dd_desc = {};
   dd_desc.rows = 1;
   dd_desc.cols = 1;
   dd_desc.element_type = d_base;
   dd_desc.scope = SCOPE_SUBGROUP;
   dd_desc.use = GLSL_CMAT_USE_ACCUMULATOR;

   nir_variable *va =
      nir_local_variable_create(b.impl, glsl_cmat_type(&da_desc), "a");
   nir_variable *vb =
      nir_local_variable_create(b.impl, glsl_cmat_type(&db_desc), "b");
   nir_variable *vc =
      nir_local_variable_create(b.impl, glsl_cmat_type(&dc_desc), "c");
   nir_variable *vd =
      nir_local_variable_create(b.impl, glsl_cmat_type(&dd_desc), "d");

   nir_deref_instr *da = nir_build_deref_var(&b, va);
   nir_deref_instr *db = nir_build_deref_var(&b, vb);
   nir_deref_instr *dc = nir_build_deref_var(&b, vc);
   nir_deref_instr *dd = nir_build_deref_var(&b, vd);

   nir_cmat_construct(
      &b, &da->def, nir_imm_intN_t(&b, a_raw, glsl_base_type_bit_size(a_base)));
   nir_cmat_construct(
      &b, &db->def, nir_imm_intN_t(&b, b_raw, glsl_base_type_bit_size(b_base)));
   nir_cmat_construct(
      &b, &dc->def, nir_imm_intN_t(&b, c_raw, glsl_base_type_bit_size(c_base)));
   nir_cmat_muladd(&b, &dd->def, &da->def, &db->def, &dc->def, .saturate = sat,
                   .cmat_signed_mask = signed_mask);

   nir_def *elem = nir_cmat_extract(
      &b, glsl_base_type_bit_size(d_base), &dd->def, nir_imm_int(&b, 0));
   nir_store_global(&b, elem, nir_imm_int64(&b, 0x10000),
                    .align_mul = glsl_base_type_bit_size(d_base) / 8);

   EXPECT_TRUE(agx_nir_lower_cmat_sw(b.shader, false));
   nir_validate_shader(b.shader, "cmat_sw_muladd_eval");

   if (out_shader) {
      *out_shader = nir_shader_clone(nullptr, b.shader);
   }

   /* Replace the dynamic extract index with constant 0 so vars-to-SSA and
    * constant folding evaluate element 0 directly through the lowered ALU. */
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            if (deref->deref_type == nir_deref_type_array &&
                !nir_src_is_const(deref->arr.index)) {
               nir_builder b2 = nir_builder_at(nir_before_instr(instr));
               nir_src_rewrite(&deref->arr.index, nir_imm_int(&b2, 0));
            }
         }
      }
   }

   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_copy_prop);

   /* Fold uniform-constant shuffles emitted by gather_elem(). */
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_shuffle &&
                nir_src_is_const(intr->src[0])) {
               nir_def_replace(&intr->def, intr->src[0].ssa);
            }
         }
      }
   }

   NIR_PASS(_, b.shader, nir_opt_constant_folding);

   uint64_t result = 0;
   bool found_const = false;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_global) {
               EXPECT_TRUE(nir_src_is_const(intr->src[0]));
               if (nir_src_is_const(intr->src[0])) {
                  result = nir_src_as_uint(intr->src[0]);
                  found_const = true;
               }
            }
         }
      }
   }
   EXPECT_TRUE(found_const);
   ralloc_free(b.shader);
   return result;
}

TEST(AGX2Cmat, SoftwareMulAddSaturateEdgeCases)
{
   glsl_type_singleton_init_or_ref();

   /* 1. SINT8 * UINT8 + UINT32 -> UINT32 (sat=true): signed negative product
    * must clamp to 0 (and not wrap via uadd_sat to UINT32_MAX). */
   {
      nir_shader *lowered = nullptr;
      uint64_t res = eval_cmat_sw_muladd_1x1(
         GLSL_TYPE_UINT8, GLSL_TYPE_UINT8, GLSL_TYPE_UINT, GLSL_TYPE_UINT,
         NIR_CMAT_A_SIGNED, true, 1, (uint8_t)-1, 1, 0, &lowered);
      EXPECT_EQ(res, 0u);
      ASSERT_NE(lowered, nullptr);
      EXPECT_EQ(count_alu_op(lowered, nir_op_uadd_sat), 0u);
      EXPECT_GT(count_alu_op(lowered, nir_op_imax), 0u);
      ralloc_free(lowered);

      /* Positive accumulator minus small negative product stays exact. */
      EXPECT_EQ(eval_cmat_sw_muladd_1x1(
                   GLSL_TYPE_UINT8, GLSL_TYPE_UINT8, GLSL_TYPE_UINT,
                   GLSL_TYPE_UINT, NIR_CMAT_A_SIGNED, true, 1, (uint8_t)-1, 1,
                   5),
                4u);
      /* Upper saturation still clamps to UINT32_MAX. */
      EXPECT_EQ(eval_cmat_sw_muladd_1x1(
                   GLSL_TYPE_UINT8, GLSL_TYPE_UINT8, GLSL_TYPE_UINT,
                   GLSL_TYPE_UINT, NIR_CMAT_A_SIGNED, true, 1, 10, 10,
                   UINT32_MAX - 5),
                UINT32_MAX);
   }

   /* 2. SINT16 * SINT16 + UINT16 -> UINT16 (sat=true): negative product clamps
    * to 0; large positive (-1000)*(-1000) clamps to UINT16_MAX. */
   {
      nir_shader *lowered = nullptr;
      uint64_t res_neg = eval_cmat_sw_muladd_1x1(
         GLSL_TYPE_UINT16, GLSL_TYPE_UINT16, GLSL_TYPE_UINT16, GLSL_TYPE_UINT16,
         (nir_cmat_signed)(NIR_CMAT_A_SIGNED | NIR_CMAT_B_SIGNED), true, 1,
         (uint16_t)-1000, 1000, 5, &lowered);
      EXPECT_EQ(res_neg, 0u);
      ASSERT_NE(lowered, nullptr);
      EXPECT_EQ(count_alu_op(lowered, nir_op_uadd_sat), 0u);
      EXPECT_GT(count_alu_op(lowered, nir_op_imax), 0u);
      ralloc_free(lowered);

      uint64_t res_pos = eval_cmat_sw_muladd_1x1(
         GLSL_TYPE_UINT16, GLSL_TYPE_UINT16, GLSL_TYPE_UINT16, GLSL_TYPE_UINT16,
         (nir_cmat_signed)(NIR_CMAT_A_SIGNED | NIR_CMAT_B_SIGNED), true, 1,
         (uint16_t)-1000, (uint16_t)-1000, 0);
      EXPECT_EQ(res_pos, UINT16_MAX);
   }

   /* 3. UINT32 * UINT32 + SINT32 -> SINT32 (sat=true): unsigned 64-bit product
    * >= 2^63 must clamp unsigned before signed add and saturate to INT32_MAX,
    * NOT wrap negative to INT32_MIN. */
   {
      nir_shader *lowered = nullptr;
      uint64_t res = eval_cmat_sw_muladd_1x1(
         GLSL_TYPE_UINT, GLSL_TYPE_UINT, GLSL_TYPE_UINT, GLSL_TYPE_UINT,
         (nir_cmat_signed)(NIR_CMAT_C_SIGNED | NIR_CMAT_RESULT_SIGNED), true, 1,
         UINT32_MAX, UINT32_MAX, (uint32_t)INT32_MIN, &lowered);
      EXPECT_EQ((int32_t)res, INT32_MAX);
      ASSERT_NE(lowered, nullptr);
      EXPECT_GT(count_alu_op(lowered, nir_op_umin), 0u);
      ralloc_free(lowered);

      /* Smaller product that does not overflow INT32 stays exact. */
      uint64_t res_exact = eval_cmat_sw_muladd_1x1(
         GLSL_TYPE_UINT, GLSL_TYPE_UINT, GLSL_TYPE_UINT, GLSL_TYPE_UINT,
         (nir_cmat_signed)(NIR_CMAT_C_SIGNED | NIR_CMAT_RESULT_SIGNED), true, 1,
         100, 200, (uint32_t)-500);
      EXPECT_EQ((int32_t)res_exact, 19500);
   }

   /* 4. Mismatched c_type vs d_type (UINT32 C -> SINT32 D, and SINT32 C ->
    * UINT32 D, sat=true): initial accumulator must saturate to d_type range
    * rather than wrapping via cmat_convert_elem(..., false). */
   {
      /* UINT32(0xffffffff) C + 0*0 -> SINT32 must clamp to INT32_MAX. */
      uint64_t u_to_s = eval_cmat_sw_muladd_1x1(
         GLSL_TYPE_UINT8, GLSL_TYPE_UINT8, GLSL_TYPE_UINT, GLSL_TYPE_UINT,
         (nir_cmat_signed)(NIR_CMAT_A_SIGNED | NIR_CMAT_B_SIGNED |
                           NIR_CMAT_RESULT_SIGNED),
         true, 1, 0, 0, UINT32_MAX);
      EXPECT_EQ((int32_t)u_to_s, INT32_MAX);

      /* SINT32(-5) C + 0*0 -> UINT32 must clamp to 0. */
      uint64_t s_to_u = eval_cmat_sw_muladd_1x1(
         GLSL_TYPE_UINT8, GLSL_TYPE_UINT8, GLSL_TYPE_UINT, GLSL_TYPE_UINT,
         NIR_CMAT_C_SIGNED, true, 1, 0, 0, (uint32_t)-5);
      EXPECT_EQ(s_to_u, 0u);

      /* Mismatched bit size + signedness: UINT32(0xffffffff) C -> SINT16 D
       * must clamp to INT16_MAX, and SINT8(-1) * UINT8(1) + UINT16(0) ->
       * UINT16 must clamp to 0. */
      uint64_t u32_to_s16 = eval_cmat_sw_muladd_1x1(
         GLSL_TYPE_UINT8, GLSL_TYPE_UINT8, GLSL_TYPE_UINT, GLSL_TYPE_UINT16,
         (nir_cmat_signed)(NIR_CMAT_A_SIGNED | NIR_CMAT_B_SIGNED |
                           NIR_CMAT_RESULT_SIGNED),
         true, 1, 0, 0, UINT32_MAX);
      EXPECT_EQ((int16_t)u32_to_s16, INT16_MAX);

      uint64_t s8_u8_u16 = eval_cmat_sw_muladd_1x1(
         GLSL_TYPE_UINT8, GLSL_TYPE_UINT8, GLSL_TYPE_UINT16, GLSL_TYPE_UINT16,
         NIR_CMAT_A_SIGNED, true, 1, (uint8_t)-1, 1, 0);
      EXPECT_EQ(s8_u8_u16, 0u);

      /* 64-bit saturating SINT64 * SINT64 + SINT64 -> SINT64: no shift UB and
       * overflows clamp to INT64_MAX / INT64_MIN. */
      uint64_t s64_pos = eval_cmat_sw_muladd_1x1(
         GLSL_TYPE_UINT64, GLSL_TYPE_UINT64, GLSL_TYPE_UINT64, GLSL_TYPE_UINT64,
         (nir_cmat_signed)(NIR_CMAT_A_SIGNED | NIR_CMAT_B_SIGNED |
                           NIR_CMAT_C_SIGNED | NIR_CMAT_RESULT_SIGNED),
         true, 1, (uint64_t)INT64_MIN, (uint64_t)INT64_MIN,
         (uint64_t)INT64_MIN);
      EXPECT_EQ((int64_t)s64_pos, INT64_MAX);

      uint64_t s64_neg = eval_cmat_sw_muladd_1x1(
         GLSL_TYPE_UINT64, GLSL_TYPE_UINT64, GLSL_TYPE_UINT64, GLSL_TYPE_UINT64,
         (nir_cmat_signed)(NIR_CMAT_A_SIGNED | NIR_CMAT_B_SIGNED |
                           NIR_CMAT_C_SIGNED | NIR_CMAT_RESULT_SIGNED),
         true, 1, (uint64_t)INT64_MIN, 2, 100);
      EXPECT_EQ((int64_t)s64_neg, INT64_MIN);
   }

   glsl_type_singleton_decref();
}

namespace {

static nir_def *
cmat16_var(nir_builder *b, enum glsl_base_type type, enum glsl_cmat_use use)
{
   struct glsl_cmat_description desc = {};
   desc.rows = 16;
   desc.cols = 16;
   desc.element_type = type;
   desc.scope = SCOPE_SUBGROUP;
   desc.use = use;
   return &nir_build_deref_var(
              b, nir_local_variable_create(b->impl, glsl_cmat_type(&desc), "m"))
              ->def;
}

/* Loads A (row-major) and B, and stores their product. Returns A. */
static nir_def *
build_cmat16_product(nir_builder *b, enum glsl_base_type ab,
                     enum glsl_base_type c, enum glsl_matrix_layout b_layout,
                     bool saturate, unsigned offset)
{
   nir_def *addr = nir_iadd_imm(
      b, nir_pack_64_2x32(b, nir_load_preamble(b, 2, 32)), offset);
   auto pointer = [&](enum glsl_base_type type, unsigned offs) {
      return &nir_build_deref_cast(b, nir_iadd_imm(b, addr, offs),
                                   nir_var_mem_global, glsl_scalar_type(type),
                                   glsl_base_type_bit_size(type) / 8)
                 ->def;
   };
   nir_def *ma = cmat16_var(b, ab, GLSL_CMAT_USE_A);
   nir_def *mb = cmat16_var(b, ab, GLSL_CMAT_USE_B);
   nir_def *mc = cmat16_var(b, c, GLSL_CMAT_USE_ACCUMULATOR);
   nir_def *stride = nir_imm_int(b, 16);

   nir_cmat_load(b, ma, pointer(ab, 0), stride, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_load(b, mb, pointer(ab, 1024), stride, b_layout);
   nir_cmat_construct(b, mc, nir_imm_int(b, 0));
   nir_cmat_muladd(b, mc, ma, mb, mc, .saturate = saturate,
                   .cmat_signed_mask = (nir_cmat_signed)(
                      ab == GLSL_TYPE_INT8 ? 0xf : 0));
   nir_cmat_store(b, pointer(c, 2048), mc, stride,
                  GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   return ma;
}

static nir_builder
cmat16_builder()
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx3_cmat16_test");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   return b;
}

} /* namespace */

/* The INT8 operands of a 16x16 GEMM are loaded as the 32-bit words the
 * instruction takes, with no byte moved, in both layouts of B. */
TEST(AGX3Cmat, Int8Gemm16OperandsAreLoadedWords)
{
   glsl_type_singleton_init_or_ref();

   for (unsigned i = 0; i < 4; ++i) {
      const bool col = i & 1, saturate = i & 2;
      nir_builder b = cmat16_builder();
      build_cmat16_product(&b, GLSL_TYPE_INT8, GLSL_TYPE_INT,
                           col ? GLSL_MATRIX_LAYOUT_COLUMN_MAJOR
                               : GLSL_MATRIX_LAYOUT_ROW_MAJOR,
                           saturate, 0);
      nir_shader *nir = b.shader;
      ASSERT_TRUE(agx_nir_lower_cmat(nir, true, false, true, false));
      nir_validate_shader(nir, "after agx_nir_lower_cmat int8");
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_algebraic);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);

      unsigned muladds = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_cmat_muladd_agx)
               continue;
            ++muladds;
            EXPECT_EQ(nir_intrinsic_saturate(intr),
                      (saturate ? 1u : 0u) |
                      (col ? AGX3_CMAT_MULADD_TRANSPOSE_B : 0u));
            for (unsigned s = 0; s < 2; ++s) {
               for (unsigned c = 0; c < 2; ++c) {
                  nir_scalar word = nir_scalar_chase_movs(
                     nir_get_scalar(intr->src[s].ssa, c));
                  ASSERT_TRUE(nir_scalar_is_intrinsic(word));
                  EXPECT_EQ(nir_scalar_intrinsic_op(word),
                            nir_intrinsic_load_deref);
                  EXPECT_EQ(word.def->bit_size, 32u);
               }
            }
         }
      }
      EXPECT_EQ(muladds, 1u);
      ralloc_free(nir);
   }

   glsl_type_singleton_decref();
}

/* An INT8 matrix that needs the usual layout does not take the relabelled one
 * from the 16-bit matrices of the shader. */
TEST(AGX3Cmat, Int8ElementAccessKeepsF16Relabelled)
{
   glsl_type_singleton_init_or_ref();

   nir_builder b = cmat16_builder();
   build_cmat16_product(&b, GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT,
                        GLSL_MATRIX_LAYOUT_COLUMN_MAJOR, false, 0);
   nir_def *a = build_cmat16_product(&b, GLSL_TYPE_INT8, GLSL_TYPE_INT,
                                     GLSL_MATRIX_LAYOUT_COLUMN_MAJOR, false,
                                     8192);
   nir_cmat_insert(&b, a, nir_imm_intN_t(&b, 1, 8), a, nir_imm_int(&b, 0));
   ASSERT_TRUE(agx_nir_lower_cmat(b.shader, true, false, true, false));
   nir_validate_shader(b.shader, "after agx_nir_lower_cmat mixed sizes");

   unsigned muladds = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_cmat_muladd_agx)
            continue;
         ++muladds;
         const bool f16 = nir_intrinsic_src_type(intr) == nir_type_float16;
         EXPECT_EQ(nir_intrinsic_saturate(intr),
                   f16 ? AGX3_CMAT_MULADD_TRANSPOSE_B : 0u);
      }
   }
   EXPECT_EQ(muladds, 2u);
   ralloc_free(b.shader);

   glsl_type_singleton_decref();
}

/* Mixed ColumnMajor and RowMajor 16x16 f16 B loads in the same shader (the
 * flash_attn_cm1 K*Q^T + P*V pattern): ColumnMajor loads take layout_16_btk
 * (vectorized 4-wide shared loads) + AGX3_CMAT_MULADD_TRANSPOSE_B on their
 * matmad16, while RowMajor loads keep layout_16_bk (vectorized 4-wide shared
 * loads) without TRANSPOSE_B — both for distinct B variables and when a single
 * local B variable (QMat) is reused across disjoint live ranges. */
TEST(AGX3Cmat, PerUseTransposeBMixedColumnAndRowMajor)
{
   glsl_type_singleton_init_or_ref();

   for (unsigned reuse_var = 0; reuse_var < 2; ++reuse_var) {
      SCOPED_TRACE(reuse_var ? "reused_var" : "distinct_vars");
      nir_builder b = cmat16_builder();
      nir_variable *sh = nir_variable_create(
         b.shader, nir_var_mem_shared,
         glsl_array_type(glsl_vector_type(GLSL_TYPE_FLOAT16, 4), 256, 8), "sh");
      nir_deref_instr *base = nir_build_deref_var(&b, sh);
      nir_def *p0 = &nir_build_deref_array_imm(&b, base, 0)->def;
      nir_def *p1 = &nir_build_deref_array_imm(&b, base, 64)->def;
      nir_def *p2 = &nir_build_deref_array_imm(&b, base, 128)->def;
      nir_def *stride = nir_imm_int(&b, 4);

      nir_def *ma = cmat16_var(&b, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_A);
      nir_def *mb0 = cmat16_var(&b, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_B);
      nir_def *mb1 =
         reuse_var ? mb0 : cmat16_var(&b, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_B);
      nir_def *mc0 = cmat16_var(&b, GLSL_TYPE_FLOAT, GLSL_CMAT_USE_ACCUMULATOR);
      nir_def *mc1 = cmat16_var(&b, GLSL_TYPE_FLOAT, GLSL_CMAT_USE_ACCUMULATOR);

      nir_cmat_load(&b, ma, p0, stride, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_construct(&b, mc0, nir_imm_float(&b, 0.0f));
      nir_cmat_construct(&b, mc1, nir_imm_float(&b, 0.0f));

      /* Phase 1: ColumnMajor B load -> muladd 0 */
      nir_cmat_load(&b, mb0, p1, stride, GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
      nir_cmat_muladd(&b, mc0, ma, mb0, mc0);

      /* Phase 2: RowMajor B load -> muladd 1 */
      nir_cmat_load(&b, mb1, p2, stride, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_muladd(&b, mc1, ma, mb1, mc1);

      nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
      nir_def *out0 = &nir_build_deref_cast(&b, addr, nir_var_mem_global,
                                            glsl_float_type(), 4)->def;
      nir_def *out1 = &nir_build_deref_cast(
                         &b, nir_iadd_imm(&b, addr, 1024), nir_var_mem_global,
                         glsl_float_type(), 4)->def;
      nir_cmat_store(&b, out0, mc0, nir_imm_int(&b, 16),
                     GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_store(&b, out1, mc1, nir_imm_int(&b, 16),
                     GLSL_MATRIX_LAYOUT_ROW_MAJOR);

      ASSERT_TRUE(agx_nir_lower_cmat(b.shader, true, false, true, false));
      nir_validate_shader(b.shader, "after agx_nir_lower_cmat per-use bt");

      unsigned shared_vec4_loads = 0, shared_scalar_loads = 0;
      unsigned muladd_idx = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_deref) {
               nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
               if (nir_deref_mode_is(d, nir_var_mem_shared)) {
                  if (intr->def.num_components == 4)
                     shared_vec4_loads++;
                  else
                     shared_scalar_loads++;
               }
            } else if (intr->intrinsic == nir_intrinsic_cmat_muladd_agx) {
               EXPECT_EQ(nir_intrinsic_saturate(intr),
                         muladd_idx == 0 ? AGX3_CMAT_MULADD_TRANSPOSE_B : 0u);
               muladd_idx++;
            }
         }
      }
      /* A (2 vec4) + ColumnMajor B (2 vec4) + RowMajor B (2 vec4) = 6 vec4, 0 scalar. */
      EXPECT_EQ(shared_vec4_loads, 6u);
      EXPECT_EQ(shared_scalar_loads, 0u);
      EXPECT_EQ(muladd_idx, 2u);
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}

/* Safety gates for per-use transpose_b: conflicting ColumnMajor/RowMajor
 * definitions reaching the same muladd (across a branch or conditional
 * overwrite) and non-muladd observations conservatively stay non-transposed. */
TEST(AGX3Cmat, PerUseTransposeBConflictsStayNonTransposed)
{
   glsl_type_singleton_init_or_ref();

   enum conflict_case {
      CONFLICT_IF_ELSE_MERGE,
      CONFLICT_SHARED_DEF_AND_COND_OVERWRITE,
      CONFLICT_LOAD_DEREF_OBSERVATION,
   };

   const conflict_case cases[] = {
      CONFLICT_IF_ELSE_MERGE,
      CONFLICT_SHARED_DEF_AND_COND_OVERWRITE,
      CONFLICT_LOAD_DEREF_OBSERVATION,
   };

   for (conflict_case tc : cases) {
      SCOPED_TRACE(tc);
      nir_builder b = cmat16_builder();
      nir_variable *sh = nir_variable_create(
         b.shader, nir_var_mem_shared,
         glsl_array_type(glsl_vector_type(GLSL_TYPE_FLOAT16, 4), 256, 8), "sh");
      nir_deref_instr *base = nir_build_deref_var(&b, sh);
      nir_def *p0 = &nir_build_deref_array_imm(&b, base, 0)->def;
      nir_def *p1 = &nir_build_deref_array_imm(&b, base, 64)->def;
      nir_def *p2 = &nir_build_deref_array_imm(&b, base, 128)->def;
      nir_def *stride = nir_imm_int(&b, 4);

      nir_def *ma = cmat16_var(&b, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_A);
      nir_def *mb = cmat16_var(&b, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_B);
      nir_def *mc = cmat16_var(&b, GLSL_TYPE_FLOAT, GLSL_CMAT_USE_ACCUMULATOR);
      nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32), 0);

      nir_cmat_load(&b, ma, p0, stride, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_construct(&b, mc, nir_imm_float(&b, 0.0f));

      if (tc == CONFLICT_IF_ELSE_MERGE) {
         nir_push_if(&b, cond);
         nir_cmat_load(&b, mb, p1, stride, GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
         nir_push_else(&b, NULL);
         nir_cmat_load(&b, mb, p2, stride, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
         nir_pop_if(&b, NULL);
         nir_cmat_muladd(&b, mc, ma, mb, mc);
      } else if (tc == CONFLICT_SHARED_DEF_AND_COND_OVERWRITE) {
         nir_cmat_load(&b, mb, p1, stride, GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
         nir_cmat_muladd(&b, mc, ma, mb, mc);
         nir_push_if(&b, cond);
         nir_cmat_load(&b, mb, p2, stride, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
         nir_pop_if(&b, NULL);
         nir_cmat_muladd(&b, mc, ma, mb, mc);
      } else {
         nir_cmat_load(&b, mb, p1, stride, GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
         nir_def *obs =
            nir_build_load_deref(&b, 8, 16, mb, (enum gl_access_qualifier)0);
         nir_build_store_deref(&b, mb, obs, 0xff);
         nir_cmat_muladd(&b, mc, ma, mb, mc);
      }

      nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
      nir_def *out = &nir_build_deref_cast(&b, addr, nir_var_mem_global,
                                           glsl_float_type(), 4)->def;
      nir_cmat_store(&b, out, mc, nir_imm_int(&b, 16),
                     GLSL_MATRIX_LAYOUT_ROW_MAJOR);

      ASSERT_TRUE(agx_nir_lower_cmat(b.shader, true, false, true, false));
      nir_validate_shader(b.shader, "after agx_nir_lower_cmat conflict");

      unsigned muladds = 0;
      unsigned col_scalar_loads = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_cmat_muladd_agx) {
               EXPECT_EQ(nir_intrinsic_saturate(intr), 0u);
               muladds++;
            } else if (intr->intrinsic == nir_intrinsic_load_deref) {
               nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
               if (nir_deref_mode_is(d, nir_var_mem_shared) &&
                   intr->def.num_components == 1)
                  col_scalar_loads++;
            }
         }
      }
      EXPECT_EQ(muladds, tc == CONFLICT_SHARED_DEF_AND_COND_OVERWRITE ? 2u : 1u);
      /* ColumnMajor B load fell back to layout_16_bk (8 scalar loads). */
      EXPECT_EQ(col_scalar_loads, 8u);
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}

/* Mixed RowMajor A (K*Q^T) and ColumnMajor A (P*V) in the same shader,
 * including reused local A variable (KMat), simultaneous transpose_a +
 * transpose_b orthogonality, and RowMajor accumulator load + fadd + store
 * reduction (matching flash_attn_cm1 PVMat0 + PVPart). */
TEST(AGX3Cmat, PerUseTransposeAMixedColumnAndRowMajor)
{
   glsl_type_singleton_init_or_ref();

   for (unsigned reuse_var = 0; reuse_var < 2; ++reuse_var) {
      SCOPED_TRACE(reuse_var ? "reused_var" : "distinct_vars");
      nir_builder b = cmat16_builder();
      nir_variable *sh = nir_variable_create(
         b.shader, nir_var_mem_shared,
         glsl_array_type(glsl_vector_type(GLSL_TYPE_FLOAT16, 4), 512, 8), "sh");
      nir_deref_instr *base = nir_build_deref_var(&b, sh);
      nir_def *p0 = &nir_build_deref_array_imm(&b, base, 0)->def;
      nir_def *p1 = &nir_build_deref_array_imm(&b, base, 64)->def;
      nir_def *p2 = &nir_build_deref_array_imm(&b, base, 128)->def;
      nir_def *p3 = &nir_build_deref_array_imm(&b, base, 192)->def;
      nir_def *p4 = &nir_build_deref_array_imm(&b, base, 256)->def;
      nir_def *stride = nir_imm_int(&b, 4);

      nir_def *ma0 = cmat16_var(&b, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_A);
      nir_def *ma1 =
         reuse_var ? ma0 : cmat16_var(&b, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_A);
      nir_def *mb0 = cmat16_var(&b, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_B);
      nir_def *mb1 =
         reuse_var ? mb0 : cmat16_var(&b, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_B);
      nir_def *mc0 = cmat16_var(&b, GLSL_TYPE_FLOAT, GLSL_CMAT_USE_ACCUMULATOR);
      nir_def *mc1 =
         cmat16_var(&b, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_ACCUMULATOR);
      nir_def *mpart =
         cmat16_var(&b, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_ACCUMULATOR);
      nir_def *mc2 = cmat16_var(&b, GLSL_TYPE_FLOAT, GLSL_CMAT_USE_ACCUMULATOR);

      nir_cmat_construct(&b, mc0, nir_imm_float(&b, 0.0f));
      nir_cmat_construct(&b, mc1, nir_imm_float16(&b, 0.0f));
      nir_cmat_construct(&b, mc2, nir_imm_float(&b, 0.0f));

      /* Phase 1 (K*Q^T): RowMajor A + ColumnMajor B -> TRANSPOSE_B only. */
      nir_cmat_load(&b, ma0, p0, stride, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_load(&b, mb0, p1, stride, GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
      nir_cmat_muladd(&b, mc0, ma0, mb0, mc0);

      /* Phase 2 (P*V): ColumnMajor A + RowMajor B -> TRANSPOSE_A only,
       * plus RowMajor accumulator reduction (load + fadd + store). */
      nir_cmat_load(&b, ma1, p2, stride, GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
      nir_cmat_load(&b, mb1, p3, stride, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_muladd(&b, mc1, ma1, mb1, mc1);
      nir_cmat_load(&b, mpart, p4, stride, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_binary_op(&b, mc1, mc1, mpart, nir_op_fadd);

      /* Phase 3: ColumnMajor A + ColumnMajor B -> TRANSPOSE_A | TRANSPOSE_B. */
      nir_cmat_load(&b, mb1, p1, stride, GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
      nir_cmat_muladd(&b, mc2, ma1, mb1, mc2);

      nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
      nir_def *out0 = &nir_build_deref_cast(&b, addr, nir_var_mem_global,
                                            glsl_float_type(), 4)->def;
      nir_def *out1 =
         &nir_build_deref_cast(&b, nir_iadd_imm(&b, addr, 1024),
                               nir_var_mem_global, glsl_float16_t_type(), 2)
             ->def;
      nir_def *out2 =
         &nir_build_deref_cast(&b, nir_iadd_imm(&b, addr, 2048),
                               nir_var_mem_global, glsl_float_type(), 4)
             ->def;
      nir_cmat_store(&b, out0, mc0, nir_imm_int(&b, 16),
                     GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_store(&b, out1, mc1, nir_imm_int(&b, 16),
                     GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_store(&b, out2, mc2, nir_imm_int(&b, 16),
                     GLSL_MATRIX_LAYOUT_ROW_MAJOR);

      ASSERT_TRUE(agx_nir_lower_cmat(b.shader, true, false, true, false));
      nir_validate_shader(b.shader, "after agx_nir_lower_cmat per-use ta");

      unsigned shared_vec4_loads = 0;
      unsigned shared_narrow_loads = 0;
      unsigned muladd_idx = 0;
      const unsigned expected_flags[3] = {
         AGX3_CMAT_MULADD_TRANSPOSE_B,
         AGX3_CMAT_MULADD_TRANSPOSE_A,
         AGX3_CMAT_MULADD_TRANSPOSE_A | AGX3_CMAT_MULADD_TRANSPOSE_B,
      };
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_deref) {
               nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
               if (nir_deref_mode_is(d, nir_var_mem_shared)) {
                  if (intr->def.num_components == 4)
                     shared_vec4_loads++;
                  else
                     shared_narrow_loads++;
               }
            } else if (intr->intrinsic == nir_intrinsic_cmat_muladd_agx) {
               ASSERT_LT(muladd_idx, 3u);
               EXPECT_EQ(nir_intrinsic_saturate(intr),
                         expected_flags[muladd_idx]);
               muladd_idx++;
            }
         }
      }
      /* 6 matrix loads from shared memory (2 vec4 each) = 12 vec4, 0 narrow. */
      EXPECT_EQ(shared_vec4_loads, 12u);
      EXPECT_EQ(shared_narrow_loads, 0u);
      EXPECT_EQ(muladd_idx, 3u);
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}

/* Safety gates for transpose_a + M-relabelling: conflicting A layouts, mixed
 * RowMajor/ColMajor A accumulating into the same C, element extract/insert,
 * convert, column-major C store, and int8 A must all conservatively stay
 * non-transposed (ta = 0). */
TEST(AGX3Cmat, PerUseTransposeAConflictsStayNonTransposed)
{
   glsl_type_singleton_init_or_ref();

   enum conflict_case {
      CONFLICT_A_IF_ELSE_MERGE,
      CONFLICT_C_SHARED_WITH_ROW_A,
      CONFLICT_C_EXTRACT,
      CONFLICT_C_INSERT,
      CONFLICT_C_CONVERT,
      CONFLICT_C_COL_MAJOR_STORE,
      CONFLICT_INT8_A,
   };

   const conflict_case cases[] = {
      CONFLICT_A_IF_ELSE_MERGE,
      CONFLICT_C_SHARED_WITH_ROW_A,
      CONFLICT_C_EXTRACT,
      CONFLICT_C_INSERT,
      CONFLICT_C_CONVERT,
      CONFLICT_C_COL_MAJOR_STORE,
      CONFLICT_INT8_A,
   };

   for (conflict_case tc : cases) {
      SCOPED_TRACE(tc);
      nir_builder b = cmat16_builder();
      const bool is_i8 = tc == CONFLICT_INT8_A;
      nir_variable *sh = nir_variable_create(
         b.shader, nir_var_mem_shared,
         glsl_array_type(glsl_vector_type(
                            is_i8 ? GLSL_TYPE_INT8 : GLSL_TYPE_FLOAT16, 4),
                         256, is_i8 ? 4 : 8),
         "sh");
      nir_deref_instr *base = nir_build_deref_var(&b, sh);
      nir_def *p0 = &nir_build_deref_array_imm(&b, base, 0)->def;
      nir_def *p1 = &nir_build_deref_array_imm(&b, base, 64)->def;
      nir_def *p2 = &nir_build_deref_array_imm(&b, base, 128)->def;
      nir_def *stride = nir_imm_int(&b, 4);

      nir_def *ma = cmat16_var(&b, is_i8 ? GLSL_TYPE_INT8 : GLSL_TYPE_FLOAT16,
                               GLSL_CMAT_USE_A);
      nir_def *mb = cmat16_var(&b, is_i8 ? GLSL_TYPE_INT8 : GLSL_TYPE_FLOAT16,
                               GLSL_CMAT_USE_B);
      nir_def *mc = cmat16_var(&b, is_i8 ? GLSL_TYPE_INT : GLSL_TYPE_FLOAT,
                               GLSL_CMAT_USE_ACCUMULATOR);
      nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32), 0);

      nir_cmat_load(&b, mb, p2, stride, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_construct(&b, mc,
                         is_i8 ? nir_imm_int(&b, 0) : nir_imm_float(&b, 0.0f));

      if (tc == CONFLICT_A_IF_ELSE_MERGE) {
         nir_push_if(&b, cond);
         nir_cmat_load(&b, ma, p0, stride, GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
         nir_push_else(&b, NULL);
         nir_cmat_load(&b, ma, p1, stride, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
         nir_pop_if(&b, NULL);
         nir_cmat_muladd(&b, mc, ma, mb, mc);
      } else if (tc == CONFLICT_C_SHARED_WITH_ROW_A) {
         nir_cmat_load(&b, ma, p0, stride, GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
         nir_cmat_muladd(&b, mc, ma, mb, mc);
         nir_cmat_load(&b, ma, p1, stride, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
         nir_cmat_muladd(&b, mc, ma, mb, mc);
      } else {
         nir_cmat_load(&b, ma, p0, stride, GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
         nir_cmat_muladd(&b, mc, ma, mb, mc);
      }

      nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
      nir_def *out = &nir_build_deref_cast(
                         &b, addr, nir_var_mem_global,
                         is_i8 ? glsl_int_type() : glsl_float_type(), 4)
                         ->def;

      if (tc == CONFLICT_C_EXTRACT) {
         nir_def *el = nir_cmat_extract(&b, 32, mc, nir_imm_int(&b, 0));
         nir_build_store_deref(&b, out, el, 1);
      } else if (tc == CONFLICT_C_INSERT) {
         nir_cmat_insert(&b, mc, nir_imm_float(&b, 1.0f), mc,
                         nir_imm_int(&b, 0));
         nir_cmat_store(&b, out, mc, nir_imm_int(&b, 16),
                        GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      } else if (tc == CONFLICT_C_CONVERT) {
         nir_def *mc16 =
            cmat16_var(&b, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_ACCUMULATOR);
         nir_cmat_convert(&b, mc16, mc);
         nir_def *out16 = &nir_build_deref_cast(&b, addr, nir_var_mem_global,
                                                glsl_float16_t_type(), 2)
                              ->def;
         nir_cmat_store(&b, out16, mc16, nir_imm_int(&b, 16),
                        GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      } else {
         nir_cmat_store(&b, out, mc, nir_imm_int(&b, 16),
                        tc == CONFLICT_C_COL_MAJOR_STORE
                           ? GLSL_MATRIX_LAYOUT_COLUMN_MAJOR
                           : GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      }

      ASSERT_TRUE(agx_nir_lower_cmat(b.shader, true, false, true, false));
      nir_validate_shader(b.shader, "after agx_nir_lower_cmat ta conflict");

      unsigned muladds = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_cmat_muladd_agx) {
               EXPECT_EQ(nir_intrinsic_saturate(intr) &
                            AGX3_CMAT_MULADD_TRANSPOSE_A,
                         0u);
               muladds++;
            }
         }
      }
      EXPECT_EQ(muladds, tc == CONFLICT_C_SHARED_WITH_ROW_A ? 2u : 1u);
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}

/* ColumnMajor A with transpose_a + M-relabelling also works when K-relabelling
 * is disabled (e.g. another B matrix is stored to memory), using layout_16_atm
 * for A (2 vec4 shared loads) and layout_16_m for C/D. */
TEST(AGX3Cmat, TransposeAWithoutKRelabel)
{
   glsl_type_singleton_init_or_ref();

   nir_builder b = cmat16_builder();
   nir_variable *sh = nir_variable_create(
      b.shader, nir_var_mem_shared,
      glsl_array_type(glsl_vector_type(GLSL_TYPE_FLOAT16, 4), 256, 8), "sh");
   nir_deref_instr *base = nir_build_deref_var(&b, sh);
   nir_def *p0 = &nir_build_deref_array_imm(&b, base, 0)->def;
   nir_def *p1 = &nir_build_deref_array_imm(&b, base, 64)->def;
   nir_def *stride = nir_imm_int(&b, 4);

   nir_def *ma = cmat16_var(&b, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_A);
   nir_def *mb = cmat16_var(&b, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_B);
   nir_def *mc = cmat16_var(&b, GLSL_TYPE_FLOAT, GLSL_CMAT_USE_ACCUMULATOR);

   nir_cmat_load(&b, ma, p0, stride, GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
   nir_cmat_load(&b, mb, p1, stride, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_construct(&b, mc, nir_imm_float(&b, 0.0f));
   nir_cmat_muladd(&b, mc, ma, mb, mc);

   nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_def *out_b = &nir_build_deref_cast(&b, addr, nir_var_mem_global,
                                          glsl_float16_t_type(), 2)->def;
   nir_def *out_c =
      &nir_build_deref_cast(&b, nir_iadd_imm(&b, addr, 1024),
                            nir_var_mem_global, glsl_float_type(), 4)
          ->def;
   /* Storing B disables k_relabel_legal() shader-wide, but transpose_a + M
    * relabelling still applies via layout_16_atm. */
   nir_cmat_store(&b, out_b, mb, nir_imm_int(&b, 16),
                  GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_store(&b, out_c, mc, nir_imm_int(&b, 16),
                  GLSL_MATRIX_LAYOUT_ROW_MAJOR);

   ASSERT_TRUE(agx_nir_lower_cmat(b.shader, true, false, true, false));
   nir_validate_shader(b.shader, "after agx_nir_lower_cmat ta no-k-relabel");

   unsigned shared_vec4_loads = 0;
   unsigned shared_narrow_loads = 0;
   unsigned ta_muladds = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_deref) {
            nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
            if (nir_deref_mode_is(d, nir_var_mem_shared)) {
               if (intr->def.num_components == 4)
                  shared_vec4_loads++;
               else
                  shared_narrow_loads++;
            }
         } else if (intr->intrinsic == nir_intrinsic_cmat_muladd_agx) {
            EXPECT_EQ(nir_intrinsic_saturate(intr),
                      AGX3_CMAT_MULADD_TRANSPOSE_A);
            ta_muladds++;
         }
      }
   }
   /* A (layout_16_atm: 2 vec4) + B (layout_16: 2 vec4) = 4 vec4, 0 narrow. */
   EXPECT_EQ(shared_vec4_loads, 4u);
   EXPECT_EQ(shared_narrow_loads, 0u);
   EXPECT_EQ(ta_muladds, 1u);

   ralloc_free(b.shader);
   glsl_type_singleton_decref();
}

namespace {

/* Lowers a 16x16 row-major load of an A operand from shared memory, through
 * the pointer `point` builds from a variable of the type, and expects two
 * loads of `bits` with exactly the alignment `align`. */
template <typename F>
static void
expect_shared_loads(const char *name, const struct glsl_type *type,
                    enum glsl_base_type element, unsigned stride,
                    unsigned bits, unsigned align, F point)
{
   SCOPED_TRACE(name);
   nir_builder b = cmat16_builder();
   nir_variable *var =
      nir_variable_create(b.shader, nir_var_mem_shared, type, "shared");
   nir_deref_instr *ptr = point(&b, nir_build_deref_var(&b, var));
   nir_cmat_load(&b, cmat16_var(&b, element, GLSL_CMAT_USE_A), &ptr->def,
                 nir_imm_int(&b, stride), GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   ASSERT_TRUE(agx_nir_lower_cmat(b.shader, true, false, true, false));
   nir_validate_shader(b.shader, "after agx_nir_lower_cmat shared");

   unsigned loads = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_deref)
            continue;
         nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
         if (!nir_deref_mode_is(deref, nir_var_mem_shared))
            continue;
         ++loads;
         EXPECT_EQ(intr->def.bit_size, bits);
         ASSERT_EQ(deref->deref_type, nir_deref_type_cast);
         EXPECT_EQ(deref->cast.align_mul, align);
         EXPECT_EQ(deref->cast.align_offset, 0u);
      }
   }
   EXPECT_EQ(loads, 2u);
   /* The variable is aligned to what the loads take, and only then. */
   const unsigned element_bytes = glsl_base_type_bit_size(element) / 8;
   EXPECT_EQ(var->data.alignment, align > element_bytes ? align : 0u);
   ralloc_free(b.shader);
}

} /* namespace */

/* Where a shared array starts is up to the driver, so one that matrices are
 * loaded from in words is aligned to them. That needs every step from the
 * variable to the matrix to be a multiple of a word; else the loads are of
 * elements and claim no more than their alignment. */
TEST(AGX3Cmat, SharedLoadsClaimOnlyKnownAlignment)
{
   glsl_type_singleton_init_or_ref();

   const struct glsl_type *i8 = glsl_int8_t_type(), *u8 = glsl_uint8_t_type();
   auto at = [](nir_builder *b, nir_deref_instr *d, unsigned i) {
      return nir_build_deref_array_imm(b, d, i);
   };
   auto tile = [&](unsigned i, unsigned j) {
      return [=](nir_builder *b, nir_deref_instr *d) {
         return at(b, at(b, d, i), j);
      };
   };
   /* An index no pass knows, times a factor. */
   auto dynamic = [](nir_builder *b, unsigned factor) {
      return nir_imul_imm(b, nir_load_local_invocation_index(b), factor);
   };

   expect_shared_loads("array", glsl_array_type(i8, 256, 0), GLSL_TYPE_INT8,
                       16, 32, 4, [&](nir_builder *b, nir_deref_instr *d) {
                          return at(b, d, 0);
                       });
   expect_shared_loads("array, offset 1", glsl_array_type(i8, 257, 0),
                       GLSL_TYPE_INT8, 16, 8, 1,
                       [&](nir_builder *b, nir_deref_instr *d) {
                          return at(b, d, 1);
                       });
   expect_shared_loads("array, stride 17", glsl_array_type(i8, 272, 0),
                       GLSL_TYPE_INT8, 17, 8, 1,
                       [&](nir_builder *b, nir_deref_instr *d) {
                          return at(b, d, 0);
                       });
   for (unsigned factor = 1; factor <= 16; factor *= 16) {
      const bool known = factor == 16;
      expect_shared_loads(known ? "array[16 * x]" : "array[x]",
                          glsl_array_type(i8, 1024, 0), GLSL_TYPE_INT8, 16,
                          known ? 32 : 8, known ? 4 : 1,
                          [&](nir_builder *b, nir_deref_instr *d) {
                             return nir_build_deref_array(
                                b, d, dynamic(b, factor));
                          });
   }

   /* uint8_t tiles[2][257]: tiles[1] starts at byte 257. */
   const struct glsl_type *odd =
      glsl_array_type(glsl_array_type(u8, 257, 0), 2, 0);
   expect_shared_loads("tiles[1][0] of [2][257]", odd, GLSL_TYPE_UINT8, 16, 8,
                       1, tile(1, 0));
   expect_shared_loads("tiles[0][0] of [2][257]", odd, GLSL_TYPE_UINT8, 16, 32,
                       4, tile(0, 0));
   expect_shared_loads("tiles[x][0] of [2][257]", odd, GLSL_TYPE_UINT8, 16, 8,
                       1, [&](nir_builder *b, nir_deref_instr *d) {
                          return at(b, nir_build_deref_array(b, d, dynamic(b, 1)),
                                    0);
                       });
   expect_shared_loads("tiles[x][0] of [2][260]",
                       glsl_array_type(glsl_array_type(u8, 260, 0), 2, 0),
                       GLSL_TYPE_UINT8, 16, 32, 4,
                       [&](nir_builder *b, nir_deref_instr *d) {
                          return at(b, nir_build_deref_array(b, d, dynamic(b, 1)),
                                    0);
                       });

   /* A member of a structure, behind a byte. */
   struct glsl_struct_field fields[2] = {
      glsl_struct_field(i8, "pad"),
      glsl_struct_field(glsl_array_type(i8, 256, 0), "data"),
   };
   expect_shared_loads("struct member", glsl_struct_type(fields, 2, "s", false),
                       GLSL_TYPE_INT8, 16, 8, 1,
                       [&](nir_builder *b, nir_deref_instr *d) {
                          return at(b, nir_build_deref_struct(b, d, 1), 0);
                       });

   /* The other element types do not claim more than is known either. */
   const struct glsl_type *f16_tiles =
      glsl_array_type(glsl_array_type(glsl_float16_t_type(), 257, 0), 2, 0);
   expect_shared_loads("float16_t tiles[1][0]", f16_tiles, GLSL_TYPE_FLOAT16,
                       16, 16, 2, tile(1, 0));
   expect_shared_loads("float16_t tiles[0][0]", f16_tiles, GLSL_TYPE_FLOAT16,
                       16, 16, 4, tile(0, 0));

   glsl_type_singleton_decref();
}

/* wg_offset_cmat_ptr() must handle 64-bit Stride without NIR bit-size
 * validation failures and compute element offsets in 64 bits so large strides
 * or wide vector deref scaling cannot wrap in 32-bit arithmetic. */
TEST(AGX2Cmat, WorkgroupOffsetCmatPtr64BitStrideAndNoWrap)
{
   glsl_type_singleton_init_or_ref();

   struct Case {
      const char *name;
      const struct glsl_type *ptr_type;
      unsigned ptr_stride_B;
      unsigned stride_bits;
      uint64_t stride_val;
      uint64_t expect_stride_elems;
   };
   const Case cases[] = {
      {"f16_ptr_u64_stride", glsl_float16_t_type(), 2, 64,
       UINT64_C(0x100000020), UINT64_C(0x100000020)},
      {"uvec4_ptr_u64_stride", glsl_uvec4_type(), 16, 64,
       UINT64_C(0x40000004), UINT64_C(0x200000020)},
      {"uvec4_ptr_u32_stride_overflows_u32_when_scaled", glsl_uvec4_type(),
       16, 32, UINT64_C(0x20000001), UINT64_C(0x100000008)},
   };

   const struct glsl_cmat_description wg_desc = {
      .rows = 32,
      .cols = 32,
      .element_type = GLSL_TYPE_FLOAT16,
      .scope = SCOPE_WORKGROUP,
      .use = GLSL_CMAT_USE_ACCUMULATOR,
   };

   for (const Case &c : cases) {
      SCOPED_TRACE(c.name);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "%s", c.name);
      b.shader->info.cs.has_cooperative_matrix = true;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_variable *mat = nir_local_variable_create(
         b.impl, glsl_cmat_type(&wg_desc), "wg_mat");
      nir_deref_instr *dmat = nir_build_deref_var(&b, mat);

      nir_def *base = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
      nir_deref_instr *in_ptr = nir_build_deref_cast(
         &b, base, nir_var_mem_global, c.ptr_type, c.ptr_stride_B);
      nir_deref_instr *out_ptr = nir_build_deref_cast(
         &b, nir_iadd_imm(&b, base, 0x1000), nir_var_mem_global, c.ptr_type,
         c.ptr_stride_B);
      nir_def *stride = nir_imm_intN_t(&b, c.stride_val, c.stride_bits);

      nir_cmat_load(&b, &dmat->def, &in_ptr->def, stride,
                    .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_store(&b, &out_ptr->def, &dmat->def, stride,
                     .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR,
                     .access = ACCESS_COHERENT);

      unsigned sg_m = 1, sg_n = 1;
      bool pairing = false;
      ASSERT_TRUE(agx_nir_lower_cmat_dimensions(b.shader, &sg_m, &sg_n,
                                                &pairing, false, false));
      EXPECT_EQ(sg_m * sg_n, 2u);
      nir_validate_shader(b.shader, "after agx_nir_lower_cmat_dimensions");
      NIR_PASS(_, b.shader, nir_opt_constant_folding);
      nir_validate_shader(b.shader, "after constant folding wg cmat");

      unsigned loads = 0, stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_cmat_load ||
                intr->intrinsic == nir_intrinsic_cmat_store) {
               const bool is_load = intr->intrinsic == nir_intrinsic_cmat_load;
               loads += is_load;
               stores += !is_load;
               if (!is_load) {
                  EXPECT_EQ(nir_intrinsic_access(intr), ACCESS_COHERENT);
               }
               nir_def *sdef = intr->src[2].ssa;
               EXPECT_EQ(sdef->bit_size, 64u);
               ASSERT_TRUE(nir_src_is_const(intr->src[2]));
               EXPECT_EQ(nir_src_as_uint(intr->src[2]), c.expect_stride_elems);
            }
         }
      }
      EXPECT_GT(loads, 0u);
      EXPECT_GT(stores, 0u);

      /* Must also lower cleanly all the way through agx_nir_lower_cmat. */
      ASSERT_TRUE(agx_nir_lower_cmat(b.shader, true, false, false, false));
      nir_validate_shader(b.shader, "after agx_nir_lower_cmat");
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}

/* For robust bounded 32-bit SSBO pointers, both wg_offset_cmat_ptr() and
 * split_cmat_load_store() must compute 64-bit byte offsets, clamp >UINT32_MAX
 * 64-bit strides, and guard slice/tile loads (zero-constructing on overflow)
 * and stores so neither narrowing nor flexible tile offsets wrap back inside
 * the buffer. When robust_ssbo is false, no deref_buffer_offset or guard
 * branches are emitted. */
TEST(AGX2Cmat, WorkgroupOffsetCmatPtrRobustSSBONoWrap)
{
   glsl_type_singleton_init_or_ref();

   struct Case {
      const char *name;
      uint16_t rows;
      uint16_t cols;
      unsigned wg_size;
      enum glsl_matrix_layout layout;
      const struct glsl_type *ptr_type;
      unsigned ptr_stride_B;
      unsigned stride_bits;
      uint64_t stride_val;
      uint32_t base_off;
      unsigned subgroup_id;
      unsigned expect_in_bounds_loads;
      unsigned expect_stores;
      uint32_t expect_min_in_bounds_off;
   };
   const Case cases[] = {
      /* Out-of-bounds subgroup 1 cases that previously wrapped into 0..4096. */
      {"f16_u64_stride_sg1", 32, 32, 64, GLSL_MATRIX_LAYOUT_ROW_MAJOR,
       glsl_float16_t_type(), 2, 64, UINT64_C(0x100000020), 0, 1, 0, 0, 0},
      {"uvec4_u32_stride_0x20000001_sg1", 32, 32, 64,
       GLSL_MATRIX_LAYOUT_ROW_MAJOR, glsl_uvec4_type(), 16, 32,
       UINT64_C(0x20000001), 0, 1, 0, 0, 0},
      {"uvec4_u32_stride_0x20000000_sg1", 32, 32, 64,
       GLSL_MATRIX_LAYOUT_ROW_MAJOR, glsl_uvec4_type(), 16, 32,
       UINT64_C(0x20000000), 0, 1, 0, 0, 0},
      {"f16_u32_stride_0x10000000_sg1", 32, 32, 64,
       GLSL_MATRIX_LAYOUT_ROW_MAJOR, glsl_float16_t_type(), 2, 32,
       UINT64_C(0x10000000), 0, 1, 0, 0, 0},
      {"uvec4_u64_stride_wraps_64_sg1", 32, 32, 64,
       GLSL_MATRIX_LAYOUT_ROW_MAJOR, glsl_uvec4_type(), 16, 64,
       UINT64_C(0x2000000000000001), 0, 1, 0, 0, 0},
      {"f16_nonzero_base_overflow_sg1", 32, 32, 64,
       GLSL_MATRIX_LAYOUT_ROW_MAJOR, glsl_float16_t_type(), 2, 32, 32,
       0xFFFFFC00u, 1, 0, 0, 0},
      /* Tile col_offset wrap: sg1 origin lands at 0xFFFFFFE0 <= oob_off, then
       * tile i=1 adds +32B which would wrap to 0 without per-tile guarding. */
      {"f16_tile_col_wrap_sg1", 32, 32, 64, GLSL_MATRIX_LAYOUT_ROW_MAJOR,
       glsl_float16_t_type(), 2, 32, 32, 0xFFFFFBE0u, 1, 0, 0, 0},
      /* 64-bit stride with deref_bytes_size == elem_size: (stride*2)/2 would
       * wrap to 32 in split_cmat_load_store() without unconditional clamping. */
      {"f16_u64_stride_wrap_tile1_sg0", 32, 32, 64,
       GLSL_MATRIX_LAYOUT_ROW_MAJOR, glsl_float16_t_type(), 2, 64,
       UINT64_C(0x8000000000000020), 0, 0, 8, 8, 0},
      /* Subgroup 0 with huge uvec4 64-bit stride: row 0 stays in bounds (8),
       * while scaled stride stays > UINT32_MAX so row 8 stays OOB. */
      {"uvec4_u64_stride_wraps_64_sg0", 32, 32, 64,
       GLSL_MATRIX_LAYOUT_ROW_MAJOR, glsl_uvec4_type(), 16, 64,
       UINT64_C(0x2000000000000001), 0, 0, 8, 8, 0},
      /* Multi-row flexible tiles (64x32 -> 32x32 per subgroup -> 2x2 tiles):
       * tiles i=2,3 have row_offset=16 and must not wrap past UINT32_MAX. */
      {"uvec4_64x32_row_tile_wrap_sg0", 64, 32, 64,
       GLSL_MATRIX_LAYOUT_ROW_MAJOR, glsl_uvec4_type(), 16, 32,
       UINT64_C(0x20000001), 0, 0, 8, 8, 0},
      {"f16_64x32_row_tile_wrap_sg0", 64, 32, 64,
       GLSL_MATRIX_LAYOUT_ROW_MAJOR, glsl_float16_t_type(), 2, 32,
       UINT64_C(0x08000000), 0, 0, 8, 8, 0},
      {"f16_64x32_row_tile_wrap_sg1", 64, 32, 64,
       GLSL_MATRIX_LAYOUT_ROW_MAJOR, glsl_float16_t_type(), 2, 32,
       UINT64_C(0x02000000), 0x40000000u, 1, 0, 0, 0},
      /* Column-major with sg_n > 1 (128 threads -> 2x2 subgroups): sg1 has
       * col_off=16 (major offset in column-major) -> must not wrap. */
      {"f16_col_major_sg_n_wrap_sg1", 32, 32, 128,
       GLSL_MATRIX_LAYOUT_COLUMN_MAJOR, glsl_float16_t_type(), 2, 32,
       UINT64_C(0x10000000), 0, 1, 0, 0, 0},
      /* Edge cases: base_off = UINT32_MAX (> oob_off) and stride == 0. */
      {"f16_base_u32_max_sg0", 32, 32, 64, GLSL_MATRIX_LAYOUT_ROW_MAJOR,
       glsl_float16_t_type(), 2, 32, 32, UINT32_MAX, 0, 0, 0, 0},
      {"f16_stride_zero_sg1", 32, 32, 64, GLSL_MATRIX_LAYOUT_ROW_MAJOR,
       glsl_float16_t_type(), 2, 32, 0, 0, 1, 16, 16, 0},
      /* In-bounds subgroup 1 case: row_off=16, stride=32 f16 -> offset 1024. */
      {"f16_in_bounds_stride32_sg1", 32, 32, 64, GLSL_MATRIX_LAYOUT_ROW_MAJOR,
       glsl_float16_t_type(), 2, 32, 32, 0, 1, 16, 16, 1024},
   };

   for (const Case &c : cases) {
      SCOPED_TRACE(c.name);
      const struct glsl_cmat_description wg_desc = {
         .rows = c.rows,
         .cols = c.cols,
         .element_type = GLSL_TYPE_FLOAT16,
         .scope = SCOPE_WORKGROUP,
         .use = GLSL_CMAT_USE_ACCUMULATOR,
      };
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "%s", c.name);
      b.shader->info.cs.has_cooperative_matrix = true;
      b.shader->info.workgroup_size[0] = c.wg_size;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_variable *mat = nir_local_variable_create(
         b.impl, glsl_cmat_type(&wg_desc), "wg_mat");
      nir_deref_instr *dmat = nir_build_deref_var(&b, mat);

      nir_def *base_lo = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *base_hi = nir_load_preamble(&b, 1, 32, .base = 1);
      nir_def *buf_size = nir_imm_int(&b, 4096);
      nir_def *buf_off = nir_imm_int(&b, c.base_off);
      nir_def *ssbo_addr =
         nir_vec4(&b, base_lo, base_hi, buf_size, buf_off);

      nir_deref_instr *in_ptr = nir_build_deref_cast(
         &b, ssbo_addr, nir_var_mem_ssbo, c.ptr_type, c.ptr_stride_B);
      nir_deref_instr *out_ptr = nir_build_deref_cast(
         &b, ssbo_addr, nir_var_mem_ssbo, c.ptr_type, c.ptr_stride_B);
      nir_def *stride = nir_imm_intN_t(&b, c.stride_val, c.stride_bits);

      nir_cmat_load(&b, &dmat->def, &in_ptr->def, stride,
                    .matrix_layout = c.layout);
      nir_cmat_store(&b, &out_ptr->def, &dmat->def, stride,
                     .matrix_layout = c.layout,
                     .access = ACCESS_COHERENT);

      unsigned sg_m = 1, sg_n = 1;
      bool pairing = false;
      ASSERT_TRUE(agx_nir_lower_cmat_dimensions(b.shader, &sg_m, &sg_n,
                                                &pairing, false, true));
      EXPECT_EQ(sg_m * sg_n, c.wg_size / 32u);
      nir_validate_shader(b.shader, "after agx_nir_lower_cmat_dimensions ssbo");
      NIR_PASS(_, b.shader, nir_opt_deref);
      NIR_PASS(_, b.shader, nir_opt_dce);
      NIR_PASS(_, b.shader, nir_remove_dead_variables,
               nir_var_function_temp | nir_var_shader_temp, NULL);
      nir_validate_shader(b.shader, "after nir_opt_deref ssbo");

      ASSERT_TRUE(agx_nir_lower_cmat(b.shader, true, false, false, true));
      nir_validate_shader(b.shader, "after agx_nir_lower_cmat robust ssbo");

      NIR_PASS(_, b.shader, nir_lower_explicit_io, nir_var_mem_ssbo,
               nir_address_format_64bit_bounded_global);
      nir_validate_shader(b.shader, "after explicit io robust ssbo");

      /* Specialize subgroup_id and lane 0 so bounds checks fold completely. */
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_subgroup_id) {
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&intr->def, nir_imm_int(&b, c.subgroup_id));
            } else if (intr->intrinsic ==
                       nir_intrinsic_load_subgroup_invocation) {
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&intr->def, nir_imm_int(&b, 0));
            }
         }
      }

      bool progress;
      do {
         progress = false;
         NIR_PASS(progress, b.shader, nir_lower_vars_to_ssa);
         NIR_PASS(progress, b.shader, nir_opt_copy_prop);
         NIR_PASS(progress, b.shader, nir_opt_algebraic);
         NIR_PASS(progress, b.shader, nir_opt_constant_folding);
         NIR_PASS(progress, b.shader, nir_opt_dead_cf);
         NIR_PASS(progress, b.shader, nir_opt_dce);
      } while (progress);
      nir_validate_shader(b.shader, "after folding robust ssbo wg cmat");

      unsigned in_bounds_loads = 0, total_stores = 0;
      uint32_t min_load_off = UINT32_MAX;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global_bounded) {
               ASSERT_TRUE(nir_src_is_const(intr->src[1]));
               uint32_t off = nir_src_as_uint(intr->src[1]);
               if (off < 4096) {
                  in_bounds_loads++;
                  min_load_off = MIN2(min_load_off, off);
               }
            } else if (intr->intrinsic == nir_intrinsic_store_global_bounded ||
                       intr->intrinsic == nir_intrinsic_store_global) {
               total_stores++;
            }
         }
      }

      EXPECT_EQ(in_bounds_loads, c.expect_in_bounds_loads);
      EXPECT_EQ(total_stores, c.expect_stores);
      if (c.expect_in_bounds_loads > 0) {
         EXPECT_EQ(min_load_off, c.expect_min_in_bounds_off);
      }

      ralloc_free(b.shader);
   }

   /* Verify that an OOB robust SSBO load zero-initializes the matrix via the
    * else cmat_construct(0) branch (non-vacuous: store to a separate in-bounds
    * buffer so the loaded zero elements stay live). */
   {
      const struct glsl_cmat_description wg_desc = {
         .rows = 32,
         .cols = 32,
         .element_type = GLSL_TYPE_FLOAT16,
         .scope = SCOPE_WORKGROUP,
         .use = GLSL_CMAT_USE_ACCUMULATOR,
      };
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "oob_load_zero_construct");
      b.shader->info.cs.has_cooperative_matrix = true;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_variable *mat = nir_local_variable_create(
         b.impl, glsl_cmat_type(&wg_desc), "wg_mat");
      nir_deref_instr *dmat = nir_build_deref_var(&b, mat);

      nir_def *base_lo = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *base_hi = nir_load_preamble(&b, 1, 32, .base = 1);
      nir_def *ssbo_addr =
         nir_vec4(&b, base_lo, base_hi, nir_imm_int(&b, 4096), nir_imm_int(&b, 0));
      nir_deref_instr *in_ptr = nir_build_deref_cast(
         &b, ssbo_addr, nir_var_mem_ssbo, glsl_float16_t_type(), 2);
      nir_deref_instr *out_ptr = nir_build_deref_cast(
         &b, ssbo_addr, nir_var_mem_ssbo, glsl_float16_t_type(), 2);

      nir_cmat_load(&b, &dmat->def, &in_ptr->def,
                    nir_imm_int64(&b, UINT64_C(0x100000020)),
                    .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_store(&b, &out_ptr->def, &dmat->def, nir_imm_int(&b, 32),
                     .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

      unsigned sg_m = 1, sg_n = 1;
      bool pairing = false;
      ASSERT_TRUE(agx_nir_lower_cmat_dimensions(b.shader, &sg_m, &sg_n,
                                                &pairing, false, true));
      ASSERT_TRUE(agx_nir_lower_cmat(b.shader, true, false, false, true));
      NIR_PASS(_, b.shader, nir_lower_explicit_io, nir_var_mem_ssbo,
               nir_address_format_64bit_bounded_global);

      nir_foreach_block(block, b.impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_subgroup_id) {
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&intr->def, nir_imm_int(&b, 1));
            } else if (intr->intrinsic ==
                       nir_intrinsic_load_subgroup_invocation) {
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&intr->def, nir_imm_int(&b, 0));
            }
         }
      }
      bool progress;
      do {
         progress = false;
         NIR_PASS(progress, b.shader, nir_lower_vars_to_ssa);
         NIR_PASS(progress, b.shader, nir_opt_copy_prop);
         NIR_PASS(progress, b.shader, nir_opt_algebraic);
         NIR_PASS(progress, b.shader, nir_opt_constant_folding);
         NIR_PASS(progress, b.shader, nir_opt_dead_cf);
         NIR_PASS(progress, b.shader, nir_opt_dce);
      } while (progress);

      unsigned loads = 0, zero_stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global_bounded) {
               loads++;
            } else if (intr->intrinsic == nir_intrinsic_store_global_bounded ||
                       intr->intrinsic == nir_intrinsic_store_global) {
               ASSERT_TRUE(nir_src_is_const(intr->src[0]));
               EXPECT_EQ(nir_src_as_uint(intr->src[0]), 0u);
               zero_stores++;
            }
         }
      }
      EXPECT_EQ(loads, 0u);
      EXPECT_EQ(zero_stores, 16u);
      ralloc_free(b.shader);
   }

   /* Non-robust 32-bit SSBOs (robust_ssbo = false) must keep the zero-overhead
    * fast path with zero deref_buffer_offset intrinsics and zero guard ifs. */
   {
      const struct glsl_cmat_description wg_desc = {
         .rows = 32,
         .cols = 32,
         .element_type = GLSL_TYPE_FLOAT16,
         .scope = SCOPE_WORKGROUP,
         .use = GLSL_CMAT_USE_ACCUMULATOR,
      };
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "non_robust_ssbo_fast_path");
      b.shader->info.cs.has_cooperative_matrix = true;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_variable *mat = nir_local_variable_create(
         b.impl, glsl_cmat_type(&wg_desc), "wg_mat");
      nir_deref_instr *dmat = nir_build_deref_var(&b, mat);

      nir_def *ssbo_addr = nir_load_preamble(&b, 4, 32, .base = 0);
      nir_def *stride = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_deref_instr *ptr = nir_build_deref_cast(
         &b, ssbo_addr, nir_var_mem_ssbo, glsl_float16_t_type(), 2);

      nir_cmat_load(&b, &dmat->def, &ptr->def, stride,
                    .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_store(&b, &ptr->def, &dmat->def, stride,
                     .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

      unsigned sg_m = 1, sg_n = 1;
      bool pairing = false;
      ASSERT_TRUE(agx_nir_lower_cmat_dimensions(b.shader, &sg_m, &sg_n,
                                                &pairing, false, false));
      nir_validate_shader(b.shader, "after non-robust dimensions");

      unsigned deref_offsets = 0, ifs = 0;
      foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
         if (node->type == nir_cf_node_if)
            ifs++;
      }
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_deref_buffer_offset) {
               deref_offsets++;
            }
         }
      }
      EXPECT_EQ(deref_offsets, 0u);
      EXPECT_EQ(ifs, 0u);
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}

/* Cooperative matrix loads and stores must propagate ACCESS_COHERENT and
 * ACCESS_VOLATILE (and preserve access == 0 when unset) in both hardware and
 * software lowering paths, including the alternate 16-bit and 8-bit A-operand
 * fast load paths. */
TEST(AGX3Cmat, PreservesCoherentAndVolatileAccess)
{
   glsl_type_singleton_init_or_ref();

   const enum gl_access_qualifier flags[] = {
      (enum gl_access_qualifier)0,
      ACCESS_COHERENT,
      ACCESS_VOLATILE,
      (enum gl_access_qualifier)(ACCESS_COHERENT | ACCESS_VOLATILE),
   };

   for (enum gl_access_qualifier acc : flags) {
      SCOPED_TRACE(acc);

      /* 1. agx_nir_lower_cmat: regular 16x16 f32 load + store, 16-bit alternate
       * word load (A operand row-major, 4B aligned), and 8-bit alternate load. */
      {
         nir_builder b = cmat16_builder();
         nir_deref_instr *g_f32 = nir_build_deref_cast(
            &b, nir_imm_int64(&b, 0x10000), nir_var_mem_global,
            glsl_float_type(), 4);
         nir_deref_instr *g_f16 = nir_build_deref_cast(
            &b, nir_imm_int64(&b, 0x20000), nir_var_mem_global,
            glsl_float16_t_type(), 2);
         nir_deref_instr *g_i8 = nir_build_deref_cast(
            &b, nir_imm_int64(&b, 0x30000), nir_var_mem_global,
            glsl_int8_t_type(), 1);

         nir_def *mat_c = cmat16_var(&b, GLSL_TYPE_FLOAT, GLSL_CMAT_USE_ACCUMULATOR);
         nir_def *mat_a16 = cmat16_var(&b, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_A);
         nir_def *mat_a8 = cmat16_var(&b, GLSL_TYPE_INT8, GLSL_CMAT_USE_A);

         nir_cmat_load(&b, mat_c, &g_f32->def, nir_imm_int(&b, 16),
                       .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR,
                       .access = acc);
         nir_cmat_store(&b, &g_f32->def, mat_c, nir_imm_int(&b, 16),
                        .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR,
                        .access = acc);
         nir_cmat_load(&b, mat_a16, &g_f16->def, nir_imm_int(&b, 16),
                       .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR,
                       .access = acc);
         nir_cmat_load(&b, mat_a8, &g_i8->def, nir_imm_int(&b, 16),
                       .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR,
                       .access = acc);

         ASSERT_TRUE(agx_nir_lower_cmat(b.shader, true, false, true, false));
         nir_validate_shader(b.shader, "after agx_nir_lower_cmat access");

         unsigned loads = 0, stores = 0;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_load_deref &&
                   intr->intrinsic != nir_intrinsic_store_deref)
                  continue;
               nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
               if (!nir_deref_mode_is(d, nir_var_mem_global))
                  continue;
               EXPECT_EQ(nir_intrinsic_access(intr), acc);
               if (intr->intrinsic == nir_intrinsic_load_deref)
                  loads++;
               else
                  stores++;
            }
         }
         EXPECT_GT(loads, 0u);
         EXPECT_GT(stores, 0u);
         ralloc_free(b.shader);
      }

      /* 2. agx_nir_lower_cmat_sw: load + store preserve access flags. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "cmat_sw_access");
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         b.shader->info.cs.has_cooperative_matrix = true;
         struct glsl_cmat_description d = {
            .rows = 8,
            .cols = 8,
            .element_type = GLSL_TYPE_FLOAT,
            .scope = SCOPE_SUBGROUP,
            .use = GLSL_CMAT_USE_ACCUMULATOR,
         };
         nir_variable *mv = nir_local_variable_create(
            b.impl, glsl_cmat_type(&d), "mat");
         nir_deref_instr *m = nir_build_deref_var(&b, mv);
         nir_deref_instr *g = nir_build_deref_cast(
            &b, nir_imm_int64(&b, 0x10000), nir_var_mem_global,
            glsl_float_type(), 4);
         nir_cmat_load(&b, &m->def, &g->def, nir_imm_int(&b, 8),
                       .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR,
                       .access = acc);
         nir_cmat_store(&b, &g->def, &m->def, nir_imm_int(&b, 8),
                        .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR,
                        .access = acc);

         ASSERT_TRUE(agx_nir_lower_cmat_sw(b.shader, false));
         nir_validate_shader(b.shader, "after agx_nir_lower_cmat_sw access");

         unsigned loads = 0, stores = 0;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_load_deref &&
                   intr->intrinsic != nir_intrinsic_store_deref)
                  continue;
               nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
               if (!nir_deref_mode_is(deref, nir_var_mem_global))
                  continue;
               EXPECT_EQ(nir_intrinsic_access(intr), acc);
               if (intr->intrinsic == nir_intrinsic_load_deref)
                  loads++;
               else
                  stores++;
            }
         }
         EXPECT_GT(loads, 0u);
         EXPECT_GT(stores, 0u);
         ralloc_free(b.shader);
      }
   }

   glsl_type_singleton_decref();
}

TEST(AGX2Cmat, F16AccumChainFoldsConsecutiveSameBlock)
{
   for (unsigned scalarize = 0; scalarize < 2; ++scalarize) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cmat_f16_chain_fold");
      nir_def *a0 = nir_load_preamble(&b, 8, 16);
      nir_def *b0 = nir_load_preamble(&b, 8, 16);
      nir_def *a1 = nir_load_preamble(&b, 8, 16);
      nir_def *b1 = nir_load_preamble(&b, 8, 16);
      nir_def *zero = nir_imm_float(&b, 0.0f);
      nir_def *z8 = nir_replicate(&b, zero, 8);

      b.fp_math_ctrl = nir_fp_exact;
      nir_def *m0 = nir_cmat_muladd_agx(
         &b, a0, b0, z8, .src_type = nir_type_float16,
         .src_type2 = nir_type_float16);
      nir_def *h0 = nir_f2f16(&b, m0);
      nir_def *w0 = nir_f2f32(&b, h0);
      nir_def *m1 = nir_cmat_muladd_agx(
         &b, a1, b1, w0, .src_type = nir_type_float16,
         .src_type2 = nir_type_float16);
      nir_def *h1 = nir_f2f16(&b, m1);
      nir_store_global(&b, h1, nir_imm_int64(&b, 0x1000), .align_mul = 16);

      if (scalarize) {
         nir_lower_alu_to_scalar(b.shader, NULL, NULL);
         nir_opt_copy_prop(b.shader);
         nir_opt_dce(b.shader);
      }

      ASSERT_TRUE(agx_nir_opt_cmat_f16_accum_chain(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after cmat f16 chain fold");

      nir_intrinsic_instr *m1_intr = nir_def_as_intrinsic(m1);
      EXPECT_EQ(m1_intr->src[2].ssa, m0);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_f2f32), 0u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_f2f16), scalarize ? 8u : 1u);
      ralloc_free(b.shader);
   }
}

TEST(AGX2Cmat, F16AccumChainSkipsInterleavedAccumulators)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cmat_f16_chain_interleaved");
   nir_def *a = nir_load_preamble(&b, 8, 16);
   nir_def *b0 = nir_load_preamble(&b, 8, 16);
   nir_def *b1 = nir_load_preamble(&b, 8, 16);
   nir_def *z8 = nir_replicate(&b, nir_imm_float(&b, 0.0f), 8);

   b.fp_math_ctrl = nir_fp_exact;
   nir_def *m0 = nir_cmat_muladd_agx(
      &b, a, b0, z8, .src_type = nir_type_float16,
      .src_type2 = nir_type_float16);
   nir_def *h0 = nir_f2f16(&b, m0);
   /* Intervening muladd for a second accumulator tile prevents widening both
    * accumulators to f32 simultaneously. */
   nir_def *m_other = nir_cmat_muladd_agx(
      &b, a, b1, z8, .src_type = nir_type_float16,
      .src_type2 = nir_type_float16);
   nir_def *h_other = nir_f2f16(&b, m_other);
   nir_def *w0 = nir_f2f32(&b, h0);
   nir_def *m1 = nir_cmat_muladd_agx(
      &b, a, b0, w0, .src_type = nir_type_float16,
      .src_type2 = nir_type_float16);
   nir_def *h1 = nir_f2f16(&b, m1);

   nir_store_global(&b, h1, nir_imm_int64(&b, 0x1000), .align_mul = 16);
   nir_store_global(&b, h_other, nir_imm_int64(&b, 0x2000), .align_mul = 16);

   EXPECT_FALSE(agx_nir_opt_cmat_f16_accum_chain(b.shader));
   EXPECT_EQ(count_alu_op(b.shader, nir_op_f2f32), 1u);
   ralloc_free(b.shader);
}

TEST(AGX2Cmat, F16AccumChainSkipsBarrierExtraUseAndCrossBlock)
{
   /* 1. Workgroup barrier between muladds. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cmat_f16_chain_barrier");
      nir_def *a = nir_load_preamble(&b, 8, 16);
      nir_def *bb = nir_load_preamble(&b, 8, 16);
      nir_def *z8 = nir_replicate(&b, nir_imm_float(&b, 0.0f), 8);

      b.fp_math_ctrl = nir_fp_exact;
      nir_def *m0 = nir_cmat_muladd_agx(
         &b, a, bb, z8, .src_type = nir_type_float16,
         .src_type2 = nir_type_float16);
      nir_def *h0 = nir_f2f16(&b, m0);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_def *w0 = nir_f2f32(&b, h0);
      nir_def *m1 = nir_cmat_muladd_agx(
         &b, a, bb, w0, .src_type = nir_type_float16,
         .src_type2 = nir_type_float16);
      nir_store_global(&b, nir_f2f16(&b, m1), nir_imm_int64(&b, 0x1000),
                       .align_mul = 16);

      EXPECT_FALSE(agx_nir_opt_cmat_f16_accum_chain(b.shader));
      ralloc_free(b.shader);
   }

   /* 2. Extra consumer of intermediate f16 result. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cmat_f16_chain_multi_use");
      nir_def *a = nir_load_preamble(&b, 8, 16);
      nir_def *bb = nir_load_preamble(&b, 8, 16);
      nir_def *z8 = nir_replicate(&b, nir_imm_float(&b, 0.0f), 8);

      b.fp_math_ctrl = nir_fp_exact;
      nir_def *m0 = nir_cmat_muladd_agx(
         &b, a, bb, z8, .src_type = nir_type_float16,
         .src_type2 = nir_type_float16);
      nir_def *h0 = nir_f2f16(&b, m0);
      nir_store_global(&b, h0, nir_imm_int64(&b, 0x2000), .align_mul = 16);
      nir_def *w0 = nir_f2f32(&b, h0);
      nir_def *m1 = nir_cmat_muladd_agx(
         &b, a, bb, w0, .src_type = nir_type_float16,
         .src_type2 = nir_type_float16);
      nir_store_global(&b, nir_f2f16(&b, m1), nir_imm_int64(&b, 0x1000),
                       .align_mul = 16);

      EXPECT_FALSE(agx_nir_opt_cmat_f16_accum_chain(b.shader));
      ralloc_free(b.shader);
   }

   /* 3. Cross-block accumulator. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cmat_f16_chain_cross_block");
      nir_def *a = nir_load_preamble(&b, 8, 16);
      nir_def *bb = nir_load_preamble(&b, 8, 16);
      nir_def *cond = nir_i2b(&b, nir_load_preamble(&b, 1, 32));
      nir_def *z8 = nir_replicate(&b, nir_imm_float(&b, 0.0f), 8);

      b.fp_math_ctrl = nir_fp_exact;
      nir_def *m0 = nir_cmat_muladd_agx(
         &b, a, bb, z8, .src_type = nir_type_float16,
         .src_type2 = nir_type_float16);
      nir_def *h0 = nir_f2f16(&b, m0);
      nir_push_if(&b, cond);
      nir_def *w0 = nir_f2f32(&b, h0);
      nir_def *m1 = nir_cmat_muladd_agx(
         &b, a, bb, w0, .src_type = nir_type_float16,
         .src_type2 = nir_type_float16);
      nir_store_global(&b, nir_f2f16(&b, m1), nir_imm_int64(&b, 0x1000),
                       .align_mul = 16);
      nir_pop_if(&b, NULL);

      EXPECT_FALSE(agx_nir_opt_cmat_f16_accum_chain(b.shader));
      ralloc_free(b.shader);
   }
}
