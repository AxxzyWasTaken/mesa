/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"
}

/* Uniform slots go to what every fragment runs before what an if may skip. */
static nir_def *
ubo_load(nir_builder *b, unsigned comps, unsigned offset)
{
   return nir_load_ubo(b, comps, 32, nir_imm_int(b, 0), nir_imm_int(b, offset),
                       .align_mul = 4, .range = 1 << 16);
}

static void
consume(nir_builder *b, nir_def *v)
{
   nir_store_global(b, v, nir_imm_int64(b, 0x1000));
}

static unsigned
main_loads(nir_shader *s, unsigned comps)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         n += intr->intrinsic == nir_intrinsic_load_ubo &&
              intr->def.num_components == comps;
      }
   }
   return n;
}

class PreamblePriority : public testing::Test {
 protected:
   PreamblePriority()
   {
      glsl_type_singleton_init_or_ref();
   }
   ~PreamblePriority()
   {
      glsl_type_singleton_decref();
   }
};

static nir_shader *
cold_branch_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "cold");
   nir_push_if(&b, nir_ine_imm(&b, ubo_load(&b, 1, 0), 0));
   /* Scalars alone overflow the 480 halves, and cost less per half. */
   for (unsigned i = 0; i < 300; ++i)
      consume(&b, ubo_load(&b, 1, 4096 + 4 * i));
   nir_pop_if(&b, NULL);
   for (unsigned i = 0; i < 8; ++i)
      consume(&b, ubo_load(&b, 4, 16 * (i + 1)));
   return b.shader;
}

/* agx_optimize_nir's nir_opt_peephole_select after the constant program. */
static const nir_opt_peephole_select_options flatten = {
   .limit = 64,
   .expensive_alu_ok = true,
};

TEST_F(PreamblePriority, EveryFragmentBeatsAColdBranch)
{
   for (bool agx3c : {false, true}) {
      SCOPED_TRACE(agx3c ? "AGX3C" : "AGX3B");
      nir_shader *s = cold_branch_shader();
      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(s, sizes, true, agx3c, &flatten));
      EXPECT_EQ(main_loads(s, 4), 0u);
      EXPECT_GT(main_loads(s, 1), 0u);
      ralloc_free(s);
   }
}

/* Ifs inside ifs are not much colder than the outermost one: a chain of three
 * loads there (table, descriptor, constant) still outbids single instructions
 * that every fragment runs. */
TEST_F(PreamblePriority, LoadsInNestedIfsBeatTopLevelArithmetic)
{
   for (bool agx3c : {false, true}) {
      SCOPED_TRACE(agx3c ? "AGX3C" : "AGX3B");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "nested");
      nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
      nir_def *u = nir_channel(&b, ubo_load(&b, 2, 0), 0);
      nir_def *conds = ubo_load(&b, 3, 16);

      /* These alone overflow the 480 halves. Each saves one instruction. */
      for (unsigned i = 0; i < 300; ++i)
         x = nir_fadd(&b, x, nir_fmul_imm(&b, u, 1.5 + i));
      consume(&b, x);

      for (unsigned depth = 0; depth < 3; ++depth) {
         nir_push_if(&b, nir_ine_imm(&b, nir_channel(&b, conds, depth), 0));
         consume(&b, nir_imm_int(&b, depth));
      }
      for (unsigned i = 0; i < 40; ++i) {
         nir_def *value = ubo_load(&b, 1, 4096 + 4 * i);
         for (unsigned j = 0; j < 2; ++j) {
            value = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 1), value,
                                 .align_mul = 4, .range = 1 << 16);
         }
         consume(&b, value);
      }
      for (unsigned depth = 0; depth < 3; ++depth)
         nir_pop_if(&b, NULL);

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, agx3c, &flatten));
      EXPECT_EQ(main_loads(b.shader, 1), 0u);
      ralloc_free(b.shader);
   }
}

/* Older AGX2 encoding keeps the plain unweighted order. */
TEST_F(PreamblePriority, UnweightedOnAGX2)
{
   nir_shader *s = cold_branch_shader();
   unsigned sizes[] = {0, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(s, sizes, false, false, &flatten));
   EXPECT_GT(main_loads(s, 4), 0u);
   ralloc_free(s);
}

/* An if whose arms become selects once their loads move runs for every
 * fragment, so its loads keep their full value. */
static nir_shader *
select_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "select");
   nir_def *zero = nir_imm_int(&b, 0), *loads[100];
   nir_push_if(&b, nir_ine_imm(&b, ubo_load(&b, 1, 0), 0));
   for (unsigned i = 0; i < 100; ++i)
      loads[i] = ubo_load(&b, 1, 4096 + 4 * i);
   nir_pop_if(&b, NULL);
   for (unsigned i = 0; i < 100; ++i)
      loads[i] = nir_if_phi(&b, loads[i], zero);
   for (unsigned i = 0; i < 100; ++i)
      consume(&b, loads[i]);
   /* With the scalars, overflows the 480 halves. */
   for (unsigned i = 0; i < 40; ++i)
      consume(&b, ubo_load(&b, 4, 16 * (i + 1)));
   return b.shader;
}

TEST_F(PreamblePriority, AnIfThatBecomesSelectsIsNotCold)
{
   nir_shader *s = select_shader();
   unsigned sizes[] = {0, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(s, sizes, true, false, &flatten));
   EXPECT_EQ(main_loads(s, 1), 0u);
   EXPECT_GT(main_loads(s, 4), 0u);
   ralloc_free(s);

   /* Without the select pass the if stays, and its loads give way. */
   s = select_shader();
   unsigned sizes_branch[] = {0, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(s, sizes_branch, true, false, NULL));
   EXPECT_GT(main_loads(s, 1), 0u);
   ralloc_free(s);
}

TEST_F(PreamblePriority, FreeSlotsStillTakeDeepCode)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "deep");
   nir_def *c = nir_ine_imm(&b, ubo_load(&b, 1, 0), 0);
   nir_push_if(&b, c);
   nir_push_if(&b, c);
   nir_push_if(&b, c);
   /* The store needs a move out of the uniform, the weight must not hide it. */
   consume(&b, ubo_load(&b, 4, 16));
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);

   unsigned sizes[] = {0, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, NULL));
   EXPECT_EQ(main_loads(b.shader, 4), 0u);
   ralloc_free(b.shader);
}

TEST_F(PreamblePriority, FreeSlotsStillTakeAUniformSelect)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "phi");
   nir_push_if(&b, nir_ine_imm(&b, ubo_load(&b, 1, 0), 0));
   nir_def *x = ubo_load(&b, 4, 16);
   nir_push_else(&b, NULL);
   nir_def *y = ubo_load(&b, 4, 32);
   nir_pop_if(&b, NULL);
   consume(&b, nir_if_phi(&b, x, y));

   unsigned sizes[] = {0, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, NULL));
   EXPECT_EQ(main_loads(b.shader, 4), 0u);
   ralloc_free(b.shader);
}

/* Uniform loads executed or used inside a loop outbid top-level scalar loads
 * when the uniform file overflows on AGX3B. */
TEST_F(PreamblePriority, LoopBeatsTopLevelOnAGX3B)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "loop");
   for (unsigned i = 0; i < 280; ++i)
      consume(&b, ubo_load(&b, 1, 4096 + 4 * i));

   /* Pre-loop vec4 load used inside the loop. */
   nir_def *pre_vec = ubo_load(&b, 4, 16);

   nir_push_loop(&b);
   consume(&b, pre_vec);
   for (unsigned i = 0; i < 8; ++i) {
      nir_def *v = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                                nir_imm_int(&b, 32 + 16 * i),
                                .access = ACCESS_CAN_SPECULATE,
                                .align_mul = 4, .range = 1 << 16);
      consume(&b, v);
   }
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, NULL);

   unsigned sizes[] = {0, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, &flatten));
   EXPECT_EQ(main_loads(b.shader, 4), 0u);
   EXPECT_GT(main_loads(b.shader, 1), 0u);
   ralloc_free(b.shader);
}

/* On AGX3B fragment shaders, agx_opt_promote_constants stops at
 * AGX3_FRAGMENT_UNIFORM_END (252), so the preamble can expand past 480 halves
 * while reserving the trailing 12 halves (500..512) for the Borealis fragment
 * epilog's eMRT spill heap pointer (4 halves) and relocated blend constants
 * (8 halves). */
TEST_F(PreamblePriority, FragmentReservesEpilogTailOnAGX3B)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "frag500");
   for (unsigned i = 0; i < 252; ++i)
      consume(&b, ubo_load(&b, 1, 4 * i));

   unsigned sizes[] = {0, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, &flatten));
   EXPECT_GT(main_loads(b.shader, 1), 0u);
   EXPECT_GT(sizes[0], 480u);
   EXPECT_LE(sizes[0], AGX3B_FRAGMENT_PREAMBLE_LIMIT);
   EXPECT_LE(ALIGN_POT(sizes[0], 4u), AGX3B_FRAGMENT_PREAMBLE_LIMIT);
   ralloc_free(b.shader);
}

TEST_F(PreamblePriority, RelocateUnorderedSlotsWithInteriorReads)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "interior-preamble-read");
   nir_function *pre = nir_function_create(b.shader, "preamble");
   b.impl->preamble = pre;
   nir_builder pb = nir_builder_at(nir_before_impl(nir_function_impl_create(pre)));

   /* The high flag moves first. The remaining slots follow their original
    * base order, regardless of store order. Read the second half of a vec2.
    */
   nir_store_preamble(&pb, nir_imm_int(&pb, 1), .base = 300);
   nir_store_preamble(&pb, nir_imm_ivec2(&pb, 2, 3), .base = 16);
   nir_store_preamble(&pb, nir_imm_int(&pb, 4), .base = 8);
   nir_def *flag = nir_load_preamble(&b, 1, 32, .base = 300);
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 18);
   nir_push_if(&b, nir_ine_imm(&b, flag, 0));
   consume(&b, x);
   nir_pop_if(&b, nullptr);

   unsigned size = 302;
   ASSERT_TRUE(agx_nir_place_preamble_handles_low(
      b.shader, 8, size, &size, 504, false, false, true, true, false));
   EXPECT_EQ(nir_intrinsic_base(nir_def_as_intrinsic(flag)), 8u);
   EXPECT_EQ(nir_intrinsic_base(nir_def_as_intrinsic(x)), 14u);
   ralloc_free(b.shader);
}

/* Relocating a high preamble handle or flag must never grow an AGX3B/AGX3C
 * fragment shader's allocated uniform size past AGX3B_FRAGMENT_PREAMBLE_LIMIT
 * (500) through alignment padding: pack without alignment waste when possible,
 * and strictly refuse when no zero-growth layout exists. */
TEST_F(PreamblePriority, FragmentHandleRelocationRespectsEpilogTailOnAGX3B)
{
   /* 1. Zero-waste repacking fits a saturated 500-half preamble without
    *    growing into the epilog tail. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "reloc500_pack");
      nir_function *pre = nir_function_create(b.shader, "preamble");
      nir_function_impl *pre_impl = nir_function_impl_create(pre);
      b.impl->preamble = pre;

      /* Layout inside [8, 500):
       * - 8..12:    4-half 64-bit export (align 4)
       * - 12..496:  242 2-half 32-bit exports (484 halves, even count)
       * - 496..498: 2-half 32-bit flag export (above 256 -> triggers relocation)
       * - 498..500: 2-half 32-bit export
       * Grouping the 4-aligned export after an even count of 2-half exports
       * avoids alignment padding and keeps allocated == 500. */
      nir_builder pb = nir_builder_at(nir_before_impl(pre_impl));
      nir_store_preamble(&pb, nir_imm_int64(&pb, 1), .base = 8,
                         .preamble_class = nir_preamble_class_general);
      for (int base = 12; base < 496; base += 2) {
         nir_store_preamble(&pb, nir_imm_int(&pb, base), .base = base,
                            .preamble_class = nir_preamble_class_general);
      }
      nir_store_preamble(&pb, nir_imm_int(&pb, 1), .base = 496,
                         .preamble_class = nir_preamble_class_general);
      nir_store_preamble(&pb, nir_imm_int(&pb, 2), .base = 498,
                         .preamble_class = nir_preamble_class_general);

      nir_def *u64 = nir_load_preamble(
         &b, 1, 64, .base = 8, .preamble_class = nir_preamble_class_general);
      nir_def *flag_word = nir_load_preamble(
         &b, 1, 32, .base = 496, .preamble_class = nir_preamble_class_general);
      nir_def *tail = nir_load_preamble(
         &b, 1, 32, .base = 498, .preamble_class = nir_preamble_class_general);
      nir_push_if(&b, nir_ine_imm(&b, flag_word, 0));
      consume(&b, nir_u2u32(&b, u64));
      nir_push_else(&b, NULL);
      consume(&b, tail);
      nir_pop_if(&b, NULL);

      unsigned allocated = 500;
      EXPECT_TRUE(agx_nir_place_preamble_handles_low(
         b.shader, 8, allocated, &allocated, AGX3B_FRAGMENT_PREAMBLE_LIMIT,
         false, false, true, true, false));
      EXPECT_EQ(allocated, 500u);
      EXPECT_LT(nir_intrinsic_base(nir_instr_as_intrinsic(nir_def_instr(flag_word))),
                256u);
      EXPECT_EQ(nir_intrinsic_base(nir_instr_as_intrinsic(nir_def_instr(u64))) & 3u,
                0u);
      ralloc_free(b.shader);
   }

   /* 2. Irreducible overflow (two 1-half slots whose padded pairs exceed 500)
    *    with no matching low non-priority swap target must strictly refuse
    *    and leave allocated == 500. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "reloc500_refuse");
      nir_function *pre = nir_function_create(b.shader, "preamble");
      nir_function_impl *pre_impl = nir_function_impl_create(pre);
      b.impl->preamble = pre;

      nir_builder pb = nir_builder_at(nir_before_impl(pre_impl));
      /* Two 1-half slots at 8 and 9 share one pair (pad_size 2 each -> +2h
       * growth if repacked). The rest of [12, 496) are 4-half slots, so a
       * 2-half flag at 498 cannot swap with any low non-priority slot. */
      nir_store_preamble(&pb, nir_imm_intN_t(&pb, 1, 16), .base = 8,
                         .preamble_class = nir_preamble_class_general);
      nir_store_preamble(&pb, nir_imm_intN_t(&pb, 2, 16), .base = 9,
                         .preamble_class = nir_preamble_class_general);
      nir_store_preamble(&pb, nir_imm_intN_t(&pb, 3, 16), .base = 10,
                         .preamble_class = nir_preamble_class_general);
      nir_store_preamble(&pb, nir_imm_intN_t(&pb, 4, 16), .base = 11,
                         .preamble_class = nir_preamble_class_general);
      for (int base = 12; base < 496; base += 4) {
         nir_store_preamble(&pb, nir_imm_int64(&pb, base), .base = base,
                            .preamble_class = nir_preamble_class_general);
      }
      nir_store_preamble(&pb, nir_imm_int(&pb, 1), .base = 496,
                         .preamble_class = nir_preamble_class_general);
      nir_store_preamble(&pb, nir_imm_int(&pb, 2), .base = 498,
                         .preamble_class = nir_preamble_class_general);

      nir_def *flag_word = nir_load_preamble(
         &b, 1, 32, .base = 498, .preamble_class = nir_preamble_class_general);
      nir_def *h0 = nir_load_preamble(
         &b, 1, 16, .base = 8, .preamble_class = nir_preamble_class_general);
      nir_push_if(&b, nir_ine_imm(&b, flag_word, 0));
      consume(&b, nir_u2u32(&b, h0));
      nir_pop_if(&b, NULL);

      unsigned allocated = 500;
      EXPECT_FALSE(agx_nir_place_preamble_handles_low(
         b.shader, 8, allocated, &allocated, AGX3B_FRAGMENT_PREAMBLE_LIMIT,
         false, false, true, true, false));
      EXPECT_EQ(allocated, 500u);
      ralloc_free(b.shader);
   }
}

/* Saturated 500-half fragment preambles must relocate high texture handles
 * below u256 without alignment growth (including reserved == 2 mod 4 and the
 * zero-growth in-place swap fallback when repacking exceeds limit). */
TEST_F(PreamblePriority, FragmentHandleRelocationPacksSaturated500AndSwapFallback)
{
   /* 1. reserved == 10 (2 mod 4), high bindless texture handle at base 496. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "reloc500_hdl_mod2");
      nir_function *pre = nir_function_create(b.shader, "preamble");
      nir_function_impl *pre_impl = nir_function_impl_create(pre);
      b.impl->preamble = pre;

      nir_builder pb = nir_builder_at(nir_before_impl(pre_impl));
      nir_store_preamble(&pb, nir_imm_int(&pb, 10), .base = 10,
                         .preamble_class = nir_preamble_class_general);
      for (int base = 12; base < 100; base += 4) {
         nir_store_preamble(&pb, nir_imm_int64(&pb, base), .base = base,
                            .preamble_class = nir_preamble_class_general);
      }
      for (int base = 100; base < 496; base += 2) {
         nir_store_preamble(&pb, nir_imm_int(&pb, base), .base = base,
                            .preamble_class = nir_preamble_class_general);
      }
      nir_store_preamble(&pb, nir_imm_int64(&pb, 0x1234), .base = 496,
                         .preamble_class = nir_preamble_class_general);

      nir_def *hdl = nir_bindless_image_agx(&b, nir_imm_int(&b, 0),
                                            .desc_set = 496);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        nir_imm_ivec2(&b, 0, 0));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, hdl);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      consume(&b, &tex->def);

      unsigned allocated = 500;
      EXPECT_TRUE(agx_nir_place_preamble_handles_low(
         b.shader, 10, allocated, &allocated, AGX3B_FRAGMENT_PREAMBLE_LIMIT,
         false, false, true, true, false));
      EXPECT_EQ(allocated, 500u);
      unsigned new_base =
         nir_intrinsic_desc_set(nir_instr_as_intrinsic(nir_def_instr(hdl)));
      EXPECT_LE(new_base, 252u);
      EXPECT_EQ(new_base & 3u, 0u);
      ralloc_free(b.shader);
   }

   /* 2. Irreducible 1-half repacking overflow falls back to in-place swap of
    *    the high 4-half texture handle with a low 4-half non-priority slot. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "reloc500_hdl_swap");
      nir_function *pre = nir_function_create(b.shader, "preamble");
      nir_function_impl *pre_impl = nir_function_impl_create(pre);
      b.impl->preamble = pre;

      nir_builder pb = nir_builder_at(nir_before_impl(pre_impl));
      nir_store_preamble(&pb, nir_imm_intN_t(&pb, 1, 16), .base = 8,
                         .preamble_class = nir_preamble_class_general);
      nir_store_preamble(&pb, nir_imm_intN_t(&pb, 2, 16), .base = 9,
                         .preamble_class = nir_preamble_class_general);
      nir_store_preamble(&pb, nir_imm_int(&pb, 10), .base = 10,
                         .preamble_class = nir_preamble_class_general);
      nir_store_preamble(&pb, nir_imm_int64(&pb, 12), .base = 12,
                         .preamble_class = nir_preamble_class_general);
      for (int base = 16; base < 496; base += 2) {
         nir_store_preamble(&pb, nir_imm_int(&pb, base), .base = base,
                            .preamble_class = nir_preamble_class_general);
      }
      nir_store_preamble(&pb, nir_imm_int64(&pb, 0x5678), .base = 496,
                         .preamble_class = nir_preamble_class_general);

      nir_def *u64 = nir_load_preamble(
         &b, 1, 64, .base = 12, .preamble_class = nir_preamble_class_general);
      nir_def *hdl = nir_bindless_image_agx(&b, nir_imm_int(&b, 0),
                                            .desc_set = 496);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        nir_imm_ivec2(&b, 0, 0));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, hdl);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      consume(&b, &tex->def);
      consume(&b, nir_u2u32(&b, u64));

      unsigned allocated = 500;
      EXPECT_TRUE(agx_nir_place_preamble_handles_low(
         b.shader, 8, allocated, &allocated, AGX3B_FRAGMENT_PREAMBLE_LIMIT,
         false, false, true, true, false));
      EXPECT_EQ(allocated, 500u);
      EXPECT_EQ(nir_intrinsic_desc_set(nir_instr_as_intrinsic(nir_def_instr(hdl))),
                12u);
      EXPECT_EQ(nir_intrinsic_base(nir_instr_as_intrinsic(nir_def_instr(u64))),
                496u);
      ralloc_free(b.shader);
   }
}

/* Compaction during handle relocation must only shrink *allocated_inout when
 * the preamble saturated the uniform file (allocated >= max_allocated). When
 * headroom below the limit was already reserved for promoted constants, keep
 * *allocated_inout intact so dead-export holes do not expand high-uniform
 * constant promotion past the preamble allocator's budget. */
TEST_F(PreamblePriority, RelocateLowPreservesNonSaturatedReserveAndShrinksSaturated)
{
   /* 1. Non-saturated compute preamble (480 < 512) with a 10-half hole from
    *    removed exports keeps allocated == 480 while relocating the handle. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "reloc_nonsat_reserve");
      nir_function *pre = nir_function_create(b.shader, "preamble");
      nir_function_impl *pre_impl = nir_function_impl_create(pre);
      b.impl->preamble = pre;

      nir_builder pb = nir_builder_at(nir_before_impl(pre_impl));
      /* Populate [8, 466) and leave [466, 476) as a 10-half dead-export hole
       * before the 4-half texture handle at [476, 480). */
      for (int base = 8; base < 466; base += 2) {
         nir_store_preamble(&pb, nir_imm_int(&pb, base), .base = base,
                            .preamble_class = nir_preamble_class_general);
      }
      nir_store_preamble(&pb, nir_imm_int64(&pb, 0x1234), .base = 476,
                         .preamble_class = nir_preamble_class_general);

      nir_def *hdl = nir_bindless_image_agx(&b, nir_imm_int(&b, 0),
                                            .desc_set = 476);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        nir_imm_ivec2(&b, 0, 0));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, hdl);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      consume(&b, &tex->def);

      unsigned allocated = 480;
      EXPECT_TRUE(agx_nir_place_preamble_handles_low(
         b.shader, 8, allocated, &allocated, AGX_NUM_UNIFORMS, false, false,
         true, true, true));
      EXPECT_EQ(allocated, 480u);
      unsigned new_base =
         nir_intrinsic_desc_set(nir_instr_as_intrinsic(nir_def_instr(hdl)));
      EXPECT_LE(new_base, 252u);
      EXPECT_EQ(new_base & 3u, 0u);
      ralloc_free(b.shader);
   }

   /* 2. Saturated fragment preamble (500 == AGX3B_FRAGMENT_PREAMBLE_LIMIT)
    *    with a 4-half hole reclaims the hole (500 -> 496) so rodata is not
    *    starved to 0 bytes. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "reloc_sat_reclaim");
      nir_function *pre = nir_function_create(b.shader, "preamble");
      nir_function_impl *pre_impl = nir_function_impl_create(pre);
      b.impl->preamble = pre;

      nir_builder pb = nir_builder_at(nir_before_impl(pre_impl));
      for (int base = 8; base < 492; base += 2) {
         nir_store_preamble(&pb, nir_imm_int(&pb, base), .base = base,
                            .preamble_class = nir_preamble_class_general);
      }
      nir_store_preamble(&pb, nir_imm_int64(&pb, 0x5678), .base = 496,
                         .preamble_class = nir_preamble_class_general);

      nir_def *hdl = nir_bindless_image_agx(&b, nir_imm_int(&b, 0),
                                            .desc_set = 496);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        nir_imm_ivec2(&b, 0, 0));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, hdl);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      consume(&b, &tex->def);

      unsigned allocated = 500;
      EXPECT_TRUE(agx_nir_place_preamble_handles_low(
         b.shader, 8, allocated, &allocated, AGX3B_FRAGMENT_PREAMBLE_LIMIT,
         false, false, true, true, false));
      EXPECT_EQ(allocated, 496u);
      unsigned new_base =
         nir_intrinsic_desc_set(nir_instr_as_intrinsic(nir_def_instr(hdl)));
      EXPECT_LE(new_base, 252u);
      EXPECT_EQ(new_base & 3u, 0u);
      ralloc_free(b.shader);
   }
}

TEST_F(PreamblePriority, FragmentRespectsMaxGeneralUniformCapOnAGX3B)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "frag480");
   for (unsigned i = 0; i < 252; ++i)
      consume(&b, ubo_load(&b, 1, 4 * i));

   unsigned sizes[] = {0, 1000, 1000};
   ASSERT_TRUE(
      agx_nir_opt_preamble_capped(b.shader, sizes, true, false, false, false,
                                  480u, &flatten));
   EXPECT_GT(sizes[0], 0u);
   EXPECT_LE(sizes[0], 480u);
   ralloc_free(b.shader);
}

TEST_F(PreamblePriority, SaturatedAGX3BPreambleReservesForHotLoopConstants)
{
   /* Saturated AGX3B fragment shader with 12 distinct hot loop float constants
    * reserves 24 halves below the 500-half fragment promotion ceiling (<= 476). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options, "frag_res");
      nir_def *acc = nir_channel(&b, nir_load_frag_coord(&b), 0);
      for (unsigned i = 0; i < 252; ++i)
         acc = nir_fadd(&b, acc, ubo_load(&b, 1, 4 * i));

      nir_push_loop(&b);
      for (unsigned i = 0; i < 12; ++i)
         acc = nir_ffma(&b, acc, nir_imm_float(&b, 1.375f + 0.125f * i),
                        nir_imm_float(&b, 0.25f));
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, NULL);
      consume(&b, acc);

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, &flatten));
      EXPECT_GT(sizes[0], 400u);
      EXPECT_LE(sizes[0], 476u);
      ralloc_free(b.shader);
   }

   /* Saturated AGX3B compute shader with 12 distinct hot loop float constants
    * reserves 24 halves below 512 (<= 488). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "cs_res");
      nir_def *acc = nir_u2f32(&b, nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0));
      for (unsigned i = 0; i < 252; ++i)
         acc = nir_fadd(&b, acc, ubo_load(&b, 1, 4 * i));

      nir_push_loop(&b);
      for (unsigned i = 0; i < 12; ++i)
         acc = nir_fadd(&b, acc, nir_imm_float(&b, 2.375f + 0.125f * i));
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, NULL);
      nir_store_global(&b, acc, nir_imm_int64(&b, 0x1000), .write_mask = 1);

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, &flatten));
      EXPECT_GT(sizes[0], 400u);
      EXPECT_LE(sizes[0], 488u);
      ralloc_free(b.shader);
   }
}

static unsigned
main_const_agx_loads(nir_shader *s, unsigned comps)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         n += intr->intrinsic == nir_intrinsic_load_constant_agx &&
              intr->def.num_components == comps;
      }
   }
   return n;
}

static unsigned
main_alu_op_count(nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == op)
            n++;
      }
   }
   return n;
}

/* Under a saturated AGX3B preamble, multi-use cross-block load_constant_agx
 * vectors must outbid single-use 1-cycle uniform ALU (fmul/fadd/bcsel/fneg)
 * even when the cheap ALU sits inside a loop. */
TEST_F(PreamblePriority, SaturatedPreambleFavorsCrossBlockUboOverSingleUseUniformAlu)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "sat_alu");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *u0 = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *u1 = nir_load_preamble(&b, 1, 32, .base = 10);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *div = nir_u2f32(&b, gid);

   /* 8 vec4 load_constant_agx (64 halves) used across >= 4 distinct blocks. */
   nir_def *vecs[8];
   for (unsigned i = 0; i < 8; ++i) {
      vecs[i] = nir_load_constant_agx(
         &b, 4, 32, base, nir_imm_int(&b, i * 4),
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                              ACCESS_CAN_REORDER |
                                              ACCESS_CAN_SPECULATE),
         .base = 2, .format = PIPE_FORMAT_R32_UINT);
   }

   for (unsigned blk = 0; blk < 5; ++blk) {
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, gid, 1u << blk), 0));
      nir_def *acc = div;
      for (unsigned i = 0; i < 8; ++i)
         acc = nir_fadd(&b, acc, nir_channel(&b, vecs[i], blk & 3));
      consume(&b, acc);
      nir_pop_if(&b, NULL);
   }

   /* 260 single-use uniform fmuls inside a loop (520 halves > 504 limit). */
   nir_push_loop(&b);
   nir_def *loop_acc = div;
   for (unsigned i = 0; i < 260; ++i) {
      nir_def *m = nir_fmul(&b, u0, nir_imm_float(&b, (float)(i + 1) * 0.25f));
      loop_acc = nir_fadd(&b, loop_acc, m);
   }
   /* Also mix in single-use uniform fadd so both opcodes are exercised. */
   nir_def *fa = nir_fadd(&b, u0, u1);
   loop_acc = nir_fadd(&b, loop_acc, fa);
   consume(&b, loop_acc);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, NULL);

   unsigned sizes[] = {16, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, &flatten));
   EXPECT_EQ(main_const_agx_loads(b.shader, 4), 0u);
   EXPECT_GT(main_alu_op_count(b.shader, nir_op_fmul), 0u);
   ralloc_free(b.shader);
}

/* A single top-level compute bounds guard (`if (gid < dims)`) wrapping > 80%
 * of main's blocks must not incur the /8 cold-branch penalty: its loads keep
 * full weight against entry-block loads while speculative inner branches still
 * lose priority. */
TEST_F(PreamblePriority, TopLevelComputeGuardNotPenalizedOnAGX3B)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "compute_guard");
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *dims = ubo_load(&b, 1, 0);

   /* 240 single-use scalar loads in the entry block (480 halves). If the top-
    * level compute guard were penalized /8, these entry-block loads would
    * outbid the guard body's multi-use cross-block vec4 loads. */
   for (unsigned i = 0; i < 240; ++i)
      consume(&b, ubo_load(&b, 1, 4096 + 4 * i));

   /* Single top-level bounds guard wrapping > 80% of main's blocks (5 inner
    * branches = 15 blocks inside then_list vs 3 outside -> 88.9% wrapped). */
   nir_push_if(&b, nir_ult(&b, gid, dims));
   nir_def *hot_vecs[4];
   for (unsigned i = 0; i < 4; ++i) {
      hot_vecs[i] = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                                 nir_imm_int(&b, 16 * (i + 1)),
                                 .access = ACCESS_CAN_SPECULATE,
                                 .align_mul = 4, .range = 1 << 16);
   }

   for (unsigned k = 0; k < 5; ++k) {
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, gid, 1u << k), 0));
      for (unsigned i = 0; i < 4; ++i)
         consume(&b, nir_channel(&b, hot_vecs[i], k & 3));
      if (k == 0) {
         /* Speculative inner branch scalars must still be penalized /8. */
         for (unsigned j = 0; j < 60; ++j) {
            nir_def *s = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                      nir_imm_int(&b, 8192 + 4 * j),
                                      .access = ACCESS_CAN_SPECULATE,
                                      .align_mul = 4, .range = 1 << 16);
            consume(&b, s);
         }
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   unsigned sizes[] = {0, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, &flatten));
   EXPECT_EQ(main_loads(b.shader, 4), 0u);
   EXPECT_GT(main_loads(b.shader, 1), 0u);
   ralloc_free(b.shader);
}

/* Verify the clone-skipping fast-path in surviving_branches() preserves exact
 * branch survival semantics for:
 *  1. Divergent-ALU-limit cold branches (exceeding flatten.limit),
 *  2. Nested collapsible ifs (nir_opt_collapse_if collapses outer into inner
 *     so the collapsible pair keeps /8 weight and beats a non-collapsible
 *     2-level nested branch at /24 weight). */
TEST_F(PreamblePriority, SurvivingBranchFastPathMatchesExactFlattenSemantics)
{
   /* 1. Single-block if with > flatten.limit (64) divergent ALU ops stays cold. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options, "div_alu");
      nir_def *div = nir_channel(&b, nir_load_frag_coord(&b), 0);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_push_if(&b, nir_ine_imm(&b, ubo_load(&b, 1, 0), 0));
      nir_def *acc = div;
      for (unsigned i = 0; i < 260; ++i)
         acc = nir_fadd(&b, acc, ubo_load(&b, 1, 4096 + 4 * i));
      nir_pop_if(&b, NULL);
      consume(&b, nir_if_phi(&b, acc, zero));

      for (unsigned i = 0; i < 8; ++i)
         consume(&b, ubo_load(&b, 4, 16 * (i + 1)));

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, &flatten));
      EXPECT_EQ(main_loads(b.shader, 4), 0u);
      EXPECT_GT(main_loads(b.shader, 1), 0u);
      ralloc_free(b.shader);
   }

   /* 2. Collapsible nested if (`if (c1) { if (c2) { ... } }`, /8 after collapse)
    *    beats non-collapsible 2-level nested if (`if (c1) { store; if (c2) ... }`,
    *    /24) under saturated AGX3B preamble. Per half of storage, the vec3 loads
    *    are worth twice the vec2 loads, and only 2/3 without the collapse. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options, "collapse");
      nir_def *c1 = nir_ine_imm(&b, ubo_load(&b, 1, 0), 0);
      nir_def *c2 = nir_ine_imm(&b, ubo_load(&b, 1, 4), 0);

      /* Non-collapsible 2-level branch (store in outer then block): /24 weight. */
      nir_push_if(&b, c1);
      consume(&b, nir_imm_int(&b, 1));
      nir_push_if(&b, c2);
      for (unsigned i = 0; i < 130; ++i)
         consume(&b, ubo_load(&b, 2, 4096 + 8 * i));
      nir_pop_if(&b, NULL);
      nir_pop_if(&b, NULL);

      /* Collapsible 2-level branch (empty outer then/else): collapses to 1 level (/8). */
      nir_push_if(&b, c1);
      nir_push_if(&b, c2);
      for (unsigned i = 0; i < 8; ++i)
         consume(&b, ubo_load(&b, 3, 16 * (i + 1)));
      nir_pop_if(&b, NULL);
      nir_pop_if(&b, NULL);

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, &flatten));
      EXPECT_EQ(main_loads(b.shader, 3), 0u);
      EXPECT_GT(main_loads(b.shader, 2), 0u);
      ralloc_free(b.shader);
   }
}

/* On AGX3C, compute and vertex preambles expand past 480 halves up to 504
 * halves while respecting explicit caps and reserving room below 512 for hot
 * promoted constants in main. */
TEST_F(PreamblePriority, Agx3cComputeExpandsTo504AndReservesHotConstants)
{
   /* 1. Without hot constants in main, AGX3C compute fills past 480 up to 504. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3c_cs504");
      for (unsigned i = 0; i < 260; ++i)
         consume(&b, ubo_load(&b, 1, 4 * i));

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, true, &flatten));
      EXPECT_GT(sizes[0], 480u);
      EXPECT_LE(sizes[0], 504u);
      ralloc_free(b.shader);
   }

   /* 2. Explicit caller cap (such as the 476-half fog reserve) is preserved. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3c_cs476");
      for (unsigned i = 0; i < 260; ++i)
         consume(&b, ubo_load(&b, 1, 4 * i));

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble_capped(b.shader, sizes, true, true, false,
                                              false, 476u, &flatten));
      EXPECT_LE(sizes[0], 476u);
      ralloc_free(b.shader);
   }

   /* 3. With >= 12 hot loop 32-bit float constants in main, AGX3C compute
    *    reserves 24 halves below AGX_NUM_UNIFORMS (512 -> <= 488). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3c_cs_const_reserve");
      nir_def *gid = nir_u2f32(
         &b, nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0));
      for (unsigned i = 0; i < 260; ++i)
         consume(&b, ubo_load(&b, 1, 4 * i));

      nir_push_loop(&b);
      nir_def *acc = gid;
      for (unsigned i = 0; i < 12; ++i)
         acc = nir_fadd(&b, acc, nir_imm_float(&b, 1.37f + (float)i * 0.13f));
      consume(&b, acc);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, NULL);

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, true, &flatten));
      EXPECT_LE(sizes[0], 488u);
      ralloc_free(b.shader);
   }
}

TEST_F(PreamblePriority, AGX3CPreamble480RollbackHeuristic)
{
   struct agx_shader_info base = {};
   struct agx_shader_info expanded = {};

   /* Unchanged occupancy (248 halves -> 384 threads) with added spills: roll back */
   base.nr_gprs = 248;
   base.stats.spills = 113;
   base.stats.fills = 197;
   base.ra_spill_ops = 310;
   base.scratch_size = 64;

   expanded = base;
   expanded.stats.spills = 120;
   expanded.stats.fills = 192;
   expanded.ra_spill_ops = 312;
   EXPECT_TRUE(agx_agx3c_preamble_480_should_rollback(&base, &expanded));

   /* Unchanged occupancy (136 halves -> 768 threads) with added spills: roll back */
   base = {};
   base.nr_gprs = 136;
   base.stats.spills = 22;
   base.stats.fills = 23;
   base.ra_spill_ops = 45;
   base.scratch_size = 24;

   expanded = base;
   expanded.stats.spills = 25;
   expanded.stats.fills = 26;
   expanded.ra_spill_ops = 51;
   EXPECT_TRUE(agx_agx3c_preamble_480_should_rollback(&base, &expanded));

   /* Improved occupancy tier keeps expanded 504 budget even if spills exist */
   base = {};
   base.nr_gprs = 160;
   base.stats.spills = 10;
   base.stats.fills = 10;
   base.ra_spill_ops = 20;

   expanded = base;
   expanded.nr_gprs = 144;
   expanded.stats.spills = 12;
   expanded.stats.fills = 12;
   expanded.ra_spill_ops = 24;
   EXPECT_FALSE(agx_agx3c_preamble_480_should_rollback(&base, &expanded));

   /* Unchanged occupancy with fewer spills keeps expanded 504 budget */
   base = {};
   base.nr_gprs = 184;
   base.stats.spills = 20;
   base.stats.fills = 20;
   base.ra_spill_ops = 40;

   expanded = base;
   expanded.stats.spills = 16;
   expanded.stats.fills = 16;
   expanded.ra_spill_ops = 32;
   EXPECT_FALSE(agx_agx3c_preamble_480_should_rollback(&base, &expanded));
}

TEST_F(PreamblePriority, SurvivingBranchInsideLoopBeatsOuterColdAndPreLoop)
{
   auto spec_ubo = [](nir_builder *b, unsigned comps, unsigned off) {
      return nir_load_ubo(b, comps, 32, nir_imm_int(b, 0), nir_imm_int(b, off),
                          .access = ACCESS_CAN_SPECULATE,
                          .align_mul = 4, .range = 1 << 16);
   };

   /* Inside a loop, a surviving branch gets /2 instead of /8 so its loop-scaled
    * weight (8 / 2 = 4.0) lets vec4 loads (benefit/size 1.5) beat unconditional
    * pre-loop vec2 loads (weight 1.0, benefit/size 0.75); with /8 they would
    * drop to 0.375 and lose. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "loop_if_vs_preloop");
      nir_def *cond = nir_ine_imm(&b, ubo_load(&b, 1, 0), 0);

      for (unsigned i = 0; i < 150; ++i)
         consume(&b, ubo_load(&b, 2, 4096 + 8 * i));

      nir_push_loop(&b);
      nir_push_if(&b, cond);
      for (unsigned i = 0; i < 8; ++i)
         consume(&b, spec_ubo(&b, 4, 16 * (i + 1)));
      nir_pop_if(&b, NULL);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, NULL);

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, &flatten));
      EXPECT_EQ(main_loads(b.shader, 4), 0u);
      EXPECT_GT(main_loads(b.shader, 2), 0u);
      ralloc_free(b.shader);
   }

   /* Unconditional loop-body loads (weight 8.0) still beat a loop-internal
    * surviving branch (weight 4.0) of the same width under saturated preamble. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "loop_uncond_vs_if");
      nir_def *cond = nir_ine_imm(&b, ubo_load(&b, 1, 0), 0);

      nir_push_loop(&b);
      nir_push_if(&b, cond);
      for (unsigned i = 0; i < 150; ++i)
         consume(&b, spec_ubo(&b, 2, 4096 + 8 * i));
      nir_pop_if(&b, NULL);
      for (unsigned i = 0; i < 8; ++i)
         consume(&b, spec_ubo(&b, 2, 16 + 8 * i));
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, NULL);

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, &flatten));
      /* All 8 unconditional loop loads (offsets 16..72) must be hoisted. */
      unsigned uncond_left = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_ubo &&
                nir_src_as_uint(intr->src[1]) >= 16 && nir_src_as_uint(intr->src[1]) < 1024)
               uncond_left++;
         }
      }
      EXPECT_EQ(uncond_left, 0u);
      EXPECT_GT(main_loads(b.shader, 2), 0u);
      ralloc_free(b.shader);
   }
}

/* A loop in nested ifs repeats its loads once it runs, so those outbid loads
 * that run once at the top level. The same loads in the same ifs without the
 * loop do not. */
TEST_F(PreamblePriority, LoopInNestedIfsBeatsTopLevel)
{
   for (auto stage : {MESA_SHADER_COMPUTE, MESA_SHADER_FRAGMENT}) {
      for (bool agx3c : {false, true}) {
         for (bool loop : {false, true}) {
            SCOPED_TRACE(testing::Message() << "stage " << stage << " agx3c "
                                            << agx3c << " loop " << loop);
            nir_builder b = nir_builder_init_simple_shader(
               stage, &agx_nir_options, "loop_in_ifs");
            nir_def *conds = ubo_load(&b, 4, 0);

            /* These alone overflow the uniform file. */
            for (unsigned i = 0; i < 260; ++i)
               consume(&b, ubo_load(&b, 2, 4096 + 8 * i));

            /* The stores keep the ifs from collapsing into one. */
            for (unsigned depth = 0; depth < 2; ++depth) {
               nir_push_if(&b,
                           nir_ine_imm(&b, nir_channel(&b, conds, depth), 0));
               consume(&b, nir_imm_int(&b, depth));
            }
            if (loop)
               nir_push_loop(&b);
            for (unsigned i = 0; i < 8; ++i) {
               consume(&b, nir_load_ubo(&b, 3, 32, nir_imm_int(&b, 0),
                                        nir_imm_int(&b, 16 * (i + 1)),
                                        .access = ACCESS_CAN_SPECULATE,
                                        .align_mul = 4, .range = 1 << 16));
            }
            if (loop) {
               nir_jump(&b, nir_jump_break);
               nir_pop_loop(&b, NULL);
            }
            for (unsigned depth = 0; depth < 2; ++depth)
               nir_pop_if(&b, NULL);

            unsigned sizes[] = {0, 1000, 1000};
            ASSERT_TRUE(
               agx_nir_opt_preamble(b.shader, sizes, true, agx3c, &flatten));
            EXPECT_EQ(main_loads(b.shader, 3), loop ? 0u : 8u);
            EXPECT_GT(main_loads(b.shader, 2), 0u);
            ralloc_free(b.shader);
         }
      }
   }
}

/* A ray kernel that repeats one load at many sites four ifs deep saves more
 * than one top-level load does, so that load wins the last uniforms. */
enum traversal { NO_TRAVERSAL, TRAVERSAL_AGX3C, TRAVERSAL_GEN1 };

static nir_shader *
repeated_deep_load_shader(enum traversal traversal)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "repeat");
   for (unsigned i = 0; i < 280; ++i)
      consume(&b, ubo_load(&b, 1, 4096 + 4 * i));

   nir_def *id = nir_load_local_invocation_index(&b);
   if (traversal == TRAVERSAL_AGX3C) {
      nir_enter_query_agx(&b);
      nir_intersect_ray_agx(&b, nir_imm_int64(&b, 0x100),
                            nir_imm_int64(&b, 0x200), nir_imm_int(&b, 0),
                            nir_imm_int(&b, 0), id);
   } else if (traversal == TRAVERSAL_GEN1) {
      nir_intersect_ray_gen1_agx(&b, nir_imm_int64(&b, 0x100),
                                 nir_imm_int64(&b, 0x200), id,
                                 nir_imm_int(&b, 0));
   }

   /* Sibling branches, so that no copy dominates another. */
   for (unsigned i = 0; i < 200; ++i) {
      for (unsigned depth = 0; depth < 4; ++depth)
         nir_push_if(&b, nir_ieq_imm(&b, id, 4 * i + depth));
      consume(&b, nir_load_ubo(&b, 2, 32, nir_imm_int(&b, 0),
                               nir_imm_int(&b, 16),
                               .access = ACCESS_CAN_SPECULATE,
                               .align_mul = 4, .range = 1 << 16));
      for (unsigned depth = 0; depth < 4; ++depth)
         nir_pop_if(&b, NULL);
   }
   return b.shader;
}

TEST_F(PreamblePriority, RepeatedDeepLoadWinsInAGX3CRayKernels)
{
   for (auto traversal : {NO_TRAVERSAL, TRAVERSAL_AGX3C}) {
      SCOPED_TRACE(traversal);
      nir_shader *s = repeated_deep_load_shader(traversal);
      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(s, sizes, true, true, NULL));
      EXPECT_EQ(main_loads(s, 2), traversal ? 0u : 200u);
      EXPECT_GT(main_loads(s, 1), 0u);
      ralloc_free(s);
   }
}

TEST_F(PreamblePriority, RepeatedDeepLoadWinsInAGX3BRayKernels)
{
   for (auto traversal : {NO_TRAVERSAL, TRAVERSAL_GEN1}) {
      SCOPED_TRACE(traversal);
      nir_shader *s = repeated_deep_load_shader(traversal);
      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(s, sizes, true, false, NULL));
      EXPECT_EQ(main_loads(s, 2), traversal ? 0u : 200u);
      EXPECT_GT(main_loads(s, 1), 0u);
      ralloc_free(s);
   }
}

/* Components that the constant program exports, and that main reads. */
struct trim_result {
   unsigned stored_comps, loaded_comps;
};

static trim_result
count_exports(nir_shader *s)
{
   trim_result r = {};
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_preamble)
               r.stored_comps += intr->src[0].ssa->num_components;
            else if (intr->intrinsic == nir_intrinsic_load_preamble)
               r.loaded_comps += intr->def.num_components;
         }
      }
   }
   return r;
}

/* Read channels in the ALU instructions that use them, not through moves. */
static void
fold_channels(nir_shader *s)
{
   nir_opt_copy_prop(s);
   nir_opt_dce(s);
   nir_validate_shader(s, "before preamble");
}

TEST_F(PreamblePriority, UnreadComponentsTakeNoStorage)
{
   for (bool agx3 : {false, true}) {
      SCOPED_TRACE(agx3 ? "AGX3C" : "AGX2");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "unread components");
      nir_def *sum = nir_u2f32(&b, nir_load_sample_id(&b));
      /* 880 halves as whole vectors, 440 with the two components in use. */
      for (unsigned i = 0; i < 110; ++i) {
         nir_def *v = ubo_load(&b, 4, 16 * i);
         sum = nir_fadd(&b, sum, nir_channel(&b, v, 0));
         sum = nir_fmul(&b, sum, nir_channel(&b, v, 3));
      }
      consume(&b, sum);
      fold_channels(b.shader);

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, agx3, agx3, &flatten));
      nir_validate_shader(b.shader, "after preamble");
      EXPECT_EQ(main_loads(b.shader, 4), 0u);
      EXPECT_EQ(sizes[0], 440u);

      /* The second stored component is the fourth of the load. */
      nir_foreach_block(block, nir_shader_get_preamble(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic !=
                   nir_intrinsic_store_preamble)
               continue;
            nir_def *value = nir_instr_as_intrinsic(instr)->src[0].ssa;
            ASSERT_EQ(value->num_components, 2u);
            EXPECT_EQ(nir_scalar_resolved(value, 0).comp, 0u);
            EXPECT_EQ(nir_scalar_resolved(value, 1).comp, 3u);
         }
      }
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_fadd && alu->op != nir_op_fmul)
               continue;
            EXPECT_EQ(alu->src[1].src.ssa->num_components, 2u);
            EXPECT_EQ(alu->src[1].swizzle[0], alu->op == nir_op_fmul ? 1u : 0u);
         }
      }
      ralloc_free(b.shader);
   }
}

TEST_F(PreamblePriority, ComponentsOnlyThePreambleReadsTakeNoStorage)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "hoisted components");
   nir_def *v = ubo_load(&b, 4, 0);
   nir_def *sum = nir_u2f32(&b, nir_load_sample_id(&b));
   sum = nir_fadd(&b, sum, nir_channel(&b, v, 2));
   /* Its operand leaves the main shader with it. */
   sum = nir_fmul(&b, sum, nir_fsqrt(&b, nir_channel(&b, v, 1)));
   consume(&b, sum);
   fold_channels(b.shader);

   unsigned sizes[] = {0, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, true, &flatten));
   nir_validate_shader(b.shader, "after preamble");
   const trim_result r = count_exports(b.shader);
   EXPECT_EQ(main_loads(b.shader, 4), 0u);
   EXPECT_EQ(r.stored_comps, 2u);
   EXPECT_EQ(r.loaded_comps, 2u);
   EXPECT_EQ(sizes[0], 4u);
   ralloc_free(b.shader);
}

/* One slot, read as different components on two paths, has both. */
TEST_F(PreamblePriority, SharedStorageKeepsWhatEachUserReads)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "shared components");
   nir_def *x = nir_u2f32(&b, nir_load_sample_id(&b));
   nir_def *arms[2];
   nir_push_if(&b, nir_ine_imm(&b, ubo_load(&b, 1, 4096), 0));
   arms[0] = nir_fadd(&b, x, nir_channel(&b, ubo_load(&b, 4, 16), 0));
   nir_push_else(&b, NULL);
   arms[1] = nir_fadd(&b, x, nir_channel(&b, ubo_load(&b, 4, 16), 3));
   nir_pop_if(&b, NULL);
   consume(&b, nir_if_phi(&b, arms[0], arms[1]));
   fold_channels(b.shader);

   unsigned sizes[] = {0, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, true, &flatten));
   nir_validate_shader(b.shader, "after preamble");
   EXPECT_EQ(main_loads(b.shader, 4), 0u);
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_fadd) {
            EXPECT_EQ(
               nir_instr_as_alu(instr)->src[1].src.ssa->num_components, 2u);
         }
      }
   }
   ralloc_free(b.shader);
}

TEST_F(PreamblePriority, PartialStoreKeepsItsVectorWidth)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "partial store");
   nir_store_global(&b, ubo_load(&b, 4, 0), nir_imm_int64(&b, 0x1000),
                    .write_mask = 0x2);
   nir_validate_shader(b.shader, "before preamble");

   unsigned sizes[] = {0, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, true, &flatten));
   nir_validate_shader(b.shader, "after preamble");
   const trim_result r = count_exports(b.shader);
   EXPECT_EQ(main_loads(b.shader, 4), 0u);
   EXPECT_EQ(r.stored_comps, 1u);
   EXPECT_EQ(sizes[0], 2u);
   ralloc_free(b.shader);
}

static unsigned
count_preamble_ifs(struct exec_list *cf_list)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         n++;
         n += count_preamble_ifs(&nif->then_list);
         n += count_preamble_ifs(&nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         n += count_preamble_ifs(&loop->body);
         n += count_preamble_ifs(&loop->continue_list);
      }
   }
   return n;
}

/* Sibling same-condition if-blocks in @preamble separated by store_preamble
 * exports and intervening constants merge into a single if; narrower readonly
 * loads at the same address reuse the wider load (subvector CSE); duplicate
 * top-level store_preamble exports collapse to one slot; and a sibling if that
 * depends on an SSA value defined between the ifs is NOT hoisted past its def. */
TEST_F(PreamblePriority, MergeSameCondIfsSubvectorCSEAndDedupStores)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "merge_preamble_ifs");
   nir_def *root = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *hdr = nir_load_global_constant(
      &b, 4, 32, root, .access = ACCESS_CAN_SPECULATE, .align_mul = 16);
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, hdr, 0), 0);
   nir_def *other_cond = nir_ine_imm(&b, nir_channel(&b, hdr, 1), 0);
   nir_def *ptr = nir_pack_64_2x32_split(&b, nir_channel(&b, hdr, 2),
                                         nir_channel(&b, hdr, 3));
   nir_def *zero3 = nir_imm_zero(&b, 3, 32);
   nir_def *zero4 = nir_imm_zero(&b, 4, 32);

   const enum gl_access_qualifier ro =
      (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

   /* First if (cond): loads vec3 from ptr (not speculatable, so kept inside if). */
   nir_push_if(&b, cond);
   nir_def *a_val = nir_load_global_constant(
      &b, 3, 32, ptr, .access = ro, .align_mul = 4);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p1 = nir_if_phi(&b, a_val, zero3);
   consume(&b, p1);

   /* Intervening unrelated conditional defining a non-hoistable value mid_v. */
   nir_push_if(&b, other_cond);
   nir_def *mid_t = nir_load_global_constant(
      &b, 1, 32, nir_iadd_imm(&b, ptr, 64), .access = ro, .align_mul = 4);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *mid_v = nir_if_phi(&b, mid_t, nir_imm_int(&b, 0));
   consume(&b, mid_v);

   /* Second if (cond): independent of mid_v, loads vec4 from the exact same ptr
    * (should merge with first if and CSE the vec3 load into vec4.xyz). */
   nir_push_if(&b, cond);
   nir_def *b_val = nir_load_global_constant(
      &b, 4, 32, ptr, .access = ro, .align_mul = 4);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p2 = nir_if_phi(&b, b_val, zero4);
   consume(&b, p2);
   /* Also consume p2.xyz separately so a duplicate scalar/vec3 export would form
    * after subvector CSE if stores were not deduplicated. */
   consume(&b, nir_trim_vector(&b, p2, 3));

   /* Third if (cond): depends on mid_v defined between if_a and if_c, so it
    * must NOT hoist past mid_v's defining if (other_cond). */
   nir_push_if(&b, cond);
   nir_def *c_val = nir_load_global_constant(
      &b, 1, 32, nir_iadd(&b, ptr, nir_u2u64(&b, mid_v)), .access = ro,
      .align_mul = 4);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p3 = nir_if_phi(&b, c_val, nir_imm_int(&b, 0));
   consume(&b, p3);

   unsigned sizes[] = {4, 1000, 1000};
   /* Pass flatten=NULL so the ifs survive into @preamble instead of flattening. */
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, NULL));
   nir_validate_shader(b.shader, "merge_preamble_ifs");

   nir_function_impl *pre = nir_shader_get_preamble(b.shader);
   ASSERT_NE(pre, nullptr);

   /* 4 original ifs (cond, other_cond, cond, cond) -> first two 'cond' ifs
    * merge into 1, third 'cond' stays after 'other_cond' => 3 ifs total. */
   EXPECT_EQ(count_preamble_ifs(&pre->body), 3u);

   /* The narrower vec3 load at ptr must be deduplicated into the vec4 load. */
   unsigned ptr_vec3 = 0, ptr_vec4 = 0;
   unsigned dup_store_vals = 0;
   struct set *seen_store_defs = _mesa_pointer_set_create(NULL);
   nir_foreach_block(block, pre) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_global_constant &&
             !(nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE)) {
            if (intr->num_components == 3)
               ptr_vec3++;
            else if (intr->num_components == 4)
               ptr_vec4++;
         } else if (intr->intrinsic == nir_intrinsic_store_preamble) {
            if (_mesa_set_search(seen_store_defs, intr->src[0].ssa))
               dup_store_vals++;
            else
               _mesa_set_add(seen_store_defs, intr->src[0].ssa);
         }
      }
   }
   _mesa_set_destroy(seen_store_defs, NULL);
   EXPECT_EQ(ptr_vec3, 0u);
   EXPECT_EQ(ptr_vec4, 1u);
   EXPECT_EQ(dup_store_vals, 0u);

/* On AGX3C, fragment preambles expand past 480 halves up to
 * AGX3B_FRAGMENT_PREAMBLE_LIMIT (500) while reserving the trailing 12 halves
 * below 512 and preserving explicit caller caps (such as 480-half rollback). */
}

TEST_F(PreamblePriority, Agx3cFragmentExpandsTo500AndRespectsCap)
{
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3c_fs500");
      for (unsigned i = 0; i < 252; ++i)
         consume(&b, ubo_load(&b, 1, 4 * i));

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, true, &flatten));
      EXPECT_GT(main_loads(b.shader, 1), 0u);
      EXPECT_GT(sizes[0], 480u);
      EXPECT_LE(sizes[0], AGX3B_FRAGMENT_PREAMBLE_LIMIT);
      EXPECT_LE(ALIGN_POT(sizes[0], 4u), AGX3B_FRAGMENT_PREAMBLE_LIMIT);
      ralloc_free(b.shader);
   }

   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3c_fs480");
      for (unsigned i = 0; i < 252; ++i)
         consume(&b, ubo_load(&b, 1, 4 * i));

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble_capped(b.shader, sizes, true, true,
                                              false, false, 480u, &flatten));
      EXPECT_GT(sizes[0], 0u);
      EXPECT_LE(sizes[0], 480u);
      ralloc_free(b.shader);
   }

   /* 3. With >= 12 hot loop 32-bit float constants in main, AGX3C and AGX3D
    *    fragment shaders reserve 24 halves below AGX3B_FRAGMENT_PREAMBLE_LIMIT
    *    (500 -> <= 476) so rodata promotion is not starved. */
   for (bool agx3d : {false, true}) {
      SCOPED_TRACE(agx3d ? "AGX3D" : "AGX3C");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3c_fs_const_reserve");
      nir_def *coord = nir_channel(&b, nir_load_frag_coord(&b), 0);
      for (unsigned i = 0; i < 252; ++i)
         consume(&b, ubo_load(&b, 1, 4 * i));

      nir_push_loop(&b);
      nir_def *acc = coord;
      for (unsigned i = 0; i < 12; ++i)
         acc = nir_fadd(&b, acc, nir_imm_float(&b, 1.37f + (float)i * 0.13f));
      consume(&b, acc);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, NULL);

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble_ex(b.shader, sizes, true, true, agx3d,
                                          &flatten));
      EXPECT_GT(sizes[0], 0u);
      EXPECT_LE(sizes[0], AGX3B_FRAGMENT_PREAMBLE_LIMIT - 24u);
      ralloc_free(b.shader);
   }
}

/* On AGX3B and AGX3C, a small setup branch (such as
 * `if (local_invocation_index == 0)`) preceding a dominant top-level bounds
 * guard wrapping > 80% of main's blocks must not cause the dominant guard to
 * incur the /8 cold-branch penalty. */
static void
check_top_level_compute_guard_tolerates_setup_if(bool agx3c)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx3_compute_guard");
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *dims = ubo_load(&b, 1, 0);

   /* Small setup branch before the dominant bounds guard. */
   nir_push_if(&b, nir_ieq_imm(&b, lid, 0));
   consume(&b, nir_imm_int(&b, 1));
   nir_pop_if(&b, NULL);

   /* 140 entry-block vec2 loads (560 halves > 504 limit, benefit/half = 2.5).
    * If the dominant compute guard were penalized /8, these entry-block loads
    * would outbid the guard body's multi-use cross-block vec4 loads. */
   for (unsigned i = 0; i < 140; ++i)
      consume(&b, ubo_load(&b, 2, 4096 + 8 * i));

   /* Dominant bounds guard wrapping > 80% of main's blocks. */
   nir_push_if(&b, nir_ult(&b, gid, dims));
   nir_def *hot_vecs[4];
   for (unsigned i = 0; i < 4; ++i) {
      hot_vecs[i] = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                                 nir_imm_int(&b, 16 * (i + 1)),
                                 .access = ACCESS_CAN_SPECULATE,
                                 .align_mul = 4, .range = 1 << 16);
   }

   for (unsigned k = 0; k < 8; ++k) {
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, gid, 1u << k), 0));
      for (unsigned i = 0; i < 4; ++i)
         consume(&b, nir_channel(&b, hot_vecs[i], k & 3));
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   unsigned sizes[] = {0, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, agx3c, &flatten));
   EXPECT_EQ(main_loads(b.shader, 4), 0u);
   EXPECT_GT(main_loads(b.shader, 2), 0u);
   ralloc_free(b.shader);
}

TEST_F(PreamblePriority, Agx3bTopLevelComputeGuardToleratesSetupIf)
{
   check_top_level_compute_guard_tolerates_setup_if(false);
}

TEST_F(PreamblePriority, Agx3cTopLevelComputeGuardToleratesSetupIf)
{
   check_top_level_compute_guard_tolerates_setup_if(true);
}

/* Under a saturated AGX3C preamble, pre-loop loads consumed inside a loop and
 * 64-bit buffer address packs feeding device loads must outbid top-level
 * single-use scalar loads. */
TEST_F(PreamblePriority, Agx3cSaturatedPreambleFavorsLoopUsedLoadAndAddrPack)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx3c_loop_and_pack");
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   /* 260 single-use top-level scalar loads (520 halves > 504 limit). */
   for (unsigned i = 0; i < 260; ++i)
      consume(&b, ubo_load(&b, 1, 4096 + 4 * i));

   /* 64-bit address pack feeding a device load across blocks. */
   nir_def *lo = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *hi = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *addr = nir_pack_64_2x32_split(&b, lo, hi);
   nir_def *pre_vec = nir_load_constant_agx(
      &b, 4, 32, addr, nir_imm_int(&b, 0),
      .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                           ACCESS_CAN_REORDER |
                                           ACCESS_CAN_SPECULATE),
      .base = 2, .format = PIPE_FORMAT_R32_UINT);

   /* Also use the packed address for a divergent load inside the loop so the
    * pack itself is exported to main. */
   nir_push_loop(&b);
   nir_def *dyn = nir_load_agx(
      &b, 1, 32, addr, gid, .base = 2, .format = PIPE_FORMAT_R32_UINT);
   consume(&b, nir_iadd(&b, dyn, nir_channel(&b, pre_vec, 0)));
   consume(&b, pre_vec);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, NULL);

   unsigned sizes[] = {8, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, true, &flatten));
   EXPECT_EQ(main_const_agx_loads(b.shader, 4), 0u);
   EXPECT_EQ(main_alu_op_count(b.shader, nir_op_pack_64_2x32_split), 0u);
   EXPECT_GT(main_loads(b.shader, 1), 0u);
   ralloc_free(b.shader);
}

/* Non-speculatable uniform loads in a loop header execute unconditionally on
 * iteration 0 and hoist into the preamble across all GPU families (AGX2,
 * AGX3B, AGX3C, AGX3D), while non-speculatable loads after a conditional break
 * remain in the main shader. */
TEST_F(PreamblePriority, LoopHeaderNonSpeculatableLoadsHoistAcrossAllTargets)
{
   const struct {
      const char *name;
      bool g17p, agx3c, agx3d;
   } targets[] = {
      {"AGX2", false, false, false},
      {"AGX3B", true, false, false},
      {"AGX3C", true, true, false},
      {"AGX3D", true, true, true},
   };

   for (const auto &t : targets) {
      SCOPED_TRACE(t.name);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "loop_header_hoist");
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *root = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *dyn_idx = nir_load_preamble(&b, 1, 32, .base = 4);

      nir_push_loop(&b);
      /* Non-speculatable UBO load and dynamic-uniform-indexed constant load in
       * the loop header (before any break). */
      nir_def *hdr_ubo = ubo_load(&b, 4, 64);
      nir_def *hdr_const = nir_load_constant_agx(
         &b, 4, 32, root, dyn_idx,
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                              ACCESS_CAN_REORDER),
         .base = 2, .format = PIPE_FORMAT_R32_UINT);
      consume(&b, nir_iadd(&b, hdr_ubo, hdr_const));
      nir_push_if(&b, nir_ieq_imm(&b, gid, 0));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      /* Non-speculatable UBO load AFTER a conditional break must stay in main. */
      consume(&b, ubo_load(&b, 2, 128));
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, NULL);

      unsigned sizes[] = {8, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble_ex(b.shader, sizes, t.g17p, t.agx3c,
                                          t.agx3d, NULL));
      nir_validate_shader(b.shader, "loop header hoist");
      EXPECT_EQ(main_loads(b.shader, 4), 0u);
      EXPECT_EQ(main_const_agx_loads(b.shader, 4), 0u);
      EXPECT_EQ(main_loads(b.shader, 2), 1u);
      ralloc_free(b.shader);
   }
}

/* Rotated loop (uniform if guarding a loop or nested loop): hoisting a
 * non-speculatable load from the loop header reconstructs the enclosing uniform
 * if in the preamble so no out-of-bounds speculation occurs when the uniform
 * guard is false. */
TEST_F(PreamblePriority, LoopHeaderInsideUniformIfReconstructsGuardInPreamble)
{
   for (bool nested : {false, true}) {
      SCOPED_TRACE(nested ? "nested" : "single");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "loop_under_uniform_if");
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *guard = nir_ine_imm(&b, ubo_load(&b, 1, 0), 0);

      nir_push_if(&b, guard);
      nir_push_loop(&b);
      if (nested)
         nir_push_loop(&b);
      nir_def *v = ubo_load(&b, 4, 64);
      consume(&b, v);
      consume(&b, nir_iadd(&b, nir_channel(&b, v, 0), gid));
      nir_push_if(&b, nir_ieq_imm(&b, gid, 0));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      if (nested) {
         nir_pop_loop(&b, NULL);
         /* Post-inner-loop non-speculatable load must NOT hoist. */
         consume(&b, ubo_load(&b, 2, 128));
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_loop(&b, NULL);
      nir_pop_if(&b, NULL);

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(
         agx_nir_opt_preamble_ex(b.shader, sizes, true, true, false, NULL));
      nir_validate_shader(b.shader, "loop under uniform if");
      EXPECT_EQ(main_loads(b.shader, 4), 0u);
      if (nested)
         EXPECT_EQ(main_loads(b.shader, 2), 1u);
      nir_function_impl *pre = nir_shader_get_preamble(b.shader);
      EXPECT_GE(count_preamble_ifs(&pre->body), 1u);
      ralloc_free(b.shader);
   }
}

/* Negative safety checks for loop-header preamble hoisting: loads after a
 * terminate_if in the loop header, inside a loop under a divergent if, or
 * depending on a loop phi must NOT hoist. */
TEST_F(PreamblePriority, LoopHeaderNegativeSafetyPostAbortAndDivergentIf)
{
   /* 1. Post-terminate_if load in loop header stays in main. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "loop_header_terminate");
      nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
      nir_push_loop(&b);
      nir_terminate_if(&b, nir_flt_imm(&b, x, 0.0f));
      consume(&b, ubo_load(&b, 4, 64));
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, NULL);

      unsigned sizes[] = {0, 1000, 1000};
      agx_nir_opt_preamble(b.shader, sizes, true, false, NULL);
      nir_validate_shader(b.shader, "post-terminate loop header");
      EXPECT_EQ(main_loads(b.shader, 4), 1u);
      ralloc_free(b.shader);
   }

   /* 2. Loop inside divergent if: non-speculatable header load stays in main. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "loop_in_divergent_if");
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_push_if(&b, nir_ine_imm(&b, gid, 0));
      nir_push_loop(&b);
      consume(&b, ubo_load(&b, 4, 64));
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, NULL);
      nir_pop_if(&b, NULL);

      unsigned sizes[] = {0, 1000, 1000};
      agx_nir_opt_preamble(b.shader, sizes, true, true, NULL);
      nir_validate_shader(b.shader, "loop in divergent if");
      EXPECT_EQ(main_loads(b.shader, 4), 1u);
      ralloc_free(b.shader);
   }

   /* 3. Loop-phi-dependent load in loop header stays in main. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "loop_phi_header");
      nir_variable *iv =
         nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
      nir_push_loop(&b);
      nir_def *i = nir_load_var(&b, iv);
      nir_def *v = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                                nir_ishl_imm(&b, i, 4), .align_mul = 4,
                                .range = 1 << 16);
      consume(&b, v);
      nir_def *next = nir_iadd_imm(&b, i, 1);
      nir_store_var(&b, iv, next, 1);
      nir_break_if(&b, nir_uge_imm(&b, next, 4));
      nir_pop_loop(&b, NULL);
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);

      unsigned sizes[] = {0, 1000, 1000};
      agx_nir_opt_preamble(b.shader, sizes, true, true, NULL);
      nir_validate_shader(b.shader, "loop phi header");
      EXPECT_EQ(main_loads(b.shader, 4), 1u);
      ralloc_free(b.shader);
   }
}

/* Verify that post-trim gap & tail packing backfills alignment padding holes
 * created by 64-bit candidates as well as unused tail halfwords when a wider
 * candidate hits the uniform budget cap, without overlapping slots or
 * exceeding the budget. */
TEST_F(PreamblePriority, BackfillsAlignmentGapsAndTailSpace)
{
   for (bool agx3c : {false, true}) {
      SCOPED_TRACE(agx3c ? "AGX3C" : "AGX3B");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "preamble gap and tail fill");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *lid64 = nir_u2u64(&b, lid);

      /* High-priority 32-bit scalar (2 halves, align 2) and 64-bit scalar
       * (4 halves, align 4) loads in a loop: mixing each directly with lid /
       * lid64 keeps every load an individual preamble candidate (and keeps
       * s64 at 64-bit alignment=4). Three 32-bit loads take [0..6), then the
       * first 64-bit load aligns to 8, leaving a 2-half gap [6..8) and taking
       * [8..20). */
      nir_push_loop(&b);
      nir_def *acc = lid;
      for (unsigned i = 0; i < 3; ++i) {
         nir_def *s32 = ubo_load(&b, 1, 16 + i * 32);
         nir_def *s64 = nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 0),
                                     nir_imm_int(&b, 24 + i * 32),
                                     .align_mul = 8, .range = 1 << 16);
         nir_def *m64 = nir_iadd(&b, lid64, s64);
         nir_def *lo = nir_unpack_64_2x32_split_x(&b, m64);
         nir_def *hi = nir_unpack_64_2x32_split_y(&b, m64);
         acc = nir_iadd(&b, acc, nir_imul(&b, lid, s32));
         acc = nir_iadd(&b, acc, nir_iadd(&b, lo, hi));
      }
      /* Wide 4x32 load (8 halves) in the loop: after 3 loop 32-bit loads
       * [0..6) and 3 loop 64-bit loads [8..20) (leaving a 2-half alignment gap
       * at [6..8)), wide needs [20..28) which exceeds cap 26, stopping linear
       * allocation with both the [6..8) gap and [20..26) tail unused.
       * Multiply by a vector of lid so wide stays an indivisible vec4. */
      nir_def *wide = ubo_load(&b, 4, 256);
      nir_def *wp = nir_imul(&b, nir_replicate(&b, lid, 4), wide);
      for (unsigned c = 0; c < 4; ++c)
         acc = nir_iadd(&b, acc, nir_channel(&b, wp, c));
      consume(&b, acc);
      nir_break_if(&b, nir_ieq_imm(&b, lid, 0));
      nir_pop_loop(&b, NULL);

      /* Lower-priority top-level 32-bit scalars (2 halves each): 4 of them
       * should backfill the 2-half alignment gap [6..8) plus the 6-half tail
       * [20..26), leaving only 2 in main instead of all 6. */
      for (unsigned i = 0; i < 6; ++i)
         consume(&b, nir_imul(&b, lid, ubo_load(&b, 1, 512 + i * 4)));

      nir_validate_shader(b.shader, "before gap fill");
      unsigned sizes[] = {0, 1000, 1000};
      const unsigned cap = 26;
      ASSERT_TRUE(agx_nir_opt_preamble_capped(b.shader, sizes, true, agx3c,
                                              false, false, cap, &flatten));
      nir_validate_shader(b.shader, "after gap fill");

      EXPECT_LE(sizes[0], cap);

      /* Verify zero overlapping halfword slots and full budget utilization. */
      bool used[cap] = {};
      unsigned used_halves = 0;
      bool filled_gap = false;
      bool filled_tail = false;
      nir_function_impl *pre = nir_shader_get_preamble(b.shader);
      ASSERT_NE(pre, nullptr);
      nir_foreach_block(block, pre) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *I = nir_instr_as_intrinsic(instr);
            if (I->intrinsic != nir_intrinsic_store_preamble)
               continue;
            const unsigned base = nir_intrinsic_base(I);
            const unsigned sz =
               (MAX2(I->src[0].ssa->bit_size, 16u) * I->src[0].ssa->num_components) /
               16u;
            ASSERT_LE(base + sz, cap);
            if (base == 6 && sz == 2)
               filled_gap = true;
            if (base >= 20 && sz == 2)
               filled_tail = true;
            for (unsigned h = base; h < base + sz; ++h) {
               EXPECT_FALSE(used[h]) << "overlapping halfword slot " << h;
               used[h] = true;
               used_halves++;
            }
         }
      }
      /* All 26 halfwords should be packed with both gap and tail backfilled. */
      EXPECT_EQ(used_halves, cap);
      EXPECT_TRUE(filled_gap);
      EXPECT_TRUE(filled_tail);
      EXPECT_LE(main_loads(b.shader, 1), 2u);
      ralloc_free(b.shader);
   }
}

/* Under a saturated AGX3C or AGX3B preamble, multi-use cross-block
 * load_constant_agx vectors must outbid single-use 1-cycle uniform ALU
 * (fmul/fadd/ffma/bcsel/fneg/fabs) even when the cheap ALU sits inside a loop.
 */
TEST_F(PreamblePriority, SaturatedAgx3PreambleFavorsLoadsOverSingleUseCheapAlu)
{
   for (bool agx3c : {false, true}) {
      SCOPED_TRACE(agx3c ? "AGX3C" : "AGX3B");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "sat_agx3_cheap_alu");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *u0 = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *u1 = nir_load_preamble(&b, 1, 32, .base = 10);
      nir_def *u2 = nir_load_preamble(&b, 1, 32, .base = 12);
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *div = nir_u2f32(&b, gid);

      nir_def *vecs[8];
      for (unsigned i = 0; i < 8; ++i) {
         vecs[i] = nir_load_constant_agx(
            &b, 4, 32, base, nir_imm_int(&b, i * 4),
            .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                                 ACCESS_CAN_REORDER |
                                                 ACCESS_CAN_SPECULATE),
            .base = 2, .format = PIPE_FORMAT_R32_UINT);
      }

      for (unsigned blk = 0; blk < 5; ++blk) {
         nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, gid, 1u << blk), 0));
         nir_def *acc = div;
         for (unsigned i = 0; i < 8; ++i)
            acc = nir_fadd(&b, acc, nir_channel(&b, vecs[i], blk & 3));
         consume(&b, acc);
         nir_pop_if(&b, NULL);
      }

      /* Overflow the 504-half budget with single-use cheap ALU inside a loop,
       * mixing fmul, ffma, fneg, and fabs. */
      nir_push_loop(&b);
      nir_def *loop_acc = div;
      for (unsigned i = 0; i < 200; ++i) {
         nir_def *m =
            nir_fmul(&b, u0, nir_imm_float(&b, (float)(i + 1) * 0.25f));
         loop_acc = nir_fadd(&b, loop_acc, m);
      }
      for (unsigned i = 0; i < 60; ++i) {
         nir_def *fma =
            nir_ffma(&b, u0, nir_imm_float(&b, (float)(i + 1) * 0.5f), u1);
         loop_acc = nir_fadd(&b, loop_acc, fma);
      }
      nir_def *neg = nir_fneg(&b, u2);
      nir_def *ab = nir_fabs(&b, u1);
      loop_acc = nir_fmul(&b, loop_acc, neg);
      loop_acc = nir_fadd(&b, loop_acc, ab);
      consume(&b, loop_acc);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, NULL);

      unsigned sizes[] = {16, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, agx3c, &flatten));
      EXPECT_EQ(main_const_agx_loads(b.shader, 4), 0u);
      EXPECT_GT(main_alu_op_count(b.shader, nir_op_fmul) +
                   main_alu_op_count(b.shader, nir_op_ffma),
                0u);
      ralloc_free(b.shader);
   }
}

/* Under a saturated AGX3C or AGX3B fragment preamble, nested-if texture
 * descriptor loads and bindless image descriptor payloads must outbid
 * top-level single-use cheap ALU (including fneg and fabs). */
TEST_F(PreamblePriority, SaturatedPreambleFavorsDescriptorsOverCheapAlu)
{
   for (bool agx3c : {false, true}) {
      SCOPED_TRACE(agx3c ? "AGX3C" : "AGX3B");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "sat_desc_vs_alu");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *u0 = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *u1 = nir_load_preamble(&b, 1, 32, .base = 10);
      nir_def *fc = nir_load_frag_coord(&b);
      nir_def *x = nir_channel(&b, fc, 0);
      nir_def *uv = nir_vec2(&b, x, nir_channel(&b, fc, 1));

      /* 280 single-use top-level cheap ALU ops (> 500 halves). */
      for (unsigned i = 0; i < 200; ++i)
         x = nir_fadd(&b, x,
                      nir_fmul_imm(&b, u0, 1.0f + (float)i * 0.125f));
      for (unsigned i = 0; i < 40; ++i)
         x = nir_fadd(&b, x,
                      nir_ffma(&b, u0, nir_imm_float(&b, 2.0f + (float)i), u1));
      for (unsigned i = 0; i < 40; ++i) {
         nir_def *val = nir_fadd_imm(&b, u0, (float)(i + 1));
         x = nir_fmul(&b, x, nir_fneg(&b, val));
      }
      consume(&b, x);

      /* Two nested surviving branches containing texture descriptor loads and
       * a bindless image descriptor load. */
      nir_def *cond = nir_fge(&b, x, nir_imm_float(&b, 0.5f));
      nir_push_if(&b, cond);
      consume(&b, nir_imm_int(&b, 1));
      nir_push_if(&b, nir_fge(&b, nir_channel(&b, fc, 1), nir_imm_float(&b, 0.5f)));
      consume(&b, nir_imm_int(&b, 2));

      nir_def *tex_acc = uv;
      for (unsigned i = 0; i < 6; ++i) {
         nir_def *samp16 = nir_load_constant_agx(
            &b, 1, 16, base, nir_imm_int(&b, 64 + i * 4),
            .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                                 ACCESS_CAN_REORDER |
                                                 ACCESS_CAN_SPECULATE),
            .base = 0, .format = PIPE_FORMAT_R16_UINT);
         nir_def *samp64 =
            nir_pack_64_2x32_split(&b, nir_u2u32(&b, samp16), nir_imm_int(&b, 0));
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
         tex->op = nir_texop_txl;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_float32;
         tex->coord_components = 2;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0));
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp64);
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         tex_acc = nir_fadd(&b, tex_acc, nir_channels(&b, &tex->def, 0x3));
      }
      consume(&b, tex_acc);

      nir_def *img_words = nir_load_constant_agx(
         &b, 2, 32, base, nir_imm_int(&b, 128),
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                              ACCESS_CAN_REORDER |
                                              ACCESS_CAN_SPECULATE),
         .base = 0, .format = PIPE_FORMAT_R32_UINT);
      nir_def *img_payload = nir_pack_64_2x32(&b, img_words);
      nir_def *img_handle = agx_test_bindless_image_agx(&b, img_payload, 32);
      nir_def *icoords = nir_vec4(&b, nir_f2i32(&b, x), nir_imm_int(&b, 0),
                                  nir_undef(&b, 1, 32), nir_undef(&b, 1, 32));
      nir_def *img_val = agx_test_bindless_image_load(
         &b, 4, 32, img_handle, icoords, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
         GLSL_SAMPLER_DIM_2D, PIPE_FORMAT_R32_UINT,
         (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
         nir_type_uint32);
      consume(&b, img_val);

      nir_pop_if(&b, NULL);
      nir_pop_if(&b, NULL);

      nir_validate_shader(b.shader, "before desc vs alu");
      unsigned sizes[] = {24, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, agx3c, &flatten));
      nir_validate_shader(b.shader, "after desc vs alu");
      EXPECT_EQ(main_const_agx_loads(b.shader, 1), 0u);
      EXPECT_EQ(main_const_agx_loads(b.shader, 2), 0u);
      EXPECT_GT(main_alu_op_count(b.shader, nir_op_fmul), 0u);
      ralloc_free(b.shader);
   }
}

/* In non-RT compute shaders with a saturated preamble, repeated texture
 * sampler descriptor and LOD-bias load chains inside deep sibling ifs must
 * retain a fragment-parity execution-weight floor so they hoist over top-level
 * single-use cheap ALU (without altering generic non-RT load_ubo priority). */
TEST_F(PreamblePriority, RepeatedDeepComputeSamplerDescriptorChainHoists)
{
   for (bool agx3c : {false, true}) {
      SCOPED_TRACE(agx3c ? "AGX3C" : "AGX3B");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "deep_cs_sampler_chain");
      nir_def *tbl = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *desc_tbl = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *u0 = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *div = nir_u2f32(&b, gid);
      nir_def *uv = nir_vec2(&b, div, div);

      /* Saturate the 504-half budget with top-level single-use cheap ALU. */
      nir_def *acc = div;
      for (unsigned i = 0; i < 260; ++i)
         acc = nir_fadd(&b, acc,
                        nir_fmul_imm(&b, u0, 1.0f + (float)i * 0.25f));
      consume(&b, acc);

      /* 12 sibling depth-4 ifs repeating the same sampler descriptor and LOD
       * bias table chain feeding txl. */
      for (unsigned site = 0; site < 12; ++site) {
         for (unsigned depth = 0; depth < 4; ++depth) {
            nir_push_if(&b, nir_ieq_imm(&b, gid, site * 4 + depth));
            consume(&b, nir_imm_int(&b, site * 4 + depth));
         }
         nir_def *idx = nir_load_constant_agx(
            &b, 1, 32, tbl, nir_imm_int(&b, 0xdd),
            .access = ACCESS_CAN_SPECULATE, .base = 0,
            .format = PIPE_FORMAT_R32_UINT);
         nir_def *off =
            nir_ishl_imm(&b, nir_umin(&b, nir_iadd_imm(&b, idx, 1),
                                      nir_imm_int(&b, 2047)), 7);
         nir_def *bias = nir_load_constant_agx(
            &b, 1, 32, desc_tbl, off, .access = ACCESS_CAN_SPECULATE,
            .base = 128, .format = PIPE_FORMAT_R32_UINT);
         nir_def *lod = nir_f2f16(&b, nir_fadd(&b, div, bias));
         nir_def *samp16 = nir_load_constant_agx(
            &b, 1, 16, desc_tbl, off, .access = ACCESS_CAN_SPECULATE,
            .base = 64, .format = PIPE_FORMAT_R16_UINT);
         nir_def *samp64 =
            nir_pack_64_2x32_split(&b, nir_u2u32(&b, samp16), nir_imm_int(&b, 0));

         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
         tex->op = nir_texop_txl;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_float32;
         tex->coord_components = 2;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp64);
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         consume(&b, &tex->def);

         for (unsigned depth = 0; depth < 4; ++depth)
            nir_pop_if(&b, NULL);
      }

      nir_validate_shader(b.shader, "before deep cs sampler chain");
      unsigned sizes[] = {16, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, agx3c, &flatten));
      nir_validate_shader(b.shader, "after deep cs sampler chain");
      EXPECT_EQ(main_const_agx_loads(b.shader, 1), 0u);
      EXPECT_GT(main_alu_op_count(b.shader, nir_op_fmul), 0u);
      ralloc_free(b.shader);
   }
}

TEST_F(PreamblePriority, SaturatedPreambleReclaimsMultiBitmaskFlags)
{
   for (bool agx3c : {false, true}) {
      SCOPED_TRACE(agx3c ? "AGX3C" : "AGX3B");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "sat_bitmask_flags");
      nir_def *flags0 = ubo_load(&b, 1, 0);
      nir_def *flags1 = ubo_load(&b, 1, 4);
      nir_def *div = nir_channel(&b, nir_load_frag_coord(&b), 0);

      /* 20 individual bit tests across 2 u32 words (40 halves if exported
       * individually vs 4 halves if the 2 u32 words are exported). */
      for (unsigned i = 0; i < 10; ++i) {
         nir_def *bit0 =
            i < 8 ? nir_iand_imm(&b, flags0, 1u << i)
                  : nir_ubfe(&b, flags0, nir_imm_int(&b, i), nir_imm_int(&b, 1));
         nir_push_if(&b, nir_ine_imm(&b, bit0, 0));
         consume(&b, nir_fadd_imm(&b, div, (float)i));
         nir_pop_if(&b, NULL);

         nir_def *bit1 =
            i < 8 ? nir_iand_imm(&b, flags1, 1u << i)
                  : nir_ubfe(&b, flags1, nir_imm_int(&b, i), nir_imm_int(&b, 1));
         nir_push_if(&b, nir_inot(&b, nir_ieq_imm(&b, bit1, 0)));
         consume(&b, nir_fadd_imm(&b, div, 100.0f + (float)i));
         nir_pop_if(&b, NULL);
      }

      /* 245 top-level scalar UBO loads (490 halves): with 40 halves wasted on
       * 20 individual flag slots, >= 16 loads would spill; with reclamation
       * (4 halves for flags0 + flags1), nearly all fit. */
      for (unsigned i = 0; i < 245; ++i)
         consume(&b, ubo_load(&b, 1, 64 + 4 * i));

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, agx3c, &flatten));
      nir_validate_shader(b.shader, "after sat bitmask flag reclaim");
      /* 245 loads + 2 flag words = 494 halves <= 500 fragment limit! */
      EXPECT_EQ(main_loads(b.shader, 1), 0u);
      ralloc_free(b.shader);
   }
}

TEST_F(PreamblePriority, UnsaturatedPreambleKeepsMultiBitmaskFlagsInUniforms)
{
   for (bool agx3c : {false, true}) {
      SCOPED_TRACE(agx3c ? "AGX3C" : "AGX3B");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "unsat_bitmask_flags");
      nir_def *flags = ubo_load(&b, 1, 0);
      nir_def *div = nir_channel(&b, nir_load_frag_coord(&b), 0);

      for (unsigned i = 0; i < 10; ++i) {
         nir_def *bit =
            i < 8 ? nir_iand_imm(&b, flags, 1u << i)
                  : nir_ubfe(&b, flags, nir_imm_int(&b, i), nir_imm_int(&b, 1));
         nir_push_if(&b, nir_ine_imm(&b, bit, 0));
         consume(&b, nir_fadd_imm(&b, div, (float)i));
         nir_pop_if(&b, NULL);
      }

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, agx3c, &flatten));
      nir_validate_shader(b.shader, "after unsat bitmask flags");
      /* Unsaturated shader keeps the bit tests out of main. */
      EXPECT_EQ(main_alu_op_count(b.shader, nir_op_iand), 0u);
      EXPECT_EQ(main_alu_op_count(b.shader, nir_op_ubfe), 0u);
      ralloc_free(b.shader);
   }
}

TEST_F(PreamblePriority, NestedComputeEarlyReturnGuardsNotPenalized)
{
   for (bool agx3c : {false, true}) {
      SCOPED_TRACE(agx3c ? "AGX3C" : "AGX3B");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "nested_cs_guards");
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *u0 = ubo_load(&b, 1, 0);
      nir_def *acc = nir_u2f32(&b, gid);

      /* Saturate the 504-half budget with top-level cheap single-use fmul. */
      for (unsigned i = 0; i < 260; ++i)
         acc = nir_fadd(&b, acc, nir_fmul_imm(&b, u0, 1.0f + (float)i * 0.25f));
      consume(&b, acc);

      /* 4 nested early-return guards (1-block short-circuit stub + large body). */
      for (unsigned g = 0; g < 4; ++g) {
         nir_push_if(&b, nir_ieq_imm(&b, gid, g));
         consume(&b, nir_imm_int(&b, g));
         nir_push_else(&b, NULL);
      }

      /* Large shader body (>= 8 blocks) inside the 4-deep early-return chain
       * containing vec4 UBO loads used directly in the guard body. */
      for (unsigned i = 0; i < 6; ++i) {
         nir_def *v = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                                   nir_imm_int(&b, 64 + 16 * i),
                                   .access = ACCESS_CAN_SPECULATE,
                                   .align_mul = 4, .range = 1 << 16);
         consume(&b, v);
         nir_push_if(&b, nir_ult_imm(&b, gid, 100 + i));
         consume(&b, nir_fadd_imm(&b, acc, (float)i));
         nir_pop_if(&b, NULL);
      }

      for (unsigned g = 0; g < 4; ++g)
         nir_pop_if(&b, NULL);

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, agx3c, &flatten));
      nir_validate_shader(b.shader, "after nested cs guards");
      EXPECT_EQ(main_loads(b.shader, 4), 0u);
      EXPECT_GT(main_alu_op_count(b.shader, nir_op_fmul), 0u);
      ralloc_free(b.shader);
   }
}

/* When multiple preamble storage classes are active (e.g. a bindless image in
 * the texture-state class alongside general-class uniforms), component
 * trimming must still converge and alignment-gap/tail backfill must still pack
 * general storage cleanly without leaking alignment padding past the cap. */
TEST_F(PreamblePriority, MultiClassTrimmingAndGapBackfill)
{
   for (bool agx3c : {false, true}) {
      SCOPED_TRACE(agx3c ? "AGX3C" : "AGX3B");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "multiclass_gap_fill");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *lid64 = nir_u2u64(&b, lid);

      /* 32-bit offset bindless image (desc_set < 32) activates the image
       * preamble storage class (multiple_classes == true). */
      nir_def *img_idx = ubo_load(&b, 1, 0);
      nir_def *img_handle = agx_test_bindless_image_agx(&b, img_idx, 0);
      nir_def *icoords = nir_vec4(&b, lid, nir_imm_int(&b, 0),
                                  nir_undef(&b, 1, 32), nir_undef(&b, 1, 32));
      consume(&b,
              agx_test_bindless_image_load(
                 &b, 4, 32, img_handle, icoords, nir_imm_int(&b, 0),
                 nir_imm_int(&b, 0), GLSL_SAMPLER_DIM_2D, PIPE_FORMAT_R32_UINT,
                 (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                            ACCESS_CAN_REORDER),
                 nir_type_uint32));

      /* High-priority loop loads creating a 2-half alignment gap [6..8) and
       * stopping linear allocation on an overflowing 8-half vec4 at [20..28). */
      nir_push_loop(&b);
      nir_def *acc = lid;
      for (unsigned i = 0; i < 3; ++i) {
         nir_def *s32 = ubo_load(&b, 1, 16 + i * 32);
         nir_def *s64 = nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 0),
                                     nir_imm_int(&b, 24 + i * 32),
                                     .align_mul = 8, .range = 1 << 16);
         nir_def *m64 = nir_iadd(&b, lid64, s64);
         nir_def *lo = nir_unpack_64_2x32_split_x(&b, m64);
         nir_def *hi = nir_unpack_64_2x32_split_y(&b, m64);
         acc = nir_iadd(&b, acc, nir_imul(&b, lid, s32));
         acc = nir_iadd(&b, acc, nir_iadd(&b, lo, hi));
      }
      nir_def *wide = ubo_load(&b, 4, 256);
      nir_def *wp = nir_imul(&b, nir_replicate(&b, lid, 4), wide);
      for (unsigned c = 0; c < 4; ++c)
         acc = nir_iadd(&b, acc, nir_channel(&b, wp, c));
      consume(&b, acc);
      nir_break_if(&b, nir_ieq_imm(&b, lid, 0));
      nir_pop_loop(&b, NULL);

      /* Top-level partially-read vec4 (only .x used -> trims from 8 to 2
       * halves) plus scalar 32-bit loads that backfill [6..8) and [20..26). */
      nir_def *partial_v4 = ubo_load(&b, 4, 384);
      consume(&b, nir_imul(&b, lid, nir_channel(&b, partial_v4, 0)));
      for (unsigned i = 0; i < 5; ++i)
         consume(&b, nir_imul(&b, lid, ubo_load(&b, 1, 512 + i * 4)));
      fold_channels(b.shader);

      unsigned sizes[] = {0, 0, 0};
      const unsigned cap = 26;
      ASSERT_TRUE(agx_nir_opt_preamble_capped(b.shader, sizes, true, agx3c,
                                              false, false, cap, &flatten));
      nir_validate_shader(b.shader, "after multiclass gap fill");

      EXPECT_LE(sizes[0], cap);
      EXPECT_GT(sizes[1], 0u);

      bool used[cap] = {};
      unsigned used_halves = 0;
      bool filled_gap = false;
      bool filled_tail = false;
      nir_function_impl *pre = nir_shader_get_preamble(b.shader);
      ASSERT_NE(pre, nullptr);
      nir_foreach_block(block, pre) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *I = nir_instr_as_intrinsic(instr);
            if (I->intrinsic != nir_intrinsic_store_preamble ||
                nir_intrinsic_preamble_class(I) != nir_preamble_class_general)
               continue;
            const unsigned base = nir_intrinsic_base(I);
            const unsigned sz =
               (MAX2(I->src[0].ssa->bit_size, 16u) *
                I->src[0].ssa->num_components) /
               16u;
            ASSERT_LE(base + sz, cap);
            if (base == 6 && sz == 2)
               filled_gap = true;
            if (base >= 20 && sz == 2)
               filled_tail = true;
            for (unsigned h = base; h < base + sz; ++h) {
               EXPECT_FALSE(used[h]) << "overlapping halfword slot " << h;
               used[h] = true;
               used_halves++;
            }
         }
      }
      EXPECT_EQ(used_halves, cap);
      EXPECT_TRUE(filled_gap);
      EXPECT_TRUE(filled_tail);
      ralloc_free(b.shader);
   }
}

/* Under a saturated preamble, a staying uniform if/else phi that merges branch
 * UBO loads and feeds multiple unreplaced uniform ALU consumers (so the phi
 * was skipped as an initial candidate) must be promoted over low-density
 * single-use tail ALU, eliminating the branch loads from main. */
TEST_F(PreamblePriority, SaturatedUniformPhiPromotesOverLowDensityTail)
{
   for (bool agx3c : {false, true}) {
      SCOPED_TRACE(agx3c ? "AGX3C" : "AGX3B");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "sat_uniform_phi");
      nir_def *u0 = ubo_load(&b, 1, 0);
      nir_def *div = nir_channel(&b, nir_load_frag_coord(&b), 0);

      /* Saturate the fragment budget with single-use cheap top-level fmul. */
      nir_def *acc = div;
      for (unsigned i = 0; i < 255; ++i)
         acc = nir_fadd(&b, acc, nir_fmul_imm(&b, u0, 1.5f + (float)i * 0.25f));

      /* Uniform if/else diamond with branch UBO loads merged by a uniform phi
       * whose only uses are movable bitmask ALU ops (skipped as initial
       * candidate because all uses are movable). */
      nir_def *cond = nir_ine_imm(&b, ubo_load(&b, 1, 4), 0);
      nir_push_if(&b, cond);
      nir_def *a0 = ubo_load(&b, 1, 64);
      nir_def *a1 = ubo_load(&b, 1, 68);
      nir_def *arm_t = nir_iadd(&b, a0, a1);
      nir_push_else(&b, NULL);
      nir_def *b0 = ubo_load(&b, 1, 72);
      nir_def *b1 = ubo_load(&b, 1, 76);
      nir_def *arm_e = nir_iadd(&b, b0, b1);
      nir_pop_if(&b, NULL);
      nir_def *phi_val = nir_if_phi(&b, arm_t, arm_e);

      for (unsigned k = 0; k < 12; ++k) {
         nir_def *bit = nir_iand_imm(&b, phi_val, 1u << k);
         acc = nir_fadd(&b, acc, nir_u2f32(&b, bit));
      }
      consume(&b, acc);

      nir_validate_shader(b.shader, "before sat uniform phi");
      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, agx3c, NULL));
      nir_validate_shader(b.shader, "after sat uniform phi");

      /* All 4 branch loads (offsets 64..76) must be eliminated from main, while
       * low-density fmul tail instructions stay in main. */
      unsigned branch_loads_left = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_ubo &&
                nir_src_is_const(intr->src[1]) &&
                nir_src_as_uint(intr->src[1]) >= 64)
               branch_loads_left++;
         }
      }
      EXPECT_EQ(branch_loads_left, 0u);
      EXPECT_GT(main_alu_op_count(b.shader, nir_op_fmul), 0u);
      ralloc_free(b.shader);
   }
}

/* Saturated ancestor promotion and multi-class gap filling must never hoist or
 * speculate a non-speculatable load guarded by a divergent branch. */
TEST_F(PreamblePriority, SaturatedPreambleNeverSpeculatesNonSpeculatableDivergentLoad)
{
   for (bool agx3c : {false, true}) {
      SCOPED_TRACE(agx3c ? "AGX3C" : "AGX3B");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "no_spec_div_load");
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *dims = ubo_load(&b, 1, 0);

      /* Saturate preamble with top-level scalar loads. */
      for (unsigned i = 0; i < 260; ++i)
         consume(&b, ubo_load(&b, 1, 64 + 4 * i));

      /* Non-speculatable global constant load inside a divergent if. */
      const enum gl_access_qualifier nospec =
         (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      nir_push_if(&b, nir_ult(&b, gid, dims));
      nir_def *guarded = nir_load_global_constant(
         &b, 1, 32, ptr, .access = nospec, .align_mul = 4);
      nir_def *derived = nir_iadd_imm(&b, guarded, 7);
      consume(&b, nir_iadd(&b, gid, derived));
      nir_pop_if(&b, NULL);

      nir_validate_shader(b.shader, "before no spec div load");
      unsigned sizes[] = {4, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, agx3c, &flatten));
      nir_validate_shader(b.shader, "after no spec div load");

      unsigned main_gloads = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_global_constant)
               main_gloads++;
         }
      }
      unsigned pre_gloads = 0;
      nir_function_impl *pre = nir_shader_get_preamble(b.shader);
      ASSERT_NE(pre, nullptr);
      nir_foreach_block(block, pre) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_global_constant)
               pre_gloads++;
         }
      }
      EXPECT_EQ(main_gloads, 1u);
      EXPECT_EQ(pre_gloads, 0u);
      ralloc_free(b.shader);
   }
}

/* Saturated ancestor promotion must protect partial ACCESS_BUFFER_DESCRIPTOR_AGX
 * slices and pure address-chain ALU feeding staying memory loads from Phase B
 * backfill, and protect 64-bit candidates from Phase A eviction. */
TEST_F(PreamblePriority, SaturatedAncestorPromotionProtectsBufferDescAndAddressChains)
{
   for (bool agx3c : {false, true}) {
      SCOPED_TRACE(agx3c ? "AGX3C" : "AGX3B");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "protect_desc_and_addr");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *u0 = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

      /* Fill general storage [12..36) with 6 high-priority loop 64-bit loads
       * (24 halves, align 4), leaving a 2-half tail [36..38) under cap=38. */
      nir_push_loop(&b);
      nir_def *acc = gid;
      for (unsigned i = 0; i < 6; ++i) {
         nir_def *s64 = nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 0),
                                     nir_imm_int(&b, 16 + i * 8),
                                     .align_mul = 8, .range = 1 << 16);
         nir_def *m = nir_iadd(&b, nir_u2u64(&b, gid), s64);
         acc = nir_iadd(&b, acc, nir_unpack_64_2x32_split_x(&b, m));
      }
      consume(&b, acc);
      nir_break_if(&b, nir_ieq_imm(&b, gid, 0));
      nir_pop_loop(&b, NULL);

      /* Staying vec4 buffer descriptor load whose only staying consumer reads
       * channel .z (a partial slice that would fit the 2-half tail if trimmed),
       * feeding a non-promoted uniform load_constant_agx chain. */
      nir_def *desc = nir_load_constant_agx(
         &b, 4, 32, base, nir_imm_int(&b, 0),
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                              ACCESS_CAN_REORDER |
                                              ACCESS_CAN_SPECULATE |
                                              ACCESS_BUFFER_DESCRIPTOR_AGX),
         .base = 2, .format = PIPE_FORMAT_R32_UINT);
      /* Pure address-chain ALU feeding only a staying memory load. */
      nir_def *addr_off = nir_iadd_imm(&b, nir_channel(&b, desc, 2), 16);
      nir_def *tail_load = nir_load_constant_agx(
         &b, 4, 32, base, addr_off,
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                              ACCESS_CAN_REORDER |
                                              ACCESS_CAN_SPECULATE),
         .base = 2, .format = PIPE_FORMAT_R32_UINT);
      /* Make tail_load indivisible (8 halves > 2-half tail) so it stays in main. */
      nir_def *vp = nir_imul(&b, nir_replicate(&b, gid, 4), tail_load);
      for (unsigned c = 0; c < 4; ++c)
         acc = nir_iadd(&b, acc, nir_channel(&b, vp, c));

      /* Uniform if/else phi competing for space when only 64-bit candidates
       * sit in the general prefix: 64-bit candidates must not be evicted. */
      nir_push_if(&b, nir_ine_imm(&b, u0, 0));
      nir_def *pt = nir_iadd(&b, ubo_load(&b, 1, 256), ubo_load(&b, 1, 260));
      nir_push_else(&b, NULL);
      nir_def *pe = nir_iadd(&b, ubo_load(&b, 1, 264), ubo_load(&b, 1, 268));
      nir_pop_if(&b, NULL);
      nir_def *phi_v = nir_if_phi(&b, pt, pe);
      /* Use phi_v through wide vec4 loads that won't fit, leaving phi_v staying. */
      nir_def *phi_load = nir_load_constant_agx(
         &b, 4, 32, base, phi_v,
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                              ACCESS_CAN_REORDER |
                                              ACCESS_CAN_SPECULATE),
         .base = 2, .format = PIPE_FORMAT_R32_UINT);
      consume(&b, nir_iadd(&b, nir_replicate(&b, acc, 4), phi_load));
      fold_channels(b.shader);

      unsigned sizes[] = {12, 1000, 1000};
      const unsigned cap = 38;
      ASSERT_TRUE(agx_nir_opt_preamble_capped(b.shader, sizes, true, agx3c,
                                              false, false, cap, NULL));
      nir_validate_shader(b.shader, "after protect desc and addr");

      /* All 6 loop 64-bit UBO loads must remain hoisted (none evicted). */
      unsigned loop_64_left = 0;
      unsigned desc_loads_left = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_ubo &&
                intr->def.bit_size == 64)
               loop_64_left++;
            if (intr->intrinsic == nir_intrinsic_load_constant_agx &&
                (nir_intrinsic_access(intr) & ACCESS_BUFFER_DESCRIPTOR_AGX))
               desc_loads_left++;
         }
      }
      EXPECT_EQ(loop_64_left, 0u);
      EXPECT_EQ(desc_loads_left, 1u);
      /* Pure address-chain iadd feeding only tail_load must not be backfilled. */
      EXPECT_GT(main_alu_op_count(b.shader, nir_op_iadd), 0u);
      ralloc_free(b.shader);
   }
}

static unsigned
main_load_agx_count(nir_shader *s, unsigned comps)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         n += intr->intrinsic == nir_intrinsic_load_agx &&
              intr->def.num_components == comps;
      }
   }
   return n;
}

/* Read-only reorderable load_agx (e.g. Vulkan readonly SSBO/UBO lowered
 * loads) receives the same span/use bonus as load_constant_agx on AGX3B and
 * AGX3C, while mutable/coherent load_agx stays out of the preamble. */
TEST_F(PreamblePriority, ReadonlyReorderableLoadAgxMatchesUboPriority)
{
   for (bool agx3c : {false, true}) {
      SCOPED_TRACE(agx3c ? "AGX3C" : "AGX3B");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "ro_load_agx");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *u0 = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *fc = nir_load_frag_coord(&b);
      nir_def *x = nir_channel(&b, fc, 0);
      nir_def *ix = nir_f2u32(&b, x);

      nir_def *vecs[8];
      for (unsigned i = 0; i < 8; ++i) {
         vecs[i] = nir_load_agx(
            &b, 4, 32, base, nir_imm_int(&b, i * 4),
            .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                                 ACCESS_CAN_REORDER |
                                                 ACCESS_CAN_SPECULATE),
            .base = 2, .format = PIPE_FORMAT_R32_UINT);
      }
      /* Mutable load_agx must remain in main. */
      nir_def *mut = nir_load_agx(
         &b, 2, 32, base, nir_imm_int(&b, 256),
         .access = (enum gl_access_qualifier)(ACCESS_COHERENT),
         .base = 2, .format = PIPE_FORMAT_R32_UINT);
      consume(&b, mut);

      for (unsigned blk = 0; blk < 5; ++blk) {
         nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, ix, 1u << blk), 0));
         nir_def *acc = x;
         for (unsigned i = 0; i < 8; ++i)
            acc = nir_fadd(&b, acc, nir_channel(&b, vecs[i], blk & 3));
         consume(&b, acc);
         nir_pop_if(&b, NULL);
      }

      /* Overflow the 500-half fragment budget with single-use cheap ALU. */
      nir_def *acc = x;
      for (unsigned i = 0; i < 260; ++i)
         acc = nir_fadd(&b, acc,
                        nir_fmul_imm(&b, u0, 1.0f + (float)i * 0.25f));
      consume(&b, acc);

      unsigned sizes[] = {16, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, agx3c, &flatten));
      nir_validate_shader(b.shader, "after ro load_agx");
      EXPECT_EQ(main_load_agx_count(b.shader, 4), 0u);
      EXPECT_EQ(main_load_agx_count(b.shader, 2), 1u);
      EXPECT_GT(main_alu_op_count(b.shader, nir_op_fmul), 0u);
      ralloc_free(b.shader);
   }
}

/* A dominant fragment early-out guard (`if (early_exit) { tiny_stub } else {
 * > 80% of main's blocks }`) must not incur the /8 cold-branch penalty on
 * AGX3B or AGX3C. */
TEST_F(PreamblePriority, FragmentDominantEarlyOutGuardNotPenalized)
{
   for (bool agx3c : {false, true}) {
      SCOPED_TRACE(agx3c ? "AGX3C" : "AGX3B");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "frag_early_out");
      nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
      nir_def *ix = nir_f2u32(&b, x);

      /* 140 entry-block vec2 loads (560 halves > 500 limit). */
      for (unsigned i = 0; i < 140; ++i)
         consume(&b, ubo_load(&b, 2, 4096 + 8 * i));

      /* Dominant early-out guard: 1-block early-out stub + >= 8-block body
       * wrapping > 80% of main's blocks. */
      nir_push_if(&b, nir_ieq_imm(&b, ix, 0));
      consume(&b, nir_imm_int(&b, 0));
      nir_push_else(&b, NULL);
      nir_def *hot_vecs[4];
      for (unsigned i = 0; i < 4; ++i) {
         hot_vecs[i] = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                                    nir_imm_int(&b, 16 * (i + 1)),
                                    .access = ACCESS_CAN_SPECULATE,
                                    .align_mul = 4, .range = 1 << 16);
      }
      for (unsigned k = 0; k < 8; ++k) {
         nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, ix, 1u << k), 0));
         for (unsigned i = 0; i < 4; ++i)
            consume(&b, nir_channel(&b, hot_vecs[i], k & 3));
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, agx3c, &flatten));
      nir_validate_shader(b.shader, "after frag early-out guard");
      EXPECT_EQ(main_loads(b.shader, 4), 0u);
      EXPECT_GT(main_loads(b.shader, 2), 0u);
      ralloc_free(b.shader);
   }
}

/* Under a saturated preamble, sequential top-level 1-bit uniform compares
 * guarding separate top-level ifs are hoisted (when pure & speculatable with
 * no external uses) and packed into a shared 32-bit uniform word, reclaiming
 * uniform slots for payload loads. Unsaturated shaders and non-speculatable
 * post-if loads are left untouched. */
TEST_F(PreamblePriority, SaturatedPreamblePacksCrossBlockTopLevelBools)
{
   for (bool agx3c : {false, true}) {
      SCOPED_TRACE(agx3c ? "AGX3C" : "AGX3B");

      /* 1. Saturated: 12 sequential top-level compares + 244 UBO loads (488
       * halves). Without packing, 12 separate bool exports need 24 halves
       * (512 > 500 -> spill); packed into 1 word they need 2 halves (490 <= 500). */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "sat_pack_bools");
         nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);

         for (unsigned i = 0; i < 12; ++i) {
            nir_def *u = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                      nir_imm_int(&b, 4 * i),
                                      .access = ACCESS_CAN_SPECULATE,
                                      .align_mul = 4, .range = 1 << 16);
            nir_push_if(&b, nir_ine_imm(&b, u, 0));
            consume(&b, nir_fadd_imm(&b, x, (float)i));
            nir_pop_if(&b, NULL);
         }
         for (unsigned i = 0; i < 244; ++i)
            consume(&b, ubo_load(&b, 1, 256 + 4 * i));

         unsigned sizes[] = {0, 1000, 1000};
         ASSERT_TRUE(
            agx_nir_opt_preamble(b.shader, sizes, true, agx3c, &flatten));
         nir_validate_shader(b.shader, "after sat cross-block bool pack");
         EXPECT_EQ(main_loads(b.shader, 1), 0u);
         EXPECT_GE(main_alu_op_count(b.shader, nir_op_iand), 4u);
         ralloc_free(b.shader);
      }

      /* 2. Unsaturated: same 12 sequential top-level ifs without saturating
       * payload must NOT emit bit-packing unpack ALU in main. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "unsat_pack_bools");
         nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);

         for (unsigned i = 0; i < 12; ++i) {
            nir_def *u = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                      nir_imm_int(&b, 4 * i),
                                      .access = ACCESS_CAN_SPECULATE,
                                      .align_mul = 4, .range = 1 << 16);
            nir_push_if(&b, nir_ine_imm(&b, u, 0));
            consume(&b, nir_fadd_imm(&b, x, (float)i));
            nir_pop_if(&b, NULL);
         }

         unsigned sizes[] = {0, 1000, 1000};
         ASSERT_TRUE(
            agx_nir_opt_preamble(b.shader, sizes, true, agx3c, &flatten));
         nir_validate_shader(b.shader, "after unsat cross-block bools");
         EXPECT_EQ(main_alu_op_count(b.shader, nir_op_iand), 0u);
         ralloc_free(b.shader);
      }

      /* 3. Negative safety: non-speculatable loads after an earlier top-level
       * if with an external divergent consumer must NOT be hoisted ahead of
       * the earlier if. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "nospec_pack_bools");
         nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);

         for (unsigned i = 0; i < 8; ++i) {
            nir_def *u = ubo_load(&b, 1, 4 * i);
            nir_push_if(&b, nir_ine_imm(&b, u, 0));
            consume(&b, nir_fadd(&b, x, u));
            nir_pop_if(&b, NULL);
         }
         for (unsigned i = 0; i < 245; ++i)
            consume(&b, ubo_load(&b, 1, 256 + 4 * i));

         unsigned sizes[] = {0, 1000, 1000};
         ASSERT_TRUE(
            agx_nir_opt_preamble(b.shader, sizes, true, agx3c, &flatten));
         nir_validate_shader(b.shader, "after nospec bool safety");
         EXPECT_EQ(main_alu_op_count(b.shader, nir_op_iand), 0u);
         ralloc_free(b.shader);
      }
   }
}

/* Under a saturated preamble with genuine post-preamble mixed register
 * pressure (cur_div >= 32h, cur_conv >= 16h, total >= 136h), peak-live
 * conditional if_phis outbid low-pressure top-level UBO loads; when the
 * remaining post-preamble convergent live set at the divergent peak is tiny
 * (< 16h), hot-pressure promotion stays inactive and low-pressure top-level
 * loads win. */
TEST_F(PreamblePriority, SaturatedHighPressureFavorsPeakLiveConditionalPhis)
{
   for (bool agx3c : {false, true}) {
      for (bool high_conv_peak : {true, false}) {
         SCOPED_TRACE(testing::Message()
                      << (agx3c ? "AGX3C" : "AGX3B")
                      << (high_conv_peak ? " mixed_peak" : " div_only_peak"));
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "hot_pressure_phis");
         nir_def *fc = nir_load_frag_coord(&b);
         nir_def *x = nir_channel(&b, fc, 0);
         nir_def *cond = nir_ine_imm(&b, ubo_load(&b, 1, 0), 0);

         /* 255 low-pressure top-level scalar UBO loads consumed immediately
          * before the high-pressure region (> 500 halves). */
         for (unsigned i = 0; i < 255; ++i)
            consume(&b, ubo_load(&b, 1, 4096 + 4 * i));

         /* Conditional uniform if with side effect so it survives flatten.
          * high_conv_peak=true produces 12 scalar if_phis (24h >= 16h);
          * high_conv_peak=false produces 2 scalar if_phis (4h < 16h). */
         const unsigned n_phis = high_conv_peak ? 12u : 2u;
         nir_def *zero = nir_imm_int(&b, 0);
         nir_def *arm[12];
         nir_push_if(&b, cond);
         consume(&b, nir_imm_int(&b, 1));
         for (unsigned i = 0; i < n_phis; ++i)
            arm[i] = ubo_load(&b, 1, 64 + 4 * i);
         nir_push_else(&b, NULL);
         nir_pop_if(&b, NULL);

         nir_def *phis[12];
         for (unsigned i = 0; i < n_phis; ++i)
            phis[i] = nir_if_phi(&b, arm[i], zero);

         /* High divergent live set (~140h) spanning all n_phis. */
         nir_def *divs[70];
         for (unsigned i = 0; i < 70; ++i)
            divs[i] = nir_fadd_imm(&b, x, (float)(i + 1) * 0.25f);

         nir_def *acc = nir_imm_float(&b, 0.0f);
         for (unsigned i = 0; i < n_phis; ++i)
            acc = nir_fadd(&b, acc, phis[i]);
         for (unsigned i = 0; i < 70; ++i)
            acc = nir_fadd(&b, acc, divs[i]);
         consume(&b, acc);

         unsigned sizes[] = {0, 1000, 1000};
         ASSERT_TRUE(
            agx_nir_opt_preamble(b.shader, sizes, true, agx3c, &flatten));
         nir_validate_shader(b.shader, "after hot pressure phis");

         unsigned main_phis = 0;
         nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
            nir_foreach_phi(phi, block) {
               (void)phi;
               main_phis++;
            }
         }
         if (high_conv_peak)
            EXPECT_EQ(main_phis, 0u);
         else
            EXPECT_EQ(main_phis, n_phis);
         ralloc_free(b.shader);
      }
   }
}

/* When speculative buffer loads compete for limited remaining uniform budget,
 * allow_speculative_loads() admits higher-value loop loads ahead of earlier
 * cold single-use branch loads rather than blind NIR program order. */
TEST_F(PreamblePriority, SpeculativeLoadPriorityAdmitsHigherValueFirst)
{
   for (bool agx3c : {false, true}) {
      SCOPED_TRACE(agx3c ? "AGX3C" : "AGX3B");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "spec_load_priority");
      nir_def *tbl = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
      nir_def *ix = nir_f2u32(&b, x);

      nir_def *desc = nir_load_constant_agx(
         &b, 4, 32, tbl, nir_imm_int(&b, 0),
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                              ACCESS_CAN_REORDER |
                                              ACCESS_CAN_SPECULATE |
                                              ACCESS_BUFFER_DESCRIPTOR_AGX),
         .base = 0, .format = PIPE_FORMAT_R32_UINT);
      nir_def *buf_addr = nir_pack_64_2x32_split(
         &b, nir_channel(&b, desc, 0), nir_channel(&b, desc, 1));

      /* Earlier in NIR order: 4 cold single-use speculative vec4 loads
       * (32 halves) inside a divergent branch. */
      nir_push_if(&b, nir_ine_imm(&b, ix, 0));
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *cold = nir_load_constant_agx(
            &b, 4, 32, buf_addr, nir_imm_int(&b, i * 4),
            .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                                 ACCESS_CAN_REORDER),
            .base = 0, .format = PIPE_FORMAT_R32_UINT);
         consume(&b, cold);
      }
      nir_pop_if(&b, NULL);

      /* Later in NIR order: 2 hot speculative vec4 loads (16 halves) inside a
       * loop under a divergent branch. */
      nir_push_if(&b, nir_ine_imm(&b, ix, 1));
      nir_push_loop(&b);
      for (unsigned i = 0; i < 2; ++i) {
         nir_def *hot = nir_load_constant_agx(
            &b, 4, 32, buf_addr, nir_imm_int(&b, 64 + i * 4),
            .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                                 ACCESS_CAN_REORDER),
            .base = 0, .format = PIPE_FORMAT_R32_UINT);
         consume(&b, hot);
      }
      nir_break_if(&b, nir_ieq_imm(&b, ix, 2));
      nir_pop_loop(&b, NULL);
      nir_pop_if(&b, NULL);

      /* Budget leaves 16 halves free after sizes[0]=4 and buf_addr=4 so only
       * the 2 loop vec4s (16 halves) can be admitted speculatively. */
      fold_channels(b.shader);
      unsigned sizes[] = {4, 1000, 1000};
      const unsigned cap = 24u;
      ASSERT_TRUE(agx_nir_opt_preamble_capped(b.shader, sizes, true, agx3c,
                                              false, true, cap, &flatten));
      nir_validate_shader(b.shader, "after spec load priority");

      unsigned loop_loads_left = 0;
      unsigned cold_loads_left = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_constant_agx ||
                intr->def.num_components != 4 ||
                (nir_intrinsic_access(intr) & ACCESS_BUFFER_DESCRIPTOR_AGX))
               continue;
            const unsigned idx = nir_src_as_uint(intr->src[1]);
            if (idx >= 64u)
               loop_loads_left++;
            else
               cold_loads_left++;
         }
      }
      EXPECT_EQ(loop_loads_left, 0u);
      EXPECT_GT(cold_loads_left, 0u);
      ralloc_free(b.shader);
   }
}
