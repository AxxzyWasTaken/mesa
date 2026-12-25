/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <utility>
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "aurora/isa/disasm.h"
#include "compiler/nir/nir_builder.h"
}

/* Compile one sample at a constant level on AGX2 and return its disassembly. */
static std::string
disassemble_txl(mesa_shader_stage stage, float level, unsigned level_bits,
                bool shadow)
{
   nir_builder b =
      nir_builder_init_simple_shader(stage, &agx_nir_options, "AGX2 txl");
   b.shader->info.io_lowered = true;
   if (stage == MESA_SHADER_COMPUTE) {
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
   }

   nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *xy =
      stage == MESA_SHADER_FRAGMENT
         ? nir_channels(&b, nir_load_frag_coord(&b), 0x3)
         : nir_u2f32(
              &b, nir_channels(&b, nir_load_global_invocation_id(&b, 32), 0x3));

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, shadow ? 3 : 2);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->is_shadow = shadow;
   tex->is_new_style_shadow = shadow;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, xy);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod,
                                     nir_imm_floatN_t(&b, level, level_bits));
   if (shadow)
      tex->src[2] =
         nir_tex_src_for_ssa(nir_tex_src_comparator, nir_channel(&b, xy, 0));
   nir_def_init(&tex->instr, &tex->def, shadow ? 1 : 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_global(&b, &tex->def, addr);

   agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G13G;
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.no_preamble = true;

   agx_shader_part part = {};
   std::string out;
   EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   if (part.binary) {
      char *text = nullptr;
      size_t len = 0;
      FILE *fp = open_memstream(&text, &len);
      EXPECT_FALSE(agx2_disassemble(
         static_cast<uint8_t *>(part.binary) + part.info.main_offset,
         part.info.main_size, fp));
      fclose(fp);
      out = text;
      free(text);
   }

   free(part.binary);
   ralloc_free(b.shader);
   return out;
}

/* The automatic level of a fragment shader comes from the derivatives, so
 * textureLod(..., 0.0) has to name its level like any other textureLod().
 * Driver lowerings also ask for level 0 with a 32-bit zero. */
TEST(AGX2LevelZero, FragmentSampleNamesItsLevel)
{
   for (bool shadow : {false, true}) {
      for (auto [level, bits] :
           {std::pair(0.0f, 16u), std::pair(0.0f, 32u), std::pair(1.0f, 16u)}) {
         SCOPED_TRACE(::testing::Message() << "shadow=" << shadow << " level="
                                           << level << " bits=" << bits);
         std::string code =
            disassemble_txl(MESA_SHADER_FRAGMENT, level, bits, shadow);
         EXPECT_NE(code.find("lod_min"), std::string::npos) << code;
         EXPECT_EQ(code.find("auto_lod"), std::string::npos) << code;
      }
   }
}

/* Without derivatives the automatic level is 0 and needs no register. */
TEST(AGX2LevelZero, ComputeSampleUsesTheAutomaticLevel)
{
   std::string code = disassemble_txl(MESA_SHADER_COMPUTE, 0.0f, 16, false);
   EXPECT_NE(code.find("auto_lod"), std::string::npos) << code;
   EXPECT_EQ(code.find("lod_min"), std::string::npos) << code;
}
