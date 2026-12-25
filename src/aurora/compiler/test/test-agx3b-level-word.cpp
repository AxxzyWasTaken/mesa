/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <functional>
#include <vector>
#include <gtest/gtest.h>
#include "agx3_pack.h"
#include "agx3_stage_core.h"
#include "agx3_tex_core.h"
#include "agx_test.h"
extern "C" {
#include "agx3_compose/agx3_decode.h"
#include "aurora/isa/disasm.h"
#include "agx3_transcode.h"
#include "agx_nir.h"
#include "agx_nir_texture.h"
}

/* AGX3B samples whose level or bias is a uniform read the finished word at
 * bank + 6 from the uniform file (agx_nir_pack_uniform_levels). */

namespace {

constexpr unsigned LEVEL_BASE = 40;

struct sample {
   nir_texop op = nir_texop_txl;
   glsl_sampler_dim dim = GLSL_SAMPLER_DIM_2D;
   bool array = true;
   unsigned layer = 0;
   bool shadow = false;
   bool runtime_offset = false;
   bool min_lod = false;
   unsigned base = LEVEL_BASE;
};

struct program {
   nir_shader *nir;
   nir_builder main, preamble;
   std::vector<nir_tex_instr *> tex;
};

program
begin(mesa_shader_stage stage = MESA_SHADER_FRAGMENT)
{
   program p = {};
   p.main =
      nir_builder_init_simple_shader(stage, &agx_nir_options, "uniform levels");
   p.nir = p.main.shader;
   p.preamble = nir_builder_create(nir_shader_get_preamble(p.nir));
   p.preamble.cursor = nir_after_impl(p.preamble.impl);
   return p;
}

nir_tex_instr *
add_sample(program &p, const sample &s)
{
   nir_builder *b = &p.main;
   nir_def *level = nir_load_preamble(b, 1, 16, .base = (int)s.base);
   nir_def *xy = nir_imm_vec2(b, 0.25f, 0.75f);
   nir_def *coord =
      s.dim == GLSL_SAMPLER_DIM_3D
         ? nir_imm_vec3(b, 0.25f, 0.75f, 0.5f)
         : s.array ? nir_vec3(b, nir_channel(b, xy, 0), nir_channel(b, xy, 1),
                              nir_imm_int(b, s.layer))
                   : xy;

   nir_tex_instr *tex =
      nir_tex_instr_create(p.nir, 2 + s.shadow + s.runtime_offset + s.min_lod);
   tex->op = s.op;
   tex->sampler_dim = s.dim;
   tex->is_array = s.array;
   tex->is_shadow = s.shadow;
   tex->is_new_style_shadow = s.shadow;
   tex->coord_components = coord->num_components;
   tex->dest_type = nir_type_float32;
   unsigned n = 0;
   tex->src[n++] = nir_tex_src_for_ssa(nir_tex_src_backend1, coord);
   tex->src[n++] = nir_tex_src_for_ssa(
      s.op == nir_texop_txb ? nir_tex_src_bias : nir_tex_src_lod, level);
   if (s.shadow)
      tex->src[n++] =
         nir_tex_src_for_ssa(nir_tex_src_comparator, nir_imm_float(b, 0.5f));
   if (s.runtime_offset)
      tex->src[n++] = nir_tex_src_for_ssa(
         nir_tex_src_backend2, nir_load_preamble(b, 1, 32, .base = 60));
   if (s.min_lod)
      tex->src[n++] =
         nir_tex_src_for_ssa(nir_tex_src_min_lod, nir_imm_floatN_t(b, 1, 16));
   nir_def_init(&tex->instr, &tex->def, nir_tex_instr_dest_size(tex), 32);
   nir_builder_instr_insert(b, &tex->instr);
   p.tex.push_back(tex);
   return tex;
}

void
store_level(program &p, float level, unsigned base = LEVEL_BASE)
{
   nir_builder *b = &p.preamble;
   nir_store_preamble(b, nir_u2u32(b, nir_imm_floatN_t(b, level, 16)),
                      .base = (int)base);
}

/* The value the constant program leaves at `base`. */
uint32_t
stored_word(nir_shader *nir, unsigned base = LEVEL_BASE)
{
   nir_opt_constant_folding(nir);
   uint32_t word = ~0u;
   nir_foreach_block(block, nir_shader_get_preamble(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
         if (store->intrinsic == nir_intrinsic_store_preamble &&
             (unsigned)nir_intrinsic_base(store) == base &&
             nir_src_is_const(store->src[0]))
            word = nir_src_as_uint(store->src[0]);
      }
   }
   return word;
}

nir_def *
level_of(nir_tex_instr *tex)
{
   return tex->src[1].src.ssa;
}

struct AGX3BLevelWord : testing::Test {
   AGX3BLevelWord()
   {
      glsl_type_singleton_init_or_ref();
   }
   ~AGX3BLevelWord()
   {
      glsl_type_singleton_decref();
   }

   void refuses(const char *what, const std::function<void(program &)> &fill,
                mesa_shader_stage stage = MESA_SHADER_FRAGMENT)
   {
      program p = begin(stage);
      fill(p);
      EXPECT_FALSE(agx_nir_pack_uniform_levels(p.nir)) << what;
      nir_validate_shader(p.nir, what);
      for (nir_tex_instr *tex : p.tex) {
         EXPECT_FALSE(tex->backend_flags & AGX_TEXTURE_FLAG_LEVEL_WORD) << what;
         EXPECT_EQ(level_of(tex)->bit_size, 16u) << what;
      }
      ralloc_free(p.nir);
   }
};

} // namespace

TEST_F(AGX3BLevelWord, ConstantProgramStoresTheWordTheSamplerReads)
{
   struct {
      nir_texop op;
      float level;
      uint32_t word;
   } cases[] = {
      {nir_texop_txl, 0.0f, 0},
      {nir_texop_txl, 2.5f, 160u << 16},
      /* Levels saturate at the ends of the field. */
      {nir_texop_txl, -1.0f, 0},
      {nir_texop_txl, 100.0f, 2047u << 16},
      {nir_texop_txb, 1.5f, 96u << 16},
      {nir_texop_txb, -1.0f, (uint32_t)(-64 & 0xfff) << 16},
      {nir_texop_txb, -100.0f, (uint32_t)(-2048 & 0xfff) << 16},
   };

   for (mesa_shader_stage stage : {MESA_SHADER_FRAGMENT, MESA_SHADER_COMPUTE}) {
      for (const auto &c : cases) {
         if (stage == MESA_SHADER_COMPUTE && c.op == nir_texop_txb)
            continue;
         program p = begin(stage);
         sample s;
         s.op = c.op;
         /* An array and a plain sample share a uniform. */
         add_sample(p, s);
         s.array = false;
         add_sample(p, s);
         store_level(p, c.level);
         ASSERT_TRUE(agx_nir_pack_uniform_levels(p.nir));
         nir_validate_shader(p.nir, "level words");
         EXPECT_EQ(stored_word(p.nir), c.word) << c.level;
         for (nir_tex_instr *tex : p.tex) {
            EXPECT_TRUE(tex->backend_flags & AGX_TEXTURE_FLAG_LEVEL_WORD);
            EXPECT_EQ(level_of(tex)->bit_size, 32u);
         }
         /* The word is no level to convert again. */
         EXPECT_FALSE(agx_nir_pack_uniform_levels(p.nir));
         ralloc_free(p.nir);
      }
   }
}

TEST_F(AGX3BLevelWord, OtherReadersKeepTheHalfFloat)
{
   auto one = [](sample s) {
      return [s](program &p) {
         add_sample(p, s);
         store_level(p, 2.0f);
      };
   };
   sample s;
   s.layer = 1;
   refuses("layer 1", one(s));
   s = {};
   s.layer = 1;
   s.shadow = true;
   refuses("shadow layer 1", one(s));
   s = {};
   s.runtime_offset = true;
   refuses("runtime offset", one(s));
   s = {};
   s.min_lod = true;
   refuses("minimum level", one(s));
   s = {};
   s.dim = GLSL_SAMPLER_DIM_3D;
   s.array = false;
   s.runtime_offset = true;
   refuses("3D runtime offset", one(s));
   s = {};
   s.dim = GLSL_SAMPLER_DIM_3D;
   s.array = false;
   s.min_lod = true;
   refuses("3D minimum level", one(s));
   s = {};
   s.dim = GLSL_SAMPLER_DIM_CUBE;
   refuses("cube", one(s));
   s = {};
   refuses("vertex", one(s), MESA_SHADER_VERTEX);

   refuses("one uniform is a level and a bias", [](program &p) {
      sample s;
      add_sample(p, s);
      s.op = nir_texop_txb;
      add_sample(p, s);
      store_level(p, 2.0f);
   });
   refuses("arithmetic reads the level", [](program &p) {
      add_sample(p, {});
      nir_builder *b = &p.main;
      nir_def *level = nir_load_preamble(b, 1, 16, .base = LEVEL_BASE);
      nir_fadd_imm(b, level, 1.0);
      store_level(p, 2.0f);
   });
   refuses("the constant program reads the level", [](program &p) {
      add_sample(p, {});
      store_level(p, 2.0f);
      nir_load_preamble(&p.preamble, 1, 16, .base = LEVEL_BASE);
   });
   refuses("the other half is read", [](program &p) {
      add_sample(p, {});
      nir_builder *b = &p.main;
      nir_def *other = nir_load_preamble(b, 1, 16, .base = LEVEL_BASE + 1);
      nir_fadd_imm(b, other, 1.0);
      store_level(p, 2.0f);
   });
   refuses("a wider load covers the level", [](program &p) {
      add_sample(p, {});
      nir_load_preamble(&p.main, 1, 64, .base = LEVEL_BASE);
      store_level(p, 2.0f);
   });
   refuses("unaligned", [](program &p) {
      sample s;
      s.base = LEVEL_BASE + 1;
      add_sample(p, s);
      nir_builder *b = &p.preamble;
      nir_store_preamble(b, nir_imm_floatN_t(b, 2.0f, 16),
                         .base = LEVEL_BASE + 1);
   });
   refuses("a half is all that is stored", [](program &p) {
      add_sample(p, {});
      nir_builder *b = &p.preamble;
      nir_store_preamble(b, nir_imm_floatN_t(b, 2.0f, 16), .base = LEVEL_BASE);
   });
   refuses("conflicting upper half store", [](program &p) {
      add_sample(p, {});
      store_level(p, 2.0f);
      nir_builder *b = &p.preamble;
      nir_store_preamble(b, nir_imm_floatN_t(b, 1.0f, 16),
                         .base = LEVEL_BASE + 1);
   });
   refuses("conflicting wide store", [](program &p) {
      add_sample(p, {});
      store_level(p, 2.0f);
      nir_builder *b = &p.preamble;
      nir_store_preamble(b, nir_imm_int64(b, 0), .base = LEVEL_BASE);
   });
   refuses("non-general preamble class", [](program &p) {
      add_sample(p, {});
      nir_builder *b = &p.preamble;
      nir_store_preamble(b, nir_u2u32(b, nir_imm_floatN_t(b, 2.0f, 16)),
                         .base = LEVEL_BASE,
                         .preamble_class = nir_preamble_class_image);
   });
   refuses("stored by the driver", [](program &p) { add_sample(p, {}); });
}

TEST_F(AGX3BLevelWord, OneRefusedUniformDoesNotBlockAnother)
{
   program p = begin();
   sample s;
   nir_tex_instr *good = add_sample(p, s);
   s.base = LEVEL_BASE + 2;
   s.layer = 3;
   nir_tex_instr *bad = add_sample(p, s);
   store_level(p, 1.0f);
   store_level(p, 1.0f, LEVEL_BASE + 2);
   ASSERT_TRUE(agx_nir_pack_uniform_levels(p.nir));
   nir_validate_shader(p.nir, "level words");
   EXPECT_TRUE(good->backend_flags & AGX_TEXTURE_FLAG_LEVEL_WORD);
   EXPECT_FALSE(bad->backend_flags & AGX_TEXTURE_FLAG_LEVEL_WORD);
   EXPECT_EQ(stored_word(p.nir), 64u << 16);
   EXPECT_EQ(stored_word(p.nir, LEVEL_BASE + 2), 0x3c00u);
   ralloc_free(p.nir);
}

namespace {

struct native {
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   agx_builder *b;
   std::vector<agx_index> colors;

   native(mesa_shader_stage stage = MESA_SHADER_FRAGMENT)
   {
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.fs.ignore_tib_dependencies = true;
      b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = stage;
      b->shader->nir = nir_shader_create(mem, stage, &agx_nir_options);
   }
   ~native()
   {
      ralloc_free(mem);
   }

   agx_instr *sample(agx_index x, agx_index y, agx_index level, bool word,
                     enum agx_lod_mode mode = AGX_LOD_MODE_LOD_MIN,
                     enum agx_dim dim = AGX_DIM_2D_ARRAY, bool shadow = false,
                     agx_index z_or_layer = agx_null(),
                     agx_index ref = agx_null())
   {
      const unsigned n = (dim == AGX_DIM_2D_ARRAY || dim == AGX_DIM_3D) ? 3 : 2;
      agx_index coord = agx_vec_temp(b->shader, AGX_SIZE_32, n);
      agx_index c2 = !agx_is_null(z_or_layer) ? z_or_layer : agx_mov_imm(b, 32, 0);
      agx_instr *collect = agx_collect_to(b, coord, n);
      collect->src[0] = x;
      collect->src[1] = y;
      if (n == 3)
         collect->src[2] = c2;
      agx_index color = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *I = agx_texture_sample_to(
         b, color, coord, level, agx_zero(), agx_immediate(0), agx_immediate(0),
         shadow ? ref : agx_null(), dim, mode, shadow ? 0x1 : 0xf, false,
         shadow, false, AGX_GATHER_NONE, false);
      I->memory_is_packed = word;
      colors.push_back(color);
      return I;
   }

   void finish()
   {
      for (agx_index color : colors)
         agx_device_store(b, color, agx_uniform(0, AGX_SIZE_64), agx_zero(),
                          AGX_FORMAT_I32, 0xf, 0, false);
      agx_stop(b);
   }

   std::vector<agx_instr *> find(enum agx_opcode op)
   {
      std::vector<agx_instr *> out;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == op)
            out.push_back(I);
      }
      return out;
   }

   std::vector<uint8_t> pack()
   {
      agx_validate(b->shader, "level word");
      agx_ra(b->shader);
      if (b->shader->ra_failed)
         return {};
      agx_lower_pseudo(b->shader);
      util_dynarray bin = UTIL_DYNARRAY_INIT;
      std::vector<uint8_t> code;
      if (agx3_pack_binary(b->shader, &bin))
         code.assign((uint8_t *)bin.data, (uint8_t *)bin.data + bin.size);
      util_dynarray_fini(&bin);
      return code;
   }
};

unsigned
count_bytes(const std::vector<uint8_t> &code, const uint8_t *bytes,
            unsigned len)
{
   unsigned n = 0;
   for (size_t i = 0; i + len <= code.size(); ++i)
      n += !memcmp(code.data() + i, bytes, len);
   return n;
}

} // namespace

TEST_F(AGX3BLevelWord, PublicationsShareAWordAndNothingElse)
{
   native n;
   agx_index x = agx_preload(n.b, agx_register(0, AGX_SIZE_32));
   agx_index y = agx_preload(n.b, agx_register(2, AGX_SIZE_32));
   const agx_index word = agx_uniform(40, AGX_SIZE_32);
   n.sample(x, y, word, true);
   n.sample(x, y, word, true);
   n.sample(x, y, agx_uniform(42, AGX_SIZE_32), true);
   n.sample(x, y, agx_zero(), false, AGX_LOD_MODE_AUTO_LOD);
   n.finish();
   ASSERT_TRUE(agx3_lower_scalar_texture_publications(n.b->shader));

   auto pubs = n.find(AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3);
   auto samples = n.find(AGX_OPCODE_TEXTURE_SAMPLE);
   ASSERT_EQ(pubs.size(), 3u);
   ASSERT_EQ(samples.size(), 4u);
   EXPECT_TRUE(agx3b_has_level_word(pubs[0]));
   EXPECT_TRUE(agx_is_equiv(pubs[0]->src[2], word));
   EXPECT_TRUE(agx3b_has_level_word(pubs[1]));
   EXPECT_EQ(pubs[1]->src[2].value, 42u);
   EXPECT_FALSE(agx3b_has_level_word(pubs[2]));
   EXPECT_TRUE(agx_is_null(pubs[2]->src[2]));
   for (unsigned i = 0; i < 3; ++i)
      EXPECT_TRUE(agx_is_null(samples[i]->src[1]));
   EXPECT_EQ(agx_texture_resource(samples[0]),
             agx_texture_resource(samples[1]));
   EXPECT_NE(agx_texture_resource(samples[0]),
             agx_texture_resource(samples[2]));
   EXPECT_NE(agx_texture_resource(samples[2]),
             agx_texture_resource(samples[3]));
   EXPECT_FALSE(n.pack().empty()) << agx3_last_pack_refusal();
}

namespace {

/* The sample instruction, less the low bits of its destination and less f27:
 * whether it is the last to read its staging bank. */
std::vector<uint8_t>
sample_bytes(const std::vector<uint8_t> &code)
{
   std::vector<uint8_t> out;
   for (size_t at = 0; at < code.size();) {
      const signed len =
         agx3b_instr_length(code.data() + at, code.size() - at, NULL);
      if (len <= 0)
         return {};
      uint64_t fields[AGX3_MAX_FIELDS] = {0};
      const int32_t form =
         agx3_decode(&agx3b_table, code.data() + at, len, AGX3_MN_NONE, fields);
      if (form >= 0 && agx3b_table.forms[form].mnemonic == AGX3_MN_smp) {
         EXPECT_TRUE(out.empty());
         out.assign(code.begin() + at, code.begin() + at + len);
         out[0] &= 0x0f;
         out[3] &= ~0x20;
      }
      at += len;
   }
   return out;
}

struct shape {
   mesa_shader_stage stage;
   enum agx_lod_mode mode;
   enum agx_dim dim;
};

const shape shapes[] = {
   {MESA_SHADER_FRAGMENT, AGX_LOD_MODE_LOD_MIN, AGX_DIM_2D_ARRAY},
   {MESA_SHADER_FRAGMENT, AGX_LOD_MODE_AUTO_LOD_BIAS, AGX_DIM_2D_ARRAY},
   {MESA_SHADER_COMPUTE, AGX_LOD_MODE_LOD_MIN, AGX_DIM_2D_ARRAY},
   {MESA_SHADER_FRAGMENT, AGX_LOD_MODE_LOD_MIN, AGX_DIM_2D},
   {MESA_SHADER_FRAGMENT, AGX_LOD_MODE_AUTO_LOD_BIAS, AGX_DIM_2D},
   {MESA_SHADER_COMPUTE, AGX_LOD_MODE_LOD_MIN, AGX_DIM_2D},
};

} // namespace

TEST_F(AGX3BLevelWord, PublicationStagesTheWordAtHalfSix)
{
   for (const shape &c : shapes) {
      native n(c.stage);
      agx_index x = agx_preload(n.b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(n.b, agx_register(2, AGX_SIZE_32));
      n.sample(x, y, agx_uniform(40, AGX_SIZE_32), true, c.mode, c.dim);
      n.finish();
      ASSERT_TRUE(agx3_lower_scalar_texture_publications(n.b->shader));
      agx_dce(n.b->shader, true);
      const std::vector<uint8_t> code = n.pack();
      ASSERT_FALSE(code.empty()) << agx3_last_pack_refusal();

      unsigned copies = 0, clears = 0;
      for (unsigned slot = 0; slot < 16; ++slot) {
         uint8_t bytes[AGX3_TEX_MAX_LENGTH], len;
         if (agx3_stage_copy_uniform(AGX_ISA_ENCODING_AGX3B, 6, 40, slot, 0,
                                     bytes, &len))
            copies += count_bytes(code, bytes, len);
         if (agx3_stage_clr(AGX_ISA_ENCODING_AGX3B, 6, false, slot, 0, bytes,
                            &len))
            clears += count_bytes(code, bytes, len);
      }
      EXPECT_EQ(copies, 1u);
      EXPECT_EQ(clears, 0u);
      EXPECT_EQ(n.b->shader->agx3_staging_halfs, 8u);

      /* The sampler is asked for the same thing as with a register level. */
      native half(c.stage);
      x = agx_preload(half.b, agx_register(0, AGX_SIZE_32));
      y = agx_preload(half.b, agx_register(2, AGX_SIZE_32));
      half.sample(x, y, agx_mov(half.b, agx_uniform(40, AGX_SIZE_16)), false,
                  c.mode, c.dim);
      half.finish();
      const std::vector<uint8_t> want = sample_bytes(half.pack());
      EXPECT_FALSE(want.empty()) << agx3_last_pack_refusal();
      EXPECT_EQ(sample_bytes(code), want);
   }
}

/* Nothing may move into the half that holds the word while a sample needs it. */
TEST_F(AGX3BLevelWord, PublicationsKeepBanksApart)
{
   for (enum agx_dim dim : {AGX_DIM_2D_ARRAY, AGX_DIM_2D}) {
      native n;
      agx_index x = agx_preload(n.b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(n.b, agx_register(2, AGX_SIZE_32));
      for (unsigned i = 0; i < 3; ++i)
         n.sample(x, y, agx_uniform(40 + 2 * i, AGX_SIZE_32), true,
                  AGX_LOD_MODE_LOD_MIN, dim);
      n.finish();
      ASSERT_TRUE(agx3_lower_scalar_texture_publications(n.b->shader));
      for (agx_instr *I : n.find(AGX_OPCODE_TEXTURE_SAMPLE))
         EXPECT_EQ(agx_index_size_16(I->src[0]), 8u);
      agx_dce(n.b->shader, true);
      const std::vector<uint8_t> code = n.pack();
      ASSERT_FALSE(code.empty()) << agx3_last_pack_refusal();
      EXPECT_EQ(n.b->shader->agx3_staging_halfs, 24u);
   }
}

/* A sample that keeps its register operands copies the word whole. */
TEST_F(AGX3BLevelWord, UnpublishedSampleCopiesTheWord)
{
   for (const shape &c : shapes) {
      native n(c.stage);
      agx_index x = agx_preload(n.b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(n.b, agx_register(2, AGX_SIZE_32));
      agx_index word = agx_mov(n.b, agx_uniform(40, AGX_SIZE_32));
      n.sample(x, y, word, true, c.mode, c.dim);
      n.finish();
      const std::vector<uint8_t> code = n.pack();
      ASSERT_FALSE(code.empty()) << agx3_last_pack_refusal();

      auto samples = n.find(AGX_OPCODE_TEXTURE_SAMPLE);
      ASSERT_EQ(samples.size(), 1u);
      const agx_index reg = samples[0]->src[1];
      ASSERT_EQ(reg.type, AGX_INDEX_REGISTER);
      EXPECT_LT(reg.value, 128u);

      unsigned copies = 0;
      for (unsigned slot = 0; slot < 16; ++slot) {
         for (unsigned wait = 0; wait < 256; ++wait) {
            uint8_t copy[AGX3_TEX_MAX_LENGTH], len;
            if (agx3_tex_stage_copy_hints(AGX_ISA_ENCODING_AGX3B, 6, reg.value,
                                          slot, wait, reg.cache, reg.discard,
                                          copy, &len))
               copies += count_bytes(code, copy, len);
         }
      }
      EXPECT_EQ(copies, 1u);
   }
}

TEST_F(AGX3BLevelWord, MultiStoreAndSameBlockDedup)
{
   program p = begin(MESA_SHADER_COMPUTE);
   add_sample(p, {});

   nir_builder *b = &p.preamble;
   nir_def *cond = nir_ine_imm(b, nir_load_preamble(b, 1, 32, .base = 10), 0);
   nir_if *nif = nir_push_if(b, cond);
   nir_def *v2 = nir_u2u32(b, nir_imm_floatN_t(b, 2.0f, 16));
   /* Duplicate identical stores to the same base in one block deduplicate. */
   nir_store_preamble(b, v2, .base = LEVEL_BASE);
   nir_store_preamble(b, v2, .base = LEVEL_BASE);
   nir_store_preamble(b, v2, .base = LEVEL_BASE);
   nir_push_else(b, nif);
   nir_store_preamble(b, nir_u2u32(b, nir_imm_floatN_t(b, 3.0f, 16)),
                      .base = LEVEL_BASE);
   nir_pop_if(b, nif);

   ASSERT_TRUE(agx_nir_pack_uniform_levels(p.nir));
   nir_validate_shader(p.nir, "multi store level words");
   nir_opt_constant_folding(p.nir);

   std::vector<uint32_t> words;
   nir_foreach_block(block, nir_shader_get_preamble(p.nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
         if (store->intrinsic == nir_intrinsic_store_preamble &&
             (unsigned)nir_intrinsic_base(store) == LEVEL_BASE) {
            ASSERT_TRUE(nir_src_is_const(store->src[0]));
            words.push_back(nir_src_as_uint(store->src[0]));
         }
      }
   }
   ASSERT_EQ(words.size(), 2u);
   EXPECT_EQ(words[0], 128u << 16);
   EXPECT_EQ(words[1], 192u << 16);
   EXPECT_TRUE(p.tex[0]->backend_flags & AGX_TEXTURE_FLAG_LEVEL_WORD);
   EXPECT_EQ(level_of(p.tex[0])->bit_size, 32u);
   ralloc_free(p.nir);
}

TEST_F(AGX3BLevelWord, ShadowAnd3DPackAndStageDirectly)
{
   /* 1. NIR packing accepts 2D shadow, layer-0 2D_ARRAY shadow, and 3D. */
   struct {
      mesa_shader_stage stage;
      nir_texop op;
      glsl_sampler_dim dim;
      bool array;
      bool shadow;
   } nir_cases[] = {
      {MESA_SHADER_FRAGMENT, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false, true},
      {MESA_SHADER_FRAGMENT, nir_texop_txb, GLSL_SAMPLER_DIM_2D, false, true},
      {MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false, true},
      {MESA_SHADER_FRAGMENT, nir_texop_txl, GLSL_SAMPLER_DIM_2D, true, true},
      {MESA_SHADER_FRAGMENT, nir_texop_txb, GLSL_SAMPLER_DIM_2D, true, true},
      {MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_2D, true, true},
      {MESA_SHADER_FRAGMENT, nir_texop_txl, GLSL_SAMPLER_DIM_3D, false, false},
      {MESA_SHADER_FRAGMENT, nir_texop_txb, GLSL_SAMPLER_DIM_3D, false, false},
      {MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_3D, false, false},
   };
   for (const auto &c : nir_cases) {
      program p = begin(c.stage);
      sample s;
      s.op = c.op;
      s.dim = c.dim;
      s.array = c.array;
      s.shadow = c.shadow;
      add_sample(p, s);
      store_level(p, 2.5f);
      ASSERT_TRUE(agx_nir_pack_uniform_levels(p.nir));
      nir_validate_shader(p.nir, "shadow and 3D level words");
      EXPECT_EQ(stored_word(p.nir), 160u << 16);
      EXPECT_TRUE(p.tex[0]->backend_flags & AGX_TEXTURE_FLAG_LEVEL_WORD);
      EXPECT_EQ(level_of(p.tex[0])->bit_size, 32u);
      ralloc_free(p.nir);
   }

   /* 2. Unpublished split-coord samples stage uniform and immediate level words
    * directly at bank + 6 via copy_uniform / clr / ldimm without GPR MOVs or
    * pack_smpir. */
   struct {
      mesa_shader_stage stage;
      enum agx_lod_mode mode;
      enum agx_dim dim;
      bool shadow;
   } direct_cases[] = {
      {MESA_SHADER_FRAGMENT, AGX_LOD_MODE_LOD_MIN, AGX_DIM_2D, false},
      {MESA_SHADER_FRAGMENT, AGX_LOD_MODE_AUTO_LOD_BIAS, AGX_DIM_2D, false},
      {MESA_SHADER_COMPUTE, AGX_LOD_MODE_LOD_MIN, AGX_DIM_2D_ARRAY, false},
      {MESA_SHADER_FRAGMENT, AGX_LOD_MODE_LOD_MIN, AGX_DIM_2D, true},
      {MESA_SHADER_FRAGMENT, AGX_LOD_MODE_AUTO_LOD_BIAS, AGX_DIM_2D, true},
      {MESA_SHADER_FRAGMENT, AGX_LOD_MODE_LOD_MIN, AGX_DIM_2D_ARRAY, true},
      {MESA_SHADER_FRAGMENT, AGX_LOD_MODE_AUTO_LOD_BIAS, AGX_DIM_2D_ARRAY, true},
      {MESA_SHADER_FRAGMENT, AGX_LOD_MODE_LOD_MIN, AGX_DIM_3D, false},
      {MESA_SHADER_FRAGMENT, AGX_LOD_MODE_AUTO_LOD_BIAS, AGX_DIM_3D, false},
      {MESA_SHADER_COMPUTE, AGX_LOD_MODE_LOD_MIN, AGX_DIM_3D, false},
   };
   for (const auto &c : direct_cases) {
      native n(c.stage);
      agx_index x = agx_preload(n.b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(n.b, agx_register(2, AGX_SIZE_32));
      agx_index z = c.dim == AGX_DIM_3D
                       ? agx_preload(n.b, agx_register(4, AGX_SIZE_32))
                       : agx_null();
      agx_index ref = c.shadow ? agx_preload(n.b, agx_register(6, AGX_SIZE_32))
                               : agx_null();
      n.sample(x, y, agx_uniform(40, AGX_SIZE_32), true, c.mode, c.dim,
               c.shadow, z, ref);
      n.finish();

      agx_lower_uniform_sources(n.b->shader);
      agx3_fold_m5_zero_layers(n.b->shader);
      agx3_split_texture_coordinates(n.b->shader);
      agx_dce(n.b->shader, true);

      auto samples = n.find(AGX_OPCODE_TEXTURE_SAMPLE);
      ASSERT_EQ(samples.size(), 1u);
      EXPECT_EQ(samples[0]->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(samples[0]->src[1].value, 40u);

      const std::vector<uint8_t> code = n.pack();
      ASSERT_FALSE(code.empty()) << agx3_last_pack_refusal();

      unsigned copies = 0, pack_smpirs = 0;
      for (unsigned slot = 0; slot < 16; ++slot) {
         uint8_t bytes[AGX3_TEX_MAX_LENGTH], len;
         if (agx3_stage_copy_uniform(AGX_ISA_ENCODING_AGX3B, 6, 40, slot, 0,
                                     bytes, &len))
            copies += count_bytes(code, bytes, len);
      }
      for (size_t at = 0; at < code.size();) {
         const signed len =
            agx3b_instr_length(code.data() + at, code.size() - at, NULL);
         ASSERT_GT(len, 0);
         uint64_t fields[AGX3_MAX_FIELDS] = {0};
         const int32_t form = agx3_decode(&agx3b_table, code.data() + at, len,
                                          AGX3_MN_NONE, fields);
         if (form >= 0 && agx3b_table.forms[form].mnemonic == AGX3_MN_pack_smpir)
            pack_smpirs++;
         at += len;
      }
      EXPECT_EQ(copies, 1u);
      EXPECT_EQ(pack_smpirs, 0u);
      EXPECT_EQ(n.b->shader->agx3_staging_halfs, 8u);

      /* Compare SMP encoding against a register-level reference. */
      native half(c.stage);
      x = agx_preload(half.b, agx_register(0, AGX_SIZE_32));
      y = agx_preload(half.b, agx_register(2, AGX_SIZE_32));
      z = c.dim == AGX_DIM_3D ? agx_preload(half.b, agx_register(4, AGX_SIZE_32))
                              : agx_null();
      ref = c.shadow ? agx_preload(half.b, agx_register(6, AGX_SIZE_32))
                     : agx_null();
      half.sample(x, y, agx_mov(half.b, agx_uniform(40, AGX_SIZE_16)), false,
                  c.mode, c.dim, c.shadow, z, ref);
      half.finish();
      const std::vector<uint8_t> want = sample_bytes(half.pack());
      ASSERT_FALSE(want.empty()) << agx3_last_pack_refusal();
      EXPECT_EQ(sample_bytes(code), want);
   }

   /* 3. Direct 32-bit immediate level_word stages via clr (0) and ldimm
    * (non-zero) at bank + 6 and is never misclassified as an 8-bit minifloat. */
   for (uint32_t imm : {0u, 128u << 16}) {
      native n(MESA_SHADER_FRAGMENT);
      agx_index x = agx_preload(n.b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(n.b, agx_register(2, AGX_SIZE_32));
      agx_index word = agx_mov_imm(n.b, 32, imm);
      n.sample(x, y, word, true, AGX_LOD_MODE_AUTO_LOD_BIAS, AGX_DIM_2D);
      n.finish();

      agx3_split_texture_coordinates(n.b->shader);
      agx_dce(n.b->shader, true);
      auto samples = n.find(AGX_OPCODE_TEXTURE_SAMPLE);
      ASSERT_EQ(samples.size(), 1u);
      ASSERT_EQ(samples[0]->src[1].type, AGX_INDEX_IMMEDIATE);
      ASSERT_EQ(samples[0]->src[1].value, imm);

      const std::vector<uint8_t> code = n.pack();
      ASSERT_FALSE(code.empty()) << agx3_last_pack_refusal();

      unsigned staged_word = 0;
      for (unsigned slot = 0; slot < 16; ++slot) {
         uint8_t bytes[AGX3_TEX_MAX_LENGTH], len;
         const bool ok =
            imm == 0
               ? agx3_stage_clr(AGX_ISA_ENCODING_AGX3B, 6, false, slot, 0,
                                bytes, &len)
               : agx3_stage_ldimm(AGX_ISA_ENCODING_AGX3B, 6, imm, false, slot,
                                  0, bytes, &len);
         if (ok)
            staged_word += count_bytes(code, bytes, len);
      }
      EXPECT_EQ(staged_word, 1u) << "imm=0x" << std::hex << imm;
      EXPECT_EQ(n.b->shader->agx3_staging_halfs, 8u);
   }
}

TEST_F(AGX3BLevelWord, CleanupSingleUseUnfusedPublicationsOnAGX3B)
{
   /* 1. Positive: single-use unfused AGX3B publications (GPR coords, direct
    * uniform coords, uniform level_word, 2D shadow with GPR ref) revert back
    * to split-coord samples and pack cleanly without publication slots. */
   {
      native n(MESA_SHADER_FRAGMENT);
      agx_index x = agx_preload(n.b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(n.b, agx_register(2, AGX_SIZE_32));
      agx_index ref = agx_preload(n.b, agx_register(4, AGX_SIZE_32));
      agx_index ux = agx_mov(n.b, agx_uniform(20, AGX_SIZE_32));
      agx_index uy = agx_mov(n.b, agx_uniform(22, AGX_SIZE_32));
      n.sample(x, y, agx_uniform(40, AGX_SIZE_32), true, AGX_LOD_MODE_LOD_MIN,
               AGX_DIM_2D);
      n.sample(ux, uy, agx_uniform(42, AGX_SIZE_32), true,
               AGX_LOD_MODE_AUTO_LOD_BIAS, AGX_DIM_2D_ARRAY);
      n.sample(x, y, agx_zero(), false, AGX_LOD_MODE_AUTO_LOD, AGX_DIM_2D, true,
               agx_null(), ref);
      n.finish();

      ASSERT_TRUE(agx3_lower_scalar_texture_publications(n.b->shader));
      ASSERT_EQ(n.find(AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3).size(), 3u);

      ASSERT_TRUE(agx3_cleanup_single_use_texture_publications(n.b->shader));
      EXPECT_EQ(n.find(AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3).size(), 0u);
      auto samples = n.find(AGX_OPCODE_TEXTURE_SAMPLE);
      ASSERT_EQ(samples.size(), 3u);
      for (agx_instr *S : samples) {
         EXPECT_TRUE(S->agx3_split_coords);
         EXPECT_EQ(agx_texture_resource(S), 0u);
      }
      EXPECT_TRUE(samples[0]->memory_is_packed);
      EXPECT_EQ(samples[0]->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(samples[0]->src[1].value, 40u);
      EXPECT_TRUE(samples[1]->memory_is_packed);
      EXPECT_EQ(samples[1]->src[0].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(samples[1]->src[6].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(samples[1]->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(samples[1]->src[1].value, 42u);
      EXPECT_EQ(samples[2]->src[5].type, AGX_INDEX_NORMAL);

      agx_dce(n.b->shader, true);
      EXPECT_FALSE(n.pack().empty()) << agx3_last_pack_refusal();
   }

   /* 2. Negative: multi-use publication stays published. */
   {
      native n(MESA_SHADER_FRAGMENT);
      agx_index x = agx_preload(n.b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(n.b, agx_register(2, AGX_SIZE_32));
      n.sample(x, y, agx_uniform(40, AGX_SIZE_32), true, AGX_LOD_MODE_LOD_MIN,
               AGX_DIM_2D);
      n.sample(x, y, agx_uniform(40, AGX_SIZE_32), true, AGX_LOD_MODE_LOD_MIN,
               AGX_DIM_2D);
      n.finish();

      ASSERT_TRUE(agx3_lower_scalar_texture_publications(n.b->shader));
      ASSERT_EQ(n.find(AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3).size(), 1u);
      EXPECT_FALSE(agx3_cleanup_single_use_texture_publications(n.b->shader));
      EXPECT_EQ(n.find(AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3).size(), 1u);
      EXPECT_FALSE(n.pack().empty()) << agx3_last_pack_refusal();
   }

   /* 3. Negative: FMA-fused publication stays published. */
   {
      native n(MESA_SHADER_FRAGMENT);
      agx_index x = agx_preload(n.b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(n.b, agx_register(2, AGX_SIZE_32));
      n.sample(x, y, agx_uniform(40, AGX_SIZE_32), true, AGX_LOD_MODE_LOD_MIN,
               AGX_DIM_2D);
      n.finish();

      ASSERT_TRUE(agx3_lower_scalar_texture_publications(n.b->shader));
      auto pubs = n.find(AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3);
      ASSERT_EQ(pubs.size(), 1u);
      pubs[0]->agx3_tex_coords_staged = true;
      EXPECT_FALSE(agx3_cleanup_single_use_texture_publications(n.b->shader));
      EXPECT_EQ(n.find(AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3).size(), 1u);
   }

   /* 4. Negative: single-use publication nested inside a live multi-use
    * publication stays published so it cannot clobber the outer bank. */
   {
      native n(MESA_SHADER_FRAGMENT);
      agx_index x0 = agx_preload(n.b, agx_register(0, AGX_SIZE_32));
      agx_index y0 = agx_preload(n.b, agx_register(2, AGX_SIZE_32));
      agx_index x1 = agx_preload(n.b, agx_register(4, AGX_SIZE_32));
      agx_index y1 = agx_preload(n.b, agx_register(6, AGX_SIZE_32));
      n.sample(x0, y0, agx_uniform(40, AGX_SIZE_32), true, AGX_LOD_MODE_LOD_MIN,
               AGX_DIM_2D);
      n.sample(x1, y1, agx_uniform(42, AGX_SIZE_32), true, AGX_LOD_MODE_LOD_MIN,
               AGX_DIM_2D);
      n.sample(x0, y0, agx_uniform(40, AGX_SIZE_32), true, AGX_LOD_MODE_LOD_MIN,
               AGX_DIM_2D);
      n.finish();

      ASSERT_TRUE(agx3_lower_scalar_texture_publications(n.b->shader));
      ASSERT_EQ(n.find(AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3).size(), 2u);
      EXPECT_FALSE(agx3_cleanup_single_use_texture_publications(n.b->shader));
      EXPECT_EQ(n.find(AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3).size(), 2u);
      EXPECT_FALSE(n.pack().empty()) << agx3_last_pack_refusal();
   }

   /* 5. Negative: shadow publication with direct uniform ref stays published
    * (non-published shadow samples require a GPR comparator). */
   {
      native n(MESA_SHADER_FRAGMENT);
      agx_index x = agx_preload(n.b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(n.b, agx_register(2, AGX_SIZE_32));
      agx_index uref = agx_mov(n.b, agx_uniform(30, AGX_SIZE_32));
      n.sample(x, y, agx_zero(), false, AGX_LOD_MODE_AUTO_LOD, AGX_DIM_2D, true,
               agx_null(), uref);
      n.finish();

      ASSERT_TRUE(agx3_lower_scalar_texture_publications(n.b->shader));
      auto pubs = n.find(AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3);
      ASSERT_EQ(pubs.size(), 1u);
      ASSERT_EQ(pubs[0]->src[2].type, AGX_INDEX_UNIFORM);
      EXPECT_FALSE(agx3_cleanup_single_use_texture_publications(n.b->shader));
      EXPECT_EQ(n.find(AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3).size(), 1u);
      agx_dce(n.b->shader, true);
      EXPECT_FALSE(n.pack().empty()) << agx3_last_pack_refusal();
   }

   /* 6. Negative: aliasing coord == level_word stays published to preserve the
    * split-coord non-aliasing invariant. */
   {
      native n(MESA_SHADER_FRAGMENT);
      agx_index x = agx_preload(n.b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(n.b, agx_register(2, AGX_SIZE_32));
      n.sample(x, y, x, true, AGX_LOD_MODE_LOD_MIN, AGX_DIM_2D);
      n.finish();

      ASSERT_TRUE(agx3_lower_scalar_texture_publications(n.b->shader));
      ASSERT_EQ(n.find(AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3).size(), 1u);
      EXPECT_FALSE(agx3_cleanup_single_use_texture_publications(n.b->shader));
      EXPECT_EQ(n.find(AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3).size(), 1u);
      EXPECT_FALSE(n.pack().empty()) << agx3_last_pack_refusal();
   }
}
