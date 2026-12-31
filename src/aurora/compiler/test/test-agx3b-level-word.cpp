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

   native(mesa_shader_stage stage = MESA_SHADER_FRAGMENT,
          enum agx_isa_encoding enc = AGX_ISA_ENCODING_AGX3B,
          enum agx_chip chip = AGX_CHIP_G17P, bool emit_agx3d = false)
   {
      key.dev.encoding = enc;
      key.dev.chip = chip;
      key.dev.emit_agx3d = emit_agx3d;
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

   std::vector<uint8_t> pack(bool reg_cache = false)
   {
      agx_validate(b->shader, "level word");
      agx_ra(b->shader);
      if (b->shader->ra_failed)
         return {};
      agx_lower_pseudo(b->shader);
      if (reg_cache)
         agx_opt_register_cache(b->shader);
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

   /* 5. Single-use shadow publication with direct uniform ref is cleaned up
    * now that non-published split shadow samples directly stage uniform and
    * immediate comparators. */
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
      EXPECT_TRUE(agx3_cleanup_single_use_texture_publications(n.b->shader));
      EXPECT_EQ(n.find(AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3).size(), 0u);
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

/* Under 128 halves of low-bank SMP destinations (15 live vec4 texture loads +
 * the final sample's own vec4 result), AGX3B COPY-staged texture coordinates
 * and level words are forced into halves >= 128 without spilling or refusing,
 * while every SMP destination remains below half 128. */
TEST_F(AGX3BLevelWord, WideStagingHighBankAllocatesWithoutSpill)
{
   native n(MESA_SHADER_COMPUTE);
   const agx_index base = agx_uniform(0, AGX_SIZE_64);
   agx_index x = agx_temp(n.b->shader, AGX_SIZE_32);
   agx_index y = agx_temp(n.b->shader, AGX_SIZE_32);
   agx_index word = agx_temp(n.b->shader, AGX_SIZE_32);
   agx_device_load_to(n.b, x, base, agx_immediate(64), AGX_FORMAT_I32, 0x1, 0,
                      false);
   agx_device_load_to(n.b, y, base, agx_immediate(65), AGX_FORMAT_I32, 0x1, 0,
                      false);
   agx_device_load_to(n.b, word, base, agx_immediate(66), AGX_FORMAT_I32, 0x1,
                      0, false);

   agx_index fetch_coord = agx_vec_temp(n.b->shader, AGX_SIZE_32, 2);
   agx_instr *fc = agx_collect_to(n.b, fetch_coord, 2);
   fc->src[0] = x;
   fc->src[1] = y;
   std::vector<agx_index> live;
   for (unsigned i = 0; i < 15; ++i) {
      agx_index v = agx_vec_temp(n.b->shader, AGX_SIZE_32, 4);
      agx_texture_load_to(n.b, v, fetch_coord, agx_immediate(0),
                          agx_immediate(0), agx_immediate(i), agx_immediate(0),
                          agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf,
                          false, false);
      live.push_back(v);
   }

   n.sample(x, y, word, true, AGX_LOD_MODE_LOD_MIN, AGX_DIM_2D);

   for (unsigned i = 0; i < live.size(); ++i) {
      agx_device_store(n.b, live[i], base, agx_immediate(128 + i * 4),
                       AGX_FORMAT_I32, 0xf, 0, false);
   }
   agx_device_store(n.b, x, base, agx_immediate(200), AGX_FORMAT_I32, 0x1, 0,
                    false);
   agx_device_store(n.b, y, base, agx_immediate(201), AGX_FORMAT_I32, 0x1, 0,
                    false);
   agx_device_store(n.b, word, base, agx_immediate(202), AGX_FORMAT_I32, 0x1, 0,
                    false);
   n.finish();

   const std::vector<uint8_t> code = n.pack();
   ASSERT_FALSE(code.empty()) << agx3_last_pack_refusal();
   EXPECT_GE(n.b->shader->max_reg, 128u);
   EXPECT_TRUE(n.find(AGX_OPCODE_STACK_STORE).empty());
   EXPECT_TRUE(n.find(AGX_OPCODE_STACK_LOAD).empty());

   unsigned high_stage_copies = 0, smp_count = 0;
   for (size_t at = 0; at < code.size();) {
      const signed len =
         agx3b_instr_length(code.data() + at, code.size() - at, NULL);
      ASSERT_GT(len, 0);
      uint64_t fields[AGX3_MAX_FIELDS] = {0};
      const int32_t form =
         agx3_decode(&agx3b_table, code.data() + at, len, AGX3_MN_NONE, fields);
      ASSERT_GE(form, 0);
      const enum agx3_mnemonic mn =
         static_cast<enum agx3_mnemonic>(agx3b_table.forms[form].mnemonic);
      if (mn == AGX3_MN_copy && fields[9] == 5 && fields[23] == 2 &&
          fields[16] >= 128)
         ++high_stage_copies;
      if (mn == AGX3_MN_smp) {
         ++smp_count;
         EXPECT_LT(fields[2], 128u);
      }
      at += len;
   }
   EXPECT_EQ(smp_count, 16u);
   EXPECT_GE(high_stage_copies, 1u);
}

/* Under 128 halves of low-bank SMP destinations, AGX3B PACK_SMPIR operands
 * (array layer + float16 register LOD) are forced into halves 128..191 via
 * log2_gpr without spilling or refusing. */
TEST_F(AGX3BLevelWord, WideStagingPackSmpirMidHighBankAllocatesWithoutSpill)
{
   native n(MESA_SHADER_COMPUTE);
   const agx_index base = agx_uniform(0, AGX_SIZE_64);
   agx_index x = agx_temp(n.b->shader, AGX_SIZE_32);
   agx_index y = agx_temp(n.b->shader, AGX_SIZE_32);
   agx_index layer = agx_temp(n.b->shader, AGX_SIZE_32);
   agx_index lod = agx_temp(n.b->shader, AGX_SIZE_16);
   agx_device_load_to(n.b, x, base, agx_immediate(64), AGX_FORMAT_I32, 0x1, 0,
                      false);
   agx_device_load_to(n.b, y, base, agx_immediate(65), AGX_FORMAT_I32, 0x1, 0,
                      false);
   agx_device_load_to(n.b, layer, base, agx_immediate(66), AGX_FORMAT_I32, 0x1,
                      0, false);
   agx_device_load_to(n.b, lod, base, agx_immediate(67), AGX_FORMAT_I16, 0x1, 0,
                      false);

   agx_index fetch_coord = agx_vec_temp(n.b->shader, AGX_SIZE_32, 2);
   agx_instr *fc = agx_collect_to(n.b, fetch_coord, 2);
   fc->src[0] = x;
   fc->src[1] = y;
   std::vector<agx_index> live;
   for (unsigned i = 0; i < 15; ++i) {
      agx_index v = agx_vec_temp(n.b->shader, AGX_SIZE_32, 4);
      agx_texture_load_to(n.b, v, fetch_coord, agx_immediate(0),
                          agx_immediate(0), agx_immediate(i), agx_immediate(0),
                          agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf,
                          false, false);
      live.push_back(v);
   }

   agx_index coord = agx_vec_temp(n.b->shader, AGX_SIZE_32, 3);
   agx_instr *collect = agx_collect_to(n.b, coord, 3);
   collect->src[0] = x;
   collect->src[1] = y;
   collect->src[2] = layer;
   agx_index color = agx_vec_temp(n.b->shader, AGX_SIZE_32, 4);
   agx_texture_sample_to(n.b, color, coord, lod, agx_zero(), agx_immediate(0),
                         agx_immediate(0), agx_null(), AGX_DIM_2D_ARRAY,
                         AGX_LOD_MODE_LOD_MIN, 0xf, false, false, false,
                         AGX_GATHER_NONE, false);
   n.colors.push_back(color);

   for (unsigned i = 0; i < live.size(); ++i) {
      agx_device_store(n.b, live[i], base, agx_immediate(128 + i * 4),
                       AGX_FORMAT_I32, 0xf, 0, false);
   }
   agx_device_store(n.b, x, base, agx_immediate(200), AGX_FORMAT_I32, 0x1, 0,
                    false);
   agx_device_store(n.b, y, base, agx_immediate(201), AGX_FORMAT_I32, 0x1, 0,
                    false);
   agx_device_store(n.b, layer, base, agx_immediate(202), AGX_FORMAT_I32, 0x1,
                    0, false);
   agx_device_store(n.b, lod, base, agx_immediate(203), AGX_FORMAT_I16, 0x1, 0,
                    false);
   n.finish();

   const std::vector<uint8_t> code = n.pack();
   ASSERT_FALSE(code.empty()) << agx3_last_pack_refusal();
   EXPECT_GE(n.b->shader->max_reg, 128u);
   EXPECT_TRUE(n.find(AGX_OPCODE_STACK_STORE).empty());
   EXPECT_TRUE(n.find(AGX_OPCODE_STACK_LOAD).empty());

   unsigned high_pack_smpir = 0, smp_count = 0;
   for (size_t at = 0; at < code.size();) {
      const signed len =
         agx3b_instr_length(code.data() + at, code.size() - at, NULL);
      ASSERT_GT(len, 0);
      uint64_t fields[AGX3_MAX_FIELDS] = {0};
      const int32_t form =
         agx3_decode(&agx3b_table, code.data() + at, len, AGX3_MN_NONE, fields);
      ASSERT_GE(form, 0);
      const enum agx3_mnemonic mn =
         static_cast<enum agx3_mnemonic>(agx3b_table.forms[form].mnemonic);
      if (mn == AGX3_MN_pack_smpir &&
          (fields[16] >= 128 || fields[30] >= 128)) {
         EXPECT_LT(fields[16], 192u);
         EXPECT_LT(fields[30], 192u);
         ++high_pack_smpir;
      }
      if (mn == AGX3_MN_smp) {
         ++smp_count;
         EXPECT_LT(fields[2], 128u);
      }
      at += len;
   }
   EXPECT_EQ(smp_count, 16u);
   EXPECT_GE(high_pack_smpir, 1u);
}

TEST_F(AGX3BLevelWord, WideStagingPreservesStageCacheReuse)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;

   /* Two back-to-back split 2D_ARRAY samples sharing high-bank x/y (COPY
    * 128..254), mid-high layer (PACK_SMPIR 128..190), and mid-high 16-bit
    * LOD (PACK_SMPIR 128..191) must reuse the staged bank on AGX3B while
    * AGX3C keeps its 7-bit <128 bound. */
   auto make_arr_sample = [&](unsigned dest_reg) {
      agx_index dst = agx_register(dest_reg, AGX_SIZE_32);
      dst.channels_m1 = 3;
      agx_instr *I = agx_alloc_instr(b, AGX_OPCODE_TEXTURE_SAMPLE, 1, 8);
      I->dest[0] = dst;
      I->src[0] = agx_register(200, AGX_SIZE_32);
      I->src[1] = agx_register(157, AGX_SIZE_16);
      I->src[2] = agx_immediate(0);
      I->src[3] = agx_uniform(0, AGX_SIZE_64);
      I->src[4] = agx_uniform(4, AGX_SIZE_64);
      I->src[5] = agx_null();
      I->src[6] = agx_register(202, AGX_SIZE_32);
      I->src[7] = agx_register(154, AGX_SIZE_32);
      I->dim = AGX_DIM_2D_ARRAY;
      I->lod_mode = AGX_LOD_MODE_LOD_MIN;
      I->mask = 15;
      I->agx3_split_coords = true;
      agx_builder_insert(&b->cursor, I);
      return I;
   };
   agx_instr *s0 = make_arr_sample(0);
   agx_instr *s1 = make_arr_sample(8);
   agx_stop(b);

   agx_block *block = agx_start_block(b->shader);
   EXPECT_EQ(agx3_m5_next_array_sample(AGX_ISA_ENCODING_AGX3B, block, s0, true,
                                       false, false),
             s1);
   EXPECT_EQ(agx3_m5_next_array_sample(AGX_ISA_ENCODING_AGX3C, block, s0, true,
                                       false, false),
             nullptr);

   util_dynarray bin;
   util_dynarray_init(&bin, mem);
   ASSERT_TRUE(agx3_pack_binary(b->shader, &bin)) << agx3_last_pack_refusal();
   /* Second sample reuses the first sample's staged coords + layer/lod: only
    * two COPYs and one PACK_SMPIR total across both SMPs. */
   unsigned copies = 0, pack_smpir = 0, smps = 0;
   const uint8_t *code = static_cast<const uint8_t *>(bin.data);
   for (size_t at = 0; at < bin.size;) {
      const signed len = agx3b_instr_length(code + at, bin.size - at, NULL);
      ASSERT_GT(len, 0);
      uint64_t fields[AGX3_MAX_FIELDS] = {0};
      const int32_t form =
         agx3_decode(&agx3b_table, code + at, len, AGX3_MN_NONE, fields);
      ASSERT_GE(form, 0);
      const enum agx3_mnemonic mn =
         static_cast<enum agx3_mnemonic>(agx3b_table.forms[form].mnemonic);
      if (mn == AGX3_MN_copy)
         ++copies;
      else if (mn == AGX3_MN_pack_smpir)
         ++pack_smpir;
      else if (mn == AGX3_MN_smp)
         ++smps;
      at += len;
   }
   EXPECT_EQ(smps, 2u);
   EXPECT_EQ(copies, 2u);
   EXPECT_EQ(pack_smpir, 1u);
   util_dynarray_fini(&bin);
   ralloc_free(mem);
}

/* On non-G18G AGX3C, def_size_agx3() reserves an aligned 2-half slot [h, h+1]
 * for scalar 16-bit preamble exports without widening them. Verify that
 * agx_nir_pack_uniform_levels_ex(..., true) packs aligned even-base 16-bit
 * stores across 2D, layer-0 2D_ARRAY, shadow, and 3D samples while still
 * refusing odd bases and any conflict on the upper half h+1. */
TEST_F(AGX3BLevelWord, AGX3CHalfStoreUniformLevels)
{
   struct {
      mesa_shader_stage stage;
      nir_texop op;
      glsl_sampler_dim dim;
      bool array;
      bool shadow;
      float level;
      uint32_t word;
   } cases[] = {
      {MESA_SHADER_FRAGMENT, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false, false,
       2.5f, 160u << 16},
      {MESA_SHADER_FRAGMENT, nir_texop_txb, GLSL_SAMPLER_DIM_2D, false, false,
       -1.0f, (uint32_t)(-64 & 0xfff) << 16},
      {MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false, false,
       1.5f, 96u << 16},
      {MESA_SHADER_FRAGMENT, nir_texop_txl, GLSL_SAMPLER_DIM_2D, true, false,
       2.0f, 128u << 16},
      {MESA_SHADER_FRAGMENT, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false, true,
       1.0f, 64u << 16},
      {MESA_SHADER_FRAGMENT, nir_texop_txl, GLSL_SAMPLER_DIM_2D, true, true,
       1.0f, 64u << 16},
      {MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_3D, false, false,
       3.0f, 192u << 16},
      {MESA_SHADER_FRAGMENT, nir_texop_txb, GLSL_SAMPLER_DIM_3D, false, false,
       0.5f, 32u << 16},
   };

   for (const auto &c : cases) {
      program p = begin(c.stage);
      sample s;
      s.op = c.op;
      s.dim = c.dim;
      s.array = c.array;
      s.shadow = c.shadow;
      add_sample(p, s);
      nir_builder *pb = &p.preamble;
      nir_store_preamble(pb, nir_imm_floatN_t(pb, c.level, 16),
                         .base = LEVEL_BASE);

      /* Default (allow_half_stores = false) stays fail-closed. */
      EXPECT_FALSE(agx_nir_pack_uniform_levels(p.nir));

      ASSERT_TRUE(agx_nir_pack_uniform_levels_ex(p.nir, true));
      nir_validate_shader(p.nir, "agx3c half store level word");
      EXPECT_EQ(stored_word(p.nir), c.word);
      EXPECT_TRUE(p.tex[0]->backend_flags & AGX_TEXTURE_FLAG_LEVEL_WORD);
      EXPECT_EQ(level_of(p.tex[0])->bit_size, 32u);
      /* Idempotent: already-widened word is not repacked. */
      EXPECT_FALSE(agx_nir_pack_uniform_levels_ex(p.nir, true));
      ralloc_free(p.nir);
   }

   /* Negative boundaries for allow_half_stores = true. */
   auto refuses_half = [](const char *what,
                          const std::function<void(program &)> &fill) {
      program p = begin(MESA_SHADER_FRAGMENT);
      fill(p);
      EXPECT_FALSE(agx_nir_pack_uniform_levels_ex(p.nir, true)) << what;
      nir_validate_shader(p.nir, what);
      for (nir_tex_instr *tex : p.tex) {
         EXPECT_FALSE(tex->backend_flags & AGX_TEXTURE_FLAG_LEVEL_WORD) << what;
         EXPECT_EQ(level_of(tex)->bit_size, 16u) << what;
      }
      ralloc_free(p.nir);
   };

   refuses_half("odd half base", [](program &p) {
      sample s;
      s.base = LEVEL_BASE + 1;
      add_sample(p, s);
      nir_store_preamble(&p.preamble, nir_imm_floatN_t(&p.preamble, 2.0f, 16),
                         .base = LEVEL_BASE + 1);
   });
   refuses_half("upper half read", [](program &p) {
      add_sample(p, {});
      nir_def *other =
         nir_load_preamble(&p.main, 1, 16, .base = LEVEL_BASE + 1);
      nir_fadd_imm(&p.main, other, 1.0);
      nir_store_preamble(&p.preamble, nir_imm_floatN_t(&p.preamble, 2.0f, 16),
                         .base = LEVEL_BASE);
   });
   refuses_half("upper half written", [](program &p) {
      add_sample(p, {});
      nir_store_preamble(&p.preamble, nir_imm_floatN_t(&p.preamble, 2.0f, 16),
                         .base = LEVEL_BASE);
      nir_store_preamble(&p.preamble, nir_imm_floatN_t(&p.preamble, 1.0f, 16),
                         .base = LEVEL_BASE + 1);
   });
   refuses_half("conflicting wide store", [](program &p) {
      add_sample(p, {});
      nir_store_preamble(&p.preamble, nir_imm_floatN_t(&p.preamble, 2.0f, 16),
                         .base = LEVEL_BASE);
      nir_store_preamble(&p.preamble, nir_imm_int64(&p.preamble, 0),
                         .base = LEVEL_BASE);
   });
}

/* Non-G18G AGX3C supports packed level-word publications (2D/2D_ARRAY), direct
 * split-coord bank+6 staging via copy_uniform/clr/ldimm/copy_hints (including
 * shadow and 3D without colliding with 3D Z), single-use publication cleanup,
 * and keeps G18G (emit_agx3d) fail-closed. */
TEST_F(AGX3BLevelWord, AGX3CPublicationsDirectStagingAndG18GFailClosed)
{
   auto decode_agx3c_smp_fields = [](const std::vector<uint8_t> &code,
                                     uint64_t out[AGX3_MAX_FIELDS],
                                     unsigned *pack_smpirs) -> unsigned {
      unsigned smps = 0;
      *pack_smpirs = 0;
      for (size_t at = 0; at < code.size();) {
         const signed len =
            agx3c_instr_length(code.data() + at, code.size() - at, NULL);
         EXPECT_GT(len, 0);
         if (len <= 0)
            return 0;
         uint64_t f[AGX3_MAX_FIELDS] = {0};
         const int32_t form = agx3_decode(&agx3c_table, code.data() + at, len,
                                          AGX3_MN_NONE, f);
         if (form >= 0) {
            if (agx3c_table.forms[form].mnemonic == AGX3_MN_smp) {
               memcpy(out, f, sizeof(f));
               smps++;
            } else if (agx3c_table.forms[form].mnemonic ==
                       AGX3_MN_pack_smpir) {
               (*pack_smpirs)++;
            }
         }
         at += len;
      }
      return smps;
   };

   /* 1. Shared publications on AGX3C stage the level word at half 6 via
    * copy_uniform and match a register-level reference SMP encoding. */
   for (const shape &c : shapes) {
      native n(c.stage, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S);
      agx_index x = agx_preload(n.b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(n.b, agx_register(2, AGX_SIZE_32));
      n.sample(x, y, agx_uniform(40, AGX_SIZE_32), true, c.mode, c.dim);
      n.sample(x, y, agx_uniform(40, AGX_SIZE_32), true, c.mode, c.dim);
      n.finish();

      ASSERT_TRUE(agx3_lower_scalar_texture_publications(n.b->shader));
      EXPECT_EQ(n.find(AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3).size(), 1u);
      agx_dce(n.b->shader, true);
      const std::vector<uint8_t> code = n.pack();
      ASSERT_FALSE(code.empty()) << agx3_last_pack_refusal();

      unsigned copies = 0, clears = 0;
      for (unsigned slot = 1; slot <= 8; ++slot) {
         uint8_t bytes[AGX3_TEX_MAX_LENGTH], len;
         if (agx3_stage_copy_uniform(AGX_ISA_ENCODING_AGX3C, 6, 40, slot, 0,
                                     bytes, &len))
            copies += count_bytes(code, bytes, len);
         if (agx3_stage_clr(AGX_ISA_ENCODING_AGX3C, 6, false, slot, 0, bytes,
                            &len))
            clears += count_bytes(code, bytes, len);
      }
      EXPECT_EQ(copies, 1u);
      EXPECT_EQ(clears, 0u);
      EXPECT_EQ(n.b->shader->agx3_staging_halfs, 8u);

      uint64_t f_word[AGX3_MAX_FIELDS] = {0}, f_ref[AGX3_MAX_FIELDS] = {0};
      unsigned word_packs = 0, ref_packs = 0;
      EXPECT_EQ(decode_agx3c_smp_fields(code, f_word, &word_packs), 2u);
      EXPECT_EQ(word_packs, 0u);

      native half(c.stage, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S);
      x = agx_preload(half.b, agx_register(0, AGX_SIZE_32));
      y = agx_preload(half.b, agx_register(2, AGX_SIZE_32));
      half.sample(x, y, agx_mov(half.b, agx_uniform(40, AGX_SIZE_16)), false,
                  c.mode, c.dim);
      half.finish();
      const std::vector<uint8_t> ref_code = half.pack(true);
      ASSERT_FALSE(ref_code.empty()) << agx3_last_pack_refusal();
      EXPECT_EQ(decode_agx3c_smp_fields(ref_code, f_ref, &ref_packs), 1u);
      EXPECT_EQ(f_word[139], f_ref[139]);
      EXPECT_EQ(f_word[77], f_ref[77]);
      EXPECT_EQ(f_word[143], f_ref[143]);
   }

   /* 2. Unpublished split-coord AGX3C samples (2D, 2D_ARRAY, 2D shadow,
    * 2D_ARRAY shadow, and 3D) stage uniform level words directly at bank + 6
    * via copy_uniform with zero pack_smpir; 3D level-word samples stay out of
    * 3-src publications so Z and level_word never collide. */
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
      native n(c.stage, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S);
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
      if (c.dim == AGX_DIM_3D) {
         EXPECT_FALSE(agx3_lower_scalar_texture_publications(n.b->shader));
      }
      agx3_split_texture_coordinates(n.b->shader);
      agx_dce(n.b->shader, true);

      auto samples = n.find(AGX_OPCODE_TEXTURE_SAMPLE);
      ASSERT_EQ(samples.size(), 1u);
      EXPECT_EQ(samples[0]->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(samples[0]->src[1].value, 40u);

      const std::vector<uint8_t> code = n.pack();
      ASSERT_FALSE(code.empty()) << agx3_last_pack_refusal();

      unsigned copies = 0;
      for (unsigned slot = 1; slot <= 8; ++slot) {
         uint8_t bytes[AGX3_TEX_MAX_LENGTH], len;
         if (agx3_stage_copy_uniform(AGX_ISA_ENCODING_AGX3C, 6, 40, slot, 0,
                                     bytes, &len))
            copies += count_bytes(code, bytes, len);
      }
      uint64_t f_word[AGX3_MAX_FIELDS] = {0};
      unsigned pack_smpirs = 0;
      EXPECT_EQ(decode_agx3c_smp_fields(code, f_word, &pack_smpirs), 1u);
      EXPECT_EQ(copies, 1u);
      EXPECT_EQ(pack_smpirs, 0u);
      EXPECT_EQ(n.b->shader->agx3_staging_halfs, 8u);
   }

   /* 3. Unpublished GPR level_word on AGX3C stages via copy_hints with AGX3C's
    * cache = !discard lifetime invariant on both 2D and layer-0 2D_ARRAY. */
   for (enum agx_dim dim : {AGX_DIM_2D, AGX_DIM_2D_ARRAY}) {
      native n(MESA_SHADER_COMPUTE, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S);
      agx_index x = agx_preload(n.b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(n.b, agx_register(2, AGX_SIZE_32));
      agx_index word = agx_preload(n.b, agx_register(4, AGX_SIZE_32));
      n.sample(x, y, word, true, AGX_LOD_MODE_LOD_MIN, dim);
      n.finish();
      if (dim == AGX_DIM_2D_ARRAY) {
         ASSERT_TRUE(agx3_fold_m5_zero_layers(n.b->shader));
      }
      const std::vector<uint8_t> code = n.pack();
      ASSERT_FALSE(code.empty()) << agx3_last_pack_refusal();
      unsigned pack_smpirs = 0;
      for (size_t off = 0; off < code.size();) {
         const signed len =
            agx3c_instr_length(code.data() + off, code.size() - off, NULL);
         ASSERT_GT(len, 0);
         uint64_t f[AGX3_MAX_FIELDS] = {0};
         const int32_t form = agx3_decode(&agx3c_table, code.data() + off, len,
                                          AGX3_MN_NONE, f);
         if (form >= 0 && agx3c_table.forms[form].mnemonic == AGX3_MN_pack_smpir)
            pack_smpirs++;
         off += len;
      }
      EXPECT_EQ(pack_smpirs, 0u);
   }

   /* 4. Single-use AGX3C publication cleanup reverts direct uniform/level_word
    * publications back to split-coord samples and packs cleanly. */
   {
      native n(MESA_SHADER_FRAGMENT, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S);
      agx_index x = agx_preload(n.b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(n.b, agx_register(2, AGX_SIZE_32));
      agx_index ux = agx_mov(n.b, agx_uniform(20, AGX_SIZE_32));
      agx_index uy = agx_mov(n.b, agx_uniform(22, AGX_SIZE_32));
      n.sample(x, y, agx_uniform(40, AGX_SIZE_32), true, AGX_LOD_MODE_LOD_MIN,
               AGX_DIM_2D);
      n.sample(ux, uy, agx_uniform(42, AGX_SIZE_32), true,
               AGX_LOD_MODE_AUTO_LOD_BIAS, AGX_DIM_2D_ARRAY);
      n.finish();

      ASSERT_TRUE(agx3_lower_scalar_texture_publications(n.b->shader));
      ASSERT_EQ(n.find(AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3).size(), 2u);
      ASSERT_TRUE(agx3_cleanup_single_use_texture_publications(n.b->shader));
      EXPECT_EQ(n.find(AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3).size(), 0u);
      auto samples = n.find(AGX_OPCODE_TEXTURE_SAMPLE);
      ASSERT_EQ(samples.size(), 2u);
      EXPECT_TRUE(samples[0]->agx3_split_coords);
      EXPECT_EQ(samples[0]->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_TRUE(samples[1]->agx3_split_coords);
      EXPECT_EQ(samples[1]->src[0].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(samples[1]->src[6].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(samples[1]->src[1].type, AGX_INDEX_UNIFORM);

      agx_dce(n.b->shader, true);
      EXPECT_FALSE(n.pack().empty()) << agx3_last_pack_refusal();
   }

   /* 5. Fail-closed G18G (AGX3C + emit_agx3d): no level-word support and no
    * standalone single-use publication cleanup. */
   {
      agx_device_key g18g = {};
      g18g.encoding = AGX_ISA_ENCODING_AGX3C;
      g18g.chip = AGX_CHIP_G18G;
      g18g.emit_agx3d = true;
      EXPECT_FALSE(agx3_supports_level_word(&g18g));

      native n(MESA_SHADER_FRAGMENT, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G,
               true);
      agx_index x = agx_preload(n.b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(n.b, agx_register(2, AGX_SIZE_32));
      n.sample(x, y, agx_uniform(40, AGX_SIZE_32), true, AGX_LOD_MODE_LOD_MIN,
               AGX_DIM_2D);
      n.finish();
      EXPECT_FALSE(agx3_lower_scalar_texture_publications(n.b->shader));
      EXPECT_FALSE(agx3_cleanup_single_use_texture_publications(n.b->shader));
   }
}

/* End-to-end AGX3C compute compilation with a uniform 16-bit buffer-loaded LOD
 * hoisted into @preamble: verifies the CProg packs the finished level word via
 * pack_g17p_lod_field() and main stages it directly from the uniform file with
 * zero PACK_SMPIR instructions, while G18G keeps its existing path cleanly. */
TEST_F(AGX3BLevelWord, AGX3CEndToEndCompileWithPreambleLevelWord)
{
   for (bool g18g : {false, true}) {
      SCOPED_TRACE(g18g ? "G18G" : "G17S");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3c e2e uniform lod");
      b.shader->info.io_lowered = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lod = nir_load_global_constant(&b, 1, 16, buf, .align_mul = 2);
      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *u = nir_fmul_imm(&b, nir_u2f32(&b, tid), 0.03125f);
      nir_def *v = nir_imm_float(&b, 0.5f);
      nir_def *coord = nir_vec2(&b, u, v);

      nir_def *sum = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
      for (unsigned i = 0; i < 2; ++i) {
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
         tex->op = nir_texop_txl;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->coord_components = 2;
         tex->dest_type = nir_type_float32;
         tex->texture_index = i;
         tex->sampler_index = 0;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         sum = nir_fadd(&b, sum, &tex->def);
      }

      nir_def *out_addr =
         nir_iadd(&b, nir_iadd_imm(&b, buf, 16),
                  nir_u2u64(&b, nir_ishl_imm(&b, tid, 4)));
      nir_store_global(&b, sum, out_addr, .align_mul = 16);

      agx_nir_lower_texture_early(b.shader, false);
      agx_nir_lower_texture_for_generation(
         b.shader, 10u | (g18g ? AGX_NIR_TEXTURE_GENERATION_G18G : 0u));
      if (g18g)
         agx_preprocess_nir_g18g(b.shader);
      else
         agx_preprocess_nir_native(b.shader, AGX_CHIP_G17S);

      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev,
                                g18g ? AGX_CHIP_G18G : AGX_CHIP_G17S);
      key.agx3_native_cprog = true;
      key.g17p_native_uniforms = true;
      key.reserved_preamble = 16;

      agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << agx3_last_pack_refusal();
      ASSERT_TRUE(part.info.has_preamble);
      EXPECT_GT(part.info.preamble_size, 0u);
      EXPECT_GT(part.info.main_size, 0u);

      if (!g18g) {
         const uint8_t *main =
            (const uint8_t *)part.binary + part.info.main_offset;
         unsigned smps = 0, pack_smpirs = 0, uniform_stage_copies = 0;
         for (size_t off = 0; off < part.info.main_size;) {
            const signed len =
               agx3c_instr_length(main + off, part.info.main_size - off, NULL);
            ASSERT_GT(len, 0);
            uint64_t f[AGX3_MAX_FIELDS] = {0};
            const int32_t form = agx3_decode(&agx3c_table, main + off, len,
                                             AGX3_MN_NONE, f);
            if (form >= 0) {
               const uint16_t mn = agx3c_table.forms[form].mnemonic;
               if (mn == AGX3_MN_smp)
                  smps++;
               else if (mn == AGX3_MN_pack_smpir)
                  pack_smpirs++;
               else if (mn == AGX3_MN_copy && f[9] == 5 && f[23] == 3 &&
                        (f[5] & 7u) == 6u)
                  uniform_stage_copies++;
            }
            off += len;
         }
         EXPECT_EQ(smps, 2u);
         EXPECT_EQ(pack_smpirs, 0u);
         EXPECT_EQ(uniform_stage_copies, 1u);
      }

      free(part.binary);
      ralloc_free(b.shader);
   }
}
