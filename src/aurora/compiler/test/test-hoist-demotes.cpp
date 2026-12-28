/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <vector>
#include <gtest/gtest.h>

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"
#include "agx_compile.h"
extern "C" {
#include "agx_nir.h"
}

namespace {

constexpr unsigned LANES = 4;
using Lanes = std::array<uint64_t, LANES>;

uint32_t
mix(uint32_t a, uint32_t b)
{
   uint32_t h = (a ^ (b + 0x9e3779b9u + (a << 6))) * 0x85ebca6bu;
   return h ^ (h >> 13);
}

/* Runs a shader for one quad. A demoted lane runs on as a helper. Buffers and
 * textures return a hash of what they are read with, which for a sample with
 * implicit derivatives includes the coordinates of the whole quad. */
struct Quad {
   uint32_t demoted = 0;
   std::map<unsigned, Lanes> outputs;
   std::set<std::pair<unsigned, uint64_t>> loads;
   unsigned textures_before_demote = 0;

   Quad(nir_shader *shader, unsigned seed): seed(seed)
   {
      run(&nir_shader_get_entrypoint(shader)->body, BITFIELD_MASK(LANES));
   }

   /* The other shader does the same, and samples and loads nothing more. */
   void expect_same(const Quad &o) const
   {
      EXPECT_EQ(demoted, o.demoted);
      ASSERT_EQ(outputs.size(), o.outputs.size());
      for (auto &[slot, value] : outputs) {
         for (unsigned l = 0; l < LANES; ++l) {
            if (!(demoted & BITFIELD_BIT(l))) {
               EXPECT_EQ(value[l], o.outputs.at(slot)[l]) << slot << " " << l;
            }
         }
      }
      EXPECT_TRUE(std::includes(loads.begin(), loads.end(), o.loads.begin(),
                                o.loads.end()));
      EXPECT_LE(o.textures, textures);
   }

 private:
   unsigned seed, textures = 0;
   std::map<const nir_def *, std::vector<Lanes>> values;
   std::array<const nir_block *, LANES> prev = {};
   uint32_t broken = 0;

   const Lanes &comp(const nir_src &src, unsigned c = 0)
   {
      return values.at(src.ssa)[c];
   }

   void run_alu(nir_alu_instr *alu, uint32_t mask)
   {
      const nir_op_info &info = nir_op_infos[alu->op];
      unsigned bits =
         nir_alu_type_get_type_size(info.output_type) ? 0 : alu->def.bit_size;
      for (unsigned i = 0; i < info.num_inputs; ++i) {
         if (!bits && !nir_alu_type_get_type_size(info.input_types[i]))
            bits = nir_src_bit_size(alu->src[i].src);
      }

      u_foreach_bit(lane, mask) {
         nir_const_value src[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS];
         nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
         nir_const_value dest[NIR_MAX_VEC_COMPONENTS] = {};
         for (unsigned i = 0; i < info.num_inputs; ++i) {
            for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(alu, i);
                 ++c)
               src[i][c] = nir_const_value_for_raw_uint(
                  comp(alu->src[i].src, alu->src[i].swizzle[c])[lane],
                  nir_src_bit_size(alu->src[i].src));
            srcs[i] = src[i];
         }

         nir_eval_const_opcode(alu->op, dest, NULL, alu->def.num_components,
                               bits ? bits : 32, srcs, 0);
         for (unsigned c = 0; c < alu->def.num_components; ++c)
            values[&alu->def][c][lane] =
               nir_const_value_as_uint(dest[c], alu->def.bit_size);
      }
   }

   void run_intrinsic(nir_intrinsic_instr *intr, uint32_t mask)
   {
      u_foreach_bit(lane, mask) {
         for (unsigned c = 0; c < MAX2(intr->def.num_components, 1); ++c) {
            uint64_t *def =
               intr->def.num_components ? &values[&intr->def][c][lane] : NULL;

            switch (intr->intrinsic) {
            case nir_intrinsic_load_input: {
               unsigned input = nir_intrinsic_base(intr) * 4 + c;
               *def = fui((mix(mix(seed, input), lane) % 64) * 0.25f - 6.0f);
               break;
            }
            case nir_intrinsic_load_global_constant:
            case nir_intrinsic_load_global:
               loads.insert({lane, comp(intr->src[0])[lane]});
               *def = mix(seed + c, comp(intr->src[0])[lane]) % 8;
               break;
            case nir_intrinsic_ddx: {
               const Lanes &v = comp(intr->src[0], c);
               *def = fui(uif(v[lane | 1]) - uif(v[lane & ~1]));
               break;
            }
            case nir_intrinsic_demote_samples:
               if (comp(intr->src[0])[lane])
                  demoted |= BITFIELD_BIT(lane);
               textures_before_demote = textures;
               break;
            case nir_intrinsic_store_output:
               outputs[nir_intrinsic_base(intr)][lane] =
                  comp(intr->src[0])[lane];
               break;
            default:
               UNREACHABLE("not in these tests");
            }
         }
      }
   }

   void run_tex(nir_tex_instr *tex, uint32_t mask)
   {
      ++textures;
      const nir_src &coord =
         tex->src[nir_tex_instr_src_index(tex, nir_tex_src_coord)].src;
      u_foreach_bit(lane, mask) {
         uint32_t h = mix(tex->texture_index, comp(coord)[lane]);
         if (nir_tex_instr_has_implicit_derivative(tex)) {
            for (unsigned l = 0; l < LANES; ++l)
               h = mix(h, (mask & BITFIELD_BIT(l)) ? comp(coord)[l] : ~0u);
         }
         for (unsigned c = 0; c < tex->def.num_components; ++c)
            values[&tex->def][c][lane] = fui((mix(h, c) % 256) / 32.0f - 4.0f);
      }
   }

   uint32_t run_block(nir_block *block, uint32_t mask)
   {
      /* An undef, or a value of the path not taken, reads as zero. */
      std::map<nir_phi_instr *, std::vector<Lanes>> phis;
      nir_foreach_phi(phi, block) {
         phis[phi].resize(phi->def.num_components);
         nir_foreach_phi_src(src, phi) {
            if (!values.count(src->src.ssa))
               continue;

            u_foreach_bit(lane, mask) {
               for (unsigned c = 0; c < phi->def.num_components; ++c) {
                  if (src->pred == prev[lane])
                     phis[phi][c][lane] = comp(src->src, c)[lane];
               }
            }
         }
      }
      for (auto &[phi, v] : phis)
         values[&phi->def] = v;

      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (def && instr->type != nir_instr_type_phi)
            values[def].resize(def->num_components);

         switch (instr->type) {
         case nir_instr_type_load_const:
            for (unsigned c = 0; c < def->num_components; ++c)
               values[def][c].fill(nir_const_value_as_uint(
                  nir_instr_as_load_const(instr)->value[c], def->bit_size));
            break;
         case nir_instr_type_alu:
            run_alu(nir_instr_as_alu(instr), mask);
            break;
         case nir_instr_type_intrinsic:
            run_intrinsic(nir_instr_as_intrinsic(instr), mask);
            break;
         case nir_instr_type_tex:
            run_tex(nir_instr_as_tex(instr), mask);
            break;
         case nir_instr_type_jump:
            assert(nir_instr_as_jump(instr)->type == nir_jump_break);
            broken |= mask;
            mask = 0;
            break;
         case nir_instr_type_phi:
         case nir_instr_type_undef:
            break;
         default:
            UNREACHABLE("not in these tests");
         }
      }

      u_foreach_bit(lane, mask)
         prev[lane] = block;
      return mask;
   }

   uint32_t run(struct exec_list *list, uint32_t mask)
   {
      foreach_list_typed(nir_cf_node, node, node, list) {
         if (!mask)
            return 0;

         if (node->type == nir_cf_node_block) {
            const uint32_t before = mask;
            mask = run_block(nir_cf_node_as_block(node), mask);
            u_foreach_bit(lane, before & ~mask)
               prev[lane] = nir_cf_node_as_block(node);
         } else if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            uint32_t taken = 0;
            u_foreach_bit(lane, mask) {
               if (comp(nif->condition)[lane])
                  taken |= BITFIELD_BIT(lane);
            }
            const uint32_t t = run(&nif->then_list, taken);
            mask = t | run(&nif->else_list, mask & ~taken);
         } else {
            const uint32_t outer = broken, entered = mask;
            broken = 0;
            for (unsigned i = 0; i < 64 && mask; ++i)
               mask = run(&nir_cf_node_as_loop(node)->body, mask);
            EXPECT_EQ(mask, 0u);
            mask = entered;
            broken = outer;
         }
      }
      return mask;
   }
};

class HoistDemotes : public ::testing::Test {
 protected:
   nir_builder b;

   HoistDemotes()
   {
      glsl_type_singleton_init_or_ref();
      reset();
   }

   ~HoistDemotes()
   {
      ralloc_free(b.shader);
      glsl_type_singleton_decref();
   }

   void reset()
   {
      b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &agx_nir_options,
                                         "hoist demotes");
      b.shader->info.fs.uses_discard = true;
      b.shader->info.fs.needs_coarse_quad_helper_invocations = true;
   }

   nir_def *input(unsigned i)
   {
      nir_io_semantics sem = {};
      sem.location = VARYING_SLOT_VAR0 + i;
      return nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = (int)i,
                            .dest_type = nir_type_float32, .io_semantics = sem);
   }

   nir_def *load(nir_def *index, unsigned access = ACCESS_CAN_REORDER)
   {
      nir_def *addr = nir_iadd_imm(&b, nir_u2u64(&b, index), 0x1000);
      return access & ACCESS_CAN_REORDER
                ? nir_load_global_constant(
                     &b, 1, 32, addr, .access = gl_access_qualifier(access))
                : nir_load_global(&b, 1, 32, addr);
   }

   nir_def *sample(unsigned texture, nir_def *u, bool implicit = true)
   {
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, implicit ? 1 : 2);
      tex->op = implicit ? nir_texop_tex : nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->texture_index = tex->sampler_index = texture;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_vec2(&b, u, u));
      if (!implicit)
         tex->src[1] =
            nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      return nir_channel(&b, &tex->def, 3);
   }

   nir_def *sample_sparse(unsigned texture, nir_def *u, unsigned bits = 32,
                          bool implicit = true)
   {
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, implicit ? 1 : 2);
      tex->op = implicit ? nir_texop_tex : nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = bits == 16 ? nir_type_float16 : nir_type_float32;
      tex->is_sparse = true;
      tex->coord_components = 2;
      tex->texture_index = tex->sampler_index = texture;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_vec2(&b, u, u));
      if (!implicit)
         tex->src[1] =
            nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
      nir_def_init(&tex->instr, &tex->def, 5, bits);
      nir_builder_instr_insert(&b, &tex->instr);
      return &tex->def;
   }

   nir_def *shade(nir_def *v)
   {
      for (unsigned i = 0; i < 6; ++i)
         v = nir_fadd(&b, v, sample(8 + i, nir_fadd_imm(&b, v, i)));
      return v;
   }

   void output(nir_def *v, unsigned slot = 0)
   {
      nir_io_semantics sem = {};
      sem.location = FRAG_RESULT_DATA0 + slot;
      nir_store_output(&b, v, nir_imm_int(&b, 0), .base = (int)slot,
                       .src_type = nir_type_float32, .io_semantics = sem);
   }

   /* Runs the pass, and the shader before and after it. Returns the textures
    * above the last demote, or -1 without progress. */
   int hoist()
   {
      agx_nir_lower_discard_zs_emit(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "before");
      nir_shader *before = nir_shader_clone(NULL, b.shader);
      const bool progress = agx_nir_opt_hoist_demotes(b.shader);
      nir_validate_shader(b.shader, "after");

      unsigned textures = 0;
      for (unsigned seed = 0; seed < 16; ++seed) {
         Quad x(before, seed), y(b.shader, seed);
         x.expect_same(y);
         textures = MAX2(textures, y.textures_before_demote);
      }
      ralloc_free(before);
      return progress ? (int)textures : -1;
   }

   /* The fade of a material: its flags and opacity come from buffers. */
   void dithered_fade(nir_def *material, nir_def *position)
   {
      nir_def *flags = load(material);
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 4), 0));
      nir_def *opacity = nir_u2f32(&b, load(nir_iadd_imm(&b, material, 64)));
      nir_demote_if(&b, nir_flt(&b, opacity, position));
      nir_pop_if(&b, NULL);
   }
};

TEST_F(HoistDemotes, DitheredFadeGoesAboveTheTextures)
{
   nir_def *material = nir_f2u32(&b, nir_fabs(&b, input(0)));
   nir_def *color = shade(input(1));
   dithered_fade(material, input(2));
   output(nir_fmul(&b, color, nir_ddx(&b, color)));

   EXPECT_EQ(hoist(), 0);
}

/* The one texture that decides goes with the demote, and its other uses keep
 * their value although they are in a second if now. */
TEST_F(HoistDemotes, AlphaTestTakesItsTextureAlong)
{
   nir_def *x = input(0), *y = input(1);
   nir_def *color = shade(x);
   nir_def *cutout = nir_flt(&b, y, x);

   nir_push_if(&b, cutout);
   nir_def *alpha = sample(0, y);
   nir_demote_if(&b, nir_flt_imm(&b, alpha, 0.5));
   nir_def *tinted = nir_fmul(&b, color, alpha);
   nir_pop_if(&b, NULL);
   output(nir_if_phi(&b, tinted, color));

   EXPECT_EQ(hoist(), 1);

   unsigned samples = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block)
         samples += instr->type == nir_instr_type_tex;
   }
   EXPECT_EQ(samples, 7u) << "the texture must not be sampled again";
}

/* The loads of a material sit in one if. Those that the demote does not need
 * follow the others, rather than to have the if twice. */
TEST_F(HoistDemotes, IfOfLoadsMovesAsAWhole)
{
   nir_def *x = input(0);
   nir_def *index = nir_f2u32(&b, nir_fabs(&b, x));
   nir_def *one = nir_imm_float(&b, 1.0f);

   nir_push_if(&b, nir_flt_imm(&b, x, 0.0));
   nir_def *opacity = nir_u2f32(&b, load(index));
   nir_def *tint = nir_u2f32(&b, load(nir_iadd_imm(&b, index, 1)));
   nir_pop_if(&b, NULL);
   opacity = nir_if_phi(&b, opacity, one);
   tint = nir_if_phi(&b, tint, one);

   nir_def *color = nir_fmul(&b, shade(x), tint);
   nir_demote_if(&b, nir_flt(&b, opacity, input(1)));
   output(color);

   EXPECT_EQ(hoist(), 0);

   unsigned ifs = 0;
   foreach_list_typed(nir_cf_node, node, node, &b.impl->body)
      ifs += node->type == nir_cf_node_if;
   EXPECT_EQ(ifs, 1u);
}

/* Too much would run twice for the few instructions that move. */
TEST_F(HoistDemotes, LeavesDemotesThatShareTheirWork)
{
   nir_def *x = input(0);
   nir_def *color = shade(x);

   nir_push_if(&b, nir_flt(&b, x, input(1)));
   nir_def *alpha = sample(0, x);
   for (unsigned i = 0; i < 40; ++i)
      alpha = nir_ffma(&b, alpha, alpha, x);
   nir_demote_if(&b, nir_flt_imm(&b, alpha, 0.5));
   nir_def *tinted = nir_fmul(&b, sample(1, alpha), alpha);
   nir_pop_if(&b, NULL);
   output(nir_if_phi(&b, tinted, color));

   EXPECT_EQ(hoist(), -1);
}

TEST_F(HoistDemotes, SeveralDemotesMoveTogether)
{
   nir_def *x = input(0);
   nir_demote_if(&b, nir_flt_imm(&b, x, -5.0));
   nir_def *color = shade(x);
   nir_demote_if(&b, nir_flt_imm(&b, input(1), -5.0));
   color = shade(color);
   dithered_fade(nir_f2u32(&b, nir_fabs(&b, input(2))), input(3));
   output(color);

   EXPECT_EQ(hoist(), 0);
}

TEST_F(HoistDemotes, LoopAboveStaysBelow)
{
   nir_def *x = input(0);
   nir_def *color = shade(x);
   nir_variable *i = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_store_var(&b, i, nir_imm_int(&b, 0), 1);
   nir_push_loop(&b);
   nir_break_if(&b, nir_uge_imm(&b, nir_load_var(&b, i), 3));
   nir_store_var(&b, i, nir_iadd_imm(&b, nir_load_var(&b, i), 1), 1);
   nir_pop_loop(&b, NULL);
   color = nir_fadd(&b, color, nir_u2f32(&b, nir_load_var(&b, i)));
   nir_demote_if(&b, nir_flt(&b, x, input(1)));
   output(color);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);

   EXPECT_EQ(hoist(), 0);
}

TEST_F(HoistDemotes, LeavesDemotesThatNeedALoop)
{
   nir_def *x = input(0);
   nir_def *color = shade(x);
   nir_push_loop(&b);
   nir_demote_if(&b, nir_flt(&b, x, input(1)));
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, NULL);
   output(color);

   EXPECT_EQ(hoist(), -1);
}

TEST_F(HoistDemotes, LeavesDemotesThatReadWritableMemory)
{
   nir_def *x = input(0);
   nir_def *color = shade(x);
   nir_def *v = load(nir_f2u32(&b, nir_fabs(&b, x)), 0);
   nir_demote_if(&b, nir_ieq_imm(&b, v, 1));
   output(color);

   EXPECT_EQ(hoist(), -1);
}

TEST_F(HoistDemotes, LeavesDemotesWithLittleAbove)
{
   nir_def *x = input(0);
   nir_def *color = nir_fmul(&b, sample(0, x), x);
   nir_demote_if(&b, nir_flt(&b, x, input(1)));
   output(color);

   EXPECT_EQ(hoist(), -1);
}

/* What has an effect stays in order with the demotes. */
TEST_F(HoistDemotes, LeavesDemotesBelowSideEffects)
{
   nir_def *x = input(0);
   nir_def *color = shade(x);
   output(color, 1);
   nir_demote_if(&b, nir_flt(&b, x, input(1)));
   output(color);

   EXPECT_EQ(hoist(), -1);
}

/* Little of the shader moves below the test, at the price of registers. */
TEST_F(HoistDemotes, LeavesDemotesWithMostBelow)
{
   nir_def *x = input(0);
   nir_def *color = shade(x);
   nir_demote_if(&b, nir_flt(&b, x, input(1)));
   for (unsigned i = 0; i < 4; ++i)
      color = shade(color);
   output(color);

   EXPECT_EQ(hoist(), -1);
}

/* The test is not after the last demote, or fragments that fail it still have
 * something to do. */
TEST_F(HoistDemotes, LeavesShadersThatTestElsewhere)
{
   for (unsigned i = 0; i < 5; ++i) {
      if (i) {
         ralloc_free(b.shader);
         reset();
      }

      nir_def *color = shade(input(0));
      dithered_fade(nir_f2u32(&b, nir_fabs(&b, input(1))), input(2));
      output(color);

      shader_info *info = &b.shader->info;
      info->writes_memory = i == 0;
      info->fs.early_fragment_tests = i == 1;
      info->fs.uses_sample_shading = i == 2;
      if (i == 3)
         info->outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DEPTH);
      if (i == 4) {
         agx_nir_lower_discard_zs_emit(b.shader);
         nir_builder t = nir_builder_at(
            nir_before_impl(nir_shader_get_entrypoint(b.shader)));
         nir_ballot(&t, 1, 32, nir_imm_true(&t));
         EXPECT_FALSE(agx_nir_opt_hoist_demotes(b.shader));
         continue;
      }

      EXPECT_EQ(hoist(), -1) << i;
   }
}

/* The coverage update that tests follows the demotes to the top. */
TEST_F(HoistDemotes, TestsRunAboveTheTextures)
{
   nir_def *material = nir_f2u32(&b, nir_fabs(&b, input(0)));
   nir_def *color = shade(input(1));
   dithered_fade(material, input(2));
   output(color);

   ASSERT_EQ(hoist(), 0);
   agx_nir_lower_sample_mask_deferred_g17p(b.shader, NULL);
   nir_validate_shader(b.shader, "coverage update");

   bool updated = false;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_tex)
            EXPECT_TRUE(updated);
         else if (instr->type == nir_instr_type_intrinsic)
            updated |= nir_instr_as_intrinsic(instr)->intrinsic ==
                       nir_intrinsic_sample_mask_agx;
      }
   }
   EXPECT_TRUE(updated);
}

/* Random nests of ifs with textures, loads, derivatives and demotes */
TEST_F(HoistDemotes, RandomShadersKeepTheirResults)
{
   unsigned moved = 0;

   for (unsigned seed = 0; seed < 400; ++seed) {
      ralloc_free(b.shader);
      reset();
      std::mt19937 rng(seed);
      std::vector<nir_def *> pool = {input(0), input(1), input(2), input(3)};
      auto pick = [&] { return pool[rng() % pool.size()]; };

      std::function<void(unsigned)> body = [&](unsigned depth) {
         for (unsigned n = 4 + rng() % 8; n; --n) {
            switch (rng() % (depth ? 9 : 7)) {
            case 0:
               pool.push_back(sample(rng() % 8, pick()));
               break;
            case 1:
               pool.push_back(sample(rng() % 8, pick(), false));
               break;
            case 2:
               pool.push_back(
                  nir_u2f32(&b, load(nir_f2u32(&b, nir_fabs(&b, pick())))));
               break;
            case 3:
               pool.push_back(nir_fmin(&b, pick(), pick()));
               break;
            case 4:
               pool.push_back(nir_fadd(&b, pick(), pick()));
               break;
            case 5:
               pool.push_back(
                  nir_bcsel(&b, nir_flt(&b, pick(), pick()), pick(), pick()));
               break;
            case 6:
               if (rng() % 2)
                  nir_demote_if(&b, nir_flt_imm(&b, pick(), -5.0));
               break;
            default: {
               const size_t outer = pool.size();
               nir_if *nif = nir_push_if(&b, nir_flt(&b, pick(), pick()));
               body(depth - 1);
               nir_def *t = pick();
               pool.resize(outer);
               nir_push_else(&b, nif);
               if (rng() % 2)
                  body(depth - 1);
               nir_def *e = pick();
               pool.resize(outer);
               nir_pop_if(&b, nif);
               pool.push_back(nir_if_phi(&b, t, e));
               break;
            }
            }
         }
      };

      nir_def *color = shade(shade(pool[0]));
      body(3);
      output(color, 0);
      for (unsigned i = 1; i < 4; ++i)
         output(pick(), i);

      moved += hoist() >= 0;
      if (HasFailure()) {
         ADD_FAILURE() << "seed " << seed;
         return;
      }
   }

   EXPECT_GE(moved, 100u);
}

TEST_F(HoistDemotes, FiveComponentSparseTextureInsideIf)
{
   for (unsigned bits : {32u, 16u}) {
      SCOPED_TRACE(bits);
      ralloc_free(b.shader);
      reset();

      nir_def *x = input(0), *y = input(1);
      nir_def *color = shade(x);
      nir_def *cutout = nir_flt(&b, y, x);

      nir_push_if(&b, cutout);
      nir_def *sp = sample_sparse(0, y, bits);
      nir_def *alpha = nir_channel(&b, sp, 3);
      nir_def *resident = nir_channel(&b, sp, 4);
      if (bits == 16) {
         alpha = nir_f2f32(&b, alpha);
         resident = nir_u2u32(&b, resident);
      }
      nir_demote_if(&b, nir_ior(&b, nir_flt_imm(&b, alpha, 0.5f),
                                nir_ieq_imm(&b, resident, 0)));
      /* Keep both data channels and the 5th residency channel live below. */
      nir_def *tinted =
         nir_fadd(&b, nir_fmul(&b, color, alpha), nir_u2f32(&b, resident));
      nir_pop_if(&b, NULL);
      output(nir_if_phi(&b, tinted, color));

      EXPECT_EQ(hoist(), 1);

      unsigned samples = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block)
            samples += instr->type == nir_instr_type_tex;
      }
      EXPECT_EQ(samples, 7u) << "the sparse texture must not be sampled again";
   }

   /* Verify a hoisted 5-component sparse texture (with all 5 channels including
    * residency live across the exported phi) compiles cleanly on every chip
    * where Borealis runs agx_nir_opt_hoist_demotes (AGX2, AGX3B, AGX3C). */
   for (enum agx_chip chip : {AGX_CHIP_G13G, AGX_CHIP_G17P, AGX_CHIP_G17S}) {
      for (unsigned bits : {32u, 16u}) {
         SCOPED_TRACE(::testing::Message()
                      << "chip=" << chip << " bits=" << bits);
         nir_builder cb = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "hoist sparse compile");
         cb.shader->info.io_lowered = true;
         cb.shader->info.fs.uses_discard = true;
         cb.shader->info.fs.needs_coarse_quad_helper_invocations = true;

         nir_def *coord = nir_load_frag_coord(&cb);
         nir_def *u = nir_channel(&cb, coord, 0);
         nir_def *v = nir_channel(&cb, coord, 1);
         nir_def *color = u;
         for (unsigned i = 0; i < 6; ++i) {
            nir_tex_instr *t = nir_tex_instr_create(cb.shader, 1);
            t->op = nir_texop_tex;
            t->sampler_dim = GLSL_SAMPLER_DIM_2D;
            t->dest_type = nir_type_float32;
            t->coord_components = 2;
            t->texture_index = t->sampler_index = 8 + i;
            t->src[0] =
               nir_tex_src_for_ssa(nir_tex_src_coord, nir_vec2(&cb, color, v));
            nir_def_init(&t->instr, &t->def, 4, 32);
            nir_builder_instr_insert(&cb, &t->instr);
            color = nir_fadd(&cb, color, nir_channel(&cb, &t->def, 0));
         }

         nir_push_if(&cb, nir_flt(&cb, v, u));
         nir_tex_instr *st = nir_tex_instr_create(cb.shader, 1);
         st->op = nir_texop_tex;
         st->sampler_dim = GLSL_SAMPLER_DIM_2D;
         st->dest_type = bits == 16 ? nir_type_float16 : nir_type_float32;
         st->is_sparse = true;
         st->coord_components = 2;
         st->texture_index = st->sampler_index = 0;
         st->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_vec2(&cb, u, v));
         nir_def_init(&st->instr, &st->def, 5, bits);
         nir_builder_instr_insert(&cb, &st->instr);
         nir_def *r = nir_channel(&cb, &st->def, 0);
         nir_def *alpha = nir_channel(&cb, &st->def, 3);
         nir_def *resident = nir_channel(&cb, &st->def, 4);
         if (bits == 16) {
            r = nir_f2f32(&cb, r);
            alpha = nir_f2f32(&cb, alpha);
            resident = nir_u2u32(&cb, resident);
         }
         nir_demote_if(&cb, nir_ior(&cb, nir_flt_imm(&cb, alpha, 0.5f),
                                    nir_ieq_imm(&cb, resident, 0)));
         nir_def *tinted = nir_fadd(
            &cb, nir_fmul(&cb, color, nir_fadd(&cb, r, alpha)),
            nir_u2f32(&cb, resident));
         nir_pop_if(&cb, NULL);
         nir_def *out = nir_if_phi(&cb, tinted, color);
         nir_store_local_pixel_agx(
            &cb, nir_vec4(&cb, out, out, out, out),
            nir_imm_intN_t(&cb, 0xff, 16), nir_undef(&cb, 2, 16), 0, 0xf,
            PIPE_FORMAT_R8_UNORM);
         cb.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);

         agx_nir_lower_texture_for_generation(
            cb.shader, chip == AGX_CHIP_G13G ? 7 : 9);
         agx_nir_lower_discard_zs_emit(cb.shader);
         ASSERT_TRUE(agx_nir_opt_hoist_demotes(cb.shader));
         nir_validate_shader(cb.shader, "hoisted 5-comp sparse before compile");
         if (chip == AGX_CHIP_G13G) {
            agx_nir_lower_sample_mask(cb.shader);
         } else if (chip == AGX_CHIP_G17P) {
            agx_nir_lower_sample_mask_deferred_g17p(cb.shader, NULL);
         } else {
            agx_nir_lower_sample_mask_deferred_m5(cb.shader, true);
         }
         nir_foreach_block(block, cb.impl) {
            nir_foreach_instr_safe(in, block) {
               if (in->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(in);
               if (intr->intrinsic ==
                   nir_intrinsic_load_shader_part_tests_zs_agx) {
                  cb.cursor = nir_before_instr(in);
                  nir_def_replace(
                     &intr->def,
                     nir_imm_intN_t(&cb, 1, intr->def.bit_size));
               }
            }
         }
         if (chip == AGX_CHIP_G13G)
            agx_preprocess_nir(cb.shader);
         else if (chip == AGX_CHIP_G17P)
            agx_preprocess_nir_g17p(cb.shader);
         else
            agx_preprocess_nir_m5_chip(cb.shader, chip);

         agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         key.fs.nr_samples = 1;
         key.no_preamble = true;
         agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(cb.shader, &key, &part));
         free(part.binary);
         ralloc_free(cb.shader);
      }
   }
}

} // namespace
