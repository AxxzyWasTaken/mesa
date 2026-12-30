/* SPDX-License-Identifier: MIT */

#include "compiler/nir/nir_builder.h"
#include <gtest/gtest.h>
#include "agx_builder.h"
#include "agx_test.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
#include "agx_shader_profile.h"
#include "agx3_matrix_core.h"
#include "agx3_transcode.h"
}

namespace {

TEST(ShaderProfile, BoundedVertexStride)
{
   for (unsigned mode = 0; mode < 9; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      ctx->stage = MESA_SHADER_VERTEX;
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index partial = agx_temp(ctx, AGX_SIZE_32);
      agx_iadd_to(b, partial, agx_zero(), x, 1);
      agx_index offset = agx_temp(ctx, AGX_SIZE_32);
      agx_instr *shift = agx_iadd_to(b, offset, agx_immediate(mode == 4),
                                     partial, mode == 5 ? 3 : 4);
      shift->bounded_stride = mode != 1;
      if (mode == 2)
         agx_iadd(b, offset, x, 0);

      agx_instr *load = agx_device_load_to(
         b, agx_temp(ctx, AGX_SIZE_32), agx_uniform(0, AGX_SIZE_64),
         mode == 3 ? offset : agx_abs(offset), AGX_FORMAT_I32, 1, 0, false);
      load->memory_index_is_bytes = mode != 6;
      load->memory_byte_offset = -16;
      if (mode == 7)
         shift->saturate = true;
      if (mode == 8)
         load->format = AGX_FORMAT_I16;

      EXPECT_EQ(agx3_fold_bounded_stride(ctx), mode == 0 ? 1u : 0u);
      EXPECT_EQ(unsigned(load->src[1].value), mode == 0 ? partial.value : offset.value);
      EXPECT_EQ(bool(load->src[1].abs), mode != 3);
      EXPECT_EQ(bool(load->memory_index_is_bytes), mode != 0 && mode != 6);
      EXPECT_EQ(load->memory_byte_offset, -16);
      EXPECT_EQ(unsigned(load->shift), mode == 0 ? 2u : 0u);
      EXPECT_FALSE(agx3_fold_bounded_stride(ctx));
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, MaterialReadSpacing)
{
   for (unsigned mode = 0; mode < 6; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      const unsigned limit = mode == 5 ? 6 : 9;
      ctx->stage = mode == 5 ? MESA_SHADER_COMPUTE : MESA_SHADER_FRAGMENT;
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index base = agx_uniform(0, AGX_SIZE_64);
      agx_index idx = agx_iadd(b, x, agx_immediate(9), 0);
      unsigned count = mode >= 4 ? 12 : 3;
      for (unsigned i = 0; i < count; ++i)
         agx_iadd(b, x, agx_immediate(i + 1), 0);

      if (mode == 1)
         agx_device_store(b, x, base, idx, AGX_FORMAT_I32, 1, 2, true);

      unsigned channels = mode == 3 ? 2 : 1;
      agx_instr *load = agx_device_load_to(
         b, agx_vec_temp(ctx, AGX_SIZE_32, channels), base, idx,
         AGX_FORMAT_I32, BITFIELD_MASK(channels), 2, mode == 2);

      const bool move = mode == 0 || mode >= 4;
      EXPECT_EQ(agx3_space_material_reads(ctx, limit), move);
      unsigned before = 0;
      agx_foreach_instr_global(ctx, I) {
         if (I == load)
            break;
         before += I->op == AGX_OPCODE_IADD;
      }
      EXPECT_EQ(before, 1u + count - (move ? MIN2(count, limit) : 0u));
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, LightingRequiresPrivateElectionAndIdleAccumulator)
{
   enum variant { valid, const_lod, shared_ballot, shared_index, changed_skip };
   for (variant test : {valid, const_lod, shared_ballot, shared_index, changed_skip}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "light list");
      static const uint8_t module[32] = {
         0xfb, 0x7b, 0xc8, 0xe9, 0x96, 0xab, 0xc0, 0x8e,
         0xb4, 0xc0, 0xf4, 0xa2, 0x5c, 0xad, 0xfb, 0x6b,
         0xa0, 0xf6, 0xc8, 0x93, 0x01, 0xf7, 0x21, 0x07,
         0xd7, 0xde, 0x04, 0xaf, 0x8f, 0x2d, 0x9c, 0x29,
      };
      b.shader->info.internal = false;
      memcpy(b.shader->info.source_blake3, module, sizeof(module));
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *uv = nir_load_preamble(&b, 2, 32, .base = 4);
      nir_def *lod = test == const_lod
                        ? nir_imm_float(&b, 0.0f)
                        : nir_load_preamble(&b, 1, 32, .base = 8);
      nir_loop *loop = nir_push_loop(&b);
      nir_phi_instr *acc = nir_phi_instr_create(b.shader);
      nir_def_init(&acc->instr, &acc->def, 1, 32);
      nir_phi_instr_add_src(acc, nir_loop_predecessor_block(loop), zero);
      nir_def *lane = nir_load_active_subgroup_invocation_agx(&b, 16);
      nir_def *mask = nir_ballot(&b, 1, 32, nir_ieq_imm(&b, lane, 0));
      nir_def *index = nir_ufind_msb(&b, mask);
      nir_def *own = nir_ubfe(&b, &acc->def, zero, nir_imm_int(&b, 8));
      nir_def *pick = nir_read_invocation(&b, own, index);
      nir_if *hit = nir_push_if(&b, nir_ieq(&b, own, pick));
      nir_def *offset = nir_ishl_imm(&b, pick, 2);
      nir_def *sum = test == shared_ballot ? mask :
                     test == shared_index ? index : &acc->def;
      for (unsigned i = 0; i < 9; ++i) {
         nir_def *value = nir_load_agx(&b, 1, 32, base, offset,
                                       .access = ACCESS_NON_WRITEABLE,
                                       .format = PIPE_FORMAT_R32_UINT);
         sum = nir_iadd(&b, sum, value);
      }
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      sum = nir_iadd(&b, sum, nir_channel(&b, &tex->def, 0));
      nir_pop_if(&b, hit);
      nir_def *skip = test == changed_skip ? zero : &acc->def;
      nir_def *next = nir_if_phi(&b, sum, skip);
      nir_push_if(&b, nir_ige_imm(&b, next, 16));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_phi_instr_add_src(acc, nir_loop_last_block(loop), next);
      nir_block *header = nir_loop_first_block(loop);
      nir_instr_insert(nir_before_block(header), &acc->instr);
      nir_pop_loop(&b, loop);
      nir_store_global(&b, next, nir_imm_int64(&b, 4096), .align_mul = 4);
      nir_validate_shader(b.shader, "before lighting");
      agx_opt_profile_nir(b.shader);
      nir_validate_shader(b.shader, "after lighting");
      bool found = false;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(I, block) {
            found |= I->type == nir_instr_type_intrinsic &&
                     nir_instr_as_intrinsic(I)->intrinsic ==
                        nir_intrinsic_read_invocation;
         }
      }
      EXPECT_EQ(found, test != valid && test != const_lod);
      ralloc_free(b.shader);
   }
}

TEST(ShaderProfile, RayUnrollHeadroom)
{
   agx_device_key dev = {};
   dev.encoding = AGX_ISA_ENCODING_AGX3B;
   EXPECT_FALSE(agx_ray_unroll_fits(&dev));
   dev.encoding = AGX_ISA_ENCODING_AGX3C;
   EXPECT_TRUE(agx_ray_unroll_fits(&dev));
   agx_device_key_set_target(&dev, AGX_CHIP_G18G);
   EXPECT_TRUE(agx_ray_unroll_fits(&dev));
}

TEST(ShaderProfile, RayTrialMayDropDeviceLoads)
{
   agx_shader_info base = {};
   base.nr_gprs = 112;
   base.device_loads = 3;
   base.stats.native = 887;
   base.stats.texture_operations = 19;
   base.stats.carriers = base.stats.cf_drains = 1;
   EXPECT_FALSE(agx_ray_trial_better(&base, &base));

   agx_shader_info win = base;
   win.nr_gprs = AGX_RAY_TARGET_HALVES;
   EXPECT_TRUE(agx_ray_trial_better(&base, &win));
   win.device_loads = 1;
   EXPECT_TRUE(agx_ray_trial_better(&base, &win));
   win.stats.native = base.stats.native + 88;
   EXPECT_TRUE(agx_ray_trial_better(&base, &win));

   for (auto change : std::initializer_list<void (*)(agx_shader_info &)>{
           [](agx_shader_info &i) { i.nr_gprs = 0; },
           [](agx_shader_info &i) { i.nr_gprs++; },
           [](agx_shader_info &i) { i.device_loads = 4; },
           [](agx_shader_info &i) { i.scratch_size = 16; },
           [](agx_shader_info &i) { i.stats.scratch = 16; },
           [](agx_shader_info &i) { i.stats.native++; },
           [](agx_shader_info &i) { i.stats.texture_operations++; },
           [](agx_shader_info &i) { i.stats.texture_operations--; },
           [](agx_shader_info &i) { i.stats.carriers++; },
           [](agx_shader_info &i) { i.stats.cf_drains++; },
        }) {
      agx_shader_info trial = win;
      change(trial);
      EXPECT_FALSE(agx_ray_trial_better(&base, &trial));
   }
}

TEST(ShaderProfile, MatchModuleAndStage)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "abddc9898e331cfc.dxil");
   nir_shader *nir = b.shader;
   nir->info.internal = false;
   EXPECT_FALSE(agx_profile_ray(nir));

   static const uint8_t module[32] = {
      0xce, 0xaf, 0x0f, 0xf8, 0x85, 0x4a, 0x19, 0x72,
      0x18, 0xd7, 0x34, 0xdd, 0x47, 0x75, 0xef, 0x70,
      0xe0, 0x91, 0xac, 0xfe, 0x0c, 0xee, 0x06, 0xb8,
      0x46, 0x1a, 0xa4, 0xab, 0x49, 0x7c, 0x1c, 0x23,
   };
   memcpy(nir->info.source_blake3, module, sizeof(module));
   EXPECT_EQ(agx_shader_profile(nir)->kind, AGX_PROFILE_RAY3);
   nir->info.internal = true;
   EXPECT_FALSE(agx_profile_ray(nir));
   nir->info.internal = false;
   nir->info.stage = MESA_SHADER_FRAGMENT;
   EXPECT_FALSE(agx_profile_ray(nir));
   nir->info.stage = MESA_SHADER_COMPUTE;
   ((uint8_t *)nir->info.source_blake3)[31] ^= 1;
   EXPECT_FALSE(agx_profile_ray(nir));
   ralloc_free(nir);
}

TEST(ShaderProfile, SkinnedShadowRequiresExactVertexModule)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "shadow");
   nir_shader *nir = b.shader;
   nir->info.internal = false;
   static const uint8_t module[32] = {
      0x74, 0x31, 0x58, 0x1b, 0x17, 0x9c, 0xec, 0x61,
      0x23, 0x0c, 0x56, 0x54, 0x3f, 0x9f, 0x93, 0x55,
      0xbd, 0x58, 0x9e, 0xe3, 0xea, 0x89, 0x84, 0xfd,
      0x10, 0xb5, 0xa8, 0x8e, 0xc5, 0x65, 0x55, 0x57,
   };
   memcpy(nir->info.source_blake3, module, sizeof(module));
   const auto *profile = agx_shader_profile(nir);
   EXPECT_EQ(profile->kind, AGX_PROFILE_SHADOW);
   EXPECT_TRUE(profile->skin_shadow);
   EXPECT_TRUE(profile->keep_order);
   EXPECT_TRUE(profile->guard_descriptor);
   EXPECT_FALSE(profile->volume_shadow);

   nir->info.stage = MESA_SHADER_FRAGMENT;
   EXPECT_EQ(agx_shader_profile(nir)->kind, AGX_PROFILE_DEFAULT);
   nir->info.stage = MESA_SHADER_VERTEX;
   ((uint8_t *)nir->info.source_blake3)[31] ^= 1;
   EXPECT_EQ(agx_shader_profile(nir)->kind, AGX_PROFILE_DEFAULT);
   ralloc_free(nir);
}

TEST(ShaderProfile, TransparentFillPreservesQuadDependencies)
{
   for (bool barrier : {false, true}) {
      SCOPED_TRACE(barrier);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      ctx->stage = MESA_SHADER_FRAGMENT;
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      ctx->key = &key;
      ctx->out = rzalloc(mem, agx_shader_info);
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_instr *xy = agx_collect_to(b, coord, 2);
      xy->src[0] = xy->src[1] = x;
      auto sample = [&](unsigned i, unsigned channels) {
         return agx_texture_sample_to(
            b, agx_vec_temp(ctx, AGX_SIZE_32, channels), coord, agx_immediate(0),
            agx_immediate(i), agx_immediate(0), agx_immediate(0), agx_null(),
            AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, BITFIELD_MASK(channels), false,
            false, false, AGX_GATHER_NONE, false);
      };
      sample(0, 1);
      agx_instr *a = sample(1, 2);
      agx_instr *split = agx_split(b, 2, a->dest[0]);
      split->dest[0] = agx_temp(ctx, AGX_SIZE_32);
      split->dest[1] = agx_temp(ctx, AGX_SIZE_32);
      agx_instr *z = sample(2, 1);
      agx_instr *use = agx_fadd_to(b, agx_temp(ctx, AGX_SIZE_32),
                                   split->dest[0], z->dest[0]);
      agx_instr *dx = agx_dfdx_to(b, agx_temp(ctx, AGX_SIZE_32), x);
      if (barrier)
         agx_unit_test(b, x);
      agx_instr *dy = agx_dfdy_to(b, agx_temp(ctx, AGX_SIZE_32), use->dest[0]);
      agx_unit_test(b, dy->dest[0]);

      struct agx_shader_profile profile = {};
      profile.kind = AGX_PROFILE_TRANSPARENT;
      agx_schedule_profile(ctx, &profile);
      EXPECT_EQ(a->link.next, &split->link);
      EXPECT_EQ(split->link.next, &z->link);
      EXPECT_EQ(z->link.next, barrier ? &use->link : &dx->link);
      if (!barrier) {
         EXPECT_EQ(dx->link.next, &use->link);
         EXPECT_EQ(use->link.next, &dy->link);
      }
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, TransparentVolumeIssuesBothBeforeFirstWait)
{
   enum variant { valid, early_use, skip_work, outside_use, reverse_edges };
   for (variant v : {valid, early_use, skip_work, outside_use, reverse_edges}) {
      SCOPED_TRACE(v);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      ctx->stage = MESA_SHADER_FRAGMENT;
      ctx->any_cf = true;
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      ctx->key = &key;
      ctx->out = rzalloc(mem, agx_shader_info);
      agx_block *head = agx_start_block(ctx);
      agx_block *take = agx_test_block(ctx);
      agx_block *skip = agx_test_block(ctx);
      agx_block *join = agx_test_block(ctx);
      agx_block_add_successor(head, take);
      agx_block_add_successor(head, skip);
      agx_block_add_successor(v == reverse_edges ? skip : take, join);
      agx_block_add_successor(v == reverse_edges ? take : skip, join);

      b->cursor = agx_after_block(head);
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 3);
      agx_instr *xyz = agx_collect_to(b, coord, 3);
      xyz->src[0] = xyz->src[1] = xyz->src[2] = x;
      auto sample = [&]() {
         agx_index rgba = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         agx_texture_sample_to(
            b, rgba, coord, agx_immediate(0), agx_immediate(0),
            agx_immediate(0), agx_immediate(0), agx_null(), AGX_DIM_3D,
            AGX_LOD_MODE_AUTO_LOD, 15, false, false, false, AGX_GATHER_NONE,
            false);
         agx_instr *split = agx_split(b, 4, rgba);
         for (unsigned c = 0; c < 4; ++c)
            split->dest[c] = agx_temp(ctx, AGX_SIZE_32);
         return split;
      };
      agx_instr *first = sample();
      agx_index scaled[3], sum[3];
      for (unsigned c = 0; c < 3; ++c)
         scaled[c] = agx_fmul(b, first->dest[c], agx_uniform(2, AGX_SIZE_32));
      agx_if_fcmp(b, x, agx_zero(), 1, AGX_FCOND_LT, false, skip);

      b->cursor = agx_after_block(take);
      if (v == early_use)
         agx_unit_test(b, scaled[1]);
      agx_instr *second = sample();
      for (unsigned c = 0; c < 3; ++c)
         sum[c] = agx_fadd(b, scaled[c], second->dest[c]);

      b->cursor = agx_after_block(skip);
      agx_else_fcmp(b, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false, join);
      if (v == skip_work)
         agx_unit_test(b, x);
      agx_pop_exec(b, 1);

      b->cursor = agx_after_block(join);
      unsigned edge = agx_predecessor_index(join, skip);
      agx_instr *phi[3];
      for (unsigned c = 0; c < 3; ++c) {
         phi[c] = agx_phi_to(b, agx_temp(ctx, AGX_SIZE_32), 2);
         phi[c]->src[edge] = scaled[c];
         phi[c]->src[1 - edge] = sum[c];
      }
      for (unsigned c = 0; c < 3; ++c)
         agx_unit_test(b, phi[c]->dest[0]);
      if (v == outside_use)
         agx_unit_test(b, scaled[2]);

      struct agx_shader_profile profile = {};
      profile.kind = AGX_PROFILE_TRANSPARENT;
      agx_schedule_profile(ctx, &profile);
      const bool changed = v == valid || v == reverse_edges;
      agx_instr *left = second, *right = agx_first_instr(skip);
      for (unsigned c = 0; c < 3; ++c) {
         EXPECT_TRUE(agx_is_equiv(phi[c]->src[1 - edge], sum[c]));
         EXPECT_EQ(!agx_is_equiv(phi[c]->src[edge], scaled[c]), changed);
         if (changed) {
            left = agx_next_op(left);
            right = agx_next_op(right);
            ASSERT_EQ(left->op, AGX_OPCODE_FMUL);
            ASSERT_EQ(right->op, AGX_OPCODE_FMUL);
            EXPECT_TRUE(agx_is_equiv(left->dest[0], scaled[c]));
            EXPECT_TRUE(agx_is_equiv(right->dest[0], phi[c]->src[edge]));
            EXPECT_TRUE(agx_is_equiv(right->src[0], first->dest[c]));
         }
      }
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, TransparentVolumeUniformDoesNotSplitArithmetic)
{
   for (bool uniform : {false, true}) {
      SCOPED_TRACE(uniform);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      ctx->stage = MESA_SHADER_FRAGMENT;
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      ctx->key = &key;
      ctx->out = rzalloc(mem, agx_shader_info);
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));

      /* Neither side of the move is long enough to schedule on its own. */
      agx_index y = x;
      for (unsigned i = 0; i < 6; ++i)
         y = agx_fadd(b, y, x);
      agx_instr *move = agx_mov_to(b, agx_temp(ctx, AGX_SIZE_32),
                                   uniform ? agx_uniform(2, AGX_SIZE_32) : x);
      agx_instr *use = agx_fadd_to(b, agx_temp(ctx, AGX_SIZE_32),
                                   move->dest[0], y);
      agx_index z = agx_rcp(b, x);
      agx_instr *first = agx_fadd_to(b, agx_temp(ctx, AGX_SIZE_32), z, x);
      z = agx_log2(b, first->dest[0]);
      agx_unit_test(b, agx_fmul(b, z, use->dest[0]));

      struct agx_shader_profile profile = {};
      profile.kind = AGX_PROFILE_TRANSPARENT;
      profile.special = 8;
      profile.simple = 2;
      profile.priority = 12;
      agx_schedule_profile(ctx, &profile);

      unsigned pos = 0, moved = 0, used = 0, rcp = 0, consumed = 0;
      agx_foreach_instr_global(ctx, I) {
         ++pos;
         if (I == move)
            moved = pos;
         if (I == use)
            used = pos;
         if (I->op == AGX_OPCODE_RCP)
            rcp = pos;
         if (I == first)
            consumed = pos;
      }
      EXPECT_LT(moved, used);
      if (uniform) {
         EXPECT_LT(rcp, moved);
         EXPECT_GT(consumed - rcp, 1u);
      } else {
         EXPECT_GT(rcp, used);
         EXPECT_EQ(consumed, rcp + 1);
      }
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, FillRayStepRespectsSampleDependencies)
{
   for (unsigned rays : {3u, 4u}) {
      SCOPED_TRACE(rays);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      agx_block *header = list_first_entry(&ctx->blocks, agx_block, link);
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_instr *xy = agx_collect_to(b, coord, 2);
      xy->src[0] = xy->src[1] = x;

      agx_instr *sample[4], *consume[4], *early[4], *literal[4], *late[4];
      agx_block *tail[4];
      for (unsigned i = 0; i < rays; ++i) {
         agx_block *mid = agx_test_block(ctx);
         tail[i] = agx_test_block(ctx);
         agx_block *next = agx_test_block(ctx);
         agx_block *exit = agx_test_block(ctx);
         agx_block_add_successor(header, exit);
         agx_block_add_successor(header, mid);
         agx_block_add_successor(mid, tail[i]);
         agx_block_add_successor(tail[i], exit);
         agx_block_add_successor(tail[i], next);

         b->cursor = agx_after_block(header);
         for (unsigned j = 0; j < 4; ++j) {
            sample[i] = agx_texture_sample_to(
               b, agx_temp(ctx, AGX_SIZE_32), coord, agx_immediate(0),
               agx_immediate(j), agx_immediate(0), agx_immediate(0), agx_null(),
               AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 1, false, false, false,
               AGX_GATHER_NONE, false);
         }
         consume[i] = agx_ffma_to(b, agx_temp(ctx, AGX_SIZE_32),
                                  sample[i]->dest[0], x, x);
         b->cursor = agx_after_block(tail[i]);
         early[i] = agx_fadd_to(b, agx_temp(ctx, AGX_SIZE_32), x, x);
         agx_mov_imm(b, 32, 1);
         literal[i] = agx_last_instr(tail[i]);
         late[i] = agx_fadd_to(b, agx_temp(ctx, AGX_SIZE_32),
                               consume[i]->dest[0], early[i]->dest[0]);
         header = next;
      }

      EXPECT_TRUE(agx_fill_ray_step(ctx, rays));
      for (unsigned i = 0; i < rays; ++i) {
         /* Only the first and last steps can afford the longer live range.
          * The dependent add must never move above its FFMA producer.
          */
         SCOPED_TRACE(i);
         const bool end = i == 0 || i == rays - 1;
         EXPECT_EQ(sample[i]->link.next, &early[i]->link);
         EXPECT_EQ(early[i]->link.next,
                   end ? &literal[i]->link : &consume[i]->link);
         EXPECT_EQ(agx_first_instr(tail[i]), end ? late[i] : literal[i]);
         EXPECT_EQ(agx_last_instr(tail[i]), late[i]);
         if (end) {
            EXPECT_EQ(literal[i]->link.next, &consume[i]->link);
         }
      }
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, RayDepthsStayAfterTheirInputs)
{
   enum Mode { Independent, HitInput, SampleInput, ShortBlock };
   for (Mode mode : {Independent, HitInput, SampleInput, ShortBlock}) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      agx_block *header = list_first_entry(&ctx->blocks, agx_block, link);
      agx_block *mid = agx_test_block(ctx);
      agx_block *tail = agx_test_block(ctx);
      agx_block *next = agx_test_block(ctx);
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(header, exit);
      agx_block_add_successor(header, mid);
      agx_block_add_successor(mid, tail);
      agx_block_add_successor(tail, exit);
      agx_block_add_successor(tail, next);

      b->cursor = agx_after_block(header);
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_instr *xy = agx_collect_to(b, coord, 2);
      xy->src[0] = xy->src[1] = x;
      agx_index t[4];
      for (unsigned j = 0; j < 4; ++j) {
         t[j] = agx_temp(ctx, AGX_SIZE_32);
         agx_texture_sample_to(b, t[j], coord, agx_immediate(0),
                               agx_immediate(j), agx_immediate(0),
                               agx_immediate(0), agx_null(), AGX_DIM_2D,
                               AGX_LOD_MODE_AUTO_LOD, 1, false, false, false,
                               AGX_GATHER_NONE, false);
      }
      auto fma = [&](agx_index a, agx_index c) {
         return agx_ffma_to(b, agx_temp(ctx, AGX_SIZE_32), a, a, c);
      };
      agx_instr *first = fma(t[0], x);
      agx_instr *d1 = agx_fadd_to(b, agx_temp(ctx, AGX_SIZE_32), x, x);
      agx_instr *hit = fma(t[1], d1->dest[0]);
      agx_instr *d2 = fma(x, x);
      agx_instr *second = fma(t[2], d2->dest[0]);
      agx_instr *d3 = nullptr;
      if (mode != ShortBlock) {
         agx_index input = mode == HitInput ? hit->dest[0] :
                           mode == SampleInput ? t[3] : x;
         d3 = fma(x, input);
         fma(t[3], d3->dest[0]);
      }

      b->cursor = agx_after_block(tail);
      fma(x, x);
      agx_instr *prefix = fma(x, x);
      EXPECT_TRUE(agx_fill_ray_step(ctx, 3));
      EXPECT_EQ(hit->link.next, &d2->link);
      EXPECT_EQ(d2->link.next, &second->link);
      if (mode == Independent) {
         EXPECT_EQ(prefix->link.next, &d1->link);
         EXPECT_EQ(d1->link.next, &d3->link);
         EXPECT_EQ(d3->link.next, &first->link);
         EXPECT_EQ(first->link.next, &hit->link);
      } else {
         EXPECT_EQ(prefix->link.next, &first->link);
         EXPECT_EQ(first->link.next, &d1->link);
         if (d3) {
            EXPECT_EQ(second->link.next, &d3->link);
         }
      }
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, InterleaveSecondaryRayChecks)
{
   enum Mode { Valid, CrossedHit, CrossedBound, Staging, ShortBlock };
   for (Mode mode : {Valid, CrossedHit, CrossedBound, Staging, ShortBlock}) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      agx_block *block = list_first_entry(&ctx->blocks, agx_block, link);
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      auto temp = [&]() { return agx_temp(ctx, AGX_SIZE_32); };
      auto half = [&]() { return agx_temp(ctx, AGX_SIZE_16); };
      auto hit = [&](agx_index d) { return agx_ffma_to(b, temp(), x, x, d); };
      auto mag = [&](agx_instr *t) {
         return agx_fadd_to(b, temp(), agx_abs(t->dest[0]), agx_zero());
      };
      auto minimum = [&](agx_instr *a, agx_instr *c) {
         return agx_fcmpsel_to(b, temp(), a->dest[0], c->dest[0],
                               a->dest[0], c->dest[0], AGX_FCOND_LT);
      };

      agx_instr *h3 = hit(x);
      agx_instr *d2 = hit(x);
      agx_instr *h2 = hit(d2->dest[0]);
      agx_instr *d1 = agx_fadd_to(b, temp(), x, x);
      agx_instr *h1 = hit(d1->dest[0]);
      agx_instr *m3 = mag(mode == CrossedHit ? h2 : h3);
      agx_instr *m2 = mag(h2);
      agx_instr *h0 = hit(x);
      agx_instr *m32 = minimum(m3, m2);
      agx_instr *m0 = mag(h0);
      agx_instr *m320 = minimum(m32, m0);
      agx_instr *m1 = mag(h1);
      agx_instr *dist = minimum(m320, m1);
      agx_instr *test = agx_fcmp_to(b, half(), dist->dest[0], x,
                                    AGX_FCOND_LT, false);
      agx_instr *imm = agx_mov_imm_to(b, temp(), 0xcffffff);
      agx_index src = mode == CrossedBound ? imm->dest[0] : x;
      agx_instr *offset = agx_iadd_to(b, temp(), src, x, 0);
      agx_instr *cmp = agx_icmp_to(b, half(), offset->dest[0], imm->dest[0],
                                   AGX_ICOND_ULT, false);
      agx_instr *limit = agx_icmpsel_to(b, half(), x, x, cmp->dest[0],
                                        agx_zero(), AGX_ICOND_UEQ);
      if (mode == Staging)
         m1->agx3_tex_coord_stage = true;
      agx_instr *advance = mode == ShortBlock ? nullptr : hit(x);

      agx_instr *original[] = {h3, d2, h2, d1, h1, m3, m2, h0, m32, m0,
                               m320, m1, dist, test, imm, offset, cmp, limit,
                               advance};
      agx_instr *scheduled[] = {h3, d2, m3, h2, d1, h1, m2, m1, m32, h0,
                                offset, m0, imm, cmp, m320, limit, dist,
                                advance, test};
      EXPECT_EQ(agx_interleave_ray_checks(block, h3), mode == Valid);
      agx_instr **expected = mode == Valid ? scheduled : original;
      unsigned count = ARRAY_SIZE(original) - (mode == ShortBlock);
      for (unsigned i = 1; i < count; ++i)
         EXPECT_EQ(expected[i - 1]->link.next, &expected[i]->link);
      EXPECT_EQ(agx_last_instr(block), expected[count - 1]);
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, RematerializeBeforeExportTail)
{
   for (unsigned padding : {0u, 41u}) {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(entry, exit);
      ctx->alloc += padding;
      b->cursor = agx_after_block(entry);
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index sum = agx_fadd(b, x, x);
      agx_index inv = agx_rcp(b, sum);
      b->cursor = agx_after_block(exit);
      agx_export(b, x, 8);
      agx_export(b, inv, 10);

      ASSERT_TRUE(agx_remat_profile(ctx, AGX_REMAT_RAY3));
      unsigned exports = 0, clones = 0;
      agx_foreach_instr_in_block(exit, I) {
         if (I->op == AGX_OPCODE_EXPORT) {
            if (++exports == 2) {
               EXPECT_NE(I->src[0].value, inv.value);
            }
         } else {
            EXPECT_EQ(exports, 0u);
            EXPECT_EQ(I->op, AGX_OPCODE_RCP);
            ++clones;
         }
      }
      EXPECT_EQ(exports, 2u);
      EXPECT_EQ(clones, 1u);
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, FogRecordReverseOrder)
{
   for (bool vol : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fog fields");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *idx = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_loop *loop = nir_push_loop(&b);
      const unsigned access = ACCESS_CAN_SPECULATE | ACCESS_CAN_REORDER |
                              ACCESS_NON_WRITEABLE | ACCESS_ROBUST_PER_ELEMENT;
      auto field = [&](unsigned n, unsigned off, unsigned flags) {
         return nir_load_agx(&b, n, 32, base, idx,
                             .access = (enum gl_access_qualifier)flags,
                             .base = (int)(AGX_NIR_MEMORY_INDEX_BYTES |
                                           (off << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT)),
                             .format = PIPE_FORMAT_R32_UINT);
      };
      nir_def *x = field(1, 60, access);
      nir_def *y = field(3, 48, vol ? ACCESS_VOLATILE : access);
      nir_intrinsic_instr *hi =
         nir_store_global(&b, x, nir_imm_int64(&b, 0x1000), .align_mul = 4);
      nir_intrinsic_instr *lo =
         nir_store_global(&b, y, nir_imm_int64(&b, 0x2000), .align_mul = 4);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, loop);
      EXPECT_EQ(agx_pair_fog_loads(b.shader), !vol);
      nir_validate_shader(b.shader, "fog record load order");
      if (!vol) {
         nir_scalar last = nir_scalar_resolved(hi->src[0].ssa, 0);
         EXPECT_EQ(last.comp, 3u);
         EXPECT_EQ(last.def->num_components, 4);
         for (unsigned i = 0; i < 3; ++i) {
            nir_scalar v = nir_scalar_resolved(lo->src[0].ssa, i);
            EXPECT_EQ(v.def, last.def);
            EXPECT_EQ(v.comp, i);
         }
      }
      EXPECT_FALSE(agx_pair_fog_loads(b.shader));
      ralloc_free(b.shader);
   }
}

} // namespace

TEST(ShaderProfile, AllocatedMaterialLoadUsesPhysicalRegisterHoles)
{
   for (unsigned mode = 0; mode <= 7; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_index base = agx_uniform(4, AGX_SIZE_64);
      agx_index idx = agx_register(8, AGX_SIZE_32);
      agx_index d = agx_register(16, AGX_SIZE_32);
      d.channels_m1 = 3;
      for (unsigned i = 0; i < 8; ++i) {
         /* Both 22 and 23 belong to the last component. 24 is disjoint. */
         unsigned src = mode == 1 ? 22 : 24;
         unsigned dst = mode == 2 ? 22 : mode == 3 ? 8 : 28;
         agx_instr *add = agx_fadd_to(b, agx_register(dst, AGX_SIZE_32),
                                      agx_register(src, AGX_SIZE_32),
                                      agx_register(32, AGX_SIZE_32));
         if (mode == 4)
            add->agx3_tex_coord_stage = true;
      }
      if (mode == 5)
         agx_device_store(b, idx, base, idx, AGX_FORMAT_I32, 1, 2, false);
      agx_instr *load =
         agx_device_load_to(b, d, base, idx, AGX_FORMAT_I32, 15, 2, mode == 6);
      unsigned limit = mode == 7 ? 3 : 6;
      EXPECT_EQ(agx3_space_allocated_reads(b->shader, limit),
                mode == 0 || mode == 7);
      unsigned before = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I == load)
            break;
         before += I->op == AGX_OPCODE_FADD;
      }
      EXPECT_EQ(before, mode == 0 ? 2u : mode == 7 ? 5u : 8u);
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, SampledOffsetsRespectBothAllocatedAdds)
{
   for (unsigned mode = 0; mode <= 12; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      auto reg = [](unsigned n) { return agx_register(n, AGX_SIZE_32); };
      agx_index tex = reg(8);
      tex.channels_m1 = mode == 11 ? 0 : 1;
      agx_texture_sample_to(b, tex, reg(4), agx_zero(), agx_zero(), agx_zero(),
                            agx_zero(), agx_null(), AGX_DIM_2D,
                            AGX_LOD_MODE_AUTO_LOD, mode == 11 ? 1 : 3, false,
                            false, false, AGX_GATHER_NONE, false);
      agx_instr *x = agx_fadd_to(b, reg(12), reg(16), reg(10));
      agx_instr *y = agx_fadd_to(b, reg(14), reg(mode == 12 ? 30 : 8), reg(18));
      if (mode == 9)
         y->agx3_tex_coord_component = true;
      if (mode == 10)
         agx_device_store(b, reg(4), agx_uniform(4, AGX_SIZE_64), reg(8),
                          AGX_FORMAT_I32, 1, 2, false);

      /* RAW, WAW and WAR against each of the two adds. */
      unsigned dst = mode == 3 ? 12 : mode == 4 ? 14 : mode == 5 ? 16 :
                     mode == 6 ? 18 : mode == 7 ? 10 : mode == 8 ? 8 : 22;
      unsigned src = mode == 1 ? 12 : mode == 2 ? 14 : 24;
      agx_instr *first = agx_fadd_to(b, reg(dst), reg(src), reg(26));
      agx_instr *last = agx_fadd_to(b, reg(28), reg(14), reg(24));
      EXPECT_EQ(agx3_space_sample_offsets(b->shader), mode == 0);
      if (mode == 0) {
         EXPECT_EQ(first->link.next, &x->link);
         EXPECT_EQ(x->link.next, &y->link);
         EXPECT_EQ(y->link.next, &last->link);
      }
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, MaterialIndexMustBeIndependent)
{
   enum Case { Pair, FromSplit, FromSelect, Coherent, OtherBase, Store, Staged };
   for (unsigned mode = Pair; mode <= Staged; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      auto tmp = [&]() { return agx_temp(b->shader, AGX_SIZE_32); };
      auto read = [&](unsigned base, agx_index x, bool coherent) {
         agx_index dst = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         return agx_device_load_to(b, dst, agx_uniform(base, AGX_SIZE_64),
                                   x, AGX_FORMAT_I32, 3, 0, coherent);
      };

      agx_index x = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_instr *a = read(4, x, false);
      agx_instr *split = agx_split(b, 2, a->dest[0]);
      split->dest[0] = tmp();
      split->dest[1] = tmp();
      agx_instr *sel = agx_icmpsel_to(b, tmp(), x, agx_zero(), split->dest[0],
                                      agx_zero(), AGX_ICOND_UEQ);
      if (mode == Store)
         agx_device_store(b, x, agx_uniform(4, AGX_SIZE_64), x, AGX_FORMAT_I32,
                          1, 0, false);
      agx_index src = mode == FromSplit ? split->dest[1] :
                      mode == FromSelect ? sel->dest[0] : x;
      agx_instr *idx = agx_iadd_to(b, tmp(), agx_zero(), src, 3);
      idx->agx3_tex_coord_stage = mode == Staged;
      agx_instr *z = read(mode == OtherBase ? 8 : 4, idx->dest[0], mode == Coherent);
      EXPECT_EQ(agx3_pair_material_indices(b->shader), mode == Pair);
      EXPECT_EQ(a->link.next, mode == Pair ? &idx->link : &split->link);
      EXPECT_EQ(idx->link.next, &z->link);
      EXPECT_FALSE(agx3_pair_material_indices(b->shader));
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, IndependentFilterTapsLeadWithFirstConsumer)
{
   enum Case { Reverse, Forward, Depends, Staged, Coherent, Barrier, OtherDim };
   for (unsigned mode = Reverse; mode <= OtherDim; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_index x = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_instr *samples[5];
      agx_index first = agx_null();
      for (unsigned i = 0; i < 5; ++i) {
         agx_index offset = mode == Depends && i == 4 ?
            first : agx_uniform(10 + 2 * i, AGX_SIZE_32);
         agx_index t = agx_fadd(b, x, offset);
         if (i == 0)
            first = t;
         agx_index coord = agx_fmul(b, t, x);
         if (mode == Barrier && i == 2)
            agx_device_store(b, x, agx_uniform(4, AGX_SIZE_64), x,
                             AGX_FORMAT_I32, 1, 0, false);
         samples[i] = agx_texture_sample_to(
            b, agx_vec_temp(b->shader, AGX_SIZE_32, 4), coord, agx_zero(),
            agx_zero(), agx_zero(), agx_zero(), agx_null(),
            mode == OtherDim ? AGX_DIM_2D : AGX_DIM_2D_ARRAY,
            AGX_LOD_MODE_AUTO_LOD, 15, false, false, false, AGX_GATHER_NONE,
            false);
      }
      samples[2]->agx3_tex_coord_stage = mode == Staged;
      samples[1]->coherent = mode == Coherent;
      for (unsigned i = 0; i < 5; ++i) {
         agx_instr *sample = samples[mode == Forward ? i : 4 - i];
         agx_instr *split = agx_split(b, 4, sample->dest[0]);
         for (unsigned j = 0; j < 4; ++j)
            split->dest[j] = agx_temp(b->shader, AGX_SIZE_32);
      }

      EXPECT_EQ(agx3_schedule_filter_taps(b->shader), mode == Reverse);
      EXPECT_FALSE(agx3_schedule_filter_taps(b->shader));
      unsigned k = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
            ASSERT_LT(k, 5u);
            EXPECT_EQ(I, samples[mode == Reverse ? 4 - k : k]);
            ++k;
         }
      }
      EXPECT_EQ(k, 5u);
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, MaterialScalePreservesTheLowWord)
{
   enum Case { Fold, Reverse, Shared, Sat, Smaller, Larger, Neg, Stage, Add };
   for (unsigned mode = Fold; mode <= Add; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      auto tmp = [&]() { return agx_temp(b->shader, AGX_SIZE_32); };
      agx_index x = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_instr *a = agx_iadd_to(b, tmp(), agx_zero(), x,
                                 mode == Reverse || mode == Larger ? 4 : 3);
      a->saturate = mode == Sat;
      a->agx3_tex_coord_stage = mode == Stage;
      agx_index z = tmp();
      agx_instr *c = agx_iadd_to(b, z, agx_immediate(mode == Add ? 1 : 0),
                                 a->dest[0],
                                 mode == Reverse || mode == Smaller ? 3 : 4);
      c->src[1].neg = mode == Neg;
      agx_export(b, z, 0);
      if (mode == Shared)
         agx_export(b, a->dest[0], 2);
      bool fold = mode == Fold || mode == Reverse;
      EXPECT_EQ(agx3_fold_material_scale(b->shader), fold);
      unsigned adds = 0, products = 0;
      agx_foreach_instr_global(b->shader, I) {
         adds += I->op == AGX_OPCODE_IADD;
         if (I->op == AGX_OPCODE_IMAD) {
            ++products;
            EXPECT_TRUE(agx_is_equiv(I->dest[0], z));
            EXPECT_TRUE(agx_is_equiv(I->src[0], x));
            EXPECT_TRUE(agx_is_equiv(I->src[1], agx_immediate(128)));
            EXPECT_TRUE(agx_is_equiv(I->src[2], agx_zero()));
            EXPECT_EQ(unsigned(I->shift), 0u);
         }
      }
      EXPECT_EQ(adds, fold ? 0u : 2u);
      EXPECT_EQ(products, fold ? 1u : 0u);
      EXPECT_FALSE(agx3_fold_material_scale(b->shader));
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, VertexSampleHidesWaitWithoutCrossingPhysicalHazards)
{
   enum Case { Good, ReadsResult, WritesResult, WritesCoord, Stage, Overwrite,
               Use, Output, NoClamp, Multi, Store };
   for (unsigned mode = Good; mode <= Store; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      auto r = [](unsigned n) { return agx_register(n, AGX_SIZE_32); };
      unsigned dst = mode == WritesResult ? 8 : mode == WritesCoord ? 4 : 16;
      agx_instr *mul =
         agx_fmul_to(b, r(dst), r(mode == ReadsResult ? 8 : 12), r(14));
      mul->agx3_tex_coord_stage = mode == Stage;
      agx_instr *prior = agx_fadd_to(b, r(mode == Overwrite ? 12 :
                                          mode == Output ? 16 : 20),
                                     r(mode == Use ? 16 : 22), r(24));
      if (mode == Store)
         agx_device_store(b, r(18), agx_uniform(4, AGX_SIZE_64), r(26),
                          AGX_FORMAT_I32, 1, 2, false);

      agx_index tex = r(8);
      tex.channels_m1 = mode == Multi;
      agx_instr *sample = agx_texture_sample_to(
         b, tex, r(4), agx_zero(), agx_zero(), agx_zero(), agx_zero(),
         agx_null(), AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, mode == Multi ? 3 : 1,
         false, false, false, AGX_GATHER_NONE, false);
      agx_instr *add = agx_fadd_to(b, r(8), r(8), agx_zero());
      add->saturate = mode != NoClamp;
      EXPECT_EQ(agx3_space_vertex_sample(b->shader), mode == Good);
      if (mode == Good) {
         EXPECT_EQ(prior->link.next, &sample->link);
         EXPECT_EQ(sample->link.next, &mul->link);
         EXPECT_EQ(mul->link.next, &add->link);
      }
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, VertexClampAndScaleKeepAllDependencies)
{
   enum Case { Good, LoadReads, LoadWrites, Coherent, Reads, Writes, ScaleReads,
               ScaleWrites, Uniform };
   for (unsigned mode = Good; mode <= Uniform; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      auto r = [](unsigned n) { return agx_register(n, AGX_SIZE_32); };
      agx_instr *sample = agx_texture_sample_to(
         b, r(8), r(4), agx_zero(), agx_zero(), agx_zero(), agx_zero(),
         agx_null(), AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 1,
         false, false, false, AGX_GATHER_NONE, false);
      agx_instr *add = agx_fadd_to(b, r(8), r(8), agx_zero());
      add->saturate = true;
      agx_instr *load = agx_device_load_to(
         b, r(mode == LoadWrites ? 8 : 16), agx_uniform(4, AGX_SIZE_64),
         r(mode == LoadReads ? 8 : 22), AGX_FORMAT_I32, 1, 2, mode == Coherent);
      agx_instr *scale = agx_fmul_to(b, r(18), r(8),
                                    mode == Uniform ? r(20) :
                                                      agx_uniform(6, AGX_SIZE_32));
      agx_instr *mul = agx_fmul_to(
         b, r(mode == Writes ? 8 : mode == ScaleWrites ? 18 : 24),
         r(mode == Reads ? 8 : mode == ScaleReads ? 18 : 26), r(28));
      bool move = mode != LoadReads && mode != LoadWrites && mode != Coherent;
      EXPECT_EQ(agx3_space_vertex_sample(b->shader), move);
      EXPECT_EQ(sample->link.next, move ? &load->link : &add->link);
      if (move) {
         EXPECT_EQ(add->link.next, &scale->link);
         EXPECT_EQ(load->link.next, mode == Good ? &mul->link : &add->link);
      }
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, FragmentFetchGroupUsesOnlyIndependentReadSlots)
{
   enum Case { Good, IndexWAR, IndexWAW, CoordRAW, TexWAR, TexWAW,
               Coherent, Ordered, Stage, Store, NoUse };
   for (unsigned mode = Good; mode <= NoUse; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      auto r = [](unsigned n) { return agx_register(n, AGX_SIZE_32); };
      auto fetch = [&](unsigned n, unsigned c, unsigned src) {
         agx_index dst = r(n);
         dst.channels_m1 = c - 1;
         return agx_texture_load_to(
            b, dst, r(src), agx_zero(), agx_zero(), agx_uniform(6, AGX_SIZE_64),
            agx_zero(), agx_null(), AGX_DIM_2D_ARRAY, AGX_LOD_MODE_LOD_MIN,
            (1u << c) - 1, false, false);
      };
      agx_instr *first = fetch(8, 1, mode == IndexWAR ? 24 : 4);
      fetch(10, 1, 4);
      fetch(12, 1, 4);
      agx_instr *wide = fetch(14, 3, 4);
      wide->agx3_tex_coords_staged = mode == Stage;
      agx_instr *index = agx_device_load_to(
         b, r(mode == IndexWAW ? 18 : 24), agx_uniform(4, AGX_SIZE_64),
         agx_immediate(60), AGX_FORMAT_I32, 1, 2, mode == Coherent);
      index->memory_can_reorder = mode != Ordered;
      agx_instr *add = agx_iadd_to(b, r(26), r(mode == NoUse ? 22 : 24),
                                   agx_immediate(4), 0);
      agx_iadd_to(b, r(28), r(mode == TexWAR ? 46 : 26), agx_zero(), 0);
      agx_iadd_to(b, r(30), r(28), agx_zero(), 0);
      agx_iadd_to(b, r(32), r(30), agx_zero(), 1);
      if (mode == Store)
         agx_device_store(b, r(12), agx_uniform(8, AGX_SIZE_64), r(32),
                          AGX_FORMAT_I32, 1, 2, false);
      agx_device_load_to(b, r(mode == TexWAW ? 44 : 34),
                         agx_uniform(8, AGX_SIZE_64), r(32),
                         AGX_FORMAT_I32, 1, 2, false)->memory_can_reorder = true;
      agx_instr *urgent = fetch(40, 4, mode == CoordRAW ? 30 : 4);
      EXPECT_EQ(agx3_space_fetch_groups(b->shader), mode == Good);
      if (mode == Good) {
         EXPECT_EQ(index->link.next, &first->link);
         EXPECT_EQ(urgent->link.next, &wide->link);
         EXPECT_EQ(wide->link.next, &add->link);
         EXPECT_FALSE(agx3_space_fetch_groups(b->shader));
      } else {
         EXPECT_EQ(wide->link.next, &index->link);
      }
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, VolumeWriteJoinsAtLastCommonEdge)
{
   enum Case { Good, Set, Base, Coord, Level, Type, Coherent, Volatile,
               OtherDimension, FollowingInstruction, OneArm };
   for (unsigned mode = Good; mode <= OneArm; ++mode) {
      SCOPED_TRACE(mode);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "volume_write");
      b.shader->info.internal = false;
      nir_def *id = nir_load_global_invocation_id(&b, 32);
      nir_def *x = nir_channel(&b, id, 0);
      nir_def *y = nir_channel(&b, id, 1);
      nir_def *z = nir_channel(&b, id, 2);
      auto write = [&](bool second) {
         nir_def *p = nir_load_preamble(&b, 1, 32,
                                       .base = second && mode == Base ? 4 : 2);
         nir_def *img = nir_bindless_image_agx(
            &b, p, .desc_set = second && mode == Set ? 8u : 4u);
         nir_def *xyz = nir_vec4(&b, x, y, second && mode == Coord ? y : z,
                                 nir_undef(&b, 1, 32));
         nir_def *zero = nir_imm_intN_t(&b, 0, 16);
         nir_def *level = second && mode == Level ? nir_imm_intN_t(&b, 1, 16)
                                                  : zero;
         nir_def *value = nir_imm_vec4(&b, second ? 0 : 1, 2, 3, 4);
         enum gl_access_qualifier access =
            mode == Coherent ? ACCESS_COHERENT :
            mode == Volatile ? ACCESS_VOLATILE : ACCESS_NON_READABLE;
         nir_intrinsic_instr *st = nir_bindless_image_store(
            &b, img, xyz, zero, value, level,
            .image_dim = mode == OtherDimension ? GLSL_SAMPLER_DIM_2D
                                                : GLSL_SAMPLER_DIM_3D,
            .src_type = second && mode == Type ? nir_type_uint32
                                               : nir_type_float32);
         nir_intrinsic_set_access(st, access);
         return st;
      };
      nir_if *nif = nir_push_if(&b, nir_ieq_imm(&b, x, 0));
      nir_intrinsic_instr *store = write(false);
      if (mode == FollowingInstruction)
         nir_iadd_imm(&b, y, 1);
      nir_push_else(&b, nif);
      if (mode != OneArm)
         write(true);
      nir_pop_if(&b, nif);
      nir_intrinsic_instr *fence = nir_barrier(
         &b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
         .memory_semantics = NIR_MEMORY_ACQ_REL,
         .memory_modes = nir_var_mem_shared);
      EXPECT_EQ(agx_nir_join_volume_writes(b.shader), mode == Good);
      if (mode == Good) {
         EXPECT_EQ(nir_instr_next(&store->instr), &fence->instr);
         unsigned count = 0;
         nir_foreach_phi (phi, fence->instr.block) {
            EXPECT_EQ(phi->def.num_components, 1);
            ++count;
         }
         EXPECT_EQ(count, 4u);
         nir_validate_shader(b.shader, "joined volume");
         EXPECT_FALSE(agx_nir_join_volume_writes(b.shader));
      } else {
         EXPECT_EQ(store->instr.block, nir_if_last_then_block(nif));
      }
      ralloc_free(b.shader);
   }
}

TEST(ShaderProfile, ShareOnlyMatchingExplicitRaySamples)
{
   enum Case { Good, Preamble, Arithmetic, FpMode, Lod, Source, Index,
               NonUniform, Short, OtherOp, Extra };
   for (unsigned mode = Good; mode <= Extra; ++mode) {
      SCOPED_TRACE(mode);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "ray_prefix");
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *u = nir_u2f32(&b, lane);
      nir_def *v = nir_fneg(&b, u);
      nir_def *lod = nir_imm_float(&b, 0);
      nir_def *value = lod;
      for (unsigned step = 0; step < 3; ++step) {
         auto arm = [&](bool other) {
            nir_def *base = nir_load_preamble(
               &b, 1, 32, .base = other && mode == Preamble ? 8 : 4);
            nir_def *x = base;
            if (other && mode == Extra)
               nir_load_local_invocation_index(&b);
            for (unsigned j = 0; j < (mode == Short ? 2u : 12u); ++j) {
               x = other && mode == Arithmetic && j == 7
                      ? nir_fmul(&b, x, u)
                      : nir_fadd(&b, x, u);
               if (other && mode == FpMode && j == 5)
                  nir_def_as_alu(x)->fp_math_ctrl ^= nir_fp_exact;
            }

            nir_def *uv = nir_vec2(&b, x, other && mode == Source ? u : v);
            nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
            tex->op = mode == OtherOp ? nir_texop_txb : nir_texop_txl;
            tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
            tex->dest_type = nir_type_float32;
            tex->coord_components = 2;
            tex->texture_index = other && mode == Index ? 1 : 0;
            tex->texture_non_uniform = mode == NonUniform;
            tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
            tex->src[1] = nir_tex_src_for_ssa(
               mode == OtherOp ? nir_tex_src_bias : nir_tex_src_lod,
               other && mode == Lod ? u : lod);
            nir_def_init(&tex->instr, &tex->def, 4, 32);
            nir_builder_instr_insert(&b, &tex->instr);
            return nir_channel(&b, &tex->def, other ? 0 : 1);
         };
         nir_if *nif = nir_push_if(&b, nir_ieq_imm(&b, lane, step));
         nir_def *a = arm(false);
         nir_push_else(&b, nif);
         nir_def *d = arm(true);
         nir_pop_if(&b, nif);
         value = nir_fadd(&b, value, nir_if_phi(&b, a, d));
      }
      nir_store_global(&b, value, nir_imm_int64(&b, 4096), .align_mul = 4);
      EXPECT_EQ(agx_share_ray_fetches(b.shader), mode == Good);
      unsigned samples = 0, bases = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(I, block) {
            samples += I->type == nir_instr_type_tex;
            bases += I->type == nir_instr_type_intrinsic &&
                     nir_instr_as_intrinsic(I)->intrinsic ==
                        nir_intrinsic_load_preamble;
         }
      }
      EXPECT_EQ(samples, mode == Good ? 4u : 6u);
      EXPECT_EQ(bases, mode == Good ? 3u : 6u);
      if (mode == Good)
         nir_validate_shader(b.shader, "common ray fetch");
      ralloc_free(b.shader);
   }
}

TEST(ShaderProfile, VertexCountAndIndependentReads)
{
   enum Case { Good, DependentRead, UnsafeRead, DependentLimit, SingleLoop,
               NonEmptyElse, CountsOnly, Multiple, NotFetch };
   for (unsigned mode = Good; mode <= NotFetch; ++mode) {
      SCOPED_TRACE(mode);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vertex_counts");
      nir_def *id = nir_load_vertex_id(&b);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *base = nir_imm_int64(&b, 4096);
      nir_block *entry = nir_def_instr(id)->block;
      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, id, 0));
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = mode == NotFetch ? nir_texop_txl : nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_uint32;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_vec2(&b, id, id));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, zero);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_def *hit = nir_channel(&b, &tex->def, 0);
      nir_push_else(&b, nif);
      if (mode == NonEmptyElse)
         nir_load_vertex_id(&b);
      nir_pop_if(&b, nif);
      nir_def *val = nir_if_phi(&b, hit, zero);
      nir_block *merge = nir_def_instr(val)->block;
      nir_def *reads[3];
      for (unsigned i = 0; i < 3; ++i) {
         nir_def *index = mode == DependentRead && i == 2 ? val : id;
         reads[i] = nir_load_constant_agx(
            &b, 1, 32, base, nir_iadd_imm(&b, index, i + 1),
            .access = (enum gl_access_qualifier)(
               mode == UnsafeRead && i == 2 ? 0 : ACCESS_CAN_SPECULATE),
            .format = PIPE_FORMAT_R32_UINT);
      }

      nir_def *cap[5];
      unsigned loops = mode == SingleLoop ? 1 : mode == Multiple ? 5 : 2;
      for (unsigned i = 0; i < loops; ++i) {
         nir_loop *loop = nir_push_loop(&b);
         nir_def *n = mode == DependentLimit ? nir_load_vertex_id(&b) : reads[2];
         cap[i] = nir_umin(&b, nir_iand_imm(&b, n, ~3u), nir_imm_int(&b, 4096));
         nir_jump(&b, nir_jump_break);
         nir_pop_loop(&b, loop);
      }
      bool early = mode == Good || mode == Multiple;
      bool changed = early || mode == DependentRead || mode == UnsafeRead ||
                     mode == CountsOnly;
      EXPECT_EQ(agx_vertex_loop_setup(b.shader, mode != CountsOnly), changed);
      for (auto *r : reads)
         EXPECT_EQ(nir_def_instr(r)->block, early ? entry : merge);
      for (unsigned i = 0; i < loops; ++i)
         EXPECT_EQ(nir_def_instr(cap[i])->block == merge, changed);
      EXPECT_EQ(tex->instr.block, nir_if_first_then_block(nif));
      EXPECT_FALSE(agx_vertex_loop_setup(b.shader, mode != CountsOnly));
      nir_validate_shader(b.shader, "vertex record counts");
      ralloc_free(b.shader);
   }
}

TEST(ShaderProfile, FogInputsRequireIdenticalReadsAndPrivateSlots)
{
   enum Case { Good, NoRoom, ReadOverlap, WriteOverlap, LoadOffset,
               OtherRoot, OtherDescriptor, Swizzle, WrongGuard, Volatile };
   for (unsigned mode = Good; mode <= Volatile; ++mode) {
      SCOPED_TRACE(mode);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fog_inputs");
      nir_function *fn = nir_function_create(b.shader, "preamble");
      b.impl->preamble = fn;
      fn->is_preamble = true;
      nir_builder p = nir_builder_at(nir_before_impl(nir_function_impl_create(fn)));
      auto load = [&](nir_builder *q, unsigned n, unsigned off) {
         bool pre = q == &p;
         return nir_load_constant_agx(
            q, n, 32, nir_load_preamble(q, 1, 64,
               .base = (int)(pre && mode == OtherRoot ? 4 : 0)),
            nir_imm_int(q, off),
            .access = (enum gl_access_qualifier)(
               ACCESS_CAN_SPECULATE | (pre ? ACCESS_IS_SPECULATED : 0) |
               (mode == Volatile ? ACCESS_VOLATILE : 0)),
            .base = 2, .format = PIPE_FORMAT_R32_UINT);
      };
      load(&p, 4, mode == OtherDescriptor ? 8 : 7);
      load(&p, 3, mode == LoadOffset ? 9 : 5);
      nir_def *d = load(&b, 4, 7);
      nir_def *ok = nir_ult(&b, nir_imm_int(&b, 192),
                            nir_channel(&b, d, mode == Swizzle ? 3 : 2));
      nir_def *lo = nir_bcsel(&b, ok, nir_channel(&b, d, 0), nir_imm_int(&b, 0));
      nir_def *hi = nir_bcsel(&b, ok, nir_channel(&b, d, 1),
                              nir_imm_int(&b, mode == WrongGuard ? 0 : 1));
      nir_def *address = nir_pack_64_2x32_split(&b, lo, hi);
      for (unsigned i = 0; i < 4; ++i)
         nir_load_constant_agx(&b, 4, 32, address, nir_imm_int(&b, i),
                               .format = PIPE_FORMAT_R32_UINT);
      load(&b, 3, 5);
      nir_load_preamble(&b, 1, 32, .base = 10);
      if (mode == ReadOverlap)
         nir_load_preamble(&b, 1, 16, .base = 13);
      if (mode == WriteOverlap)
         nir_store_preamble(&p, nir_imm_int(&p, 1), .base = 16);
      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      nir_divergence_analysis(b.shader);
      EXPECT_EQ(agx_reuse_fog_inputs(b.shader, 8, mode == NoRoom ? 16 : 20),
                mode == Good);
      if (mode == Good)
         nir_validate_shader(b.shader, "shared fog inputs");
      ralloc_free(b.shader);
   }
}

/* G18G (AGX3D) packs and transcodes both agx3_fold_bounded_stride()
 * (lddev with total_shift=4, f75=4 -> f87=2) and agx3_fold_material_scale()
 * (imadd32 with 8-bit immediate 128 and no addend) without refusal. */
TEST(ShaderProfile, G18GBoundedStrideAndMaterialScaleTranscodeToAgx3d)
{
   /* 1. Folded bounded vertex stride: lddev f75=4 -> agx3d f87=2. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      ctx->key = &key;
      ctx->out = rzalloc(mem, agx_shader_info);
      ctx->stage = MESA_SHADER_VERTEX;
      ctx->nir = rzalloc(mem, nir_shader);
      ctx->nir->info.stage = MESA_SHADER_VERTEX;

      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index partial = agx_temp(ctx, AGX_SIZE_32);
      agx_iadd_to(b, partial, agx_zero(), x, 1);
      agx_index offset = agx_temp(ctx, AGX_SIZE_32);
      agx_instr *shift = agx_iadd_to(b, offset, agx_zero(), partial, 4);
      shift->bounded_stride = true;

      agx_index loaded = agx_temp(ctx, AGX_SIZE_32);
      agx_instr *load = agx_device_load_to(
         b, loaded, agx_uniform(0, AGX_SIZE_64), agx_abs(offset),
         AGX_FORMAT_I32, 1, 0, false);
      load->memory_index_is_bytes = true;
      load->memory_byte_offset = 0;

      agx_device_store(b, loaded, agx_uniform(4, AGX_SIZE_64), agx_zero(),
                       AGX_FORMAT_I32, 1, 0, false);
      agx_stop(b);

      ASSERT_EQ(agx3_fold_bounded_stride(ctx), 1u);
      EXPECT_FALSE(load->memory_index_is_bytes);
      EXPECT_EQ(unsigned(load->shift), 2u);

      agx_compute_liveness(ctx);
      agx_ra(ctx);
      ASSERT_FALSE(ctx->ra_failed);
      agx_lower_pseudo(ctx);
      agx_opt_register_cache(ctx);

      struct util_dynarray bin = UTIL_DYNARRAY_INIT;
      ASSERT_TRUE(agx3_pack_program(ctx, &bin));
      const char *why = NULL;
      unsigned fail_off = 0;
      EXPECT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &fail_off))
         << (why ? why : "") << " at +0x" << std::hex << fail_off;
      util_dynarray_fini(&bin);
      ralloc_free(mem);
   }

   /* 2. Folded material scale: imad x, #128, #0 -> agx3d imadd32. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      ctx->key = &key;
      ctx->out = rzalloc(mem, agx_shader_info);
      ctx->stage = MESA_SHADER_FRAGMENT;
      ctx->nir = rzalloc(mem, nir_shader);
      ctx->nir->info.stage = MESA_SHADER_FRAGMENT;

      agx_index x = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_index mid = agx_temp(ctx, AGX_SIZE_32);
      agx_iadd_to(b, mid, agx_zero(), x, 3);
      agx_index scaled = agx_temp(ctx, AGX_SIZE_32);
      agx_iadd_to(b, scaled, agx_zero(), mid, 4);
      agx_device_store(b, scaled, agx_uniform(0, AGX_SIZE_64), agx_zero(),
                       AGX_FORMAT_I32, 1, 0, false);
      agx_stop(b);

      ASSERT_TRUE(agx3_fold_material_scale(ctx));

      agx_compute_liveness(ctx);
      agx_ra(ctx);
      ASSERT_FALSE(ctx->ra_failed);
      agx_lower_pseudo(ctx);
      agx_opt_register_cache(ctx);

      struct util_dynarray bin = UTIL_DYNARRAY_INIT;
      ASSERT_TRUE(agx3_pack_program(ctx, &bin));
      const char *why = NULL;
      unsigned fail_off = 0;
      EXPECT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &fail_off))
         << (why ? why : "") << " at +0x" << std::hex << fail_off;
      util_dynarray_fini(&bin);
      ralloc_free(mem);
   }
}

/* End-to-end G18G compile covering unlocked pure-NIR passes: compute math,
 * uniform affine bcsel, late bcsel_guard, and tail-merge-if. */
TEST(ShaderProfile, G18GEndToEndParityNirPassesCompileCleanly)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "g18g_parity_nir");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *u_cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *u_a = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *u_b = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *lid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *x = nir_u2f32(&b, lid);

   /* Uniform affine bcsel + redundant nested bcsel_guard. */
   nir_def *aff = nir_bcsel(&b, u_cond, x, nir_ffma(&b, x, u_a, u_b));
   nir_def *c = nir_ult_imm(&b, lid, 16);
   nir_def *s1 = nir_bcsel(&b, c, aff, nir_fadd_imm(&b, x, 1.0f));
   nir_def *s2 = nir_bcsel(&b, c, nir_fmul_imm(&b, s1, 2.0f), x);

   /* Structurally isomorphic if/else suffix for tail_merge_if. */
   nir_push_if(&b, c);
   nir_def *t0 = nir_fadd(&b, s2, u_a);
   for (unsigned i = 0; i < 16; ++i)
      t0 = nir_ffma(&b, t0, u_a, u_b);
   nir_store_global(&b, t0, base, .align_mul = 4);
   nir_push_else(&b, NULL);
   nir_def *e0 = nir_fadd(&b, x, u_b);
   for (unsigned i = 0; i < 16; ++i)
      e0 = nir_ffma(&b, e0, u_a, u_b);
   nir_store_global(&b, e0, base, .align_mul = 4);
   nir_pop_if(&b, NULL);

   agx_preprocess_nir_native(b.shader, AGX_CHIP_G18G);

   struct agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   key.no_preamble = true;
   key.reserved_preamble = 16;
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_NE(part.binary, nullptr);
   EXPECT_GT(part.info.binary_size, 0u);
   free(part.binary);
   ralloc_free(b.shader);
}

TEST(ShaderProfile, HoistMatmadLoadsPingPongAndAddrSlice)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);

   auto reg16 = [](unsigned n, unsigned chans) {
      agx_index r = agx_register(n, AGX_SIZE_16);
      r.channels_m1 = chans - 1;
      return r;
   };
   auto reg32 = [](unsigned n, unsigned chans) {
      agx_index r = agx_register(n, AGX_SIZE_32);
      r.channels_m1 = chans - 1;
      return r;
   };

   agx_index base = reg32(32, 2);
   agx_index idx = agx_register(36, AGX_SIZE_32);
   agx_index laddr = agx_register(38, AGX_SIZE_16);
   agx_index acc = reg32(56, 8); /* halves 56..71 */

   /* Step 0 feeds matmad0 via halves 40..55. */
   agx_index a0 = reg16(40, 8);
   agx_index b0 = reg16(48, 8);
   agx_instr *m0 = agx_matmad16_agx3_to(
      b, acc, a0, b0, agx_null(),
      AGX3_MATRIX_INPUT_F16 | AGX3_MATRIX_ZERO_ACCUM);

   /* Step 1 computes an address in r34, loads into disjoint halves 72..87,
    * and feeds matmad1. Both the address ALU, device_load, and companion
    * local_load should hoist ahead of m0 in order. */
   agx_instr *addr1 = agx_iadd_to(b, agx_register(34, AGX_SIZE_32), idx,
                                  agx_immediate(32), 0);
   agx_instr *dev1 = agx_device_load_to(b, reg16(72, 4), base,
                                        agx_register(34, AGX_SIZE_32),
                                        AGX_FORMAT_I16, 0xf, 0, false);
   agx_instr *loc1 = agx_local_load_to(b, reg16(80, 4), agx_immediate(32),
                                       laddr, AGX_FORMAT_I16, 0xf);
   agx_instr *m1 = agx_matmad16_agx3_to(b, acc, reg16(72, 8), reg16(80, 8), acc,
                                        AGX3_MATRIX_INPUT_F16);

   EXPECT_TRUE(agx3_hoist_matmad_loads(b->shader));
   EXPECT_EQ(addr1->link.next, &dev1->link);
   EXPECT_EQ(dev1->link.next, &loc1->link);
   EXPECT_EQ(loc1->link.next, &m0->link);
   EXPECT_EQ(m0->link.next, &m1->link);
   ralloc_free(mem);
}

TEST(ShaderProfile, HoistMatmadLoadsPairwiseTwoBankCooldown)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);

   auto reg16 = [](unsigned n, unsigned chans) {
      agx_index r = agx_register(n, AGX_SIZE_16);
      r.channels_m1 = chans - 1;
      return r;
   };
   auto reg32 = [](unsigned n, unsigned chans) {
      agx_index r = agx_register(n, AGX_SIZE_32);
      r.channels_m1 = chans - 1;
      return r;
   };

   agx_index base = reg32(32, 2);
   agx_index idx = agx_register(36, AGX_SIZE_32);
   agx_index acc = reg32(88, 8); /* halves 88..103 */
   agx_index bankA = reg16(40, 8);
   agx_index bankB = reg16(56, 8);
   agx_index qA = reg16(48, 8);
   agx_index qB = reg16(64, 8);

   /* 2-bank ping-pong loop: A -> B -> A -> B.
    * Step 1 (B) hoists before M0. Step 2 (A) must NOT hoist before M1 because
    * M0's source bank A is still cooling. Once unhoisted Step 2's device_load
    * separates M1 from M2, Step 3 (B) hoists before M2 for pairwise batching. */
   agx_instr *dev0 = agx_device_load_to(b, reg16(40, 4), base, idx,
                                        AGX_FORMAT_I16, 0xf, 0, false);
   agx_instr *m0 = agx_matmad16_agx3_to(
      b, acc, bankA, qA, agx_null(),
      AGX3_MATRIX_INPUT_F16 | AGX3_MATRIX_ZERO_ACCUM);
   agx_instr *dev1 = agx_device_load_to(b, reg16(56, 4), base, idx,
                                        AGX_FORMAT_I16, 0xf, 0, false);
   agx_instr *m1 = agx_matmad16_agx3_to(b, acc, bankB, qB, acc,
                                        AGX3_MATRIX_INPUT_F16);
   agx_instr *dev2 = agx_device_load_to(b, reg16(40, 4), base, idx,
                                        AGX_FORMAT_I16, 0xf, 0, false);
   agx_instr *m2 = agx_matmad16_agx3_to(b, acc, bankA, qA, acc,
                                        AGX3_MATRIX_INPUT_F16);
   agx_instr *dev3 = agx_device_load_to(b, reg16(56, 4), base, idx,
                                        AGX_FORMAT_I16, 0xf, 0, false);
   agx_instr *m3 = agx_matmad16_agx3_to(b, acc, bankB, qB, acc,
                                        AGX3_MATRIX_INPUT_F16);

   EXPECT_TRUE(agx3_hoist_matmad_loads(b->shader));
   EXPECT_EQ(dev0->link.next, &dev1->link);
   EXPECT_EQ(dev1->link.next, &m0->link);
   EXPECT_EQ(m0->link.next, &m1->link);
   EXPECT_EQ(m1->link.next, &dev2->link);
   EXPECT_EQ(dev2->link.next, &dev3->link);
   EXPECT_EQ(dev3->link.next, &m2->link);
   EXPECT_EQ(m2->link.next, &m3->link);
   ralloc_free(mem);
}

TEST(ShaderProfile, HoistMatmadLoadsNegativeGuards)
{
   enum Case {
      ExposesOwnCooldown,
      LocalOnlyNoDeviceLoad,
      CoherentDeviceLoad,
      AddrAluWarOnMatmad,
      DeviceLoadWritesAccum,
      BarrierBlocksHoist,
      StoreBlocksHoist,
      TouchesR0l,
   };

   for (unsigned c = ExposesOwnCooldown; c <= TouchesR0l; ++c) {
      SCOPED_TRACE(c);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);

      auto reg16 = [](unsigned n, unsigned chans) {
         agx_index r = agx_register(n, AGX_SIZE_16);
         r.channels_m1 = chans - 1;
         return r;
      };
      auto reg32 = [](unsigned n, unsigned chans) {
         agx_index r = agx_register(n, AGX_SIZE_32);
         r.channels_m1 = chans - 1;
         return r;
      };

      agx_index base = reg32(32, 2);
      agx_index idx = agx_register(36, AGX_SIZE_32);
      agx_index laddr = agx_register(38, AGX_SIZE_16);
      agx_index acc = reg32(56, 8); /* halves 56..71 */

      agx_instr *m0 = agx_matmad16_agx3_to(
         b, acc, reg16(40, 8), reg16(48, 8), agx_null(),
         AGX3_MATRIX_INPUT_F16 | AGX3_MATRIX_ZERO_ACCUM);

      switch (c) {
      case ExposesOwnCooldown:
         /* Hoisting dev1 (halves 72..75) would expose m0 directly to loc1
          * overwriting m0's own source bank (halves 40..43). */
         agx_device_load_to(b, reg16(72, 4), base, idx, AGX_FORMAT_I16, 0xf, 0,
                            false);
         agx_local_load_to(b, reg16(40, 4), agx_immediate(32), laddr,
                           AGX_FORMAT_I16, 0xf);
         break;
      case LocalOnlyNoDeviceLoad:
         /* MUL_MAT-style local_load-only loop must be left untouched. */
         agx_local_load_to(b, reg16(72, 4), agx_immediate(32), laddr,
                           AGX_FORMAT_I16, 0xf);
         break;
      case CoherentDeviceLoad:
         agx_device_load_to(b, reg16(72, 4), base, idx, AGX_FORMAT_I16, 0xf, 0,
                            true);
         break;
      case AddrAluWarOnMatmad:
         /* Address ALU overwrites halves 40..41 (part of m0->src[0]). */
         agx_iadd_to(b, agx_register(40, AGX_SIZE_32), idx, agx_immediate(32),
                     0);
         agx_device_load_to(b, reg16(72, 4), base,
                            agx_register(40, AGX_SIZE_32), AGX_FORMAT_I16, 0xf,
                            0, false);
         break;
      case DeviceLoadWritesAccum:
         /* Destination overlaps m0's accumulator halves 56..71. */
         agx_device_load_to(b, reg16(60, 4), base, idx, AGX_FORMAT_I16, 0xf, 0,
                            false);
         break;
      case BarrierBlocksHoist:
         agx_scoped_barrier_agx3(b, 0x1);
         agx_device_load_to(b, reg16(72, 4), base, idx, AGX_FORMAT_I16, 0xf, 0,
                            false);
         break;
      case StoreBlocksHoist:
         agx_device_store(b, idx, base, idx, AGX_FORMAT_I32, 0x1, 0, false);
         agx_device_load_to(b, reg16(72, 4), base, idx, AGX_FORMAT_I16, 0xf, 0,
                            false);
         break;
      case TouchesR0l:
         agx_device_load_to(b, reg16(0, 4), base, idx, AGX_FORMAT_I16, 0xf, 0,
                            false);
         break;
      }

      EXPECT_FALSE(agx3_hoist_matmad_loads(b->shader));
      agx_block *blk = agx_start_block(b->shader);
      EXPECT_EQ(agx_first_instr(blk), m0);
      ralloc_free(mem);
   }
}
