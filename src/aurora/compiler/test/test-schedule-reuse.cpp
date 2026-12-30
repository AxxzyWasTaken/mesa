/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <string>
#include <vector>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
}

#include <gtest/gtest.h>

/* The backend compiles a shader many times, and trials that differ only in how
 * they hoist loads share one scheduled program. These tests pin what that
 * relies on: scheduling ignores the hoisting parameters, and a clone of a
 * scheduled program hoists like the original. */

static std::string
print_program(const agx_context *ctx)
{
   char *text = NULL;
   size_t size = 0;
   FILE *fp = open_memstream(&text, &size);
   agx_print_shader(ctx, fp);
   fclose(fp);
   std::string result(text, size);
   free(text);
   return result;
}

struct isa {
   const char *name;
   enum agx_isa_encoding encoding;
   enum agx_chip chip;
};

static const struct isa isas[] = {
   {"G13G", AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G},
   {"G16G", AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G},
   {"G17P", AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P},
   {"G17S", AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S},
};

class ScheduleReuse : public testing::Test {
 protected:
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};

   ~ScheduleReuse()
   {
      ralloc_free(mem);
   }

   /* Loads that each feed the arithmetic right below them, in a loop, with
    * other values live across it. There are too many for the scheduler to move
    * them all, so every target leaves some to agx_hoist_loads(). */
   agx_context *build(mesa_shader_stage stage, const struct isa &isa)
   {
      key = {};
      key.dev.encoding = isa.encoding;
      key.dev.chip = isa.chip;

      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      ctx->key = &key;
      ctx->out = rzalloc(mem, agx_shader_info);
      ctx->stage = stage;
      ctx->nir = rzalloc(mem, nir_shader);
      ctx->nir->info.stage = stage;
      ctx->nir->info.workgroup_size[0] = 64;
      ctx->nir->info.workgroup_size[1] = 1;
      ctx->nir->info.workgroup_size[2] = 1;

      agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
      agx_block *body = agx_test_block(ctx);
      agx_block *exit = agx_test_block(ctx);
      body->loop_header = true;
      agx_block_add_successor(entry, body);
      agx_block_add_successor(body, body);
      agx_block_add_successor(body, exit);

      b->cursor = agx_after_block(entry);
      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      std::vector<agx_index> held;
      for (unsigned i = 0; i < 12; ++i)
         held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

      b->cursor = agx_after_block(body);
      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 24; ++i) {
         agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         agx_device_load_to(b, v, base, agx_immediate(i * 4), AGX_FORMAT_I32,
                            0xf, 0, false);
         agx_instr *split = agx_split(b, 4, v);
         for (unsigned c = 0; c < 4; ++c)
            split->dest[c] = agx_temp(ctx, AGX_SIZE_32);
         for (unsigned c = 0; c < 4; ++c)
            acc = agx_ffma(b, split->dest[c], held[(i + c) % 12], acc);
      }
      agx_unit_test(b, acc);

      b->cursor = agx_after_block(exit);
      agx_index out = held[0];
      for (unsigned i = 1; i < held.size(); ++i)
         out = agx_fadd(b, out, held[i]);
      agx_unit_test(b, out);

      agx_validate(ctx, "built");
      return ctx;
   }

   static void schedule(agx_context *ctx)
   {
      agx_schedule_before_hoist(ctx);
      agx_validate(ctx, "scheduled");
   }
};

static const struct {
   unsigned window, ra_cap;
} hoists[] = {
   {0, 0}, {16, 0}, {48, 64}, {128, 96}, {128, AGX_HOIST_RA_CAP_TIER},
};

static const mesa_shader_stage stages[] = {
   MESA_SHADER_VERTEX,
   MESA_SHADER_FRAGMENT,
   MESA_SHADER_COMPUTE,
};

TEST_F(ScheduleReuse, SchedulingIgnoresHoistWindow)
{
   for (const auto &isa : isas) {
      for (mesa_shader_stage stage : stages) {
         SCOPED_TRACE(testing::Message() << isa.name << " stage " << stage);
         agx_context *ref = build(stage, isa);
         schedule(ref);
         const std::string expected = print_program(ref);

         for (const auto &h : hoists) {
            agx_context *ctx = build(stage, isa);
            ctx->m5_hoist_window = h.window;
            schedule(ctx);
            EXPECT_EQ(print_program(ctx), expected) << "window " << h.window;
         }
      }
   }
}

TEST_F(ScheduleReuse, CloneHoistsLikeOriginal)
{
   for (const auto &isa : isas) {
      for (mesa_shader_stage stage : stages) {
         agx_context *shared = build(stage, isa);
         schedule(shared);
         const std::string scheduled = print_program(shared);

         for (const auto &h : hoists) {
            SCOPED_TRACE(testing::Message()
                         << isa.name << " stage " << stage << " window "
                         << h.window << " cap " << h.ra_cap);

            agx_context *own = build(stage, isa);
            schedule(own);
            agx_context *clone =
               agx_clone_pre_ilp_ctx(shared, shared->nir, &key, shared->out);
            ASSERT_NE(clone, nullptr);

            for (agx_context *ctx : {own, clone}) {
               ctx->m5_hoist_window = h.window;
               if (h.ra_cap)
                  ctx->m5_hoist_ra_cap = h.ra_cap;
               agx_hoist_loads(ctx);
               agx_order_sample_consumers(ctx);
               agx_validate(ctx, "hoisted");
            }

            const std::string result = print_program(clone);
            EXPECT_EQ(result, print_program(own));
            EXPECT_EQ(clone->m5_hoist_max_dist, own->m5_hoist_max_dist);
            EXPECT_NE(result, scheduled) << "nothing was hoisted";
            ralloc_free(clone);

            /* Trials must leave the shared program alone. */
            EXPECT_EQ(print_program(shared), scheduled);
         }
      }
   }
}

TEST_F(ScheduleReuse, VertexDenseSampleCapDoesNotCollide)
{
   agx_context *ctx = build(MESA_SHADER_VERTEX, isas[3]);
   struct agx_pre_ilp_snapshot snap = {};
   snap.ctx = agx_clone_pre_ilp_ctx(ctx, ctx->nir, NULL, NULL);
   ASSERT_NE(snap.ctx, nullptr);
   snap.keep_schedules = true;
   snap.sched =
      rzalloc_array(snap.ctx, struct agx_sched_snapshot, AGX_SCHED_SNAPSHOTS);

   const struct agx_sched_params p_base = agx_make_sched_params(
      MESA_SHADER_VERTEX, 0, AGX_SAMPLED_CAP_OFF, 0, 0, 104, false,
      agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT, 0, 0, 0, 128, true);
   const struct agx_sched_params p_dcap104 = agx_make_sched_params(
      MESA_SHADER_VERTEX, 0, AGX_SAMPLED_CAP_OFF, 0, 0, 104, false,
      agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT, 0, 0, 104, 128, true);
   const struct agx_sched_params p_dcap96 = agx_make_sched_params(
      MESA_SHADER_VERTEX, 0, AGX_SAMPLED_CAP_OFF, 0, 0, 104, false,
      agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT, 0, 0, 96, 128, true);

   agx_save_sched_snapshot(&snap, &p_base, ctx, ctx->nir);
   const struct agx_sched_snapshot *hit_base =
      agx_find_sched_snapshot(&snap, &p_base);
   ASSERT_NE(hit_base, nullptr);
   EXPECT_EQ(agx_find_sched_snapshot(&snap, &p_dcap104), nullptr);
   EXPECT_EQ(agx_find_sched_snapshot(&snap, &p_dcap96), nullptr);

   agx_save_sched_snapshot(&snap, &p_dcap104, ctx, ctx->nir);
   const struct agx_sched_snapshot *hit_104 =
      agx_find_sched_snapshot(&snap, &p_dcap104);
   ASSERT_NE(hit_104, nullptr);
   EXPECT_NE(hit_104, hit_base);
   EXPECT_EQ(agx_find_sched_snapshot(&snap, &p_base), hit_base);
   EXPECT_EQ(agx_find_sched_snapshot(&snap, &p_dcap96), nullptr);

   ralloc_free(snap.ctx);
}

TEST_F(ScheduleReuse, FragmentRegisterBudgetDoesNotCollide)
{
   agx_context *ctx = build(MESA_SHADER_FRAGMENT, isas[3]);
   struct agx_pre_ilp_snapshot snap = {};
   snap.ctx = agx_clone_pre_ilp_ctx(ctx, ctx->nir, NULL, NULL);
   ASSERT_NE(snap.ctx, nullptr);
   snap.keep_schedules = true;
   snap.sched =
      rzalloc_array(snap.ctx, struct agx_sched_snapshot, AGX_SCHED_SNAPSHOTS);

   const struct agx_sched_params p_base = agx_make_sched_params(
      MESA_SHADER_FRAGMENT, 0, AGX_SAMPLED_CAP_OFF, 0, 0, 0, false,
      agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT, 0, 0, 0, 128, false);
   const struct agx_sched_params p_b192 = agx_make_sched_params(
      MESA_SHADER_FRAGMENT, 0, AGX_SAMPLED_CAP_OFF, 0, 192, 0, false,
      agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT, 0, 0, 0, 128, false);
   const struct agx_sched_params p_b184 = agx_make_sched_params(
      MESA_SHADER_FRAGMENT, 0, AGX_SAMPLED_CAP_OFF, 0, 184, 0, false,
      agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT, 0, 0, 0, 128, false);

   agx_save_sched_snapshot(&snap, &p_base, ctx, ctx->nir);
   const struct agx_sched_snapshot *hit_base =
      agx_find_sched_snapshot(&snap, &p_base);
   ASSERT_NE(hit_base, nullptr);
   EXPECT_EQ(agx_find_sched_snapshot(&snap, &p_b192), nullptr);
   EXPECT_EQ(agx_find_sched_snapshot(&snap, &p_b184), nullptr);

   agx_save_sched_snapshot(&snap, &p_b192, ctx, ctx->nir);
   const struct agx_sched_snapshot *hit_192 =
      agx_find_sched_snapshot(&snap, &p_b192);
   ASSERT_NE(hit_192, nullptr);
   EXPECT_NE(hit_192, hit_base);
   EXPECT_EQ(agx_find_sched_snapshot(&snap, &p_base), hit_base);
   EXPECT_EQ(agx_find_sched_snapshot(&snap, &p_b184), nullptr);

   ralloc_free(snap.ctx);
}

TEST_F(ScheduleReuse, GraphicsDenseTrialHoistZeroDoesNotCollide)
{
   for (mesa_shader_stage stage : {MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT}) {
      SCOPED_TRACE(testing::Message() << "stage " << stage);
      agx_context *ctx = build(stage, isas[3]);
      struct agx_pre_ilp_snapshot snap = {};
      snap.ctx = agx_clone_pre_ilp_ctx(ctx, ctx->nir, NULL, NULL);
      ASSERT_NE(snap.ctx, nullptr);
      snap.keep_schedules = true;
      snap.sched =
         rzalloc_array(snap.ctx, struct agx_sched_snapshot, AGX_SCHED_SNAPSHOTS);

      /* Under dense_sample_cap > 0 in DEFAULT mode, agx_ilp_schedule() checks
       * ctx->m5_hoist_window == 0 for dense_devload_blk. Non-zero hoist
       * windows still share a snapshot, while hoist_window == 0 must not
       * collide with them. */
      const struct agx_sched_params p_hw128 = agx_make_sched_params(
         stage, 0, AGX_SAMPLED_CAP_OFF, 0, 0, 104, false,
         agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT, 0, 0, 104, 128,
         stage == MESA_SHADER_VERTEX);
      const struct agx_sched_params p_hw48 = agx_make_sched_params(
         stage, 0, AGX_SAMPLED_CAP_OFF, 0, 0, 104, false,
         agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT, 0, 0, 104, 48,
         stage == MESA_SHADER_VERTEX);
      const struct agx_sched_params p_hw0 = agx_make_sched_params(
         stage, 0, AGX_SAMPLED_CAP_OFF, 0, 0, 104, false,
         agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT, 0, 0, 104, 0,
         stage == MESA_SHADER_VERTEX);

      agx_save_sched_snapshot(&snap, &p_hw128, ctx, ctx->nir);
      const struct agx_sched_snapshot *hit_hw128 =
         agx_find_sched_snapshot(&snap, &p_hw128);
      ASSERT_NE(hit_hw128, nullptr);
      EXPECT_EQ(agx_find_sched_snapshot(&snap, &p_hw48), hit_hw128);
      EXPECT_EQ(agx_find_sched_snapshot(&snap, &p_hw0), nullptr);

      /* With dense_sample_cap == 0, hoist_window == 0 still reuses the
       * baseline schedule. */
      const struct agx_sched_params p_nodense_hw128 = agx_make_sched_params(
         stage, 0, AGX_SAMPLED_CAP_OFF, 0, 0, 104, false,
         agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT, 0, 0, 0, 128,
         stage == MESA_SHADER_VERTEX);
      const struct agx_sched_params p_nodense_hw0 = agx_make_sched_params(
         stage, 0, AGX_SAMPLED_CAP_OFF, 0, 0, 104, false,
         agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT, 0, 0, 0, 0,
         stage == MESA_SHADER_VERTEX);
      EXPECT_TRUE(agx_sched_params_equal(&p_nodense_hw128, &p_nodense_hw0));

      ralloc_free(snap.ctx);
   }

   /* Compute dense_sample_cap ignores hoist_window in agx_ilp_schedule(). */
   const struct agx_sched_params cs_hw128 = agx_make_sched_params(
      MESA_SHADER_COMPUTE, 0, AGX_SAMPLED_CAP_OFF, 0, 0, 0, false,
      agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT, 0, 0, 124, 128, false);
   const struct agx_sched_params cs_hw0 = agx_make_sched_params(
      MESA_SHADER_COMPUTE, 0, AGX_SAMPLED_CAP_OFF, 0, 0, 0, false,
      agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT, 0, 0, 124, 0, false);
   EXPECT_TRUE(agx_sched_params_equal(&cs_hw128, &cs_hw0));
}

TEST_F(ScheduleReuse, NormalizedSchedParamsPreserveValidReuse)
{
   /* ra_budget_cut is only tested as a boolean before RA. */
   const struct agx_sched_params cut0 = agx_make_sched_params(
      MESA_SHADER_COMPUTE, 0, AGX_SAMPLED_CAP_OFF, 0, 0, 0, false,
      agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT, 0, 0, 0, 0, false);
   const struct agx_sched_params cut8 = agx_make_sched_params(
      MESA_SHADER_COMPUTE, 8, AGX_SAMPLED_CAP_OFF, 0, 0, 0, false,
      agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT, 0, 0, 0, 0, false);
   const struct agx_sched_params cut16 = agx_make_sched_params(
      MESA_SHADER_COMPUTE, 16, AGX_SAMPLED_CAP_OFF, 0, 0, 0, false,
      agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT, 0, 0, 0, 0, false);
   EXPECT_FALSE(agx_sched_params_equal(&cut0, &cut8));
   EXPECT_TRUE(agx_sched_params_equal(&cut8, &cut16));

   /* Compute-only fields normalize to zero for vertex/fragment stages. */
   const struct agx_sched_params vs_a = agx_make_sched_params(
      MESA_SHADER_VERTEX, 0, AGX_SAMPLED_CAP_OFF, 0, 0, 0, false,
      agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT, 0, 0, 0, 128, false);
   const struct agx_sched_params vs_b = agx_make_sched_params(
      MESA_SHADER_VERTEX, 0, AGX_SAMPLED_CAP_TIGHT, 160, 0, 0, false,
      agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT, 32, 104, 0, 128, false);
   EXPECT_TRUE(agx_sched_params_equal(&vs_a, &vs_b));

   /* Under PRESSURE_FIRST, dense_devload_blk already sets pf_subpeak_only=true
    * regardless of hoist_window, so hoist_window 0 and 128 still share a key. */
   const struct agx_sched_params pf_hw128 = agx_make_sched_params(
      MESA_SHADER_FRAGMENT, 0, AGX_SAMPLED_CAP_OFF, 0, 0, 0, false,
      agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST, 0, 0, 128, 128, false);
   const struct agx_sched_params pf_hw0 = agx_make_sched_params(
      MESA_SHADER_FRAGMENT, 0, AGX_SAMPLED_CAP_OFF, 0, 0, 0, false,
      agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST, 0, 0, 128, 0, false);
   EXPECT_TRUE(agx_sched_params_equal(&pf_hw128, &pf_hw0));
}
