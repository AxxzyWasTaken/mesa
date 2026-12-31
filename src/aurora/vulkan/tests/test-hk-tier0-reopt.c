/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Host tests for cross-chip Tier 0 eligibility and fast_compile
 * backend compilation across AGX2 (G13/G14), AGX3B (G15/G16/G17P), AGX3C
 * (M5), and AGX3D (G18G).
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_debug.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"

static void
check_cond(bool cond, const char *expr, int line)
{
   if (!cond) {
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, line, expr);
      exit(EXIT_FAILURE);
   }
}

#define CHECK(cond) check_cond((cond), #cond, __LINE__)

static void
test_tier0_reopt_policy(void)
{
   const struct vk_app_info game = {
      .app_name = "Game",
      .engine_name = "DXVK",
   };
   const struct vk_app_info unnamed = {0};
   const char *const names[] = {
      "fossilize_replay",
      "fossilize-replay",
      "Fossilize",
      "Fossilize-Replay",
   };

   CHECK(hk_device_tier0_reopt_requested(&game, "game.exe"));
   CHECK(hk_device_tier0_reopt_requested(&unnamed, NULL));
   CHECK(hk_device_tier0_reopt_requested(&game, "fossilize-replay-helper"));
   CHECK(hk_device_tier0_reopt_requested(&game, "fossilize_capture"));
   for (unsigned i = 0; i < ARRAY_SIZE(names); ++i) {
      const struct vk_app_info app = {.app_name = names[i]};
      const struct vk_app_info engine = {.engine_name = names[i]};
      CHECK(!hk_device_tier0_reopt_requested(&game, names[i]));
      CHECK(!hk_device_tier0_reopt_requested(&app, NULL));
      CHECK(!hk_device_tier0_reopt_requested(&engine, "wrapper"));
   }
}

static void
test_tier0_reopt_chip_matrix(void)
{
   static const enum agx_chip admitted[] = {
      AGX_CHIP_G13G, AGX_CHIP_G13X, AGX_CHIP_G14G, AGX_CHIP_G14X,
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G16G,
      AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C,
      AGX_CHIP_G17D, AGX_CHIP_G18G,
   };
   static const enum agx_chip unadmitted[] = {
      AGX_CHIP_G15P, AGX_CHIP_G15D, AGX_CHIP_G16P, AGX_CHIP_G16S,
      AGX_CHIP_G16C, AGX_CHIP_G17A, AGX_CHIP_UNKNOWN,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(admitted); ++i) {
      const enum agx_chip chip = admitted[i];
      CHECK(hk_device_tier0_reopt_supported(chip, true, 0));
      CHECK(!hk_device_tier0_reopt_supported(chip, false, 0));
      CHECK(!hk_device_tier0_reopt_supported(chip, true, AGX_DBG_SHADERDB));
      CHECK(!hk_device_tier0_reopt_supported(chip, true, AGX_DBG_SHADERS));
      CHECK(!hk_device_tier0_reopt_supported(chip, true, AGX_DBG_NOOPT));
      CHECK(hk_device_tier0_reopt_supported(chip, true, AGX_DBG_VERBOSE));
   }

   for (unsigned i = 0; i < ARRAY_SIZE(unadmitted); ++i) {
      CHECK(!hk_device_tier0_reopt_supported(unadmitted[i], true, 0));
   }
}

static nir_shader *
build_looped_compute_nir(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "tier0_reopt_loop");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, nir_imul_imm(&b, gid, 4)));

   nir_variable *acc = nir_local_variable_create(
      nir_shader_get_entrypoint(b.shader), glsl_uint_type(), "acc");
   nir_variable *iter = nir_local_variable_create(
      nir_shader_get_entrypoint(b.shader), glsl_uint_type(), "iter");
   nir_store_var(&b, acc, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, iter, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iter);
      nir_push_if(&b, nir_uge_imm(&b, i, 16));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *elem_addr =
         nir_iadd(&b, addr, nir_u2u64(&b, nir_imul_imm(&b, i, 4)));
      nir_def *v = nir_load_global(&b, 1, 32, elem_addr, .align_mul = 4);
      nir_store_var(&b, acc, nir_iadd(&b, nir_load_var(&b, acc), v), 1);
      nir_store_var(&b, iter, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, acc), addr, .align_mul = 4);
   return b.shader;
}

static void
test_fast_compile_cross_chip(void)
{
   static const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G14G,
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      const enum agx_chip chip = chips[i];
      const enum agx_isa_encoding enc = agx_chip_isa_encoding(chip);

      for (unsigned fast = 0; fast < 2; ++fast) {
         nir_shader *nir = build_looped_compute_nir();
         if (enc == AGX_ISA_ENCODING_AGX2)
            agx_preprocess_nir(nir);
         else
            agx_preprocess_nir_native(nir, chip);

         struct agx_shader_key key = {
            .dev = { .encoding = enc, .chip = chip },
            .reserved_preamble = 32,
            .fast_compile = fast != 0,
         };
         struct agx_shader_part part = {0};
         CHECK(agx_compile_shader_nir(nir, &key, &part));
         CHECK(part.binary != NULL && part.info.binary_size > 0);
         free(part.binary);
         ralloc_free(nir);
      }
   }
}

static void
test_texture_loop(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "tier0_texture_loop");
   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_texture_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_UINT), "tex");
   nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_deref_instr *deref = nir_build_deref_var(&b, tex);
   nir_txf(&b, idx, .texture_deref = deref);
   nir_txf(&b, nir_iadd_imm(&b, idx, 1), .texture_deref = deref);
   CHECK(!hk_compute_has_texture_loop(b.shader));

   nir_push_loop(&b);
   nir_push_if(&b, nir_ine_imm(&b, idx, 0));
   nir_txf(&b, idx, .texture_deref = deref);
   CHECK(!hk_compute_has_texture_loop(b.shader));
   nir_txf(&b, nir_iadd_imm(&b, idx, 1), .texture_deref = deref);
   nir_pop_if(&b, NULL);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, NULL);
   CHECK(hk_compute_has_texture_loop(b.shader));
   ralloc_free(b.shader);
}

static void
test_reopt_budget_reservation(void)
{
   uint32_t jobs = 0;
   uint64_t bytes = 0;

   /* Single job exceeding byte cap is rejected without modifying counters. */
   CHECK(!hk_reopt_try_reserve(&jobs, &bytes, 1025, 4, 1024));
   CHECK(jobs == 0 && bytes == 0);

   /* Byte cap rejection rolls back pending_jobs cleanly. */
   CHECK(hk_reopt_try_reserve(&jobs, &bytes, 600, 4, 1024));
   CHECK(jobs == 1 && bytes == 600);
   CHECK(!hk_reopt_try_reserve(&jobs, &bytes, 500, 4, 1024));
   CHECK(jobs == 1 && bytes == 600);
   CHECK(hk_reopt_try_reserve(&jobs, &bytes, 424, 4, 1024));
   CHECK(jobs == 2 && bytes == 1024);

   /* Release restores exact budget. */
   hk_reopt_release(&jobs, &bytes, 600);
   hk_reopt_release(&jobs, &bytes, 424);
   CHECK(jobs == 0 && bytes == 0);

   /* Job-count cap enforced strictly. */
   CHECK(hk_reopt_try_reserve(&jobs, &bytes, 100, 2, 1024));
   CHECK(hk_reopt_try_reserve(&jobs, &bytes, 100, 2, 1024));
   CHECK(!hk_reopt_try_reserve(&jobs, &bytes, 100, 2, 1024));
   CHECK(jobs == 2 && bytes == 200);
   hk_reopt_release(&jobs, &bytes, 100);
   hk_reopt_release(&jobs, &bytes, 100);
   CHECK(jobs == 0 && bytes == 0);
}

static void
test_reopt_byte_limit(void)
{
   const uint64_t MiB = 1024 * 1024, GiB = 1024 * MiB;

   /* Unknown or small memory keeps the least, large memory stays well below
    * the 256 MiB of jobs at which util_queue makes the caller wait. */
   CHECK(hk_reopt_max_pending_bytes(0) == 32 * MiB);
   CHECK(hk_reopt_max_pending_bytes(2 * GiB) == 32 * MiB);
   CHECK(hk_reopt_max_pending_bytes(8 * GiB) == 64 * MiB);
   CHECK(hk_reopt_max_pending_bytes(16 * GiB) == 128 * MiB);
   CHECK(hk_reopt_max_pending_bytes(24 * GiB) == 192 * MiB);
   CHECK(hk_reopt_max_pending_bytes(512 * GiB) == 192 * MiB);
}

static void
test_reopt_nested_nir_options_roundtrip(void)
{
   nir_shader_compiler_options custom_opts = agx_nir_options;
   custom_opts.bounded_ssbo_loads_whole_access = true;

   nir_shader *orig = build_looped_compute_nir();
   orig->options = &custom_opts;

   void *packed = NULL;
   size_t packed_size = 0;
   CHECK(hk_serialize_nested_nir(orig, &packed, &packed_size));
   CHECK(packed != NULL && packed_size > 0);

   nir_shader *restored = hk_deserialize_nested_nir_with_options(
      NULL, packed, packed_size, MESA_SHADER_COMPUTE, &custom_opts);
   free(packed);
   CHECK(restored != NULL);
   CHECK(restored->options == &custom_opts);
   CHECK(restored->info.stage == MESA_SHADER_COMPUTE);
   CHECK(restored->info.workgroup_size[0] == 32);

   ralloc_free(restored);
   ralloc_free(orig);
}

static void
test_reopt_priority_ranking(void)
{
   /* Age arithmetic handles normal deltas, concurrent epoch bumps ahead of
    * cur_epoch, and uint32_t wraparound. */
   CHECK(hk_reopt_use_age(100, 100) == 0);
   CHECK(hk_reopt_use_age(100, 75) == 25);
   CHECK(hk_reopt_use_age(100, 101) == 0);
   CHECK(hk_reopt_use_age(5, UINT32_MAX - 2) == 8);
   CHECK(hk_reopt_use_age(UINT32_MAX - 2, 5) == 0);

   const uint32_t cur_epoch = 100000;
   const uint32_t recent_epoch = cur_epoch - 10;
   const uint32_t stale_epoch = cur_epoch - HK_REOPT_RECENT_WINDOW - 10;

   const struct hk_reopt_prio_key hot_large = {
      .use_count = HK_REOPT_HOT_USES,
      .last_use_epoch = recent_epoch,
      .nir_size = 10u << 20,
      .seq = 50,
   };
   const struct hk_reopt_prio_key warm_recent = {
      .use_count = HK_REOPT_USE_WEIGHT_DIRECT,
      .last_use_epoch = recent_epoch,
      .nir_size = 8192,
      .seq = 10,
   };
   const struct hk_reopt_prio_key warm_stale_multi = {
      .use_count = HK_REOPT_HOT_USES * 4,
      .last_use_epoch = stale_epoch,
      .nir_size = 8192,
      .seq = 5,
   };
   const struct hk_reopt_prio_key stale_once = {
      .use_count = HK_REOPT_USE_WEIGHT_DIRECT,
      .last_use_epoch = stale_epoch,
      .nir_size = 64u << 10,
      .seq = 2,
   };
   const struct hk_reopt_prio_key cold_small = {
      .use_count = 0,
      .last_use_epoch = 0,
      .nir_size = 4096,
      .seq = 100,
   };
   const struct hk_reopt_prio_key cold_big = {
      .use_count = 0,
      .last_use_epoch = 0,
      .nir_size = 10u << 20,
      .seq = 1,
   };

   CHECK(hk_reopt_tier_for(&hot_large, cur_epoch) == HK_REOPT_TIER_HOT);
   CHECK(hk_reopt_tier_for(&warm_recent, cur_epoch) == HK_REOPT_TIER_WARM);
   CHECK(hk_reopt_tier_for(&warm_stale_multi, cur_epoch) == HK_REOPT_TIER_WARM);
   CHECK(hk_reopt_tier_for(&stale_once, cur_epoch) == HK_REOPT_TIER_STALE_ONCE);
   CHECK(hk_reopt_tier_for(&cold_small, cur_epoch) == HK_REOPT_TIER_COLD);

   /* Strict tier ordering: HOT > WARM(recent) > WARM(stale multi) > STALE_ONCE > COLD. */
   CHECK(hk_reopt_outranks(&hot_large, &warm_recent, cur_epoch));
   CHECK(!hk_reopt_outranks(&warm_recent, &hot_large, cur_epoch));
   CHECK(hk_reopt_outranks(&warm_recent, &warm_stale_multi, cur_epoch));
   CHECK(!hk_reopt_outranks(&warm_stale_multi, &warm_recent, cur_epoch));
   CHECK(hk_reopt_outranks(&warm_stale_multi, &stale_once, cur_epoch));
   CHECK(hk_reopt_outranks(&stale_once, &cold_small, cur_epoch));

   /* Inside COLD, shortest-job-first beats earlier FIFO sequence. */
   CHECK(hk_reopt_outranks(&cold_small, &cold_big, cur_epoch));
   CHECK(!hk_reopt_outranks(&cold_big, &cold_small, cur_epoch));

   /* Equal cold sizes fall back to FIFO sequence. */
   struct hk_reopt_prio_key cold_small_earlier = cold_small;
   cold_small_earlier.seq = 99;
   CHECK(hk_reopt_outranks(&cold_small_earlier, &cold_small, cur_epoch));
   CHECK(!hk_reopt_outranks(&cold_small, &cold_small_earlier, cur_epoch));

   /* Inside HOT, expected work (use_count * work_weight) governs ranking so
    * hot heavy compute/RT/loop/spilling shaders upgrade ahead of tiny shaders
    * without uint64_t overflow at extreme values. */
   const struct hk_reopt_prio_key hot_eff_hi = {
      .use_count = 80,
      .last_use_epoch = recent_epoch,
      .nir_size = 64u << 10,
      .seq = 20,
   };
   const struct hk_reopt_prio_key hot_eff_lo = {
      .use_count = 12,
      .last_use_epoch = recent_epoch,
      .nir_size = 16u << 10,
      .seq = 1,
   };
   CHECK(hk_reopt_outranks(&hot_eff_hi, &hot_eff_lo, cur_epoch));
   CHECK(!hk_reopt_outranks(&hot_eff_lo, &hot_eff_hi, cur_epoch));

   /* A hot heavy compute/RT shader with loops and spills outranks a tiny
    * shader even when the tiny shader has a much higher draw count. */
   const struct hk_reopt_prio_key hot_heavy_rt = {
      .use_count = HK_REOPT_HOT_USES,
      .last_use_epoch = recent_epoch,
      .nir_size = 2u << 20,
      .seq = 99,
      .work_flags = HK_REOPT_WORK_COMPUTE_OR_RT | HK_REOPT_WORK_HAS_LOOPS |
                    HK_REOPT_WORK_SPILLS,
   };
   const struct hk_reopt_prio_key hot_tiny = {
      .use_count = 400,
      .last_use_epoch = recent_epoch,
      .nir_size = 4096,
      .seq = 1,
   };
   CHECK(hk_reopt_outranks(&hot_heavy_rt, &hot_tiny, cur_epoch));
   CHECK(!hk_reopt_outranks(&hot_tiny, &hot_heavy_rt, cur_epoch));

   /* At equal size and use count, compute/RT + loops outranks a plain shader. */
   const struct hk_reopt_prio_key hot_plain_same = {
      .use_count = 32,
      .last_use_epoch = recent_epoch,
      .nir_size = 64u << 10,
      .seq = 1,
   };
   const struct hk_reopt_prio_key hot_heavy_same = {
      .use_count = 32,
      .last_use_epoch = recent_epoch,
      .nir_size = 64u << 10,
      .seq = 50,
      .work_flags = HK_REOPT_WORK_COMPUTE_OR_RT | HK_REOPT_WORK_HAS_LOOPS,
   };
   CHECK(hk_reopt_outranks(&hot_heavy_same, &hot_plain_same, cur_epoch));
   CHECK(!hk_reopt_outranks(&hot_plain_same, &hot_heavy_same, cur_epoch));

   const struct hk_reopt_prio_key hot_max_small = {
      .use_count = UINT32_MAX,
      .last_use_epoch = recent_epoch,
      .nir_size = 8192,
      .seq = 2,
   };
   const struct hk_reopt_prio_key hot_max_huge = {
      .use_count = UINT32_MAX,
      .last_use_epoch = recent_epoch,
      .nir_size = 1ull << 31,
      .seq = 1,
      .work_flags = HK_REOPT_WORK_COMPUTE_OR_RT | HK_REOPT_WORK_HAS_LOOPS |
                    HK_REOPT_WORK_SPILLS,
   };
   CHECK(hk_reopt_outranks(&hot_max_huge, &hot_max_small, cur_epoch));
   CHECK(!hk_reopt_outranks(&hot_max_small, &hot_max_huge, cur_epoch));

   /* Irreflexivity on identical keys. */
   CHECK(!hk_reopt_outranks(&hot_heavy_rt, &hot_heavy_rt, cur_epoch));
   CHECK(!hk_reopt_outranks(&cold_small, &cold_small, cur_epoch));
}

struct abort_probe {
   unsigned polls;
   unsigned trip_at;
};

static bool
abort_probe_cb(void *data)
{
   struct abort_probe *p = data;
   return ++p->polls >= p->trip_at;
}

static void
test_compile_cooperative_abort(void)
{
   static const enum agx_chip chips[] = {
      AGX_CHIP_G14G,
      AGX_CHIP_G15S,
      AGX_CHIP_G17S,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      const enum agx_chip chip = chips[i];
      const enum agx_isa_encoding enc = agx_chip_isa_encoding(chip);
      struct agx_shader_key key = {
         .dev = { .encoding = enc, .chip = chip },
         .reserved_preamble = 32,
         .fast_compile = false,
      };

      /* Immediate abort (poll 1) and mid-compile abort (poll 3). */
      static const unsigned trips[] = { 1, 3 };
      for (unsigned t = 0; t < ARRAY_SIZE(trips); ++t) {
         nir_shader *nir = build_looped_compute_nir();
         if (enc == AGX_ISA_ENCODING_AGX2)
            agx_preprocess_nir(nir);
         else
            agx_preprocess_nir_native(nir, chip);

         struct abort_probe probe = { .polls = 0, .trip_at = trips[t] };
         struct agx_compile_abort_scope scope;
         struct agx_shader_part part = {0};

         agx_compile_abort_push(&scope, abort_probe_cb, &probe);
         const bool ok = agx_compile_shader_nir(nir, &key, &part);
         agx_compile_abort_pop(&scope);

         CHECK(!ok);
         CHECK(scope.aborted);
         CHECK(part.aborted);
         CHECK(part.binary == NULL);
         CHECK(probe.polls == trips[t]);
         CHECK(!agx_compile_should_abort());
         ralloc_free(nir);
      }

      /* After popping the scope, a normal compile completes cleanly. */
      nir_shader *nir = build_looped_compute_nir();
      if (enc == AGX_ISA_ENCODING_AGX2)
         agx_preprocess_nir(nir);
      else
         agx_preprocess_nir_native(nir, chip);

      struct agx_shader_part part = {0};
      CHECK(agx_compile_shader_nir(nir, &key, &part));
      CHECK(!part.aborted && part.binary != NULL && part.info.binary_size > 0);
      free(part.binary);
      ralloc_free(nir);
   }
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_tier0_reopt_policy();
   test_tier0_reopt_chip_matrix();
   test_fast_compile_cross_chip();
   test_texture_loop();
   test_reopt_budget_reservation();
   test_reopt_byte_limit();
   test_reopt_nested_nir_options_roundtrip();
   test_reopt_priority_ranking();
   test_compile_cooperative_abort();
   glsl_type_singleton_decref();
   puts("PASS hk_tier0_reopt");
   return 0;
}
