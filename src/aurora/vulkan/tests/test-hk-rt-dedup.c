/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_rt_dedup.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/glsl_types.h"
#undef NDEBUG
#include <assert.h>
#include <stdio.h>

static unsigned optimized;

static void
optimize(nir_shader *nir)
{
   optimized++;
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dce);
}

/* A hit shader that stores `value` and computes with `unread` for nobody. */
static nir_shader *
stage(mesa_shader_stage type, unsigned value, unsigned unread, unsigned scratch)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(type, &options, "s%u", unread);
   nir_iadd_imm(&b, nir_imm_int(&b, unread), 7);
   nir_store_global(&b, nir_imm_int(&b, value), nir_imm_int64(&b, 0x10000),
                    .align_mul = 4, .write_mask = 1);
   b.shader->scratch_size = scratch;
   b.shader->info.source_blake3[0] = unread;
   nir_validate_shader(b.shader, "hit stage");
   return b.shader;
}

int main(void)
{
   glsl_type_singleton_init_or_ref();

   nir_shader *stages[] = {
      stage(MESA_SHADER_ANY_HIT, 1, 10, 32),     /* 0 */
      stage(MESA_SHADER_ANY_HIT, 1, 11, 32),     /* 1: 0 with another name */
      stage(MESA_SHADER_ANY_HIT, 2, 10, 32),     /* 2: stores another value */
      stage(MESA_SHADER_CLOSEST_HIT, 1, 10, 32), /* 3: another stage */
      stage(MESA_SHADER_ANY_HIT, 1, 10, 48),     /* 4: another frame */
      NULL,                                      /* 5: a raygen stage */
      stage(MESA_SHADER_ANY_HIT, 1, 12, 32),     /* 6: 0 again */
      stage(MESA_SHADER_CLOSEST_HIT, 1, 13, 32), /* 7: 3 again */
      NULL,                                      /* 8 */
      NULL,                                      /* 9: 2 itself */
   };
   stages[9] = stages[2];
   const uint32_t expected[] = {0, 0, 2, 3, 4, 5, 0, 3, 8, 2};
   uint32_t canonical[ARRAY_SIZE(stages)];

   hk_rt_find_identical_stages(stages, ARRAY_SIZE(stages), optimize, canonical);
   for (unsigned i = 0; i < ARRAY_SIZE(stages); ++i)
      assert(canonical[i] == expected[i]);

   /* The input keeps its dead code: only clones are optimized. */
   assert(optimized && exec_list_length(
      &nir_start_block(nir_shader_get_entrypoint(stages[0]))->instr_list) == 6);

   /* Without a pass to remove it, the unread constant tells them apart. */
   hk_rt_find_identical_stages(stages, 2, NULL, canonical);
   assert(canonical[0] == 0 && canonical[1] == 1);

   /* Stages that cannot match cost no clone. */
   nir_shader *distinct[] = {stages[0], stages[3], stages[4]};
   optimized = 0;
   hk_rt_find_identical_stages(distinct, 3, optimize, canonical);
   assert(canonical[0] == 0 && canonical[1] == 1 && canonical[2] == 2);
   assert(optimized == 0);
   hk_rt_find_identical_stages(NULL, 0, optimize, canonical);

   for (unsigned i = 0; i < 8; ++i)
      ralloc_free(stages[i]);
   glsl_type_singleton_decref();
   puts("PASS: identical hit stages found whatever their unread constants; others kept apart");
   return 0;
}
