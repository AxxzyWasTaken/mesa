/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "asahi/compiler/agx_compile.h"
#include "asahi/compiler/agx_nir_m5_mesh.h"
#include "asahi/lib/agx_abi.h"
#include "asahi/lib/agx_linker.h"
#include "compiler/nir/nir_builder.h"
#include "hk_cmd_buffer.h"
#include "libagx.h"
#include "libagx_shaders.h"

#undef NDEBUG
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool
lower_fs_root_test(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   (void)data;
   if (intr->intrinsic != nir_intrinsic_load_root_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def,
                   nir_load_preamble(b, 1, 64, .base = AGX_ABI_FUNI_ROOT));
   return true;
}

static void
test_stipple_reciprocal_division(void)
{
   for (uint32_t factor = 1; factor <= 256; ++factor) {
      const uint32_t recip =
         factor == 1u
            ? 0u
            : (uint32_t)(((UINT64_C(1) << 32) + factor - 1u) / factor);

      for (uint32_t s = 0; s <= 65536; ++s) {
         const uint32_t q =
            recip == 0u ? s : (uint32_t)(((uint64_t)s * recip) >> 32);
         assert(q == s / factor);
      }

      /* Spot-check large stipple counters up to 16M pixels. */
      static const uint32_t large[] = {
         100000u, 1000000u, 8388607u, 16000000u, 16777215u,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(large); ++i) {
         const uint32_t s = large[i];
         const uint32_t q =
            recip == 0u ? s : (uint32_t)(((uint64_t)s * recip) >> 32);
         assert(q == s / factor);
      }
   }
}

static void
test_root_fragment_visibility(void)
{
   struct hk_root_descriptor_table a = {0}, b = {0};
   assert(hk_root_matches_for_fragment(&a, sizeof(a), &b, sizeof(b)));

   b.draw.line_stipple_params = 0x00ffu;
   assert(!hk_root_matches_for_fragment(&a, sizeof(a), &b, sizeof(b)));
   b = a;

   b.draw.line_stipple_recip = 0x80000000u;
   assert(!hk_root_matches_for_fragment(&a, sizeof(a), &b, sizeof(b)));
   b = a;

   b.draw.line_stipple_buf = 0x100000000ull;
   assert(!hk_root_matches_for_fragment(&a, sizeof(a), &b, sizeof(b)));
   b = a;

   b.draw.line_stipple_vp[0] = 128.0f;
   assert(!hk_root_matches_for_fragment(&a, sizeof(a), &b, sizeof(b)));
   b = a;

   b.draw.line_stipple_flags = 1u;
   assert(!hk_root_matches_for_fragment(&a, sizeof(a), &b, sizeof(b)));
}

static void
test_precompiled_setup_kernel(void)
{
   const struct agx_precompiled_kernel_info *const kernels[] = {
      (const void *)libagx_g15g[LIBAGX_LINE_STIPPLE_SETUP],
      (const void *)libagx_g15s[LIBAGX_LINE_STIPPLE_SETUP],
      (const void *)libagx_g16g[LIBAGX_LINE_STIPPLE_SETUP],
      (const void *)libagx_g17p[LIBAGX_LINE_STIPPLE_SETUP],
      (const void *)libagx_g17g[LIBAGX_LINE_STIPPLE_SETUP],
   };
   for (unsigned i = 0; i < ARRAY_SIZE(kernels); ++i) {
      const struct agx_precompiled_kernel_info *info = kernels[i];
      assert(info != NULL);
      assert(info->main_size > 0 && info->nr_gprs > 0);
      assert(info->main_offset <= info->binary_size);
      assert(info->main_size <= info->binary_size - info->main_offset);
      assert(info->workgroup_size[0] == 64);
      assert(info->workgroup_size[1] == 1 && info->workgroup_size[2] == 1);
   }
}

static void
test_fs_prolog_compile(void)
{
   static const enum agx_chip chips[] = {
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17G,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "line_stipple_prolog");
      b.shader->info.internal = true;
      struct agx_fs_prolog_key pkey = {
         .api_sample_mask = 0xff,
         .line_stipple = true,
         .run_zs_tests = true,
         .nr_samples = 1,
         .cf_base = 4,
      };
      agx_nir_fs_prolog(&b, &pkey);
      NIR_PASS(_, b.shader, hk_lower_uvs_index, MESA_SHADER_FRAGMENT, 0, 0);
      NIR_PASS(_, b.shader, nir_shader_intrinsics_pass, lower_fs_root_test,
               nir_metadata_control_flow, NULL);
      assert(b.shader->info.fs.uses_discard);

      struct agx_shader_key key = {
         .dev = {
            .chip = chips[i],
            .encoding = agx_chip_isa_encoding(chips[i]),
         },
         .reserved_preamble = AGX_ABI_FUNI_ROOT + 4,
         .no_preamble = true,
         .fs.cf_base = pkey.cf_base,
         .fs.nr_samples = 1,
      };
      struct agx_shader_part part = {0};
      bool ok = agx_compile_shader_nir(b.shader, &key, &part);
      assert(ok);
      assert(part.binary != NULL);
      assert(part.info.binary_size > 0);
      assert(part.info.varyings.fs.nr_bindings == 1);
      const struct agx_cf_binding *cf = &part.info.varyings.fs.bindings[0];
      assert(cf->slot == AGX_LINE_STIPPLE_SLOT);
      assert(cf->offset == 0 && cf->count == 2);
      assert(!cf->smooth && !cf->perspective);
      assert(cf->cf_base == pkey.cf_base);

      free(part.binary);
      ralloc_free(b.shader);
   }
}

static nir_shader *
build_simple_line_mesh_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_MESH, &agx_nir_options, "line_stipple_mesh");
   b.shader->info.workgroup_size[0] = 2;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.mesh.max_vertices_out = 2;
   b.shader->info.mesh.max_primitives_out = 1;
   b.shader->info.mesh.primitive_type = MESA_PRIM_LINES;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_PRIMITIVE_INDICES;
   b.shader->info.per_primitive_outputs = VARYING_BIT_PRIMITIVE_INDICES;

   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 2),
                                      nir_imm_int(&b, 1), nir_imm_int(&b, 0));
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_store_per_vertex_output(
      &b, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f), lid, nir_imm_int(&b, 0),
      .write_mask = 0xf, .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   nir_store_per_primitive_output(
      &b, nir_imm_ivec2(&b, 0, 1), nir_imm_int(&b, 0), nir_imm_int(&b, 0),
      .write_mask = 0x3, .src_type = nir_type_uint32,
      .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES, .num_slots = 1});
   return b.shader;
}

static void
test_mesh_line_stipple_lowering(void)
{
   for (int m5 = 0; m5 <= 1; ++m5) {
      nir_shader *s = build_simple_line_mesh_shader();
      struct agx_m5_mesh_varyings v = {0};
      bool gathered = m5 ? agx_m5_mesh_gather_varyings(s, &v)
                         : agx_gen1_mesh_gather_varyings(s, &v);
      assert(gathered);
      assert(v.size == 4);

      agx_mesh_reserve_line_stipple(
         &v, m5 != 0, hk_root_descriptor_offset(draw.line_stipple_vp));
      assert(v.components[AGX_LINE_STIPPLE_SLOT] == 2);
      assert(v.first[AGX_LINE_STIPPLE_SLOT] == 4);
      assert(v.size == 6);
      assert(!v.dynamic);

      bool lowered = m5 ? agx_nir_lower_m5_mesh(s, &v)
                        : agx_nir_lower_gen1_mesh(s, &v);
      assert(lowered);
      ralloc_free(s);
   }
}

int
main(void)
{
   test_stipple_reciprocal_division();
   test_root_fragment_visibility();
   test_precompiled_setup_kernel();
   test_fs_prolog_compile();
   test_mesh_line_stipple_lowering();
   puts("line stipple: reciprocal, root visibility, precomp, FS prolog, mesh lowering passed");
   return 0;
}
