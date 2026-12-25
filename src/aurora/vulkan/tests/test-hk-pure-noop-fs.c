/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "aurora/compiler/agx_compile.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/hash_table.h"
#include "vk_alloc.h"
#include "vk_pipeline.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct fake_code_bo {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *data;
};

static struct fake_code_bo fake_code_storage[512];
static unsigned fake_code_next;

static void
free_fake_bos(void)
{
   for (unsigned i = 0; i < fake_code_next; ++i) {
      free(fake_code_storage[i].data);
      fake_code_storage[i].data = NULL;
   }
   fake_code_next = 0;
}

static struct agx_bo *
alloc_fake_bo(struct agx_device *dev, size_t size)
{
   CHECK(fake_code_next < ARRAY_SIZE(fake_code_storage));
   const size_t alloc_size = size ? ALIGN_POT(size, 4096) : 4096;
   struct fake_code_bo *slot = &fake_code_storage[fake_code_next++];
   memset(slot, 0, sizeof(*slot));
   slot->data = calloc(1, alloc_size);
   CHECK(slot->data);
   slot->va.addr = dev->shader_base + 0x100000 +
                   (uint64_t)fake_code_next * 0x100000;
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo._map = slot->data;
   return &slot->bo;
}

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint64_t *offset_out)
{
   *offset_out = 0;
   return alloc_fake_bo(&dev->dev, size);
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, unsigned size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   return alloc_fake_bo(dev, size);
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   (void)bo;
}

static nir_shader *
build_color_fs(const char *name, bool with_discard, bool with_depth,
               bool with_mem_write)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "%s", name);
   nir_variable *in_var = nir_variable_create(b.shader, nir_var_shader_in,
                                              glsl_vec4_type(), "in0");
   in_var->data.location = VARYING_SLOT_VAR0;
   in_var->data.interpolation = INTERP_MODE_SMOOTH;
   nir_def *col = nir_load_var(&b, in_var);

   if (with_discard) {
      nir_def *cond = nir_flt(&b, nir_channel(&b, col, 3), nir_imm_float(&b, 0.5f));
      nir_demote_if(&b, cond);
   }
   if (with_mem_write) {
      nir_def *addr = nir_imm_int64(&b, UINT64_C(0x200000000));
      nir_store_global(&b, col, addr, .align_mul = 16);
      b.shader->info.writes_memory = true;
   }
   if (with_depth) {
      nir_variable *z_var = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_float_type(), "z");
      z_var->data.location = FRAG_RESULT_DEPTH;
      nir_store_var(&b, z_var, nir_channel(&b, col, 0), 0x1);
   }

   nir_variable *out_var = nir_variable_create(b.shader, nir_var_shader_out,
                                               glsl_vec4_type(), "out0");
   out_var->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out_var, col, 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static struct hk_api_shader *
compile_fs(struct hk_device *dev, nir_shader *nir)
{
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = nir,
      .robustness = &vk_robustness_disabled,
   };
   struct vk_features vk_feats = {0};
   struct hk_api_shader *api = NULL;
   VkResult res =
      hk_compile_shader(dev, &info, NULL, &vk_feats, &dev->vk.alloc, &api);
   CHECK(res == VK_SUCCESS && api != NULL);
   return api;
}

static struct hk_linked_shader *
prelink_one(struct hk_device *dev, struct hk_api_shader *fs_api,
            unsigned color_att_count, uint8_t write_mask,
            uint32_t write_enables, unsigned samples, uint32_t sample_mask,
            bool alpha_to_coverage)
{
   struct vk_render_pass_state rp = {
      .color_attachment_count = color_att_count,
      .depth_attachment_format = VK_FORMAT_D32_SFLOAT,
   };
   for (unsigned i = 0; i < color_att_count; ++i)
      rp.color_attachment_formats[i] = VK_FORMAT_R8G8B8A8_UNORM;

   struct vk_multisample_state ms = {
      .rasterization_samples = samples,
      .sample_mask = sample_mask,
      .alpha_to_coverage_enable = alpha_to_coverage,
   };

   struct vk_color_blend_state cb = {
      .attachment_count = color_att_count,
      .color_write_enables = write_enables,
   };
   for (unsigned i = 0; i < color_att_count; ++i)
      cb.attachments[i].write_mask = write_mask;

   struct vk_graphics_pipeline_state state = {
      .rp = &rp,
      .ms = &ms,
      .cb = &cb,
   };

   hk_prelink_pipeline_fragment(dev, NULL, fs_api, &state);
   struct hk_shader *fs = hk_fs_variant(fs_api, samples);
   CHECK(fs->linked.ht != NULL);

   struct hk_linked_shader *found = NULL;
   unsigned count = 0;
   hash_table_foreach(fs->linked.ht, ent) {
      found = ent->data;
      count++;
   }
   CHECK(count >= 1 && found != NULL);
   return found;
}

static void
check_elided(struct hk_device *dev, struct hk_api_shader *fs_api,
             unsigned samples, struct hk_linked_shader *linked,
             const char *case_name)
{
   struct hk_shader *fs = hk_fs_variant(fs_api, samples);
   struct hk_shader *null_fs = hk_fs_variant(dev->null_fs, samples);
   if (linked->borrowed_source != null_fs) {
      fprintf(stderr, "chip=%d case=%s expected borrowed_source=null_fs\n",
              dev->dev.chip, case_name);
      abort();
   }
   CHECK(hk_linked_shader_source(fs, linked) == null_fs);
   CHECK(linked->fast_key.fs.pure_noop);
   CHECK(linked->b.no_op);
   CHECK(linked->b.cf.nr_bindings == 0);
   CHECK(linked->b.g17p_colour_classes == 0);
   CHECK(linked->fs_color_written == 0);

   agx_unpack(NULL, &linked->b.fragment_control, FRAGMENT_CONTROL, fc);
   CHECK(fc.tag_write_disable);
   CHECK(fc.pass_type == AGX_PASS_TYPE_OPAQUE);
}

static void
check_not_elided(struct hk_device *dev, struct hk_api_shader *fs_api,
                 unsigned samples, struct hk_linked_shader *linked,
                 const char *case_name)
{
   struct hk_shader *fs = hk_fs_variant(fs_api, samples);
   if (linked->borrowed_source != NULL || linked->fast_key.fs.pure_noop) {
      fprintf(stderr, "chip=%d case=%s unexpectedly elided to pure_noop\n",
              dev->dev.chip, case_name);
      abort();
   }
   CHECK(hk_linked_shader_source(fs, linked) !=
         hk_fs_variant(dev->null_fs, samples));
}

static void
run_for_chip(enum agx_chip chip, uint64_t features)
{
   fake_code_next = 0;

   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.features = features;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   dev->perftest = HK_PERF_PRELINKFS;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);

   nir_builder nb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                   &agx_nir_options, "empty FS");
   dev->null_fs = compile_fs(dev, nb.shader);

   /* 1. Positive: colorWriteMask == 0 on 1x RGBA8 + D32F */
   {
      struct hk_api_shader *api =
         compile_fs(dev, build_color_fs("zero_mask", false, false, false));
      struct hk_linked_shader *linked =
         prelink_one(dev, api, 1, 0x0, 0x1, 1, 0x1, false);
      check_elided(dev, api, 1, linked, "zero_mask");
      hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   }

   /* 2. Positive: colorWriteEnable == false with full write_mask */
   {
      struct hk_api_shader *api =
         compile_fs(dev, build_color_fs("write_disable", false, false, false));
      struct hk_linked_shader *linked =
         prelink_one(dev, api, 1, 0xf, 0x0, 1, 0x1, false);
      check_elided(dev, api, 1, linked, "write_disable");
      hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   }

   /* 3. Positive: depth-only pass (0 color attachments) */
   {
      struct hk_api_shader *api =
         compile_fs(dev, build_color_fs("depth_only", false, false, false));
      struct hk_linked_shader *linked =
         prelink_one(dev, api, 0, 0xf, 0x1, 1, 0x1, false);
      check_elided(dev, api, 1, linked, "depth_only");
      hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   }

   /* 4. Positive: MSAA 4x with colorWriteMask == 0 */
   {
      struct hk_api_shader *api =
         compile_fs(dev, build_color_fs("msaa4_zero_mask", false, false, false));
      struct hk_linked_shader *linked =
         prelink_one(dev, api, 1, 0x0, 0x1, 4, 0xf, false);
      check_elided(dev, api, 4, linked, "msaa4_zero_mask");
      hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   }

   /* 5. Negative: partial colorWriteMask != 0 */
   {
      struct hk_api_shader *api =
         compile_fs(dev, build_color_fs("partial_mask", false, false, false));
      struct hk_linked_shader *linked =
         prelink_one(dev, api, 1, 0x1, 0x1, 1, 0x1, false);
      check_not_elided(dev, api, 1, linked, "partial_mask");
      CHECK(linked->fs_color_written == 0x1);
      hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   }

   /* 6. Negative: shader discards (may_kill) */
   {
      struct hk_api_shader *api =
         compile_fs(dev, build_color_fs("discard_zero_mask", true, false, false));
      struct hk_shader *fs = hk_fs_variant(api, 1);
      CHECK(fs->info.fs.may_kill || fs->b.info.writes_sample_mask);
      if (agx_chip_agx3_path(chip)) {
         struct hk_linked_shader *linked =
            prelink_one(dev, api, 1, 0x0, 0x1, 1, 0x1, false);
         check_not_elided(dev, api, 1, linked, "discard_zero_mask");
      }
      hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   }

   /* 7. Negative: shader exports depth (write_z) */
   {
      struct hk_api_shader *api =
         compile_fs(dev, build_color_fs("depth_export", false, true, false));
      struct hk_linked_shader *linked =
         prelink_one(dev, api, 1, 0x0, 0x1, 1, 0x1, false);
      check_not_elided(dev, api, 1, linked, "depth_export");
      hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   }

   /* 8. Negative: shader writes memory */
   {
      struct hk_api_shader *api =
         compile_fs(dev, build_color_fs("mem_write", false, false, true));
      struct hk_linked_shader *linked =
         prelink_one(dev, api, 1, 0x0, 0x1, 1, 0x1, false);
      check_not_elided(dev, api, 1, linked, "mem_write");
      hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   }

   /* 9. Negative: alpha-to-coverage enabled */
   {
      struct hk_api_shader *api =
         compile_fs(dev, build_color_fs("a2c_zero_mask", false, false, false));
      struct hk_linked_shader *linked =
         prelink_one(dev, api, 1, 0x0, 0x1, 4, 0xf, true);
      check_not_elided(dev, api, 4, linked, "a2c_zero_mask");
      hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   }

   /* 10. Negative: non-full API sample mask */
   {
      struct hk_api_shader *api =
         compile_fs(dev, build_color_fs("sample_mask", false, false, false));
      struct hk_linked_shader *linked =
         prelink_one(dev, api, 1, 0x0, 0x1, 4, 0x5, false);
      check_not_elided(dev, api, 4, linked, "sample_mask");
      hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   }


   /* 11. Fragment-invocation pipeline statistics must not enable prolog
    * counting or inhibit pure_noop when only dev->null_fs is bound, while
    * an explicit application fragment shader (even an empty one) must still
    * count and stay un-elided (issue #4021). */
   {
      struct hk_shader hw_vs = {0};
      nir_builder app_nb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "app empty FS");
      struct hk_api_shader *app_empty = compile_fs(dev, app_nb.shader);

      for (unsigned si = 0; si < 2; ++si) {
         const unsigned samples = si ? 4u : 1u;
         struct hk_cmd_buffer cmd = {0};
         cmd.vk.base.device = &dev->vk;
         cmd.vk.dynamic_graphics_state.ms.rasterization_samples = samples;
         cmd.vk.dynamic_graphics_state.ms.sample_mask =
            (1u << samples) - 1u;
         cmd.vk.dynamic_graphics_state.cb.attachment_count = 0;
         cmd.state.gfx.render.tilebuffer =
            agx_build_tilebuffer_layout(NULL, 0, samples, false);
         cmd.state.gfx.render.depth_att.vk_format = VK_FORMAT_D32_SFLOAT;
         cmd.state.gfx.descriptors.root.draw.pipeline_stats_flags =
            VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;
         cmd.state.gfx.descriptors.root.draw.pipeline_stats =
            UINT64_C(0x200000000);

         /* No application fragment shader -> dev->null_fs is bound. */
         cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = dev->null_fs;
         struct hk_fast_link_key_fs key_null;
         CHECK(hk_fill_fast_link_key_fs(&cmd, hk_fs_variant(dev->null_fs, samples),
                                        &hw_vs, &key_null, false));
         CHECK(!key_null.prolog.statistics);
         CHECK(key_null.pure_noop);

         /* Explicit application empty fragment shader -> must count. */
         cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = app_empty;
         struct hk_fast_link_key_fs key_app;
         CHECK(hk_fill_fast_link_key_fs(&cmd, hk_fs_variant(app_empty, samples),
                                        &hw_vs, &key_app, false));
         CHECK(key_app.prolog.statistics);
         CHECK(!key_app.pure_noop);
      }
      hk_api_shader_destroy(&dev->vk, &app_empty->vk, &dev->vk.alloc);
   }

   /* 12. Partial API sample mask defers to the epilog (no FS prolog) on
    * G17P, G17G, and G18G when no prolog-only feature is active; stays in the
    * prolog on AGX2 or when cull_distance/writes_sample_mask is active on
    * HAL300 (G17G/G18G). */
   {
      struct hk_shader hw_vs = {0};
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "c7 sample mask FS");
      nir_store_output(&nb, nir_imm_vec4(&nb, 1.0f, 0.5f, 0.25f, 1.0f),
                       nir_imm_int(&nb, 0),
                       .io_semantics = {.location = FRAG_RESULT_DATA0,
                                        .num_slots = 1});
      nb.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
      struct hk_api_shader *color_fs = compile_fs(dev, nb.shader);

      for (unsigned si = 0; si < 2; ++si) {
         const unsigned samples = si ? 4u : 1u;
         const uint32_t mask = si ? 0x5u : 0x0u;
         const enum pipe_format fmts[1] = {PIPE_FORMAT_R8G8B8A8_UNORM};
         struct hk_cmd_buffer cmd = {0};
         cmd.vk.base.device = &dev->vk;
         cmd.vk.dynamic_graphics_state.ms.rasterization_samples = samples;
         cmd.vk.dynamic_graphics_state.ms.sample_mask = mask;
         cmd.vk.dynamic_graphics_state.cb.attachment_count = 1;
         cmd.vk.dynamic_graphics_state.cb.attachments[0].write_mask = 0xf;
         cmd.vk.dynamic_graphics_state.cal.color_map[0] = 0;
         cmd.state.gfx.render.color_att_count = 1;
         cmd.state.gfx.render.color_att[0].vk_format = VK_FORMAT_R8G8B8A8_UNORM;
         cmd.state.gfx.render.tilebuffer =
            agx_build_tilebuffer_layout(fmts, 1, samples, false);
         cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = color_fs;

         struct hk_fast_link_key_fs key;
         CHECK(hk_fill_fast_link_key_fs(&cmd, hk_fs_variant(color_fs, samples),
                                        &hw_vs, &key, false));
         const bool expect_defer = agx_chip_agx3_path(chip);
         CHECK(key.epilog.defer_api_sample_mask == expect_defer);
         CHECK(key.epilog.api_sample_mask == mask);
         CHECK(key.prolog.api_sample_mask == (expect_defer ? 0xffu : mask));

         /* With cull distances active, HAL300 (G17G/G18G) keeps the mask in the
          * prolog because a prolog is already required. */
         if (agx_chip_hal300_path(chip)) {
            hw_vs.info.cull_distance_array_size = 1;
            struct hk_fast_link_key_fs key_cull;
            CHECK(hk_fill_fast_link_key_fs(
               &cmd, hk_fs_variant(color_fs, samples), &hw_vs, &key_cull,
               false));
            CHECK(!key_cull.epilog.defer_api_sample_mask);
            CHECK(key_cull.prolog.api_sample_mask == mask);
            hw_vs.info.cull_distance_array_size = 0;
         }
      }
      hk_api_shader_destroy(&dev->vk, &color_fs->vk, &dev->vk.alloc);
   }

   /* 13. Link-key canonicalization, blend-constant liveness, clear-fill over
    * masked/write-disabled shader-written RTs, and hk_fs_color_written() for
    * preserve_rt. */
   {
      /* 13a. hk_uses_blend_constant() ignores dead/masked/MIN-MAX/logicop
       * channels while honoring live RGB/Alpha constant factors. */
      struct vk_color_blend_state cb = {
         .attachment_count = 1,
         .color_write_enables = 0x1,
         .attachments = {{
            .blend_enable = true,
            .write_mask = 0x7,
            .color_blend_op = VK_BLEND_OP_ADD,
            .src_color_blend_factor = VK_BLEND_FACTOR_ONE,
            .dst_color_blend_factor = VK_BLEND_FACTOR_ZERO,
            .alpha_blend_op = VK_BLEND_OP_ADD,
            .src_alpha_blend_factor = VK_BLEND_FACTOR_CONSTANT_ALPHA,
            .dst_alpha_blend_factor = VK_BLEND_FACTOR_ZERO,
         }},
      };
      /* Alpha is masked out -> blend constant unused. */
      CHECK(!hk_uses_blend_constant(&cb));
      /* Enabling alpha bit activates constant alpha. */
      cb.attachments[0].write_mask = 0xf;
      CHECK(hk_uses_blend_constant(&cb));
      /* Disabling colorWriteEnable or enabling logicOp disables blend constant. */
      cb.color_write_enables = 0x0;
      CHECK(!hk_uses_blend_constant(&cb));
      cb.color_write_enables = 0x1;
      cb.logic_op_enable = true;
      CHECK(!hk_uses_blend_constant(&cb));
      cb.logic_op_enable = false;
      /* MIN/MAX ignore blend factors. */
      cb.attachments[0].alpha_blend_op = VK_BLEND_OP_MIN;
      CHECK(!hk_uses_blend_constant(&cb));
      cb.attachments[0].alpha_blend_op = VK_BLEND_OP_ADD;
      /* Advanced blend ignores standard blend factors. */
      cb.attachments[0].color_blend_op = VK_BLEND_OP_MULTIPLY_EXT;
      CHECK(!hk_uses_blend_constant(&cb));

      /* 13b. Build a 2-RT fragment shader writing both RT0 and RT1. */
      struct hk_shader hw_vs = {0};
      nir_builder nb2 = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "two_rt_fs");
      nir_def *c = nir_imm_vec4(&nb2, 1.0f, 0.5f, 0.25f, 1.0f);
      for (unsigned rt = 0; rt < 2; ++rt) {
         nir_store_output(&nb2, c, nir_imm_int(&nb2, 0),
                          .base = rt, .range = 1, .write_mask = 0xf,
                          .src_type = nir_type_float32,
                          .io_semantics = {.location = FRAG_RESULT_DATA0 + rt,
                                           .num_slots = 1});
         nb2.shader->info.outputs_written |=
            BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt);
      }
      struct hk_api_shader *two_rt_fs = compile_fs(dev, nb2.shader);

      /* Canonicalization in hk_fill_fast_link_key_fs():
       * RT0 = R11G11B10_FLOAT with write_mask=0x7 + dead alpha blend,
       * RT1 = R32_UINT with write_mask=0x1 + blend_enable=true -> both become
       * full 0xf opaque blend keys. */
      {
         const enum pipe_format fmts[2] = {PIPE_FORMAT_R11G11B10_FLOAT,
                                           PIPE_FORMAT_R32_UINT};
         struct hk_cmd_buffer cmd = {0};
         cmd.vk.base.device = &dev->vk;
         cmd.vk.dynamic_graphics_state.ms.rasterization_samples = 1;
         cmd.vk.dynamic_graphics_state.ms.sample_mask = 0x1;
         cmd.vk.dynamic_graphics_state.cb.attachment_count = 2;
         cmd.vk.dynamic_graphics_state.cb.color_write_enables = 0x3;
         cmd.vk.dynamic_graphics_state.cb.attachments[0] =
            (struct vk_color_blend_attachment_state){
               .blend_enable = true,
               .write_mask = 0x7,
               .color_blend_op = VK_BLEND_OP_ADD,
               .src_color_blend_factor = VK_BLEND_FACTOR_ONE,
               .dst_color_blend_factor = VK_BLEND_FACTOR_ZERO,
               .alpha_blend_op = VK_BLEND_OP_ADD,
               .src_alpha_blend_factor = VK_BLEND_FACTOR_SRC_ALPHA,
               .dst_alpha_blend_factor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            };
         cmd.vk.dynamic_graphics_state.cb.attachments[1] =
            (struct vk_color_blend_attachment_state){
               .blend_enable = true,
               .write_mask = 0x1,
               .color_blend_op = VK_BLEND_OP_ADD,
               .src_color_blend_factor = VK_BLEND_FACTOR_SRC_ALPHA,
               .dst_color_blend_factor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
               .alpha_blend_op = VK_BLEND_OP_ADD,
               .src_alpha_blend_factor = VK_BLEND_FACTOR_ONE,
               .dst_alpha_blend_factor = VK_BLEND_FACTOR_ONE,
            };
         cmd.vk.dynamic_graphics_state.cal.color_map[0] = 0;
         cmd.vk.dynamic_graphics_state.cal.color_map[1] = 1;
         cmd.state.gfx.render.color_att_count = 2;
         cmd.state.gfx.render.active_color_mask = 0x3;
         cmd.state.gfx.render.color_att[0].vk_format =
            VK_FORMAT_B10G11R11_UFLOAT_PACK32;
         cmd.state.gfx.render.color_att[1].vk_format = VK_FORMAT_R32_UINT;
         cmd.state.gfx.render.tilebuffer =
            agx_build_tilebuffer_layout(fmts, 2, 1, false);
         cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = two_rt_fs;

         struct hk_fast_link_key_fs key;
         CHECK(hk_fill_fast_link_key_fs(&cmd, hk_fs_variant(two_rt_fs, 1),
                                        &hw_vs, &key, false));
         CHECK(key.epilog.blend.rt[0].colormask == 0xf);
         CHECK(key.epilog.blend.rt[0].mode == agx_opaque_blend_mode());
         CHECK(!key.epilog.blend.rt[0].advanced_blend);
         CHECK(key.epilog.blend.rt[1].colormask == 0xf);
         CHECK(key.epilog.blend.rt[1].mode == agx_opaque_blend_mode());
         CHECK(!key.epilog.blend.rt[1].advanced_blend);

         /* VK_LOGIC_OP_COPY collapses logicop_enable to false. */
         cmd.vk.dynamic_graphics_state.cb.logic_op_enable = true;
         cmd.vk.dynamic_graphics_state.cb.logic_op = VK_LOGIC_OP_COPY;
         CHECK(hk_fill_fast_link_key_fs(&cmd, hk_fs_variant(two_rt_fs, 1),
                                        &hw_vs, &key, false));
         CHECK(!key.epilog.blend.logicop_enable);

         /* All-float MRT collapses VK_LOGIC_OP_XOR; mixed UNORM+float keeps it. */
         const enum pipe_format float_fmts[2] = {PIPE_FORMAT_R16G16B16A16_FLOAT,
                                                 PIPE_FORMAT_R11G11B10_FLOAT};
         cmd.state.gfx.render.color_att[0].vk_format =
            VK_FORMAT_R16G16B16A16_SFLOAT;
         cmd.state.gfx.render.color_att[1].vk_format =
            VK_FORMAT_B10G11R11_UFLOAT_PACK32;
         cmd.state.gfx.render.tilebuffer =
            agx_build_tilebuffer_layout(float_fmts, 2, 1, false);
         cmd.vk.dynamic_graphics_state.cb.logic_op = VK_LOGIC_OP_XOR;
         CHECK(hk_fill_fast_link_key_fs(&cmd, hk_fs_variant(two_rt_fs, 1),
                                        &hw_vs, &key, false));
         CHECK(!key.epilog.blend.logicop_enable);

         const enum pipe_format mixed_fmts[2] = {PIPE_FORMAT_R8G8B8A8_UNORM,
                                                 PIPE_FORMAT_R16G16B16A16_FLOAT};
         cmd.state.gfx.render.color_att[0].vk_format = VK_FORMAT_R8G8B8A8_UNORM;
         cmd.state.gfx.render.color_att[1].vk_format =
            VK_FORMAT_R16G16B16A16_SFLOAT;
         cmd.state.gfx.render.tilebuffer =
            agx_build_tilebuffer_layout(mixed_fmts, 2, 1, false);
         CHECK(hk_fill_fast_link_key_fs(&cmd, hk_fs_variant(two_rt_fs, 1),
                                        &hw_vs, &key, false));
         CHECK(key.epilog.blend.logicop_enable);
      }

      /* 13c. AGX3 clear_fill_rt over masked (write_mask=0) and write-disabled
       * (!colorWriteEnable -> preserve_rt) shader-written RT1 clears
       * preserve_rt and remap[1] = -1, while user_color_written_mask blocks it. */
      if (agx_chip_agx3_path(chip)) {
         for (unsigned mode = 0; mode < 2; ++mode) {
            const enum pipe_format fmts[2] = {PIPE_FORMAT_R8G8B8A8_UNORM,
                                              PIPE_FORMAT_R8G8B8A8_UNORM};
            struct hk_cs cs = {
               .bg_live_mask = 0x3,
               .bg_clear_fill_rt =
                  (uint16_t)(AGX_EPILOG_CLEAR_FILL_ZERO << (1 * 2)),
               .user_color_written_mask = 0x0,
            };
            struct hk_cmd_buffer cmd = {0};
            cmd.vk.base.device = &dev->vk;
            cmd.current_cs.gfx = &cs;
            cmd.vk.dynamic_graphics_state.ms.rasterization_samples = 1;
            cmd.vk.dynamic_graphics_state.ms.sample_mask = 0x1;
            cmd.vk.dynamic_graphics_state.cb.attachment_count = 2;
            cmd.vk.dynamic_graphics_state.cb.color_write_enables =
               mode == 0 ? 0x3 : 0x1;
            cmd.vk.dynamic_graphics_state.cb.attachments[0].write_mask = 0xf;
            cmd.vk.dynamic_graphics_state.cb.attachments[1].write_mask =
               mode == 0 ? 0x0 : 0xf;
            cmd.vk.dynamic_graphics_state.cal.color_map[0] = 0;
            cmd.vk.dynamic_graphics_state.cal.color_map[1] = 1;
            cmd.state.gfx.render.color_att_count = 2;
            cmd.state.gfx.render.active_color_mask = 0x3;
            cmd.state.gfx.render.color_att[0].vk_format =
               VK_FORMAT_R8G8B8A8_UNORM;
            cmd.state.gfx.render.color_att[1].vk_format =
               VK_FORMAT_R8G8B8A8_UNORM;
            cmd.state.gfx.render.tilebuffer =
               agx_build_tilebuffer_layout(fmts, 2, 1, false);
            cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = two_rt_fs;

            struct hk_fast_link_key_fs key;
            CHECK(hk_fill_fast_link_key_fs(&cmd, hk_fs_variant(two_rt_fs, 1),
                                           &hw_vs, &key, false));
            CHECK(key.epilog.clear_fill_rt ==
                  (uint16_t)(AGX_EPILOG_CLEAR_FILL_ZERO << (1 * 2)));
            CHECK(key.epilog.preserve_rt == 0);
            CHECK(key.epilog.remap[1] == -1);

            /* Prior user write to RT1 must suppress clear_fill_rt. */
            cs.user_color_written_mask = 0x2;
            CHECK(hk_fill_fast_link_key_fs(&cmd, hk_fs_variant(two_rt_fs, 1),
                                           &hw_vs, &key, false));
            CHECK(key.epilog.clear_fill_rt == 0);
            CHECK(key.epilog.remap[1] == 1);
            if (mode == 1 && agx_chip_agx3bc_path(chip))
               CHECK(key.epilog.preserve_rt == BITFIELD_BIT(1));
         }

         /* An extra LOAD_OP_DONT_CARE attachment with colorWriteEnable=false
          * (preserve_rt bit outside cf_mask on AGX3B/C) must suppress
          * clear_fill_rt rather than leaving a dangling preserve_rt bit. */
         if (agx_chip_agx3bc_path(chip)) {
            const enum pipe_format fmts3[3] = {
               PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM,
               PIPE_FORMAT_R8G8B8A8_UNORM};
            struct hk_cs cs = {
               .bg_live_mask = 0x3,
               .bg_clear_fill_rt =
                  (uint16_t)(AGX_EPILOG_CLEAR_FILL_ZERO << (1 * 2)),
               .user_color_written_mask = 0x0,
            };
            struct hk_cmd_buffer cmd = {0};
            cmd.vk.base.device = &dev->vk;
            cmd.current_cs.gfx = &cs;
            cmd.vk.dynamic_graphics_state.ms.rasterization_samples = 1;
            cmd.vk.dynamic_graphics_state.ms.sample_mask = 0x1;
            cmd.vk.dynamic_graphics_state.cb.attachment_count = 3;
            cmd.vk.dynamic_graphics_state.cb.color_write_enables = 0x1;
            cmd.vk.dynamic_graphics_state.cb.attachments[0].write_mask = 0xf;
            cmd.vk.dynamic_graphics_state.cb.attachments[1].write_mask = 0xf;
            cmd.vk.dynamic_graphics_state.cb.attachments[2].write_mask = 0xf;
            cmd.vk.dynamic_graphics_state.cal.color_map[0] = 0;
            cmd.vk.dynamic_graphics_state.cal.color_map[1] = 1;
            cmd.vk.dynamic_graphics_state.cal.color_map[2] = 2;
            cmd.state.gfx.render.color_att_count = 3;
            cmd.state.gfx.render.active_color_mask = 0x7;
            cmd.state.gfx.render.color_att[0].vk_format =
               VK_FORMAT_R8G8B8A8_UNORM;
            cmd.state.gfx.render.color_att[1].vk_format =
               VK_FORMAT_R8G8B8A8_UNORM;
            cmd.state.gfx.render.color_att[2].vk_format =
               VK_FORMAT_R8G8B8A8_UNORM;
            cmd.state.gfx.render.tilebuffer =
               agx_build_tilebuffer_layout(fmts3, 3, 1, false);
            cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = two_rt_fs;

            struct hk_fast_link_key_fs key;
            CHECK(hk_fill_fast_link_key_fs(&cmd, hk_fs_variant(two_rt_fs, 1),
                                           &hw_vs, &key, false));
            CHECK(key.epilog.clear_fill_rt == 0);
            CHECK(key.epilog.preserve_rt == (BITFIELD_BIT(1) | BITFIELD_BIT(2)));
         }
      }

      /* 13d. Non-clear-fill colorWriteEnable=false on RT1 (preserve_rt) must
       * report fs_color_written == 0x1 on non-M5 chips (fixing preserve_rt +
       * colormask=0xf leak). */
      {
         struct hk_linked_shader *linked =
            prelink_one(dev, two_rt_fs, 2, 0xf, 0x1, 1, 0x1, false);
         CHECK(!linked->fast_key.fs.pure_noop);
         if (!agx_chip_g17_m5(chip))
            CHECK(linked->fs_color_written == 0x1);
      }

      hk_api_shader_destroy(&dev->vk, &two_rt_fs->vk, &dev->vk.alloc);
   }

   hk_api_shader_destroy(&dev->vk, &dev->null_fs->vk, &dev->vk.alloc);
   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}

int
main(void)
{
   run_for_chip(AGX_CHIP_G13G, 0);
   run_for_chip(AGX_CHIP_G17P, 0);
   run_for_chip(AGX_CHIP_G17G, 0);
   run_for_chip(AGX_CHIP_G18G, 0);
   printf("PASS: test-hk-pure-noop-fs (G13G/G17P/G17G/G18G)\n");
   return 0;
}
