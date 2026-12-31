/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * CPU-only unit tests for producer-EOT dual-store copy fusion (dual_store_rt0):
 *  1. agx_bg_eot dual_store_rt0 shader generation across AGX2, AGX3B, AGX3C (M5),
 *     and AGX3D (G18G), plus invalid-key refusals.
 *  2. hk_fs_analyze_pixel_copy() NIR recognition (txf, affine UV with const,
 *     push constants, UBO, textureSize, uint/sint/float, partial channels) and
 *     refusals (swizzle, arithmetic, discard/demote, side effects, multi-RT,
 *     multi-tex, non-zero LOD, non-2D, varying coords).
 *  3. hk_fs_copy_eval_affine_1to1() exact 1:1 checks, UBO/TEX_DIM evaluation,
 *     >0.0005 texel error refusal, >8192 dimension refusal, Y-flip refusal.
 *  4. hk_sync_strip_fused_copy_vdms() VDM/CDM dependency hoisting, ta_split,
 *     no self-wait, cross-submit prior clamp/pruning, recent_vdm_att merge,
 *     retired[] update, and hk_sync_queue_undo_rollback() exact restore.
 *  5. Record-time hk_try_fold_image_copy() happy path across all 4 chip
 *     families plus WAR bloom, AGX2 gfx_reads_images, memory write, VA alias,
 *     self/depth/stencil alias, format/extent/offset/tiling/ax03 refusals.
 */
#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx3_tile_core.h"
#include "aurora/genxml/agx_pack.h"
#include "aurora/lib/agx_bg_eot.h"
#include "aurora/lib/agx_bg_eot_key.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_device_aurora.h"
#include "aurora/lib/agx_pbe_agx3_core.h"
#include "aurora/lib/agx_tilebuffer.h"
#include "aurora/layout/layout.h"
#include "compiler/nir/nir_builder.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_fs_pixel_copy.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_queue.h"
#include "hk_sync.h"
#include "util/hash_table.h"
#include "util/u_math.h"
#include "vk_format.h"

static unsigned checks;

#define CHECK(cond)                                                            \
   do {                                                                        \
      checks++;                                                                \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         return 1;                                                             \
      }                                                                        \
   } while (0)

struct fake_bo {
   struct agx_bo bo;
   struct agx_va va;
};

static struct fake_bo g_bos[512];
static unsigned g_bo_count;

struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, size_t size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   (void)align;
   (void)flags;
   (void)label;
   assert(g_bo_count < ARRAY_SIZE(g_bos));
   const size_t alloc_size = MAX2(size, (size_t)4096u);
   struct fake_bo *fake = &g_bos[g_bo_count++];
   const uint64_t base =
      dev->shader_base ? dev->shader_base : UINT64_C(0x10000000);
   fake->va = (struct agx_va){
      .addr = base + (uint64_t)g_bo_count * 0x100000u,
      .size_B = alloc_size,
   };
   fake->bo = (struct agx_bo){
      .dev = dev,
      .va = &fake->va,
      .size = alloc_size,
      ._map = calloc(1, alloc_size),
      .refcnt = 100,
   };
   assert(fake->bo._map != NULL);
   return &fake->bo;
}

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint64_t *offset_out)
{
   *offset_out = 0;
   return __wrap_agx_bo_create(&dev->dev, size, 0, 0, NULL);
}

static void
fake_bos_reset(void)
{
   for (unsigned i = 0; i < g_bo_count; ++i) {
      free(g_bos[i].bo._map);
      g_bos[i].bo._map = NULL;
   }
   g_bo_count = 0;
}

static void
init_agx_dev(struct agx_device *dev, enum agx_chip chip)
{
   memset(dev, 0, sizeof(*dev));
   dev->chip = chip;
   dev->shader_base = UINT64_C(0x10000000);
   dev->params.max_attachments = 16;
   dev->params.num_clusters_total = 1;
   dev->params.chip_id =
      chip == AGX_CHIP_G13G ? 0x8103 :
      chip == AGX_CHIP_G15G ? 0x8122 :
      chip == AGX_CHIP_G16G ? 0x8132 :
      chip == AGX_CHIP_G17P ? 0x8140 :
      chip == AGX_CHIP_G17G ? 0x8142 :
      chip == AGX_CHIP_G17C ? 0x6051 : 0x8152;
}

static int
test_agx_bg_eot_dual_store(void)
{
   static const enum agx_chip chips[] = {
      AGX_CHIP_G13G, /* AGX2 */
      AGX_CHIP_G17P, /* AGX3B */
      AGX_CHIP_G17G, /* AGX3C / M5 */
      AGX_CHIP_G18G, /* AGX3D / G18G */
   };
   static const enum pipe_format fmts[] = {
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R32_FLOAT,
      PIPE_FORMAT_R8G8B8A8_SRGB,
      PIPE_FORMAT_R11G11B10_FLOAT,
   };

   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      struct agx_device dev;
      init_agx_dev(&dev, chips[ci]);
      struct agx_bg_eot_cache cache;
      agx_bg_eot_init(&cache, &dev);

      for (unsigned fi = 0; fi < ARRAY_SIZE(fmts); ++fi) {
         const enum pipe_format fmt = fmts[fi];
         struct agx_tilebuffer_layout tib =
            agx_build_tilebuffer_layout(&fmt, 1, 1, false);
         CHECK(!agx_tilebuffer_spills(&tib));
         CHECK(agx_tilebuffer_offset_B(&tib, 0) == 0);

         struct agx_bg_eot_key single_key = {
            .tib = tib,
            .op = {AGX_EOT_STORE},
         };
         enum agx_bg_eot_error err = AGX_BG_EOT_NO_ERROR;
         struct agx_bg_eot_shader *single =
            agx_get_bg_eot_shader_checked(&cache, &single_key, &err);

         struct agx_bg_eot_key dual_key = single_key;
         dual_key.dual_store_rt0 = true;
         err = AGX_BG_EOT_NO_ERROR;
         struct agx_bg_eot_shader *dual =
            agx_get_bg_eot_shader_checked(&cache, &dual_key, &err);

         /* RGBA8_UNORM and RGBA16F must succeed on every chip family. */
         if (fmt == PIPE_FORMAT_R8G8B8A8_UNORM ||
             fmt == PIPE_FORMAT_R16G16B16A16_FLOAT) {
            CHECK(dual != NULL);
            CHECK(err == AGX_BG_EOT_NO_ERROR);
            CHECK(dual->bo != NULL);
            CHECK(dual->info.binary_size > 0);
            if (single != NULL)
               CHECK(dual != single);
         } else if (dual != NULL) {
            CHECK(err == AGX_BG_EOT_NO_ERROR);
            CHECK(dual->bo != NULL);
            CHECK(dual->info.binary_size > 0);
         }
      }

      /* Invalid keys must be refused cleanly. */
      const enum pipe_format rgba8 = PIPE_FORMAT_R8G8B8A8_UNORM;
      struct agx_tilebuffer_layout tib1x =
         agx_build_tilebuffer_layout(&rgba8, 1, 1, false);
      struct agx_tilebuffer_layout tib4x =
         agx_build_tilebuffer_layout(&rgba8, 1, 4, false);
      const enum pipe_format two_fmts[2] = {rgba8, rgba8};
      struct agx_tilebuffer_layout tib2rt =
         agx_build_tilebuffer_layout(two_fmts, 2, 1, false);

      struct agx_bg_eot_key bad_msaa = {
         .tib = tib4x,
         .op = {AGX_EOT_STORE},
         .dual_store_rt0 = true,
      };
      CHECK(agx_get_bg_eot_shader_checked(&cache, &bad_msaa, NULL) == NULL);

      struct agx_bg_eot_key bad_layered = {
         .tib = tib1x,
         .op = {AGX_EOT_STORE},
         .dual_store_rt0 = true,
      };
      bad_layered.tib.layered = true;
      CHECK(agx_get_bg_eot_shader_checked(&cache, &bad_layered, NULL) == NULL);

      struct agx_bg_eot_key bad_mrt = {
         .tib = tib2rt,
         .op = {AGX_EOT_STORE, AGX_EOT_STORE},
         .dual_store_rt0 = true,
      };
      CHECK(agx_get_bg_eot_shader_checked(&cache, &bad_mrt, NULL) == NULL);

      struct agx_bg_eot_key bad_resolve = {
         .tib = tib1x,
         .op = {AGX_EOT_STORE},
         .dual_store_rt0 = true,
         .store_and_resolve = true,
      };
      CHECK(agx_get_bg_eot_shader_checked(&cache, &bad_resolve, NULL) == NULL);

      struct agx_bg_eot_key bad_spill = {
         .tib = tib1x,
         .op = {AGX_EOT_STORE},
         .dual_store_rt0 = true,
      };
      bad_spill.tib.spilled[0] = true;
      CHECK(agx_get_bg_eot_shader_checked(&cache, &bad_spill, NULL) == NULL);

      agx_bg_eot_cleanup(&cache);
      fake_bos_reset();
   }

   return 0;
}

static nir_variable *
create_tex_var(nir_shader *s, enum glsl_sampler_dim dim,
               enum glsl_base_type base_type, unsigned set, unsigned binding,
               bool combined, const char *name)
{
   const struct glsl_type *type =
      combined ? glsl_sampler_type(dim, false, false, base_type)
               : glsl_texture_type(dim, false, base_type);
   nir_variable *var = nir_variable_create(s, nir_var_uniform, type, name);
   var->data.descriptor_set = set;
   var->data.binding = binding;
   return var;
}

static nir_variable *
create_sampler_var(nir_shader *s, unsigned set, unsigned binding,
                   const char *name)
{
   nir_variable *var =
      nir_variable_create(s, nir_var_uniform, glsl_bare_sampler_type(), name);
   var->data.descriptor_set = set;
   var->data.binding = binding;
   return var;
}

static nir_def *
emit_tex_2d(nir_builder *b, nir_texop op, nir_variable *tex_var,
            nir_variable *samp_var, nir_def *coord, nir_def *lod,
            nir_alu_type dest_type)
{
   unsigned num_srcs = 2 + (samp_var ? 1 : 0) + (lod ? 1 : 0);
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, num_srcs);
   tex->op = op;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = dest_type;
   tex->coord_components = 2;

   unsigned i = 0;
   tex->src[i++] =
      nir_tex_src_for_ssa(nir_tex_src_texture_deref,
                          &nir_build_deref_var(b, tex_var)->def);
   if (samp_var) {
      tex->src[i++] =
         nir_tex_src_for_ssa(nir_tex_src_sampler_deref,
                             &nir_build_deref_var(b, samp_var)->def);
   }
   tex->src[i++] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   if (lod)
      tex->src[i++] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);

   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

static void
emit_color_out(nir_builder *b, nir_def *val, unsigned write_mask,
               nir_alu_type src_type, unsigned location)
{
   nir_store_output(b, val, nir_imm_int(b, 0),
                    .write_mask = write_mask,
                    .io_semantics = {.location = location, .num_slots = 1},
                    .src_type = src_type);
}

static nir_builder
init_fs_copy_builder(const nir_shader_compiler_options *opts, const char *name)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, opts, "%s", name);
   b.shader->info.internal = false;
   b.shader->info.fs.origin_upper_left = true;
   return b;
}

static int
test_fs_pixel_copy_nir_analysis(void)
{
   static const nir_shader_compiler_options opts = {0};

   /* 1. texelFetch(tex, ivec2(gl_FragCoord.xy), 0) float/uint/sint */
   {
      static const nir_alu_type types[3] = {
         nir_type_float32, nir_type_uint32, nir_type_int32,
      };
      static const enum glsl_base_type gtypes[3] = {
         GLSL_TYPE_FLOAT, GLSL_TYPE_UINT, GLSL_TYPE_INT,
      };
      static const enum hk_fs_copy_output_type expected_out[3] = {
         HK_FS_COPY_OUT_FLOAT, HK_FS_COPY_OUT_UINT, HK_FS_COPY_OUT_SINT,
      };
      for (unsigned i = 0; i < 3; ++i) {
         nir_builder b = init_fs_copy_builder(&opts, "txf");
         nir_variable *tex =
            create_tex_var(b.shader, GLSL_SAMPLER_DIM_2D, gtypes[i], 1, 3,
                           false, "tex");
         nir_def *fc = nir_load_frag_coord(&b);
         nir_def *icoord = nir_f2i32(&b, nir_trim_vector(&b, fc, 2));
         nir_def *val = emit_tex_2d(&b, nir_texop_txf, tex, NULL, icoord,
                                    nir_imm_int(&b, 0), types[i]);
         emit_color_out(&b, val, 0xf, types[i], FRAG_RESULT_DATA0);
         struct hk_fs_copy_1to1 c = hk_fs_analyze_pixel_copy(b.shader);
         CHECK(c.kind == HK_FS_COPY_TXF);
         CHECK(c.output_type == expected_out[i]);
         CHECK(c.identity_components == 4);
         CHECK(c.tex_set == 1 && c.tex_binding == 3);
         ralloc_free(b.shader);
      }
   }

   /* 2. Affine UV with constant scale */
   {
      nir_builder b = init_fs_copy_builder(&opts, "affine_const");
      nir_variable *tex =
         create_tex_var(b.shader, GLSL_SAMPLER_DIM_2D, GLSL_TYPE_FLOAT, 0, 2,
                        false, "tex");
      nir_variable *samp = create_sampler_var(b.shader, 0, 5, "samp");
      nir_def *fc = nir_trim_vector(&b, nir_load_frag_coord(&b), 2);
      nir_def *uv = nir_fmul(&b, fc, nir_imm_vec2(&b, 1.0f / 1920.0f,
                                                  1.0f / 1080.0f));
      nir_def *val = emit_tex_2d(&b, nir_texop_txl, tex, samp, uv,
                                 nir_imm_float(&b, 0.0f), nir_type_float32);
      emit_color_out(&b, val, 0xf, nir_type_float32, FRAG_RESULT_DATA0);
      struct hk_fs_copy_1to1 c = hk_fs_analyze_pixel_copy(b.shader);
      CHECK(c.kind == HK_FS_COPY_AFFINE_UV);
      CHECK(c.identity_components == 4);
      CHECK(c.tex_set == 0 && c.tex_binding == 2);
      CHECK(c.samp_set == 0 && c.samp_binding == 5);
      CHECK(c.pixel_origin_int == 0);
      CHECK(c.scale[0].src == HK_FS_COPY_SCALAR_CONST);
      CHECK(c.scale[1].src == HK_FS_COPY_SCALAR_CONST);
      CHECK(hk_fs_copy_eval_affine_1to1(c.scale, c.bias, c.pixel_origin_int,
                                        0, NULL, 0, 1920, 1080));
      ralloc_free(b.shader);
   }

   /* 3. Affine UV with push constants */
   {
      nir_builder b = init_fs_copy_builder(&opts, "affine_push");
      nir_variable *tex =
         create_tex_var(b.shader, GLSL_SAMPLER_DIM_2D, GLSL_TYPE_FLOAT, 0, 0,
                        true, "combined");
      nir_def *fc = nir_trim_vector(&b, nir_load_frag_coord(&b), 2);
      nir_def *pc = nir_load_push_constant(&b, 2, 32, nir_imm_int(&b, 0),
                                           .base = 16, .range = 8);
      nir_def *uv = nir_fmul(&b, fc, pc);
      nir_def *val = emit_tex_2d(&b, nir_texop_tex, tex, tex, uv, NULL,
                                 nir_type_float32);
      emit_color_out(&b, val, 0xf, nir_type_float32, FRAG_RESULT_DATA0);
      struct hk_fs_copy_1to1 c = hk_fs_analyze_pixel_copy(b.shader);
      CHECK(c.kind == HK_FS_COPY_AFFINE_UV);
      CHECK(c.scale[0].src == HK_FS_COPY_SCALAR_PUSH && c.scale[0].value == 16);
      CHECK(c.scale[1].src == HK_FS_COPY_SCALAR_PUSH && c.scale[1].value == 20);
      ralloc_free(b.shader);
   }

   /* 4. Affine UV with UBO scale + bias */
   {
      nir_builder b = init_fs_copy_builder(&opts, "affine_ubo");
      nir_variable *tex =
         create_tex_var(b.shader, GLSL_SAMPLER_DIM_2D, GLSL_TYPE_FLOAT, 0, 1,
                        true, "combined");
      nir_def *fc = nir_trim_vector(&b, nir_load_frag_coord(&b), 2);
      nir_def *idx = nir_vulkan_resource_index(
         &b, 1, 32, nir_imm_int(&b, 0), .desc_set = 2, .binding = 4,
         .desc_type = nir_descriptor_type_uniform_buffer);
      nir_def *params = nir_load_ubo(&b, 4, 32, idx, nir_imm_int(&b, 32),
                                     .align_mul = 16, .align_offset = 0,
                                     .range_base = 32, .range = 16);
      nir_def *sc = nir_trim_vector(&b, params, 2);
      nir_def *bi = nir_channels(&b, params, 0xc);
      nir_def *uv = nir_ffma(&b, fc, sc, bi);
      nir_def *val = emit_tex_2d(&b, nir_texop_txl, tex, tex, uv,
                                 nir_imm_float(&b, 0.0f), nir_type_float32);
      emit_color_out(&b, val, 0xf, nir_type_float32, FRAG_RESULT_DATA0);
      struct hk_fs_copy_1to1 c = hk_fs_analyze_pixel_copy(b.shader);
      CHECK(c.kind == HK_FS_COPY_AFFINE_UV);
      CHECK(c.ubo_set == 2 && c.ubo_binding == 4);
      CHECK(c.ubo_min_offset == 32 && c.ubo_bytes == 16);
      CHECK(c.scale[0].src == HK_FS_COPY_SCALAR_UBO && c.scale[0].value == 32);
      CHECK(c.scale[1].src == HK_FS_COPY_SCALAR_UBO && c.scale[1].value == 36);
      CHECK(c.bias[0].src == HK_FS_COPY_SCALAR_UBO && c.bias[0].value == 40);
      CHECK(c.bias[1].src == HK_FS_COPY_SCALAR_UBO && c.bias[1].value == 44);
      const float ubo_floats[4] = {1.0f / 1280.0f, 1.0f / 720.0f, 0.0f, 0.0f};
      CHECK(hk_fs_copy_eval_affine_1to1(c.scale, c.bias, c.pixel_origin_int,
                                        c.ubo_min_offset,
                                        (const uint8_t *)ubo_floats,
                                        sizeof(ubo_floats), 1280, 720));
      ralloc_free(b.shader);
   }

   /* 5. Affine UV with textureSize(tex, 0) divisor */
   {
      nir_builder b = init_fs_copy_builder(&opts, "affine_txs");
      nir_variable *tex =
         create_tex_var(b.shader, GLSL_SAMPLER_DIM_2D, GLSL_TYPE_FLOAT, 0, 0,
                        true, "combined");
      nir_tex_instr *txs = nir_tex_instr_create(b.shader, 2);
      txs->op = nir_texop_txs;
      txs->sampler_dim = GLSL_SAMPLER_DIM_2D;
      txs->dest_type = nir_type_int32;
      txs->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref,
                                        &nir_build_deref_var(&b, tex)->def);
      txs->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
      nir_def_init(&txs->instr, &txs->def, 2, 32);
      nir_builder_instr_insert(&b, &txs->instr);

      nir_def *dim_f = nir_i2f32(&b, &txs->def);
      nir_def *fc = nir_trim_vector(&b, nir_load_frag_coord(&b), 2);
      nir_def *uv = nir_fdiv(&b, fc, dim_f);
      nir_def *val = emit_tex_2d(&b, nir_texop_txl, tex, tex, uv,
                                 nir_imm_float(&b, 0.0f), nir_type_float32);
      emit_color_out(&b, val, 0xf, nir_type_float32, FRAG_RESULT_DATA0);
      struct hk_fs_copy_1to1 c = hk_fs_analyze_pixel_copy(b.shader);
      CHECK(c.kind == HK_FS_COPY_AFFINE_UV);
      CHECK(c.scale[0].src == HK_FS_COPY_SCALAR_TEX_DIM && c.scale[0].inv &&
            c.scale[0].value == 0);
      CHECK(c.scale[1].src == HK_FS_COPY_SCALAR_TEX_DIM && c.scale[1].inv &&
            c.scale[1].value == 1);
      CHECK(hk_fs_copy_eval_affine_1to1(c.scale, c.bias, c.pixel_origin_int,
                                        0, NULL, 0, 1920, 1080));
      CHECK(!hk_fs_copy_eval_affine_1to1(c.scale, c.bias, c.pixel_origin_int,
                                         0, NULL, 0, 8193, 1080));
      ralloc_free(b.shader);
   }

   /* 6. vec3 + const alpha -> identity_components == 3 */
   {
      nir_builder b = init_fs_copy_builder(&opts, "rgb_const_a");
      nir_variable *tex =
         create_tex_var(b.shader, GLSL_SAMPLER_DIM_2D, GLSL_TYPE_FLOAT, 0, 0,
                        false, "tex");
      nir_def *icoord = nir_f2i32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
      nir_def *val = emit_tex_2d(&b, nir_texop_txf, tex, NULL, icoord,
                                 nir_imm_int(&b, 0), nir_type_float32);
      nir_def *rgb1 = nir_vec4(&b, nir_channel(&b, val, 0),
                               nir_channel(&b, val, 1), nir_channel(&b, val, 2),
                               nir_imm_float(&b, 1.0f));
      emit_color_out(&b, rgb1, 0xf, nir_type_float32, FRAG_RESULT_DATA0);
      struct hk_fs_copy_1to1 c = hk_fs_analyze_pixel_copy(b.shader);
      CHECK(c.kind == HK_FS_COPY_TXF);
      CHECK(c.identity_components == 3);
      ralloc_free(b.shader);
   }

   /* 7. DXVK-shaped FS: 16-bit push-constant-indexed 2048-entry sampler array,
    * non-zero static texture & UBO array indices, UBO ffma at offset 0x2c0,
    * disjoint scalar color stores, and invariance across agx_preprocess_nir
    * (which sets nir->info.io_lowered = true). */
   {
      nir_builder b =
         init_fs_copy_builder(&agx_nir_options, "dxvk_bindless_sampler_heap");
      const struct glsl_type *tex_arr_type = glsl_array_type(
         glsl_texture_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT), 8, 0);
      nir_variable *tex_arr =
         nir_variable_create(b.shader, nir_var_uniform, tex_arr_type, "texs");
      tex_arr->data.descriptor_set = 2;
      tex_arr->data.binding = 1;

      const struct glsl_type *samp_arr_type =
         glsl_array_type(glsl_bare_sampler_type(), 2048, 0);
      nir_variable *samp_arr = nir_variable_create(
         b.shader, nir_var_uniform, samp_arr_type, "samplers");
      samp_arr->data.descriptor_set = 0;
      samp_arr->data.binding = 0;

      nir_def *fc = nir_trim_vector(&b, nir_load_frag_coord(&b), 2);
      nir_def *ubo_idx = nir_vulkan_resource_index(
         &b, 1, 32, nir_imm_int(&b, 5), .desc_set = 1, .binding = 0,
         .desc_type = nir_descriptor_type_uniform_buffer);
      nir_def *params = nir_load_ubo(&b, 4, 32, ubo_idx, nir_imm_int(&b, 704),
                                     .align_mul = 16, .align_offset = 0,
                                     .range_base = 704, .range = 16);
      nir_def *bias = nir_trim_vector(&b, params, 2);
      nir_def *scale = nir_channels(&b, params, 0xc);
      nir_def *uv = nir_ffma(&b, fc, scale, bias);

      nir_def *pc_u16 = nir_load_push_constant(&b, 1, 16, nir_imm_int(&b, 0),
                                               .base = 220, .range = 2);
      nir_def *samp_idx =
         nir_umin(&b, nir_u2u32(&b, pc_u16), nir_imm_int(&b, 2047));

      nir_deref_instr *tex_deref =
         nir_build_deref_array_imm(&b, nir_build_deref_var(&b, tex_arr), 3);
      nir_deref_instr *samp_deref =
         nir_build_deref_array(&b, nir_build_deref_var(&b, samp_arr), samp_idx);

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->src[0] =
         nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tex_deref->def);
      tex->src[1] =
         nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &samp_deref->def);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);

      for (unsigned ch = 0; ch < 4; ++ch) {
         nir_store_output(&b, nir_channel(&b, &tex->def, ch),
                          nir_imm_int(&b, 0), .write_mask = 1, .component = ch,
                          .io_semantics = {.location = FRAG_RESULT_DATA0,
                                           .num_slots = 1},
                          .src_type = nir_type_float32);
      }

      agx_preprocess_nir_native(b.shader, AGX_CHIP_G17P);
      CHECK(b.shader->info.io_lowered);

      struct hk_fs_copy_1to1 c = hk_fs_analyze_pixel_copy(b.shader);
      CHECK(c.kind == HK_FS_COPY_AFFINE_UV);
      CHECK(c.output_type == HK_FS_COPY_OUT_FLOAT);
      CHECK(c.identity_components == 4);
      CHECK(c.tex_set == 2 && c.tex_binding == 1 && c.tex_array_idx == 3);
      CHECK(c.samp_set == 0 && c.samp_binding == 0);
      CHECK(c.samp_idx_is_push && c.samp_idx_bits == 16 &&
            c.samp_idx_shift == 0 && c.samp_idx_push_off == 220 &&
            c.samp_idx_mask == 0xffffu && c.samp_idx_clamp == 2047u);
      CHECK(c.ubo_set == 1 && c.ubo_binding == 0 && c.ubo_array_idx == 5);
      CHECK(c.ubo_min_offset == 704 && c.ubo_bytes == 16);
      CHECK(c.bias[0].src == HK_FS_COPY_SCALAR_UBO && c.bias[0].value == 704);
      CHECK(c.bias[1].src == HK_FS_COPY_SCALAR_UBO && c.bias[1].value == 708);
      CHECK(c.scale[0].src == HK_FS_COPY_SCALAR_UBO && c.scale[0].value == 712);
      CHECK(c.scale[1].src == HK_FS_COPY_SCALAR_UBO && c.scale[1].value == 716);
      const float ubo_4k[4] = {0.0f, 0.0f, 1.0f / 3840.0f, 1.0f / 2160.0f};
      CHECK(hk_fs_copy_eval_affine_1to1(c.scale, c.bias, c.pixel_origin_int,
                                        c.ubo_min_offset,
                                        (const uint8_t *)ubo_4k,
                                        sizeof(ubo_4k), 3840, 2160));

      /* Verify push-offset population handles non-zero array indices,
       * PARTIALLY_BOUND/UAB flags, and rejects OOB static indices cleanly. */
      const size_t layout_sz =
         sizeof(struct hk_descriptor_set_layout) +
         2 * sizeof(struct hk_descriptor_set_binding_layout);
      struct hk_descriptor_set_layout *push_l0 = calloc(1, layout_sz);
      struct hk_descriptor_set_layout *push_l1 = calloc(1, layout_sz);
      struct hk_descriptor_set_layout *push_l2 = calloc(1, layout_sz);
      CHECK(push_l0 && push_l1 && push_l2);
      push_l0->vk.flags =
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
      push_l0->native_sampler_indices = true;
      push_l0->binding_count = 1;
      push_l0->binding[0] = (struct hk_descriptor_set_binding_layout){
         .type = VK_DESCRIPTOR_TYPE_SAMPLER,
         .flags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                  VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
         .array_size = 2048,
         .offset = 64,
         .stride = 72,
      };
      push_l1->vk.flags =
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
      push_l1->binding_count = 1;
      push_l1->binding[0] = (struct hk_descriptor_set_binding_layout){
         .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .array_size = 8,
         .offset = 16,
         .stride = sizeof(struct hk_buffer_address),
      };
      push_l2->vk.flags =
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
      push_l2->native_sampler_indices = true;
      push_l2->binding_count = 2;
      push_l2->binding[1] = (struct hk_descriptor_set_binding_layout){
         .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .flags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
         .array_size = 8,
         .offset = 128,
         .stride = 72,
      };
      struct vk_descriptor_set_layout *layouts[3] = {
         &push_l0->vk,
         &push_l1->vk,
         &push_l2->vk,
      };
      hk_fs_copy_populate_push_offsets(&c, 3, layouts, 72);
      CHECK(c.tex_push_off == 128 + 3 * 72 + 1);
      CHECK(c.samp_push_off == 64 + 1);
      CHECK(c.samp_push_array_size == 2048);
      CHECK(c.ubo_push_off == 16 + 5 * sizeof(struct hk_buffer_address) + 1);

      /* OOB static element index must be refused (0), never clamped. */
      c.tex_array_idx = 8;
      c.tex_push_off = 0;
      hk_fs_copy_populate_push_offsets(&c, 3, layouts, 72);
      CHECK(c.tex_push_off == 0);

      free(push_l0);
      free(push_l1);
      free(push_l2);
      ralloc_free(b.shader);
   }

   /* 8. Narrowing after clamp on push-constant sampler index:
    * - u2u8(umin(pc_u16, 10)) must be rejected because upper bits of pc_u16
    *   can exceed 10 before narrowing (e.g. 0x0100 -> NIR 10, masked 0).
    * - u2u8(umin(pc_u16 & 0xff, 10)) must be accepted because bits above the
    *   narrowed width are already masked off and clamp <= 0xff. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_builder b = init_fs_copy_builder(
         &opts, mode == 0 ? "refuse_narrow_after_clamp"
                          : "accept_narrow_after_masked_clamp");
      const struct glsl_type *tex_arr_type = glsl_array_type(
         glsl_texture_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT), 4, 0);
      nir_variable *tex_arr =
         nir_variable_create(b.shader, nir_var_uniform, tex_arr_type, "texs");
      tex_arr->data.descriptor_set = 0;
      tex_arr->data.binding = 1;

      const struct glsl_type *samp_arr_type =
         glsl_array_type(glsl_bare_sampler_type(), 16, 0);
      nir_variable *samp_arr = nir_variable_create(
         b.shader, nir_var_uniform, samp_arr_type, "samplers");
      samp_arr->data.descriptor_set = 0;
      samp_arr->data.binding = 0;

      nir_def *fc = nir_trim_vector(&b, nir_load_frag_coord(&b), 2);
      nir_def *uv = nir_fmul(&b, fc, nir_imm_vec2(&b, 1.0f / 64.0f, 1.0f / 64.0f));

      nir_def *pc_u16 = nir_load_push_constant(&b, 1, 16, nir_imm_int(&b, 0),
                                               .base = 16, .range = 2);
      nir_def *clamped_in = mode == 0 ? pc_u16 : nir_iand_imm(&b, pc_u16, 0xff);
      nir_def *clamped = nir_umin(&b, clamped_in, nir_imm_intN_t(&b, 10, 16));
      nir_def *samp_idx = nir_u2u32(&b, nir_u2u8(&b, clamped));

      nir_deref_instr *tex_deref =
         nir_build_deref_array_imm(&b, nir_build_deref_var(&b, tex_arr), 0);
      nir_deref_instr *samp_deref =
         nir_build_deref_array(&b, nir_build_deref_var(&b, samp_arr), samp_idx);

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->src[0] =
         nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tex_deref->def);
      tex->src[1] =
         nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &samp_deref->def);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);

      emit_color_out(&b, &tex->def, 0xf, nir_type_float32, FRAG_RESULT_DATA0);

      struct hk_fs_copy_1to1 c = hk_fs_analyze_pixel_copy(b.shader);
      if (mode == 0) {
         CHECK(c.kind == HK_FS_COPY_NONE);
      } else {
         CHECK(c.kind == HK_FS_COPY_AFFINE_UV);
         CHECK(c.samp_idx_is_push && c.samp_idx_bits == 16 &&
               c.samp_idx_push_off == 16 && c.samp_idx_mask == 0xffu &&
               c.samp_idx_clamp == 10u);
      }
      ralloc_free(b.shader);
   }

   /* Refusal A: swizzled channels (tex.bgra) */
   {
      nir_builder b = init_fs_copy_builder(&opts, "refuse_swizzle");
      nir_variable *tex =
         create_tex_var(b.shader, GLSL_SAMPLER_DIM_2D, GLSL_TYPE_FLOAT, 0, 0,
                        false, "tex");
      nir_def *icoord = nir_f2i32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
      nir_def *val = emit_tex_2d(&b, nir_texop_txf, tex, NULL, icoord,
                                 nir_imm_int(&b, 0), nir_type_float32);
      const unsigned swiz[4] = {2, 1, 0, 3};
      emit_color_out(&b, nir_swizzle(&b, val, swiz, 4), 0xf, nir_type_float32,
                     FRAG_RESULT_DATA0);
      CHECK(hk_fs_analyze_pixel_copy(b.shader).kind == HK_FS_COPY_NONE);
      ralloc_free(b.shader);
   }

   /* Refusal B: color arithmetic */
   {
      nir_builder b = init_fs_copy_builder(&opts, "refuse_arith");
      nir_variable *tex =
         create_tex_var(b.shader, GLSL_SAMPLER_DIM_2D, GLSL_TYPE_FLOAT, 0, 0,
                        false, "tex");
      nir_def *icoord = nir_f2i32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
      nir_def *val = emit_tex_2d(&b, nir_texop_txf, tex, NULL, icoord,
                                 nir_imm_int(&b, 0), nir_type_float32);
      emit_color_out(&b, nir_fmul_imm(&b, val, 0.5f), 0xf, nir_type_float32,
                     FRAG_RESULT_DATA0);
      CHECK(hk_fs_analyze_pixel_copy(b.shader).kind == HK_FS_COPY_NONE);
      ralloc_free(b.shader);
   }

   /* Refusal C: discard / demote */
   {
      nir_builder b = init_fs_copy_builder(&opts, "refuse_demote");
      nir_variable *tex =
         create_tex_var(b.shader, GLSL_SAMPLER_DIM_2D, GLSL_TYPE_FLOAT, 0, 0,
                        false, "tex");
      nir_def *fc = nir_load_frag_coord(&b);
      nir_demote_if(&b, nir_flt_imm(&b, nir_channel(&b, fc, 0), 8.0f));
      nir_def *icoord = nir_f2i32(&b, nir_trim_vector(&b, fc, 2));
      nir_def *val = emit_tex_2d(&b, nir_texop_txf, tex, NULL, icoord,
                                 nir_imm_int(&b, 0), nir_type_float32);
      emit_color_out(&b, val, 0xf, nir_type_float32, FRAG_RESULT_DATA0);
      CHECK(hk_fs_analyze_pixel_copy(b.shader).kind == HK_FS_COPY_NONE);
      ralloc_free(b.shader);
   }

   /* Refusal D: side effect (SSBO store) */
   {
      nir_builder b = init_fs_copy_builder(&opts, "refuse_ssbo");
      nir_variable *tex =
         create_tex_var(b.shader, GLSL_SAMPLER_DIM_2D, GLSL_TYPE_FLOAT, 0, 0,
                        false, "tex");
      nir_def *icoord = nir_f2i32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
      nir_def *val = emit_tex_2d(&b, nir_texop_txf, tex, NULL, icoord,
                                 nir_imm_int(&b, 0), nir_type_float32);
      nir_store_ssbo(&b, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0), .write_mask = 1);
      emit_color_out(&b, val, 0xf, nir_type_float32, FRAG_RESULT_DATA0);
      CHECK(hk_fs_analyze_pixel_copy(b.shader).kind == HK_FS_COPY_NONE);
      ralloc_free(b.shader);
   }

   /* Refusal E: multi-RT output */
   {
      nir_builder b = init_fs_copy_builder(&opts, "refuse_mrt");
      nir_variable *tex =
         create_tex_var(b.shader, GLSL_SAMPLER_DIM_2D, GLSL_TYPE_FLOAT, 0, 0,
                        false, "tex");
      nir_def *icoord = nir_f2i32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
      nir_def *val = emit_tex_2d(&b, nir_texop_txf, tex, NULL, icoord,
                                 nir_imm_int(&b, 0), nir_type_float32);
      emit_color_out(&b, val, 0xf, nir_type_float32, FRAG_RESULT_DATA0);
      emit_color_out(&b, val, 0xf, nir_type_float32, FRAG_RESULT_DATA1);
      CHECK(hk_fs_analyze_pixel_copy(b.shader).kind == HK_FS_COPY_NONE);
      ralloc_free(b.shader);
   }

   /* Refusal F: non-zero LOD */
   {
      nir_builder b = init_fs_copy_builder(&opts, "refuse_lod");
      nir_variable *tex =
         create_tex_var(b.shader, GLSL_SAMPLER_DIM_2D, GLSL_TYPE_FLOAT, 0, 0,
                        false, "tex");
      nir_def *icoord = nir_f2i32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
      nir_def *val = emit_tex_2d(&b, nir_texop_txf, tex, NULL, icoord,
                                 nir_imm_int(&b, 1), nir_type_float32);
      emit_color_out(&b, val, 0xf, nir_type_float32, FRAG_RESULT_DATA0);
      CHECK(hk_fs_analyze_pixel_copy(b.shader).kind == HK_FS_COPY_NONE);
      ralloc_free(b.shader);
   }

   /* Refusal G: interpolated varying UV instead of gl_FragCoord */
   {
      nir_builder b = init_fs_copy_builder(&opts, "refuse_varying");
      nir_variable *tex =
         create_tex_var(b.shader, GLSL_SAMPLER_DIM_2D, GLSL_TYPE_FLOAT, 0, 0,
                        true, "combined");
      nir_def *bary = nir_load_barycentric_pixel(&b, INTERP_MODE_SMOOTH);
      nir_def *uv = nir_load_interpolated_input(
         &b, 2, 32, bary, nir_imm_int(&b, 0),
         .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
      nir_def *val = emit_tex_2d(&b, nir_texop_txl, tex, tex, uv,
                                 nir_imm_float(&b, 0.0f), nir_type_float32);
      emit_color_out(&b, val, 0xf, nir_type_float32, FRAG_RESULT_DATA0);
      CHECK(hk_fs_analyze_pixel_copy(b.shader).kind == HK_FS_COPY_NONE);
      ralloc_free(b.shader);
   }

   /* Refusal H: lower-left origin */
   {
      nir_builder b = init_fs_copy_builder(&opts, "refuse_lower_left");
      b.shader->info.fs.origin_upper_left = false;
      nir_variable *tex =
         create_tex_var(b.shader, GLSL_SAMPLER_DIM_2D, GLSL_TYPE_FLOAT, 0, 0,
                        false, "tex");
      nir_def *icoord =
         nir_f2i32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
      nir_def *val = emit_tex_2d(&b, nir_texop_txf, tex, NULL, icoord,
                                 nir_imm_int(&b, 0), nir_type_float32);
      emit_color_out(&b, val, 0xf, nir_type_float32, FRAG_RESULT_DATA0);
      CHECK(hk_fs_analyze_pixel_copy(b.shader).kind == HK_FS_COPY_NONE);
      ralloc_free(b.shader);
   }

   /* Refusal I: internal driver shader */
   {
      nir_builder b = init_fs_copy_builder(&opts, "refuse_internal");
      b.shader->info.internal = true;
      nir_variable *tex =
         create_tex_var(b.shader, GLSL_SAMPLER_DIM_2D, GLSL_TYPE_FLOAT, 0, 0,
                        false, "tex");
      nir_def *icoord =
         nir_f2i32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
      nir_def *val = emit_tex_2d(&b, nir_texop_txf, tex, NULL, icoord,
                                 nir_imm_int(&b, 0), nir_type_float32);
      emit_color_out(&b, val, 0xf, nir_type_float32, FRAG_RESULT_DATA0);
      CHECK(hk_fs_analyze_pixel_copy(b.shader).kind == HK_FS_COPY_NONE);
      ralloc_free(b.shader);
   }

   return 0;
}

static struct hk_fs_copy_scalar
sc_const(float v)
{
   return (struct hk_fs_copy_scalar){
      .src = HK_FS_COPY_SCALAR_CONST,
      .value = fui(v),
   };
}

static int
test_fs_copy_eval_affine_1to1(void)
{
   const struct hk_fs_copy_scalar zero[2] = {sc_const(0.0f), sc_const(0.0f)};

   /* Exact half-pixel frag_coord mapping. */
   const struct hk_fs_copy_scalar s_1080p[2] = {
      sc_const(1.0f / 1920.0f),
      sc_const(1.0f / 1080.0f),
   };
   CHECK(hk_fs_copy_eval_affine_1to1(s_1080p, zero, 0, 0, NULL, 0, 1920, 1080));
   CHECK(!hk_fs_copy_eval_affine_1to1(s_1080p, zero, 0, 0, NULL, 0, 1280, 720));

   /* Integer pixel origin (x * (1/w) + 0.5/w). */
   const struct hk_fs_copy_scalar half_bias[2] = {
      sc_const(0.5f / 1920.0f),
      sc_const(0.5f / 1080.0f),
   };
   CHECK(hk_fs_copy_eval_affine_1to1(s_1080p, half_bias, 0x3, 0, NULL, 0,
                                     1920, 1080));
   CHECK(!hk_fs_copy_eval_affine_1to1(s_1080p, zero, 0x3, 0, NULL, 0,
                                      1920, 1080));

   /* Boundary error check: 0.0004 texels accepted, 0.0006 texels refused. */
   const struct hk_fs_copy_scalar tiny_bias[2] = {
      sc_const(0.0004f / 1920.0f),
      sc_const(0.0f),
   };
   const struct hk_fs_copy_scalar bad_bias[2] = {
      sc_const(0.0006f / 1920.0f),
      sc_const(0.0f),
   };
   CHECK(hk_fs_copy_eval_affine_1to1(s_1080p, tiny_bias, 0, 0, NULL, 0,
                                     1920, 1080));
   CHECK(!hk_fs_copy_eval_affine_1to1(s_1080p, bad_bias, 0, 0, NULL, 0,
                                      1920, 1080));

   /* Y-flip must be refused. */
   const struct hk_fs_copy_scalar yflip_scale[2] = {
      sc_const(1.0f / 1920.0f),
      sc_const(-1.0f / 1080.0f),
   };
   const struct hk_fs_copy_scalar yflip_bias[2] = {
      sc_const(0.0f),
      sc_const(1.0f),
   };
   CHECK(!hk_fs_copy_eval_affine_1to1(yflip_scale, yflip_bias, 0, 0, NULL, 0,
                                      1920, 1080));

   /* Max dim boundary: 8192 accepted, 8193 refused. */
   const struct hk_fs_copy_scalar txs_scale[2] = {
      {.src = HK_FS_COPY_SCALAR_TEX_DIM, .inv = true, .value = 0},
      {.src = HK_FS_COPY_SCALAR_TEX_DIM, .inv = true, .value = 1},
   };
   CHECK(hk_fs_copy_eval_affine_1to1(txs_scale, zero, 0, 0, NULL, 0,
                                     HK_FS_COPY_MAX_DIM, HK_FS_COPY_MAX_DIM));
   CHECK(!hk_fs_copy_eval_affine_1to1(txs_scale, zero, 0, 0, NULL, 0,
                                      HK_FS_COPY_MAX_DIM + 1, 1024));

   /* UBO bounds & NaN refusal. */
   const struct hk_fs_copy_scalar ubo_scale[2] = {
      {.src = HK_FS_COPY_SCALAR_UBO, .value = 16},
      {.src = HK_FS_COPY_SCALAR_UBO, .value = 20},
   };
   const float good_ubo[2] = {1.0f / 640.0f, 1.0f / 480.0f};
   const float nan_ubo[2] = {NAN, 1.0f / 480.0f};
   CHECK(hk_fs_copy_eval_affine_1to1(ubo_scale, zero, 0, 16,
                                     (const uint8_t *)good_ubo,
                                     sizeof(good_ubo), 640, 480));
   CHECK(!hk_fs_copy_eval_affine_1to1(ubo_scale, zero, 0, 16,
                                      (const uint8_t *)good_ubo, 4, 640, 480));
   CHECK(!hk_fs_copy_eval_affine_1to1(ubo_scale, zero, 0, 16,
                                      (const uint8_t *)nan_ubo,
                                      sizeof(nan_ubo), 640, 480));

   /* Unresolved PUSH scalar must be refused. */
   const struct hk_fs_copy_scalar push_scale[2] = {
      {.src = HK_FS_COPY_SCALAR_PUSH, .value = 0},
      sc_const(1.0f / 480.0f),
   };
   CHECK(!hk_fs_copy_eval_affine_1to1(push_scale, zero, 0, 0, NULL, 0,
                                      640, 480));

   return 0;
}

static struct hk_cs *
sync_add_cs(struct hk_cmd_buffer *cmd, struct hk_cs *cs, enum hk_cs_type type,
            uint16_t kind, uint32_t seq)
{
   memset(cs, 0, sizeof(*cs));
   cs->cmd = cmd;
   cs->type = type;
   cs->sync.seq = seq;
   cs->sync.kind = kind;
   list_addtail(&cs->node, &cmd->control_streams);
   return cs;
}

static int
test_sync_strip_fused_copy_vdms(void)
{
   /* Case A + B + D:
    * Prior submit: submitted[VDM]=5, submitted[CDM]=10, retired_ord={0,0}.
    * Current submit streams (in order):
    *   0: CDM1 (prep RT_B)
    *   1: VDM1 (prior writer of RT_B)
    *   2: VDM2 (prod RT_A — independent of CDM1 & VDM1)
    *   3: VDM3 (copy RT_A -> RT_B — depends on VDM2 & CDM1; stripped!)
    *   4: VDM4 (reads RT_B — depends on VDM3)
    *   5: CDM2 (reads RT_B — depends on VDM3)
    */
   struct hk_device dev = {0};
   dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev.dev.chip = AGX_CHIP_G17P;

   struct hk_queue queue = {0};
   queue.sync.exact_prior = true;
   queue.sync.submitted[HK_SYNC_VDM] = 5;
   queue.sync.submitted[HK_SYNC_CDM] = 10;
   queue.sync.last_absolute[HK_SYNC_GFX_FRAG][HK_SYNC_VDM] = 5;
   queue.sync.tail[HK_SYNC_GFX_FRAG][HK_SYNC_VDM] = 5;
   queue.sync.retired_count = 1;
   queue.sync.retired_next = 1;
   queue.sync.retired[0] = (struct hk_sync_retired){
      .point = 1,
      .ord = {5, 10},
   };

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.base.device = &dev.vk;
   list_inithead(&cmd.control_streams);

   const void *img_a = (const void *)(uintptr_t)0x1000;
   const void *img_b = (const void *)(uintptr_t)0x2000;
   const uint64_t bloom_a = hk_sync_image_bloom(0x100000);
   const uint64_t bloom_b = hk_sync_image_bloom(0x200000);

   struct hk_cs cs_storage[6];
   sync_add_cs(&cmd, &cs_storage[0], HK_CS_CDM, HK_SYNC_COMPUTE, 1);
   sync_add_cs(&cmd, &cs_storage[1], HK_CS_VDM, HK_SYNC_GFX_FRAG, 2);
   sync_add_cs(&cmd, &cs_storage[2], HK_CS_VDM, HK_SYNC_GFX_FRAG, 3);
   sync_add_cs(&cmd, &cs_storage[3], HK_CS_VDM, HK_SYNC_GFX_FRAG, 4);
   sync_add_cs(&cmd, &cs_storage[4], HK_CS_VDM, HK_SYNC_GFX_FRAG, 5);
   sync_add_cs(&cmd, &cs_storage[5], HK_CS_CDM, HK_SYNC_COMPUTE, 6);

   /* Populate resolved[] directly as hk_sync_resolve_submit_ex() produces it. */
   struct hk_sync_resolved resolved[6] = {
      /* 0: CDM1 */
      {.index = 1,
       .barrier = {DRM_ASAHI_BARRIER_NONE, DRM_ASAHI_BARRIER_NONE}},
      /* 1: VDM1 */
      {.index = 1,
       .barrier = {DRM_ASAHI_BARRIER_NONE, DRM_ASAHI_BARRIER_NONE},
       .barrier_ta = {DRM_ASAHI_BARRIER_NONE, DRM_ASAHI_BARRIER_NONE}},
      /* 2: VDM2 (prod RT_A, independent of VDM1 and CDM1) */
      {.index = 2,
       .barrier = {DRM_ASAHI_BARRIER_NONE, DRM_ASAHI_BARRIER_NONE},
       .barrier_ta = {DRM_ASAHI_BARRIER_NONE, DRM_ASAHI_BARRIER_NONE}},
      /* 3: VDM3 (copy RT_A -> RT_B, depends on VDM2 and CDM1) */
      {.index = 3,
       .barrier = {2, 1},
       .barrier_ta = {2, 1}},
      /* 4: VDM4 (reads RT_B from VDM3, TA independent) */
      {.index = 4,
       .barrier = {3, DRM_ASAHI_BARRIER_NONE},
       .barrier_ta = {DRM_ASAHI_BARRIER_NONE, DRM_ASAHI_BARRIER_NONE},
       .ta_split = true},
      /* 5: CDM2 (reads RT_B from VDM3) */
      {.index = 2,
       .barrier = {3, DRM_ASAHI_BARRIER_NONE}},
   };

   /* Populate post-resolve queue state as hk_sync_resolve_submit_ex() does. */
   const uint64_t prior_base[HK_SYNC_NUM_SQ] = {5, 10};
   uint32_t sq_vdm_count = 4;
   queue.sync.submitted[HK_SYNC_VDM] = 9;
   queue.sync.submitted[HK_SYNC_CDM] = 12;
   queue.sync.last_absolute[HK_SYNC_GFX_FRAG][HK_SYNC_VDM] = 8; /* VDM3 */
   queue.sync.tail[HK_SYNC_GFX_FRAG][HK_SYNC_VDM] = 9;          /* VDM4 */
   queue.sync.last_heap_slot[0][HK_SYNC_VDM] = 8;
   queue.sync.retired_count = 2;
   queue.sync.retired_next = 2;
   queue.sync.retired[1] = (struct hk_sync_retired){
      .point = 2,
      .ord = {9, 12},
   };

   /* Add recent_vdm_att entries for VDM1 (ord 6), VDM2 (ord 7, RT_A),
    * VDM3 (ord 8, RT_B), VDM4 (ord 9). */
   queue.sync.recent_vdm_att_count = 4;
   queue.sync.recent_vdm_att_next = 4;
   queue.sync.recent_vdm_att[0] = (struct hk_sync_vdm_att){
      .ordinal = 6,
      .att_bloom = bloom_b,
      .atts_exact = true,
   };
   hk_sync_att_list_add(&queue.sync.recent_vdm_att[0].written_atts,
                        img_b, 0, 0, 1, HK_SYNC_ATT_COLOR);
   queue.sync.recent_vdm_att[1] = (struct hk_sync_vdm_att){
      .ordinal = 7,
      .att_bloom = bloom_a,
      .atts_exact = true,
   };
   hk_sync_att_list_add(&queue.sync.recent_vdm_att[1].written_atts,
                        img_a, 0, 0, 1, HK_SYNC_ATT_COLOR);
   queue.sync.recent_vdm_att[2] = (struct hk_sync_vdm_att){
      .ordinal = 8,
      .att_bloom = bloom_b,
      .atts_exact = true,
   };
   hk_sync_att_list_add(&queue.sync.recent_vdm_att[2].written_atts,
                        img_b, 0, 0, 1, HK_SYNC_ATT_COLOR);
   queue.sync.recent_vdm_att[3] = (struct hk_sync_vdm_att){
      .ordinal = 9,
      .att_bloom = bloom_a,
      .atts_exact = true,
   };

   const bool strip_mask[6] = {false, false, false, true, false, false};
   uint32_t vdm_map[5] = {0};
   struct hk_cmd_buffer *cmds[1] = {&cmd};

   /* Snapshot pre-strip queue state to verify every mutation by
    * hk_sync_strip_fused_copy_vdms() is covered by the undo log. */
   struct hk_sync_queue pre_snapshot = queue.sync;
   struct hk_sync_queue_undo undo;
   hk_sync_queue_undo_begin(&queue.sync, &undo);

   const unsigned removed = hk_sync_strip_fused_copy_vdms(
      &queue.sync, cmds, 1, prior_base, &sq_vdm_count, resolved, 6, strip_mask,
      vdm_map);
   CHECK(removed == 1);
   CHECK(sq_vdm_count == 3);
   CHECK(queue.sync.submitted[HK_SYNC_VDM] == 8);

   /* VDM2 (prod) hoisted VDM1 (no self-wait on 2!) & CDM1 onto fragment half
    * while leaving TA unblocked. */
   CHECK(resolved[2].index == 2);
   CHECK(resolved[2].ta_split);
   CHECK(resolved[2].barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
   CHECK(resolved[2].prior_ta[HK_SYNC_VDM] == 0);
   CHECK(resolved[2].barrier_ta[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);
   CHECK(resolved[2].prior_ta[HK_SYNC_CDM] == 0);
   CHECK(resolved[2].barrier[HK_SYNC_VDM] == 1);
   CHECK(resolved[2].prior[HK_SYNC_VDM] == 0);
   CHECK(resolved[2].barrier[HK_SYNC_CDM] == 1);
   CHECK(resolved[2].prior[HK_SYNC_CDM] == 0);

   /* VDM3 stripped. */
   CHECK(resolved[3].index == 0);

   /* VDM4 and CDM2 remapped from VDM 3 -> VDM 2. */
   CHECK(resolved[4].index == 3);
   CHECK(resolved[4].barrier[HK_SYNC_VDM] == 2);
   CHECK(resolved[4].barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
   CHECK(resolved[5].barrier[HK_SYNC_VDM] == 2);

   /* Queue-level ordinals and retired[] updated. */
   CHECK(queue.sync.last_absolute[HK_SYNC_GFX_FRAG][HK_SYNC_VDM] == 7);
   CHECK(queue.sync.tail[HK_SYNC_GFX_FRAG][HK_SYNC_VDM] == 8);
   CHECK(queue.sync.last_heap_slot[0][HK_SYNC_VDM] == 7);
   CHECK(queue.sync.retired[1].ord[HK_SYNC_VDM] == 8);

   /* recent_vdm_att: VDM3 merged into VDM2 (ord 7), VDM3 cleared, VDM4 -> 8. */
   CHECK(queue.sync.recent_vdm_att[1].ordinal == 7);
   CHECK(queue.sync.recent_vdm_att[1].att_bloom == (bloom_a | bloom_b));
   CHECK(queue.sync.recent_vdm_att[1].atts_exact);
   CHECK(queue.sync.recent_vdm_att[1].written_atts.count == 2);
   CHECK(queue.sync.recent_vdm_att[2].ordinal == 0);
   CHECK(queue.sync.recent_vdm_att[3].ordinal == 8);

   /* Undo rollback must restore pre-submit state bit-for-bit. */
   hk_sync_queue_undo_rollback(&queue.sync, &undo);
   CHECK(queue.sync.undo == NULL);
   CHECK(memcmp(&queue.sync, &pre_snapshot, sizeof(pre_snapshot)) == 0);

   /* Case C: prev_vdm_old == 1 with unretired vs retired prior submit. */
   for (int retired = 0; retired <= 1; ++retired) {
      struct hk_queue q2 = {0};
      q2.sync.exact_prior = true;
      q2.sync.submitted[HK_SYNC_VDM] = 7;
      q2.sync.retired_ord[HK_SYNC_VDM] = retired ? 5 : 0;

      struct hk_cmd_buffer cmd2 = {0};
      cmd2.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      cmd2.vk.base.device = &dev.vk;
      list_inithead(&cmd2.control_streams);

      struct hk_cs s2[2];
      sync_add_cs(&cmd2, &s2[0], HK_CS_VDM, HK_SYNC_GFX_FRAG, 1);
      sync_add_cs(&cmd2, &s2[1], HK_CS_VDM, HK_SYNC_GFX_FRAG, 2);

      struct hk_sync_resolved r2[2] = {
         {.index = 1,
          .barrier = {DRM_ASAHI_BARRIER_NONE, DRM_ASAHI_BARRIER_NONE},
          .barrier_ta = {DRM_ASAHI_BARRIER_NONE, DRM_ASAHI_BARRIER_NONE}},
         {.index = 2,
          .barrier = {1, DRM_ASAHI_BARRIER_NONE},
          .barrier_ta = {1, DRM_ASAHI_BARRIER_NONE}},
      };
      const uint64_t base2[HK_SYNC_NUM_SQ] = {5, 0};
      uint32_t vdm_cnt2 = 2;
      const bool mask2[2] = {false, true};
      uint32_t map2[3] = {0};
      struct hk_cmd_buffer *cmds2[1] = {&cmd2};

      CHECK(hk_sync_strip_fused_copy_vdms(&q2.sync, cmds2, 1, base2, &vdm_cnt2,
                                          r2, 2, mask2, map2) == 1);
      CHECK(vdm_cnt2 == 1);
      CHECK(q2.sync.submitted[HK_SYNC_VDM] == 6);
      if (!retired) {
         /* Unretired prior submit 5 preserved on fragment half, TA clear. */
         CHECK(r2[0].ta_split);
         CHECK(r2[0].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
         CHECK(r2[0].prior[HK_SYNC_VDM] == 5);
         CHECK(r2[0].barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
         CHECK(r2[0].prior_ta[HK_SYNC_VDM] == 0);
      } else {
         /* Retired prior submit pruned cleanly: no wait, no ta_split. */
         CHECK(!r2[0].ta_split);
         CHECK(r2[0].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
         CHECK(r2[0].prior[HK_SYNC_VDM] == 0);
      }
   }

   return 0;
}

struct fold_fixture {
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct hk_cs cs;
   struct hk_device_memory mem;
   struct hk_image src;
   struct hk_image dst;
   struct hk_image z_img;
   uint8_t stream[0x1000];
   uint8_t main_upload[0x4000];
   uint8_t usc_upload[0x4000];
};

static void
init_test_image(struct hk_image *img, struct hk_device_memory *mem,
                VkFormat fmt, uint32_t w, uint32_t h, uint64_t va)
{
   memset(img, 0, sizeof(*img));
   img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img->vk.image_type = VK_IMAGE_TYPE_2D;
   img->vk.format = fmt;
   img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img->vk.extent = (VkExtent3D){w, h, 1};
   img->vk.mip_levels = 1;
   img->vk.array_layers = 1;
   img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img->plane_count = 1;
   img->planes[0].addr = va;
   img->planes[0].mem = mem;

   struct ail_layout *layout = &img->planes[0].layout;
   *layout = (struct ail_layout){
      .width_px = w,
      .height_px = h,
      .depth_px = 1,
      .sample_count_sa = 1,
      .levels = 1,
      .tiling = AIL_TILING_TWIDDLED,
      .format = vk_format_to_pipe_format(fmt),
   };
   ail_make_miptree(layout);
}

static void
fold_fixture_init_format(struct fold_fixture *f, enum agx_chip chip,
                         VkFormat fmt)
{
   memset(f, 0, sizeof(*f));
   f->dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   init_agx_dev(&f->dev.dev, chip);
   agx_bg_eot_init(&f->dev.bg_eot, &f->dev.dev);

   f->pool.vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
   f->pool.vk.base.device = &f->dev.vk;

   f->cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&f->cmd.control_streams);
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.vdm_allocations);
   f->cmd.uploader.main.map = f->main_upload;
   f->cmd.uploader.main.base = f->dev.dev.shader_base + 0x10000000u;
   f->cmd.uploader.main.capacity = sizeof(f->main_upload);
   f->cmd.uploader.usc.map = f->usc_upload;
   f->cmd.uploader.usc.base = f->dev.dev.shader_base + 0x10010000u;
   f->cmd.uploader.usc.capacity = sizeof(f->usc_upload);
   struct agx_bo *ioto_bo =
      __wrap_agx_bo_create(&f->dev.dev, 0x4000, 0, 0, "test_ioto");
   f->cmd.ioto.bo = ioto_bo;
   f->cmd.ioto.map = ioto_bo->_map;
   f->cmd.ioto.base = ioto_bo->va->addr;
   f->cmd.ioto.capacity = (uint32_t)ioto_bo->size;
   util_dynarray_init(&f->cmd.large_bos, NULL);
   util_dynarray_init(&f->cmd.sync_pass_records, NULL);
   util_dynarray_init(&f->cmd.sparse_sites, NULL);
   f->cmd.sync.next_seq = 3;
   f->cmd.pass_merge.valid = true;
   f->cmd.render_pack.tail_open = true;

   init_test_image(&f->src, &f->mem, fmt, 256, 256, 0x2000000);
   init_test_image(&f->dst, &f->mem, fmt, 256, 256, 0x3000000);
   init_test_image(&f->z_img, &f->mem, VK_FORMAT_D32_SFLOAT, 256, 256,
                   0x4000000);

   f->cs.cmd = &f->cmd;
   f->cs.type = HK_CS_VDM;
   f->cs.start = f->stream;
   f->cs.current = f->stream + 64;
   f->cs.end = f->stream + sizeof(f->stream);
   f->cs.cr.width = 256;
   f->cs.cr.height = 256;
   f->cs.cr.layers = 1;
   f->cs.stats.cmds = 1;
   f->cs.target_start = f->src.planes[0].addr;
   f->cs.target_size = f->src.planes[0].layout.size_B;
   f->cs.intra_pack_valid = true;
   f->cs.fragment_attachments.complete = true;
   hk_drm_attachment_set_add(&f->cs.fragment_attachments, f->src.planes[0].addr,
                             f->src.planes[0].layout.size_B);
   list_addtail(&f->cs.node, &f->cmd.control_streams);

   const enum pipe_format pfmt = vk_format_to_pipe_format(fmt);
   struct agx_tilebuffer_layout tib =
      agx_build_tilebuffer_layout(&pfmt, 1, 1, false);
   struct hk_native_pbe_descriptor src_pbe = {0};
   assert(hk_image_pack_eot_pbe_ex(&f->dev, &f->src, 0, 0, false, &src_pbe));

   f->cmd.state.pending_dual_store = (struct hk_pending_dual_store){
      .cs = &f->cs,
      .src_image = &f->src,
      .z_image = &f->z_img,
      .src_eot_pbe = src_pbe,
      .tib = tib,
      .src_format = fmt,
      .src_load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .src_mip_level = 0,
      .src_base_layer = 0,
      .next_seq = f->cmd.sync.next_seq,
      .alias_gen = f->dev.image_va_alias_gen,
   };
}

static void
fold_fixture_init(struct fold_fixture *f, enum agx_chip chip)
{
   fold_fixture_init_format(f, chip, VK_FORMAT_R8G8B8A8_UNORM);
}

static void
fold_fixture_fini(struct fold_fixture *f)
{
   util_dynarray_fini(&f->cmd.large_bos);
   util_dynarray_fini(&f->cmd.sync_pass_records);
   util_dynarray_fini(&f->cmd.sparse_sites);
   agx_bg_eot_cleanup(&f->dev.bg_eot);
   fake_bos_reset();
}

static VkCopyImageInfo2
make_copy_info(struct hk_image *src, struct hk_image *dst, uint32_t w,
               uint32_t h, VkImageCopy2 *region)
{
   *region = (VkImageCopy2){
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
      .dstSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
      .extent = {w, h, 1},
   };
   return (VkCopyImageInfo2){
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
      .srcImage = hk_image_to_handle(src),
      .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .dstImage = hk_image_to_handle(dst),
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = region,
   };
}

static int
test_try_fold_image_copy(void)
{
   /* Happy path across all 4 chip families. */
   static const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17G,
      AGX_CHIP_G18G,
   };
   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      struct fold_fixture f;
      fold_fixture_init(&f, chips[ci]);
      VkImageCopy2 region;
      VkCopyImageInfo2 info = make_copy_info(&f.src, &f.dst, 256, 256, &region);

      CHECK(hk_try_fold_image_copy(&f.cmd, &info));
      CHECK(f.cmd.state.pending_dual_store.cs == NULL);
      CHECK(f.cs.cr.eot.main.usc != 0);
      CHECK(f.cs.cr.process_empty_tiles);
      CHECK(f.cs.target_size == 0);
      CHECK(!f.cs.intra_pack_valid);
      CHECK(!f.cmd.pass_merge.valid);
      CHECK(!f.cmd.render_pack.tail_open);
      if (agx_uses_fragment_attachments(&f.dev.dev))
         CHECK(f.cs.fragment_attachments.count == 2);
      if (agx_chip_g17_m5(chips[ci])) {
         CHECK(f.cs.cr.eot.main.nr_gprs > 0);
         CHECK(f.cs.tile_resources.secondary_bytes >=
               f.cs.cr.eot.main.staging_storage_B);
      }
      if (agx_chip_is_agx3d(chips[ci]))
         CHECK(f.cs.g18_render_resources.tile_registers_16[1] >= 1);

      fold_fixture_fini(&f);
   }

   /* Refusal 1: AGX3 WAR read_img_bloom hits dst. */
   {
      struct fold_fixture f;
      fold_fixture_init(&f, AGX_CHIP_G17P);
      f.cs.sync.read_img_bloom = hk_sync_image_bloom(f.dst.planes[0].addr);
      VkImageCopy2 region;
      VkCopyImageInfo2 info = make_copy_info(&f.src, &f.dst, 256, 256, &region);
      CHECK(!hk_try_fold_image_copy(&f.cmd, &info));
      fold_fixture_fini(&f);
   }

   /* Refusal 2: AGX3 WAR read_img_bloom == UINT64_MAX. */
   {
      struct fold_fixture f;
      fold_fixture_init(&f, AGX_CHIP_G17G);
      f.cs.sync.read_img_bloom = UINT64_MAX;
      VkImageCopy2 region;
      VkCopyImageInfo2 info = make_copy_info(&f.src, &f.dst, 256, 256, &region);
      CHECK(!hk_try_fold_image_copy(&f.cmd, &info));
      fold_fixture_fini(&f);
   }

   /* Refusal 3: AGX2 gfx_reads_images set (non-attachment dst). */
   {
      struct fold_fixture f;
      fold_fixture_init(&f, AGX_CHIP_G13G);
      f.cs.gfx_reads_images = true;
      VkImageCopy2 region;
      VkCopyImageInfo2 info = make_copy_info(&f.src, &f.dst, 256, 256, &region);
      CHECK(!hk_try_fold_image_copy(&f.cmd, &info));
      fold_fixture_fini(&f);
   }

   /* Attachment-capable dst uses m5_read_img_view_bloom: unrelated texel-buffer
    * / non-attachment poison on sync.read_img_bloom must not block fusion, while
    * actual attachment reads or view-bloom overflow must still refuse. */
   {
      struct fold_fixture f;
      fold_fixture_init(&f, AGX_CHIP_G17P);
      f.dst.vk.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
      f.cs.sync.read_img_bloom = UINT64_MAX;
      f.cs.m5_read_img_view_bloom = 0;
      VkImageCopy2 region;
      VkCopyImageInfo2 info = make_copy_info(&f.src, &f.dst, 256, 256, &region);
      CHECK(hk_try_fold_image_copy(&f.cmd, &info));
      fold_fixture_fini(&f);
   }
   {
      struct fold_fixture f;
      fold_fixture_init(&f, AGX_CHIP_G17P);
      f.dst.vk.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
      f.cs.m5_read_img_view_bloom = hk_sync_image_bloom(f.dst.planes[0].addr);
      VkImageCopy2 region;
      VkCopyImageInfo2 info = make_copy_info(&f.src, &f.dst, 256, 256, &region);
      CHECK(!hk_try_fold_image_copy(&f.cmd, &info));
      fold_fixture_fini(&f);
   }
   {
      struct fold_fixture f;
      fold_fixture_init(&f, AGX_CHIP_G17G);
      f.dst.vk.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
      f.cs.m5_read_img_view_bloom = UINT64_MAX;
      VkImageCopy2 region;
      VkCopyImageInfo2 info = make_copy_info(&f.src, &f.dst, 256, 256, &region);
      CHECK(!hk_try_fold_image_copy(&f.cmd, &info));
      fold_fixture_fini(&f);
   }

   /* Refusal 4: shader writes memory / HK_SYNC_GFX_MEM. */
   {
      struct fold_fixture f;
      fold_fixture_init(&f, AGX_CHIP_G17P);
      f.cs.sync.kind |= HK_SYNC_GFX_MEM;
      VkImageCopy2 region;
      VkCopyImageInfo2 info = make_copy_info(&f.src, &f.dst, 256, 256, &region);
      CHECK(!hk_try_fold_image_copy(&f.cmd, &info));
      fold_fixture_fini(&f);
   }

   /* Refusal 5: VA alias flag or advanced alias_gen. */
   {
      struct fold_fixture f;
      fold_fixture_init(&f, AGX_CHIP_G17P);
      f.dst.has_va_alias = true;
      VkImageCopy2 region;
      VkCopyImageInfo2 info = make_copy_info(&f.src, &f.dst, 256, 256, &region);
      CHECK(!hk_try_fold_image_copy(&f.cmd, &info));
      fold_fixture_fini(&f);
   }
   {
      struct fold_fixture f;
      fold_fixture_init(&f, AGX_CHIP_G17P);
      f.dev.image_va_alias_gen++;
      VkImageCopy2 region;
      VkCopyImageInfo2 info = make_copy_info(&f.src, &f.dst, 256, 256, &region);
      CHECK(!hk_try_fold_image_copy(&f.cmd, &info));
      fold_fixture_fini(&f);
   }

   /* Refusal 6: dst aliases src or depth image. */
   {
      struct fold_fixture f;
      fold_fixture_init(&f, AGX_CHIP_G17P);
      VkImageCopy2 region;
      VkCopyImageInfo2 info = make_copy_info(&f.src, &f.src, 256, 256, &region);
      CHECK(!hk_try_fold_image_copy(&f.cmd, &info));
      fold_fixture_fini(&f);
   }
   {
      struct fold_fixture f;
      fold_fixture_init(&f, AGX_CHIP_G17P);
      f.z_img.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      VkImageCopy2 region;
      VkCopyImageInfo2 info =
         make_copy_info(&f.src, &f.z_img, 256, 256, &region);
      CHECK(!hk_try_fold_image_copy(&f.cmd, &info));
      fold_fixture_fini(&f);
   }

   /* Refusal 7: format, extent, offset, linear, ax03 mismatches. */
   {
      struct fold_fixture f;
      fold_fixture_init(&f, AGX_CHIP_G17P);
      f.dst.vk.format = VK_FORMAT_B8G8R8A8_UNORM;
      VkImageCopy2 region;
      VkCopyImageInfo2 info = make_copy_info(&f.src, &f.dst, 256, 256, &region);
      CHECK(!hk_try_fold_image_copy(&f.cmd, &info));
      fold_fixture_fini(&f);
   }
   {
      struct fold_fixture f;
      fold_fixture_init(&f, AGX_CHIP_G17P);
      VkImageCopy2 region;
      VkCopyImageInfo2 info = make_copy_info(&f.src, &f.dst, 128, 256, &region);
      CHECK(!hk_try_fold_image_copy(&f.cmd, &info));
      fold_fixture_fini(&f);
   }
   {
      struct fold_fixture f;
      fold_fixture_init(&f, AGX_CHIP_G17P);
      f.dst.ax03 = true;
      VkImageCopy2 region;
      VkCopyImageInfo2 info = make_copy_info(&f.src, &f.dst, 256, 256, &region);
      CHECK(!hk_try_fold_image_copy(&f.cmd, &info));
      fold_fixture_fini(&f);
   }
   {
      struct fold_fixture f;
      fold_fixture_init(&f, AGX_CHIP_G17P);
      f.dst.vk.tiling = VK_IMAGE_TILING_LINEAR;
      VkImageCopy2 region;
      VkCopyImageInfo2 info = make_copy_info(&f.src, &f.dst, 256, 256, &region);
      CHECK(!hk_try_fold_image_copy(&f.cmd, &info));
      fold_fixture_fini(&f);
   }

   return 0;
}

static const struct agx_bg_eot_shader *
find_sole_bg_eot_shader(const struct agx_bg_eot_cache *cache)
{
   const struct agx_bg_eot_shader *found = NULL;
   unsigned count = 0;
   hash_table_foreach(cache->ht, entry) {
      found = entry->data;
      count++;
   }
   return count == 1 ? found : NULL;
}

static const uint8_t *
bg_eot_shader_main_bytes(const struct agx_bg_eot_shader *shader)
{
   assert(shader && shader->bo && shader->bo->_map && shader->bo->va);
   const uint64_t offset =
      (shader->ptr - shader->bo->va->addr) + shader->info.main_offset;
   assert(offset + shader->info.main_size <= shader->bo->size);
   return (const uint8_t *)shader->bo->_map + offset;
}

static int
test_dual_store_eot_r11g11b10_selector(void)
{
   /* Native AGX3 dual-store EOT uses the 120-byte 2-target builtin template
    * (agx3_g17p_dual_raw32_eot) with IMGWBLK selector bytes at offsets
    * 92 + 9 = 101 (PBE0 / src) and 104 + 9 = 113 (PBE1 / dst). */
   enum {
      AGX3B_DUAL_EOT_SIZE = 120,
      AGX3B_DUAL_EOT_SEL0 = 92 + 9,
      AGX3B_DUAL_EOT_SEL1 = 104 + 9,
   };

   /* 1. Native AGX3 chips where hk_eot_r11g11b10_own_class() is true:
    *    G17P (t6041 / M4 Max), G16G, and G15G.
    *    hk_eot_pbe_format() packs R11G11B10_FLOAT in its own PBE class, so
    *    hk_build_dual_store_eot() must remap via hk_eot_key_format() and emit
    *    IMGWBLK selector 0x75 (NOT 0x35) on both stores. */
   static const struct {
      enum agx_chip chip;
      uint32_t chip_id;
   } own_class_chips[] = {
      {AGX_CHIP_G17P, 0x6041}, /* M4 Max (t6041) */
      {AGX_CHIP_G16G, 0x8132},
      {AGX_CHIP_G15G, 0x8122},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(own_class_chips); ++i) {
      struct fold_fixture f;
      fold_fixture_init_format(&f, own_class_chips[i].chip,
                               VK_FORMAT_B10G11R11_UFLOAT_PACK32);
      f.dev.dev.params.chip_id = own_class_chips[i].chip_id;

      CHECK(hk_eot_r11g11b10_own_class(&f.dev.dev));
      CHECK(hk_eot_pbe_format(&f.dev.dev, PIPE_FORMAT_R11G11B10_FLOAT) ==
            PIPE_FORMAT_R11G11B10_FLOAT);
      CHECK(hk_eot_key_format(&f.dev.dev, PIPE_FORMAT_R11G11B10_FLOAT) ==
            PIPE_FORMAT_R10G10B10A2_UNORM);

      /* Verify both src and dst EOT PBE descriptors are packed in own-class
       * R11G11B10_FLOAT (different from R32_UINT). */
      struct hk_native_pbe_descriptor dst_pbe = {0};
      CHECK(hk_image_pack_eot_pbe_ex(&f.dev, &f.dst, 0, 0, false, &dst_pbe));
      struct agx_pbe_agx3_2d_fields src_fields = {0}, dst_fields = {0};
      CHECK(agx_pbe_agx3_2d_unpack(AGX_PBE_AGX3_GENERATION_9,
                                   f.cmd.state.pending_dual_store.src_eot_pbe.opaque,
                                   sizeof(dst_pbe.opaque), &src_fields));
      CHECK(agx_pbe_agx3_2d_unpack(AGX_PBE_AGX3_GENERATION_9, dst_pbe.opaque,
                                   sizeof(dst_pbe.opaque), &dst_fields));
      CHECK(src_fields.channels == dst_fields.channels);
      CHECK(src_fields.type == dst_fields.type);

      struct hk_image r32_img;
      init_test_image(&r32_img, &f.mem, VK_FORMAT_R32_UINT, 256, 256,
                      0x5000000);
      struct hk_native_pbe_descriptor r32_pbe = {0};
      CHECK(hk_image_pack_eot_pbe_ex(&f.dev, &r32_img, 0, 0, false, &r32_pbe));
      struct agx_pbe_agx3_2d_fields r32_fields = {0};
      CHECK(agx_pbe_agx3_2d_unpack(AGX_PBE_AGX3_GENERATION_9, r32_pbe.opaque,
                                   sizeof(r32_pbe.opaque), &r32_fields));
      CHECK(src_fields.channels != r32_fields.channels ||
            src_fields.type != r32_fields.type);

      VkImageCopy2 region;
      VkCopyImageInfo2 info = make_copy_info(&f.src, &f.dst, 256, 256, &region);
      CHECK(hk_try_fold_image_copy(&f.cmd, &info));
      CHECK(f.cs.cr.eot.main.usc != 0);

      const struct agx_bg_eot_shader *shader =
         find_sole_bg_eot_shader(&f.dev.bg_eot);
      CHECK(shader != NULL);
      CHECK(shader->key.dual_store_rt0);
      CHECK(shader->key.tib.logical_format[0] == PIPE_FORMAT_R10G10B10A2_UNORM);
      CHECK(shader->info.main_size == AGX3B_DUAL_EOT_SIZE);
      const uint8_t *code = bg_eot_shader_main_bytes(shader);
      CHECK(code[AGX3B_DUAL_EOT_SEL0] == 0x75);
      CHECK(code[AGX3B_DUAL_EOT_SEL1] == 0x75);

      /* Contrast: passing an unmapped R11G11B10_FLOAT key directly into
       * agx_get_bg_eot_shader_checked() produces the buggy 0x35 selector. */
      struct agx_bg_eot_key raw_key = shader->key;
      raw_key.tib.logical_format[0] = PIPE_FORMAT_R11G11B10_FLOAT;
      const struct agx_bg_eot_shader *raw_shader =
         agx_get_bg_eot_shader_checked(&f.dev.bg_eot, &raw_key, NULL);
      CHECK(raw_shader != NULL);
      CHECK(raw_shader->info.main_size == AGX3B_DUAL_EOT_SIZE);
      const uint8_t *raw_code = bg_eot_shader_main_bytes(raw_shader);
      CHECK(raw_code[AGX3B_DUAL_EOT_SEL0] == 0x35);
      CHECK(raw_code[AGX3B_DUAL_EOT_SEL1] == 0x35);

      fold_fixture_fini(&f);
   }

   /* 2. Non-R11G11B10 formats on G17P (t6041) must stay bit-identical to
    *    unmapped keys with exact expected selectors, and RGB9E5 stays 0x35. */
   static const struct {
      VkFormat vk_fmt;
      enum pipe_format pipe_fmt;
      uint8_t expected_sel;
   } g17p_preserved[] = {
      {VK_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM, 0x75},
      {VK_FORMAT_R32_UINT, PIPE_FORMAT_R32_UINT, 0x35},
      {VK_FORMAT_R32_SFLOAT, PIPE_FORMAT_R32_FLOAT, 0x35},
      {VK_FORMAT_R16G16_SFLOAT, PIPE_FORMAT_R16G16_FLOAT, 0x15},
      {VK_FORMAT_R16G16B16A16_SFLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT, 0x15},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(g17p_preserved); ++i) {
      struct fold_fixture f;
      fold_fixture_init_format(&f, AGX_CHIP_G17P, g17p_preserved[i].vk_fmt);
      f.dev.dev.params.chip_id = 0x6041;

      VkImageCopy2 region;
      VkCopyImageInfo2 info = make_copy_info(&f.src, &f.dst, 256, 256, &region);
      CHECK(hk_try_fold_image_copy(&f.cmd, &info));

      const struct agx_bg_eot_shader *shader =
         find_sole_bg_eot_shader(&f.dev.bg_eot);
      CHECK(shader != NULL);
      CHECK(shader->key.tib.logical_format[0] == g17p_preserved[i].pipe_fmt);
      CHECK(shader->info.main_size == AGX3B_DUAL_EOT_SIZE);
      const uint8_t *code = bg_eot_shader_main_bytes(shader);
      CHECK(code[AGX3B_DUAL_EOT_SEL0] == g17p_preserved[i].expected_sel);
      CHECK(code[AGX3B_DUAL_EOT_SEL1] == g17p_preserved[i].expected_sel);

      /* Verify bit-identity with an independently compiled unmapped key. */
      struct agx_bg_eot_cache ref_cache;
      agx_bg_eot_init(&ref_cache, &f.dev.dev);
      const enum pipe_format pfmt = g17p_preserved[i].pipe_fmt;
      struct agx_bg_eot_key ref_key = {
         .tib = agx_build_tilebuffer_layout(&pfmt, 1, 1, false),
         .op = {AGX_EOT_STORE},
         .dual_store_rt0 = true,
      };
      const struct agx_bg_eot_shader *ref =
         agx_get_bg_eot_shader_checked(&ref_cache, &ref_key, NULL);
      CHECK(ref != NULL);
      CHECK(ref->info.main_size == shader->info.main_size);
      CHECK(memcmp(bg_eot_shader_main_bytes(ref), code,
                   shader->info.main_size) == 0);
      agx_bg_eot_cleanup(&ref_cache);

      fold_fixture_fini(&f);
   }
   {
      struct agx_device dev;
      init_agx_dev(&dev, AGX_CHIP_G17P);
      dev.params.chip_id = 0x6041;
      CHECK(hk_eot_pbe_format(&dev, PIPE_FORMAT_R9G9B9E5_FLOAT) ==
            PIPE_FORMAT_R32_UINT);
      CHECK(hk_eot_key_format(&dev, PIPE_FORMAT_R9G9B9E5_FLOAT) ==
            PIPE_FORMAT_R9G9B9E5_FLOAT);
      CHECK(agx_mrt_eot_selector(AGX_CHIP_G17P,
                                 hk_eot_key_format(&dev,
                                                   PIPE_FORMAT_R9G9B9E5_FLOAT)) ==
            0x35);
   }

   /* 3. Contrasting non-folded R11G11B10_FLOAT cases on G17P (t6041):
    *    WAR bloom hit and format mismatch must refuse cleanly. */
   {
      struct fold_fixture f;
      fold_fixture_init_format(&f, AGX_CHIP_G17P,
                               VK_FORMAT_B10G11R11_UFLOAT_PACK32);
      f.dev.dev.params.chip_id = 0x6041;
      f.cs.sync.read_img_bloom = hk_sync_image_bloom(f.dst.planes[0].addr);
      VkImageCopy2 region;
      VkCopyImageInfo2 info = make_copy_info(&f.src, &f.dst, 256, 256, &region);
      CHECK(!hk_try_fold_image_copy(&f.cmd, &info));
      CHECK(f.cs.cr.eot.main.usc == 0);
      CHECK(find_sole_bg_eot_shader(&f.dev.bg_eot) == NULL);
      fold_fixture_fini(&f);
   }
   {
      struct fold_fixture f;
      fold_fixture_init_format(&f, AGX_CHIP_G17P,
                               VK_FORMAT_B10G11R11_UFLOAT_PACK32);
      f.dev.dev.params.chip_id = 0x6041;
      f.dst.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      VkImageCopy2 region;
      VkCopyImageInfo2 info = make_copy_info(&f.src, &f.dst, 256, 256, &region);
      CHECK(!hk_try_fold_image_copy(&f.cmd, &info));
      CHECK(f.cs.cr.eot.main.usc == 0);
      CHECK(find_sole_bg_eot_shader(&f.dev.bg_eot) == NULL);
      fold_fixture_fini(&f);
   }

   /* 4. HAL300 chips (M5 / G17C and G18G): !hk_eot_r11g11b10_own_class(),
    *    agx_rg11b10_tile_is_packed_float() is true, so R11G11B10_FLOAT stays
    *    unmapped in the key and emits 0x75 on both stores (matching RGBA8 and
    *    differing from R32_UINT's 0x35). */
   static const enum agx_chip hal300_chips[] = {
      AGX_CHIP_G17C, /* M5 */
      AGX_CHIP_G18G, /* G18G */
   };
   for (unsigned ci = 0; ci < ARRAY_SIZE(hal300_chips); ++ci) {
      const enum agx_chip chip = hal300_chips[ci];
      struct fold_fixture f_r11, f_rgba8, f_r32u;
      uint8_t r11_bytes[AGX3_M5_MRT_EOT_MAX_LENGTH * 2];
      uint8_t rgba8_bytes[AGX3_M5_MRT_EOT_MAX_LENGTH * 2];
      uint8_t r32u_bytes[AGX3_M5_MRT_EOT_MAX_LENGTH * 2];
      size_t r11_size = 0, rgba8_size = 0, r32u_size = 0;

      fold_fixture_init_format(&f_r11, chip, VK_FORMAT_B10G11R11_UFLOAT_PACK32);
      CHECK(!hk_eot_r11g11b10_own_class(&f_r11.dev.dev));
      CHECK(agx_rg11b10_tile_is_packed_float(chip));
      CHECK(hk_eot_pbe_format(&f_r11.dev.dev, PIPE_FORMAT_R11G11B10_FLOAT) ==
            PIPE_FORMAT_R11G11B10_FLOAT);
      CHECK(hk_eot_key_format(&f_r11.dev.dev, PIPE_FORMAT_R11G11B10_FLOAT) ==
            PIPE_FORMAT_R11G11B10_FLOAT);
      CHECK(agx_mrt_eot_selector(chip, PIPE_FORMAT_R11G11B10_FLOAT) == 0x75);
      VkImageCopy2 region;
      VkCopyImageInfo2 info =
         make_copy_info(&f_r11.src, &f_r11.dst, 256, 256, &region);
      CHECK(hk_try_fold_image_copy(&f_r11.cmd, &info));
      const struct agx_bg_eot_shader *sh_r11 =
         find_sole_bg_eot_shader(&f_r11.dev.bg_eot);
      CHECK(sh_r11 != NULL);
      CHECK(sh_r11->key.tib.logical_format[0] == PIPE_FORMAT_R11G11B10_FLOAT);
      r11_size = sh_r11->info.main_size;
      CHECK(r11_size > 0 && r11_size <= sizeof(r11_bytes));
      memcpy(r11_bytes, bg_eot_shader_main_bytes(sh_r11), r11_size);
      if (agx_chip_g17_m5(chip)) {
         const uint8_t sels[2] = {0x75, 0x75};
         uint8_t expected[AGX3_M5_MRT_EOT_MAX_LENGTH];
         size_t expected_size = 0;
         CHECK(agx3_m5_mrt_eot_generate_sample_mask(
            2, sels, 0, false, expected, sizeof(expected), &expected_size));
         CHECK(r11_size == expected_size);
         CHECK(memcmp(r11_bytes, expected, expected_size) == 0);
      }
      fold_fixture_fini(&f_r11);

      fold_fixture_init_format(&f_rgba8, chip, VK_FORMAT_R8G8B8A8_UNORM);
      info = make_copy_info(&f_rgba8.src, &f_rgba8.dst, 256, 256, &region);
      CHECK(hk_try_fold_image_copy(&f_rgba8.cmd, &info));
      const struct agx_bg_eot_shader *sh_rgba8 =
         find_sole_bg_eot_shader(&f_rgba8.dev.bg_eot);
      CHECK(sh_rgba8 != NULL);
      rgba8_size = sh_rgba8->info.main_size;
      CHECK(rgba8_size > 0 && rgba8_size <= sizeof(rgba8_bytes));
      memcpy(rgba8_bytes, bg_eot_shader_main_bytes(sh_rgba8), rgba8_size);
      fold_fixture_fini(&f_rgba8);

      fold_fixture_init_format(&f_r32u, chip, VK_FORMAT_R32_UINT);
      info = make_copy_info(&f_r32u.src, &f_r32u.dst, 256, 256, &region);
      CHECK(hk_try_fold_image_copy(&f_r32u.cmd, &info));
      const struct agx_bg_eot_shader *sh_r32u =
         find_sole_bg_eot_shader(&f_r32u.dev.bg_eot);
      CHECK(sh_r32u != NULL);
      r32u_size = sh_r32u->info.main_size;
      CHECK(r32u_size > 0 && r32u_size <= sizeof(r32u_bytes));
      memcpy(r32u_bytes, bg_eot_shader_main_bytes(sh_r32u), r32u_size);
      if (agx_chip_g17_m5(chip)) {
         const uint8_t sels[2] = {0x35, 0x35};
         uint8_t expected[AGX3_M5_MRT_EOT_MAX_LENGTH];
         size_t expected_size = 0;
         CHECK(agx3_m5_mrt_eot_generate_sample_mask(
            2, sels, 0, false, expected, sizeof(expected), &expected_size));
         CHECK(r32u_size == expected_size);
         CHECK(memcmp(r32u_bytes, expected, expected_size) == 0);
      }
      fold_fixture_fini(&f_r32u);

      /* On both M5 and G18G, R11G11B10_FLOAT dual-store EOT uses {0x75, 0x75}
       * (byte-identical to RGBA8) and never {0x35, 0x35} (R32_UINT). */
      CHECK(r11_size == rgba8_size);
      CHECK(memcmp(r11_bytes, rgba8_bytes, r11_size) == 0);
      CHECK(r11_size != r32u_size ||
            memcmp(r11_bytes, r32u_bytes, r11_size) != 0);
   }

   /* 5. Chips without hk_eot_r11g11b10_own_class() or packed-float tile
    *    (AGX2 / G13G): preserve raw-word PBE (R32_UINT), unmapped key format
    *    (R11G11B10_FLOAT), and 0x35 selector contract. */
   {
      struct fold_fixture f;
      fold_fixture_init_format(&f, AGX_CHIP_G13G,
                               VK_FORMAT_B10G11R11_UFLOAT_PACK32);
      CHECK(!hk_eot_r11g11b10_own_class(&f.dev.dev));
      CHECK(!agx_rg11b10_tile_is_packed_float(AGX_CHIP_G13G));
      CHECK(hk_eot_pbe_format(&f.dev.dev, PIPE_FORMAT_R11G11B10_FLOAT) ==
            PIPE_FORMAT_R32_UINT);
      CHECK(hk_eot_key_format(&f.dev.dev, PIPE_FORMAT_R11G11B10_FLOAT) ==
            PIPE_FORMAT_R11G11B10_FLOAT);
      CHECK(agx_mrt_eot_selector(
               AGX_CHIP_G13G,
               hk_eot_key_format(&f.dev.dev, PIPE_FORMAT_R11G11B10_FLOAT)) ==
            0x35);
      VkImageCopy2 region;
      VkCopyImageInfo2 info = make_copy_info(&f.src, &f.dst, 256, 256, &region);
      CHECK(hk_try_fold_image_copy(&f.cmd, &info));
      const struct agx_bg_eot_shader *shader =
         find_sole_bg_eot_shader(&f.dev.bg_eot);
      CHECK(shader != NULL);
      CHECK(shader->key.dual_store_rt0);
      CHECK(shader->key.tib.logical_format[0] == PIPE_FORMAT_R11G11B10_FLOAT);
      fold_fixture_fini(&f);
   }

   return 0;
}

static void
init_test_msaa_image(struct hk_image *img, struct hk_device_memory *mem,
                     VkFormat fmt, VkSampleCountFlagBits samples, uint32_t w,
                     uint32_t h, uint64_t addr)
{
   memset(img, 0, sizeof(*img));
   img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img->vk.image_type = VK_IMAGE_TYPE_2D;
   img->vk.format = fmt;
   img->vk.samples = samples;
   img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img->vk.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_SAMPLED_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   img->vk.extent = (VkExtent3D){w, h, 1};
   img->vk.mip_levels = 1;
   img->vk.array_layers = 1;
   img->plane_count = 1;
   img->planes[0].addr = addr;
   img->planes[0].layout = (struct ail_layout){
      .width_px = w,
      .height_px = h,
      .depth_px = 1,
      .sample_count_sa = samples,
      .levels = 1,
      .tiling = AIL_TILING_TWIDDLED,
      .format = vk_format_to_pipe_format(fmt),
      .renderable = true,
   };
   ail_make_miptree(&img->planes[0].layout);
   img->planes[0].mem = mem;
}

static __attribute__((noinline)) int
test_agx2_msaa_store_and_resolve_fold(void)
{
   const enum agx_chip chips[] = {AGX_CHIP_G13G, AGX_CHIP_G14G};
   const struct {
      VkFormat fmt;
      VkSampleCountFlagBits samples;
      bool skip_srgb;
      bool expect_fold;
   } cases[] = {
      {VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_4_BIT, false, true},
      {VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_2_BIT, false, true},
      {VK_FORMAT_B8G8R8A8_UNORM, VK_SAMPLE_COUNT_4_BIT, false, true},
      {VK_FORMAT_R8G8B8A8_SRGB, VK_SAMPLE_COUNT_4_BIT, false, true},
      {VK_FORMAT_R8G8B8A8_SRGB, VK_SAMPLE_COUNT_4_BIT, true, true},
      {VK_FORMAT_R16G16B16A16_SFLOAT, VK_SAMPLE_COUNT_4_BIT, false, true},
      {VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_SAMPLE_COUNT_4_BIT, false, true},
      {VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_SAMPLE_COUNT_4_BIT, false, true},
      {VK_FORMAT_R32_SFLOAT, VK_SAMPLE_COUNT_4_BIT, false, false},
      {VK_FORMAT_R32G32B32A32_SFLOAT, VK_SAMPLE_COUNT_4_BIT, false, false},
      {VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, VK_SAMPLE_COUNT_4_BIT, false, false},
   };

   struct fold_fixture *fp = calloc(1, sizeof(*fp));
   CHECK(fp != NULL);
   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
         struct fold_fixture *f = fp;
         fold_fixture_init_format(f, chips[ci], cases[i].fmt);
         f->cmd.state.pending_dual_store.cs = NULL;

         init_test_msaa_image(&f->src, &f->mem, cases[i].fmt, cases[i].samples,
                              256, 256, 0x2000000);
         init_test_msaa_image(&f->dst, &f->mem, cases[i].fmt,
                              VK_SAMPLE_COUNT_1_BIT, 256, 256, 0x3000000);

         const enum pipe_format pfmt = vk_format_to_pipe_format(cases[i].fmt);
         struct agx_tilebuffer_layout tib =
            agx_build_tilebuffer_layout(&pfmt, 1, cases[i].samples, false);
         struct hk_native_pbe_descriptor src_pbe = {0};
         CHECK(hk_image_pack_eot_pbe_ex(&f->dev, &f->src, 0, 0, false, &src_pbe));

         f->cmd.state.pending_msaa_resolve = (struct hk_pending_msaa_resolve){
            .cs = &f->cs,
            .src_image = &f->src,
            .z_image = &f->z_img,
            .src_eot_pbe = src_pbe,
            .tib = tib,
            .src_format = cases[i].fmt,
            .src_load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .src_mip_level = 0,
            .src_base_layer = 0,
            .next_seq = f->cmd.sync.next_seq,
            .alias_gen = f->dev.image_va_alias_gen,
         };

         VkResolveImageModeInfoKHR mode_info = {
            .sType = VK_STRUCTURE_TYPE_RESOLVE_IMAGE_MODE_INFO_KHR,
            .flags = cases[i].skip_srgb
                        ? VK_RESOLVE_IMAGE_SKIP_TRANSFER_FUNCTION_BIT_KHR
                        : 0,
            .resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT,
         };
         VkImageResolve2 region = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2,
            .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .extent = {256, 256, 1},
         };
         VkResolveImageInfo2 info = {
            .sType = VK_STRUCTURE_TYPE_RESOLVE_IMAGE_INFO_2,
            .pNext = cases[i].skip_srgb ? &mode_info : NULL,
            .srcImage = hk_image_to_handle(&f->src),
            .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .dstImage = hk_image_to_handle(&f->dst),
            .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .regionCount = 1,
            .pRegions = &region,
         };

         const bool folded = hk_try_fold_msaa_resolve(&f->cmd, &info);
         CHECK(folded == cases[i].expect_fold);
         CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
         if (cases[i].expect_fold) {
            CHECK(f->cs.cr.eot.main.usc != 0);
            CHECK(f->cs.cr.process_empty_tiles);
            const struct agx_bg_eot_shader *shader =
               find_sole_bg_eot_shader(&f->dev.bg_eot);
            CHECK(shader != NULL);
            CHECK(shader->key.store_and_resolve);
            CHECK(shader->key.multisample_store);
            CHECK(!shader->key.tib.layered);
            CHECK(shader->key.tib.nr_samples == cases[i].samples);
            /* Verify PBE1 (uploaded right after PBE0 in main_upload) sets bit
             * 125 (sRGB) iff logical format is sRGB and !skip_srgb. */
            const unsigned pbe_size = hk_pbe_descriptor_size(
               agx_chip_descriptor_generation(chips[ci]));
            const uint8_t *dst_pbe_bytes =
               f->main_upload + align(pbe_size, 8);
            const bool expect_srgb =
               util_format_is_srgb(pfmt) && !cases[i].skip_srgb;
            CHECK(((dst_pbe_bytes[15] & 0x20) != 0) == expect_srgb);
         } else {
            CHECK(f->cs.cr.eot.main.usc == 0);
         }
         fold_fixture_fini(f);
      }
   }
   free(fp);

   return 0;
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   int ret = 0;
   ret |= test_agx_bg_eot_dual_store();
   ret |= test_fs_pixel_copy_nir_analysis();
   ret |= test_fs_copy_eval_affine_1to1();
   ret |= test_sync_strip_fused_copy_vdms();
   ret |= test_try_fold_image_copy();
   ret |= test_dual_store_eot_r11g11b10_selector();
   ret |= test_agx2_msaa_store_and_resolve_fold();
   glsl_type_singleton_decref();

   if (ret == 0)
      printf("PASS: test-hk-eot-dual-store-copy (%u checks)\n", checks);
   return ret;
}
