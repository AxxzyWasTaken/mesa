/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify scoped per-(dimension, sampled-type) VK_EXT_image_view_min_lod
 * emulation, progressive twin refresh without UAF, G17P Cube RA preservation,
 * and fused G17P robust txf minLod lowering.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_nir.h"
#include "aurora/lib/agx_device.h"
#include "aurora/vulkan/hk_agx3_vdm_decode.h"
#include "aurora/vulkan/hk_descriptor_set_layout.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_image_view.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_nir_lower_image_view_min_lod.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/blob.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct fake_code_bo {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *data;
};

static struct fake_code_bo fake_code_storage[256];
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
   slot->va.addr =
      dev->shader_base + 0x100000 + (uint64_t)fake_code_next * 0x100000;
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo._map = slot->data;
   p_atomic_set(&slot->bo.refcnt, 2);
   return &slot->bo;
}

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
VkResult __wrap_hk_device_ensure_geometry_heap(struct hk_device *dev);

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

VkResult
__wrap_hk_device_ensure_geometry_heap(struct hk_device *dev)
{
   return VK_SUCCESS;
}

static unsigned
instrs(struct hk_api_shader *shader)
{
   return hk_only_variant(shader)->b.info.stats.instrs;
}

static struct hk_descriptor_set_layout *
create_two_binding_layout(struct hk_physical_device *pdev)
{
   const size_t size = sizeof(struct hk_descriptor_set_layout) +
                       2 * sizeof(struct hk_descriptor_set_binding_layout);
   struct hk_descriptor_set_layout *layout = calloc(1, size);
   CHECK(layout);
   uint32_t stride = 0, alignment = 0;
   hk_descriptor_stride_align_for_type(
      pdev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, NULL, &stride,
      &alignment);
   CHECK(stride > 0);
   layout->vk.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
   layout->vk.ref_cnt = 1;
   layout->descriptor_generation =
      agx_chip_descriptor_generation(pdev->dev.chip);
   layout->binding_count = 2;
   for (unsigned i = 0; i < 2; ++i) {
      layout->binding[i].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
      layout->binding[i].array_size = 1;
      layout->binding[i].offset = i * stride;
      layout->binding[i].stride = stride;
   }
   return layout;
}

static struct hk_api_shader *
compile_compute(struct hk_device *dev, nir_shader *nir,
                struct vk_descriptor_set_layout *const *layouts,
                uint32_t layout_count)
{
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_COMPUTE,
      .nir = nir,
      .robustness = &dev->vk.robustness_state,
      .set_layout_count = layout_count,
      .set_layouts = layouts,
   };
   struct vk_shader *vk_shader = NULL;
   VkResult res = hk_device_shader_ops.compile(
      &dev->vk, 1, &info, NULL, &dev->vk.enabled_features, &dev->vk.alloc,
      &vk_shader);
   CHECK(res == VK_SUCCESS && vk_shader != NULL);
   return container_of(vk_shader, struct hk_api_shader, vk);
}

static struct hk_api_shader *
compile_fragment(struct hk_device *dev, nir_shader *nir,
                 struct vk_descriptor_set_layout *const *layouts,
                 uint32_t layout_count)
{
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = nir,
      .robustness = &dev->vk.robustness_state,
      .set_layout_count = layout_count,
      .set_layouts = layouts,
   };
   struct vk_shader *vk_shader = NULL;
   VkResult res = hk_device_shader_ops.compile(
      &dev->vk, 1, &info, NULL, &dev->vk.enabled_features, &dev->vk.alloc,
      &vk_shader);
   CHECK(res == VK_SUCCESS && vk_shader != NULL);
   return container_of(vk_shader, struct hk_api_shader, vk);
}

static void
test_image_view_class_mask(void)
{
   const uint32_t bit_2d_f =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_FLOAT);
   const uint32_t bit_2d_i =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_INT);
   const uint32_t bit_2d_s =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_SHADOW);
   const uint32_t bit_cube_f =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_CUBE, HK_MIN_LOD_TYPE_FLOAT);
   const uint32_t bit_cube_arr_f =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_CUBE_ARRAY, HK_MIN_LOD_TYPE_FLOAT);
   const uint32_t bit_cube_arr_s =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_CUBE_ARRAY, HK_MIN_LOD_TYPE_SHADOW);
   const uint32_t bit_3d_f =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_3D, HK_MIN_LOD_TYPE_FLOAT);
   const uint32_t bit_2d_arr_f =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D_ARRAY, HK_MIN_LOD_TYPE_FLOAT);
   const uint32_t bit_ms_f =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_MS, HK_MIN_LOD_TYPE_FLOAT);

   CHECK(hk_image_view_min_lod_class_mask(
            VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT, 1) == bit_2d_f);
   CHECK(hk_image_view_min_lod_class_mask(
            VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R32_SINT,
            VK_IMAGE_ASPECT_COLOR_BIT, 1) == bit_2d_i);
   CHECK(hk_image_view_min_lod_class_mask(
            VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R32_UINT,
            VK_IMAGE_ASPECT_COLOR_BIT, 1) == bit_2d_i);
   /* Depth view sets BOTH float and shadow bits (never int). */
   CHECK(hk_image_view_min_lod_class_mask(
            VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D32_SFLOAT,
            VK_IMAGE_ASPECT_DEPTH_BIT, 1) == (bit_2d_f | bit_2d_s));
   CHECK(hk_image_view_min_lod_class_mask(
            VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D32_SFLOAT_S8_UINT,
            VK_IMAGE_ASPECT_STENCIL_BIT, 1) == bit_2d_i);
   CHECK(hk_image_view_min_lod_class_mask(
            VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D32_SFLOAT_S8_UINT,
            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 1) ==
         (bit_2d_f | bit_2d_s | bit_2d_i));
   CHECK(hk_image_view_min_lod_class_mask(
            VK_IMAGE_VIEW_TYPE_CUBE, VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_ASPECT_COLOR_BIT, 1) == bit_cube_f);
   CHECK(hk_image_view_min_lod_class_mask(
            VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, VK_FORMAT_D32_SFLOAT,
            VK_IMAGE_ASPECT_DEPTH_BIT, 1) == (bit_cube_arr_f | bit_cube_arr_s));
   CHECK(hk_image_view_min_lod_class_mask(
            VK_IMAGE_VIEW_TYPE_3D, VK_FORMAT_R16_SFLOAT,
            VK_IMAGE_ASPECT_COLOR_BIT, 1) == bit_3d_f);
   CHECK(hk_image_view_min_lod_class_mask(
            VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8G8B8A8_SRGB,
            VK_IMAGE_ASPECT_COLOR_BIT, 1) == bit_2d_arr_f);
   CHECK(hk_image_view_min_lod_class_mask(
            VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT, 4) == bit_ms_f);
}

static nir_tex_instr *
emit_tex_op(nir_builder *b, const char *name, unsigned binding,
            enum glsl_sampler_dim dim, bool is_array, bool is_shadow,
            nir_texop op, nir_alu_type dest_type, nir_def *coord,
            nir_def *extra)
{
   enum glsl_base_type base =
      dest_type == nir_type_int32  ? GLSL_TYPE_INT
      : dest_type == nir_type_uint32 ? GLSL_TYPE_UINT
                                     : GLSL_TYPE_FLOAT;
   nir_variable *var = nir_variable_create(
      b->shader, nir_var_uniform,
      glsl_sampler_type(dim, is_shadow, is_array, base), name);
   var->data.descriptor_set = 0;
   var->data.binding = binding;

   nir_deref_instr *deref = nir_build_deref_var(b, var);
   unsigned nsrcs = 2 + (op != nir_texop_txf && op != nir_texop_txf_ms ? 1 : 0) +
                    (is_shadow ? 1 : 0) + (extra ? 1 : 0);
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, nsrcs);
   tex->op = op;
   tex->sampler_dim = dim;
   tex->is_array = is_array;
   tex->is_shadow = is_shadow;
   tex->is_new_style_shadow = is_shadow;
   tex->coord_components = coord->num_components;
   tex->dest_type = dest_type;

   unsigned s = 0;
   tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   if (op != nir_texop_txf && op != nir_texop_txf_ms)
      tex->src[s++] =
         nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   if (is_shadow)
      tex->src[s++] =
         nir_tex_src_for_ssa(nir_tex_src_comparator, nir_imm_float(b, 0.5f));
   if (extra) {
      nir_tex_src_type st = op == nir_texop_txf_ms ? nir_tex_src_ms_index
                                                   : nir_tex_src_lod;
      tex->src[s++] = nir_tex_src_for_ssa(st, extra);
   }
   assert(s == nsrcs);

   nir_def_init(&tex->instr, &tex->def, is_shadow ? 1 : 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return tex;
}

static bool
tex_was_lowered_for_min_lod(const nir_tex_instr *tex)
{
   if (tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms ||
       tex->op == nir_texop_tg4) {
      if (!list_is_singular(&tex->def.uses))
         return false;
      nir_src *use = list_first_entry(&tex->def.uses, nir_src, use_link);
      if (nir_src_is_if(use))
         return false;
      nir_instr *parent = nir_src_use_instr(use);
      return parent->type == nir_instr_type_alu &&
             nir_instr_as_alu(parent)->op == nir_op_bcsel;
   }
   return nir_tex_instr_src_index(tex, nir_tex_src_min_lod) >= 0;
}

static void
test_nir_scoping_and_depth(void)
{
   /* Case 1: 2D float view with minLod > 0 lowers ONLY 2D float, leaving
    * CUBE, CUBE_ARRAY, 2D_ARRAY, 3D, INT, MS, and SHADOW untouched. */
   for (unsigned pass = 0; pass < 2; ++pass) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "scoped min_lod nir");
      nir_def *uv2 = nir_imm_vec2(&b, 0.25f, 0.75f);
      nir_def *uv3 = nir_imm_vec3(&b, 0.25f, 0.5f, 0.75f);
      nir_def *uv4 = nir_imm_vec4(&b, 0.25f, 0.5f, 0.75f, 1.0f);
      nir_def *ic2 = nir_imm_ivec2(&b, 1, 2);

      nir_tex_instr *t_2d_f = emit_tex_op(
         &b, "t_2d_f", 0, GLSL_SAMPLER_DIM_2D, false, false, nir_texop_tex,
         nir_type_float32, uv2, NULL);
      nir_tex_instr *t_cube = emit_tex_op(
         &b, "t_cube", 1, GLSL_SAMPLER_DIM_CUBE, false, false, nir_texop_tex,
         nir_type_float32, uv3, NULL);
      nir_tex_instr *t_cube_arr = emit_tex_op(
         &b, "t_cube_arr", 2, GLSL_SAMPLER_DIM_CUBE, true, false, nir_texop_tex,
         nir_type_float32, uv4, NULL);
      nir_tex_instr *t_2d_arr = emit_tex_op(
         &b, "t_2d_arr", 3, GLSL_SAMPLER_DIM_2D, true, false, nir_texop_tex,
         nir_type_float32, uv3, NULL);
      nir_tex_instr *t_3d = emit_tex_op(
         &b, "t_3d", 4, GLSL_SAMPLER_DIM_3D, false, false, nir_texop_tex,
         nir_type_float32, uv3, NULL);
      nir_tex_instr *t_int = emit_tex_op(
         &b, "t_int", 5, GLSL_SAMPLER_DIM_2D, false, false, nir_texop_txf,
         nir_type_uint32, ic2, nir_imm_int(&b, 0));
      nir_tex_instr *t_ms = emit_tex_op(
         &b, "t_ms", 6, GLSL_SAMPLER_DIM_MS, false, false, nir_texop_txf_ms,
         nir_type_float32, ic2, nir_imm_int(&b, 0));
      nir_tex_instr *t_shadow = emit_tex_op(
         &b, "t_shadow", 7, GLSL_SAMPLER_DIM_2D, false, true, nir_texop_tex,
         nir_type_float32, uv2, NULL);

      /* Anchor all results so every tex op stays live. */
      nir_def *sum = nir_fadd(&b, nir_channel(&b, &t_2d_f->def, 0),
                              nir_channel(&b, &t_cube->def, 0));
      sum = nir_fadd(&b, sum, nir_channel(&b, &t_cube_arr->def, 0));
      sum = nir_fadd(&b, sum, nir_channel(&b, &t_2d_arr->def, 0));
      sum = nir_fadd(&b, sum, nir_channel(&b, &t_3d->def, 0));
      sum = nir_fadd(&b, sum, nir_u2f32(&b, nir_channel(&b, &t_int->def, 0)));
      sum = nir_fadd(&b, sum, nir_channel(&b, &t_ms->def, 0));
      sum = nir_fadd(&b, sum, &t_shadow->def);
      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_float_type(), "out");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&b, out, sum, 1);

      const uint32_t mask =
         pass == 0
            ? hk_image_view_min_lod_class_mask(VK_IMAGE_VIEW_TYPE_2D,
                                               VK_FORMAT_R8G8B8A8_UNORM,
                                               VK_IMAGE_ASPECT_COLOR_BIT, 1)
            : hk_image_view_min_lod_class_mask(VK_IMAGE_VIEW_TYPE_2D,
                                               VK_FORMAT_D32_SFLOAT,
                                               VK_IMAGE_ASPECT_DEPTH_BIT, 1);
      CHECK(hk_nir_lower_image_view_min_lod_masked(b.shader, mask));
      nir_validate_shader(b.shader, "scoped min_lod");

      CHECK(tex_was_lowered_for_min_lod(t_2d_f));
      CHECK(!tex_was_lowered_for_min_lod(t_cube));
      CHECK(!tex_was_lowered_for_min_lod(t_cube_arr));
      CHECK(!tex_was_lowered_for_min_lod(t_2d_arr));
      CHECK(!tex_was_lowered_for_min_lod(t_3d));
      CHECK(!tex_was_lowered_for_min_lod(t_int));
      CHECK(!tex_was_lowered_for_min_lod(t_ms));
      CHECK(tex_was_lowered_for_min_lod(t_shadow) == (pass == 1));

      ralloc_free(b.shader);
   }
}

static void
test_fused_g17p_txf_min_lod(void)
{
   for (unsigned robust = 0; robust < 2; ++robust) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fused txf min_lod");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *coord = nir_channels(&b, gid, 0x3);
      nir_def *lod = nir_channel(&b, gid, 2);
      nir_def *handle = nir_bindless_image_agx(
         &b, nir_imm_int(&b, 0), .desc_set = 0);

      nir_tex_instr *txf = nir_tex_instr_create(b.shader, 3);
      txf->op = nir_texop_txf;
      txf->sampler_dim = GLSL_SAMPLER_DIM_2D;
      txf->coord_components = 2;
      txf->dest_type = nir_type_float32;
      txf->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, handle);
      txf->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
      txf->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
      nir_def_init(&txf->instr, &txf->def, 4, 32);
      nir_builder_instr_insert(&b, &txf->instr);

      nir_def *out_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                                .base = 0, .range = 8);
      nir_deref_instr *dst = nir_build_deref_cast_with_alignment(
         &b, out_ptr, nir_var_mem_global, glsl_vec4_type(), 0, 16, 0);
      nir_store_deref(&b, dst, &txf->def, 0xf);

      const uint32_t mask =
         HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_FLOAT);
      CHECK(hk_nir_lower_image_view_min_lod_post_desc_masked(b.shader, 9, mask));
      CHECK(agx_nir_lower_texture_with_buffer_metadata(
         b.shader, 9, robust != 0, 0, false));
      nir_validate_shader(b.shader, "fused txf min_lod");

      /* Count 4-component bcsel instructions: both robust and non-robust must
       * have exactly ONE 4-component bcsel (fused on G17P robust, single
       * min_lod guard on non-robust), never two chained 4-component bcsels. */
      unsigned vec4_bcsels = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_bcsel && alu->def.num_components == 4)
                  vec4_bcsels++;
            }
         }
      }
      CHECK(vec4_bcsels == 1);
      ralloc_free(b.shader);
   }
}

static nir_shader *
build_2d_and_cube_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "2d and cube compute");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *f = nir_fmul_imm(&b, nir_u2f32(&b, tid), 0.0625f);
   nir_def *uv2 = nir_vec2(&b, f, f);
   nir_def *uv3 = nir_vec3(&b, f, f, nir_imm_float(&b, 1.0f));

   nir_tex_instr *t2d = emit_tex_op(
      &b, "samp_2d", 0, GLSL_SAMPLER_DIM_2D, false, false, nir_texop_txl,
      nir_type_float32, uv2, f);
   nir_tex_instr *tcube = emit_tex_op(
      &b, "samp_cube", 1, GLSL_SAMPLER_DIM_CUBE, false, false, nir_texop_txl,
      nir_type_float32, uv3, f);

   nir_def *sum = nir_fadd(&b, &t2d->def, &tcube->def);
   nir_def *out_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                             .base = 0, .range = 8);
   nir_deref_instr *dst = nir_build_deref_cast_with_alignment(
      &b, nir_iadd(&b, out_ptr, nir_ishl_imm(&b, nir_u2u64(&b, tid), 4)),
      nir_var_mem_global, glsl_vec4_type(), 0, 16, 0);
   nir_store_deref(&b, dst, sum, 0xf);
   return b.shader;
}

static nir_shader *
build_cube_only_fragment_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "cube only fragment");
   b.shader->info.internal = false;

   nir_variable *in_dir = nir_variable_create(b.shader, nir_var_shader_in,
                                              glsl_vec_type(3), "dir");
   in_dir->data.location = VARYING_SLOT_VAR0;
   nir_def *dir = nir_load_var(&b, in_dir);

   nir_tex_instr *tcube = emit_tex_op(
      &b, "cube_env", 0, GLSL_SAMPLER_DIM_CUBE, false, false, nir_texop_tex,
      nir_type_float32, dir, NULL);

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, &tcube->def, 0xf);
   return b.shader;
}

static nir_shader *
build_high_pressure_cube_fragment_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "high pressure cube fragment");
   b.shader->info.internal = false;

   /* Keep 16 vec4 values (64 f32 = 128 halfwords) live across a CUBE sample:
    * each value feeds into the cube lookup direction (preventing sinking) and
    * is nonlinearly combined with the cube result afterward (preventing
    * algebraic hoisting). Fits in AGX3B's 184-halfword cube budget (0 spills),
    * but exceeds AGX3B_CUBE_ARRAY_MAX_REGS (112 halfwords) if min_lod turns
    * the cube tex into txb + min_lod. */
   nir_def *vals[16];
   nir_def *dir_acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
   for (unsigned i = 0; i < 16; ++i) {
      char name[16];
      snprintf(name, sizeof(name), "v%u", i);
      nir_variable *v = nir_variable_create(b.shader, nir_var_shader_in,
                                            glsl_vec4_type(), name);
      v->data.location = VARYING_SLOT_VAR0 + i;
      vals[i] = nir_fsin(&b, nir_load_var(&b, v));
      dir_acc = nir_fadd(&b, dir_acc, vals[i]);
   }

   nir_def *dir = nir_channels(&b, dir_acc, 0x7);
   nir_tex_instr *tcube = emit_tex_op(
      &b, "cube_env", 0, GLSL_SAMPLER_DIM_CUBE, false, false, nir_texop_tex,
      nir_type_float32, dir, NULL);

   nir_def *acc = &tcube->def;
   for (unsigned i = 0; i < 16; ++i)
      acc = nir_fadd(&b, nir_fmul(&b, vals[i], nir_frcp(&b, nir_fadd(&b, vals[i], acc))), acc);

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, acc, 0xf);
   return b.shader;
}

static void
test_g17p_scoped_twins_and_cube_preservation(void)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   instance->drirc.misc.image_view_min_lod = true;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);

   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = AGX_CHIP_G17P;
   pdev->dev.params.num_clusters_total = 4;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages =
      VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat16 = true;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat32 = true;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1,
          sizeof(pdev->vk.supported_extensions));

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.minLod = true;
   dev->dev = pdev->dev;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);

   struct hk_descriptor_set_layout *layout = create_two_binding_layout(pdev);
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};

   const uint32_t bit_2d =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_FLOAT);
   const uint32_t bit_cube =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_CUBE, HK_MIN_LOD_TYPE_FLOAT);

   /* 1. Cube-only fragment shader stays completely untouched when only 2D
    * float minLod is active (no twin compile, identical codegen to mask=0). */
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   struct hk_api_shader *cube_zero =
      compile_fragment(dev, build_cube_only_fragment_shader(), layouts, 1);
   CHECK(cube_zero->min_lod_candidate_mask == bit_cube);
   CHECK(cube_zero->min_lod_emulated_mask == 0);
   CHECK(!cube_zero->min_lod_emulating && cube_zero->min_lod_source != NULL);

   p_atomic_set(&pdev->min_lod_emulation_mask, bit_2d);
   CHECK(!hk_api_shader_needs_min_lod_twin(pdev, cube_zero));
   CHECK(hk_min_lod_twin(dev, cube_zero) == cube_zero);
   struct hk_api_shader *cube_with_2d =
      compile_fragment(dev, build_cube_only_fragment_shader(), layouts, 1);
   CHECK(cube_with_2d->min_lod_candidate_mask == bit_cube);
   CHECK(cube_with_2d->min_lod_emulated_mask == 0);
   CHECK(!cube_with_2d->min_lod_emulating && cube_with_2d->min_lod_source != NULL);
   CHECK(instrs(cube_with_2d) == instrs(cube_zero));

   /* Once Cube minLod is actually created, Cube shader lowers it. */
   p_atomic_set(&pdev->min_lod_emulation_mask, bit_2d | bit_cube);
   CHECK(hk_api_shader_needs_min_lod_twin(pdev, cube_with_2d));
   struct hk_api_shader *cube_twin = hk_min_lod_twin(dev, cube_with_2d);
   CHECK(cube_twin && cube_twin != cube_with_2d);
   CHECK(cube_twin->min_lod_emulated_mask == bit_cube);
   CHECK(cube_twin->min_lod_emulating && cube_twin->min_lod_source == NULL);
   CHECK(instrs(cube_twin) > instrs(cube_zero));

   /* 1b. High-pressure Cube fragment shader (128 live halfwords across cube
    * tex) keeps AGX3B's 184-halfword budget (0 spills) when only 2D float
    * minLod is active, whereas activating Cube minLod drops the budget to 112
    * halfwords (AGX3B_CUBE_ARRAY_MAX_REGS) and forces spills. */
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, bit_2d);
   struct hk_api_shader *cube_hp_2d = compile_fragment(
      dev, build_high_pressure_cube_fragment_shader(), layouts, 1);
   CHECK(cube_hp_2d->min_lod_emulated_mask == 0);
   CHECK(hk_only_variant(cube_hp_2d)->b.info.stats.spills == 0);
   CHECK(hk_only_variant(cube_hp_2d)->b.info.scratch_size == 0);

   p_atomic_set(&pdev->min_lod_emulation_mask, bit_2d | bit_cube);
   struct hk_api_shader *cube_hp_cube = hk_min_lod_twin(dev, cube_hp_2d);
   CHECK(cube_hp_cube && cube_hp_cube->min_lod_emulated_mask == bit_cube);
   CHECK(hk_only_variant(cube_hp_cube)->b.info.stats.spills > 0 ||
         hk_only_variant(cube_hp_cube)->b.info.scratch_size > 0);
   fprintf(stderr,
           "G17P cube RA budget: 2d_only(spills=%u, scratch=%u, gprs=%u) vs "
           "cube_minlod(spills=%u, scratch=%u, gprs=%u)\n",
           hk_only_variant(cube_hp_2d)->b.info.stats.spills,
           hk_only_variant(cube_hp_2d)->b.info.scratch_size,
           hk_only_variant(cube_hp_2d)->b.info.nr_gprs,
           hk_only_variant(cube_hp_cube)->b.info.stats.spills,
           hk_only_variant(cube_hp_cube)->b.info.scratch_size,
           hk_only_variant(cube_hp_cube)->b.info.nr_gprs);
   hk_api_shader_destroy(&dev->vk, &cube_hp_2d->vk, &dev->vk.alloc);

   /* 2. Progressive mask growth on a shader using BOTH 2D and Cube:
    * mask=0 -> mask={2D} (partial twin) -> mask={2D, CUBE} (full twin,
    * keeping partial twin alive in retired_twins without UAF). Keep
    * border_emulation=1 so base, partial twin, and full fresh share identical
    * border state. */
   p_atomic_set(&pdev->border_emulation, 1);
   p_atomic_set(&pdev->min_lod_emulation_mask, bit_2d | bit_cube);
   struct hk_api_shader *full_fresh =
      compile_compute(dev, build_2d_and_cube_compute_shader(), layouts, 1);
   CHECK(full_fresh->min_lod_candidate_mask == (bit_2d | bit_cube));
   CHECK(full_fresh->min_lod_emulated_mask == (bit_2d | bit_cube));
   CHECK(full_fresh->min_lod_emulating && full_fresh->min_lod_source == NULL);

   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   struct hk_api_shader *base =
      compile_compute(dev, build_2d_and_cube_compute_shader(), layouts, 1);
   CHECK(base->min_lod_candidate_mask == (bit_2d | bit_cube));
   CHECK(base->min_lod_emulated_mask == 0);
   CHECK(!base->min_lod_emulating && base->min_lod_source != NULL);

   p_atomic_set(&pdev->min_lod_emulation_mask, bit_2d);
   CHECK(hk_api_shader_needs_min_lod_twin(pdev, base));
   struct hk_api_shader *twin1 = hk_min_lod_twin(dev, base);
   CHECK(twin1 && twin1 != base);
   CHECK(twin1->min_lod_candidate_mask == (bit_2d | bit_cube));
   CHECK(twin1->min_lod_emulated_mask == bit_2d);
   CHECK(twin1->min_lod_emulating && twin1->min_lod_source != NULL);
   CHECK(!hk_api_shader_needs_min_lod_twin(pdev, twin1));
   CHECK(hk_min_lod_twin(dev, base) == twin1);
   CHECK(instrs(twin1) > instrs(base));
   CHECK(instrs(twin1) < instrs(full_fresh));

   /* Serialize partial twin1 and verify deserialize demotion refusal, exact
    * match at mask={2D}, and eager promotion at mask={2D, CUBE}. */
   struct blob partial_blob;
   blob_init(&partial_blob);
   CHECK(twin1->vk.ops->serialize(&dev->vk, &twin1->vk, &partial_blob));
   CHECK(!partial_blob.out_of_memory);

   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   {
      struct blob_reader reader;
      blob_reader_init(&reader, partial_blob.data, partial_blob.size);
      struct vk_shader *deser = NULL;
      CHECK(hk_device_shader_ops.deserialize(
               &dev->vk, &reader, hk_shader_binary_version(AGX_CHIP_G17P),
               &dev->vk.alloc, &deser) ==
               VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT &&
            deser == NULL);
   }

   p_atomic_set(&pdev->min_lod_emulation_mask, bit_2d);
   {
      struct blob_reader reader;
      blob_reader_init(&reader, partial_blob.data, partial_blob.size);
      struct vk_shader *deser = NULL;
      CHECK(hk_device_shader_ops.deserialize(
               &dev->vk, &reader, hk_shader_binary_version(AGX_CHIP_G17P),
               &dev->vk.alloc, &deser) == VK_SUCCESS &&
            deser != NULL);
      struct hk_api_shader *d = container_of(deser, struct hk_api_shader, vk);
      CHECK(d->min_lod_emulated_mask == bit_2d);
      CHECK(d->min_lod_candidate_mask == (bit_2d | bit_cube));
      CHECK(d->min_lod_source != NULL);
      CHECK(instrs(d) == instrs(twin1));
      hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);
   }

   p_atomic_set(&pdev->min_lod_emulation_mask, bit_2d | bit_cube);
   {
      struct blob_reader reader;
      blob_reader_init(&reader, partial_blob.data, partial_blob.size);
      struct vk_shader *deser = NULL;
      CHECK(hk_device_shader_ops.deserialize(
               &dev->vk, &reader, hk_shader_binary_version(AGX_CHIP_G17P),
               &dev->vk.alloc, &deser) == VK_SUCCESS &&
            deser != NULL);
      struct hk_api_shader *d = container_of(deser, struct hk_api_shader, vk);
      CHECK(d->min_lod_emulated_mask == (bit_2d | bit_cube));
      CHECK(d->min_lod_source == NULL);
      CHECK(instrs(d) == instrs(full_fresh));
      hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);
   }
   blob_finish(&partial_blob);

   /* Grow mask to {2D, CUBE} on the live base shader: twin1 must stay valid in
    * retired_twins while twin2 becomes the active twin. */
   struct hk_api_shader *twin2 = hk_min_lod_twin(dev, base);
   CHECK(twin2 && twin2 != twin1 && twin2 != base);
   CHECK(twin2->min_lod_emulated_mask == (bit_2d | bit_cube));
   CHECK(twin2->min_lod_source == NULL);
   CHECK(instrs(twin2) == instrs(full_fresh));
   CHECK(hk_min_lod_twin(dev, base) == twin2);
   /* Retired twin1 must still be readable (no UAF for in-flight cmdbufs). */
   CHECK(twin1->min_lod_emulated_mask == bit_2d);
   CHECK(hk_only_variant(twin1)->code_ptr != NULL);

   fprintf(stderr,
           "G17P scoped min_lod: cube(0=%u, 2d=%u, cube=%u) "
           "2d+cube(0=%u, 2d=%u, both=%u)\n",
           instrs(cube_zero), instrs(cube_with_2d), instrs(cube_twin),
           instrs(base), instrs(twin1), instrs(twin2));

   hk_api_shader_destroy(&dev->vk, &base->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &full_fresh->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &cube_with_2d->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &cube_zero->vk, &dev->vk.alloc);
   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);
   free(layout);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_image_view_class_mask();
   test_nir_scoping_and_depth();
   test_fused_g17p_txf_min_lod();
   test_g17p_scoped_twins_and_cube_preservation();
   glsl_type_singleton_decref();
   printf("PASS hk_scoped_min_lod_test\n");
   return 0;
}
