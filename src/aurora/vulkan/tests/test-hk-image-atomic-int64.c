/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_buffer_view.h"
#include "hk_cmd_buffer.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_agx3b_compression.h"
#include "hk_image.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "aurora/compiler/agx_compile.h"
#include "aurora/layout/layout.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "vk_alloc.h"
#include "vk_pipeline.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

struct fake_code_bo {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *data;
};

static struct fake_code_bo fake_code_storage[64];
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

static void
check_format_properties(enum agx_chip chip)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   CHECK(instance && pdev);
   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->vk.supported_features.sparseBinding = true;
   pdev->vk.supported_features.sparseResidencyImage2D = true;
   pdev->vk.supported_features.sparseResidencyBuffer = true;
   pdev->vk.properties.maxImageDimension3D = 2048;

   const VkFormat fmts[] = { VK_FORMAT_R64_UINT, VK_FORMAT_R64_SINT };
   for (unsigned i = 0; i < ARRAY_SIZE(fmts); ++i) {
      const VkFormat fmt = fmts[i];
      const enum pipe_format pfmt = hk_format_to_pipe_format(fmt);
      CHECK(ail_is_valid_pixel_format(pfmt));
      CHECK(ail_pixel_format[pfmt].channels == AGX_CHANNELS_R32G32);
      CHECK(ail_pixel_format[pfmt].renderable == PIPE_FORMAT_NONE);
      CHECK(!ail_can_compress(pfmt, 64, 64, 1));
      CHECK(!hk_g17p_compression_color_format(fmt));

      const VkFormatFeatureFlags2 opt =
         hk_get_image_format_features(pdev, fmt, VK_IMAGE_TILING_OPTIMAL);
      const VkFormatFeatureFlags2 req_opt =
         VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
         VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT |
         VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
         VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT |
         VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
         VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
         VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT_EXT;
      CHECK((opt & req_opt) == req_opt);
      const VkFormatFeatureFlags2 forbidden_img =
         VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
         VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
         VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
         VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT |
         VK_FORMAT_FEATURE_2_BLIT_SRC_BIT |
         VK_FORMAT_FEATURE_2_BLIT_DST_BIT;
      CHECK((opt & forbidden_img) == 0);

      const VkFormatFeatureFlags2 lin =
         hk_get_image_format_features(pdev, fmt, VK_IMAGE_TILING_LINEAR);
      CHECK((lin & (VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
                    VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
                    VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT |
                    VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
                    VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT)) != 0);
      CHECK((lin & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT) == 0);
      CHECK((lin & forbidden_img) == 0);

      const VkFormatFeatureFlags2 buf =
         hk_get_buffer_format_features(pdev, fmt);
      const VkFormatFeatureFlags2 req_buf =
         VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT |
         VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_ATOMIC_BIT |
         VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
         VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
      CHECK((buf & req_buf) == req_buf);
      CHECK((buf & VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT) == 0);

      /* Sparse image format properties for 2D storage R64_UINT / R64_SINT. */
      const VkPhysicalDeviceSparseImageFormatInfo2 sp_info = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SPARSE_IMAGE_FORMAT_INFO_2,
         .format = fmt,
         .type = VK_IMAGE_TYPE_2D,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .usage = VK_IMAGE_USAGE_STORAGE_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
      };
      uint32_t count = 1;
      VkSparseImageFormatProperties2 sp_props = {
         .sType = VK_STRUCTURE_TYPE_SPARSE_IMAGE_FORMAT_PROPERTIES_2,
      };
      hk_GetPhysicalDeviceSparseImageFormatProperties2(
         hk_physical_device_to_handle(pdev), &sp_info, &count, &sp_props);
      CHECK(count == 1);
      CHECK(sp_props.properties.imageGranularity.width == 128);
      CHECK(sp_props.properties.imageGranularity.height == 64);
      CHECK(sp_props.properties.imageGranularity.depth == 1);
   }

   free(pdev);
   free(instance);
}

static nir_shader *
build_image_atomic64_shader(mesa_shader_stage stage,
                            enum glsl_sampler_dim dim,
                            enum pipe_format format)
{
   nir_builder b = nir_builder_init_simple_shader(stage, &agx_nir_options,
                                                  "image_atomic64");
   if (stage == MESA_SHADER_COMPUTE) {
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
   }

   const enum glsl_base_type base_type =
      format == PIPE_FORMAT_R64_SINT ? GLSL_TYPE_INT64 : GLSL_TYPE_UINT64;
   const nir_alu_type alu_type =
      format == PIPE_FORMAT_R64_SINT ? nir_type_int64 : nir_type_uint64;
   const struct glsl_type *type = glsl_image_type(dim, false, base_type);
   nir_variable *var =
      nir_variable_create(b.shader, nir_var_image, type, "img");
   var->data.descriptor_set = 0;
   var->data.binding = 0;
   var->data.image.format = format;

   nir_def *img = &nir_build_deref_var(&b, var)->def;
   nir_def *lane = stage == MESA_SHADER_COMPUTE
                      ? nir_load_local_invocation_index(&b)
                      : nir_f2u32(&b, nir_channel(&b, nir_load_frag_coord(&b), 0));
   nir_def *coord = nir_vec4(&b, lane, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                             nir_imm_int(&b, 0));
   nir_def *sample = nir_undef(&b, 1, 32);
   nir_def *lod = nir_imm_int(&b, 0);

   /* Non-atomic 64-bit imageLoad + imageStore */
   nir_def *plain_v4 = nir_image_deref_load(
      &b, 4, 64, img, coord, sample, lod, .image_dim = dim, .format = format,
      .dest_type = alu_type);
   nir_def *acc = nir_channel(&b, plain_v4, 0);

   if (format != PIPE_FORMAT_NONE) {
      /* Atomic 64-bit load (ACCESS_ATOMIC) */
      nir_def *ald = nir_image_deref_load(
         &b, 1, 64, img, coord, sample, lod, .image_dim = dim, .format = format,
         .access = ACCESS_ATOMIC | ACCESS_COHERENT, .dest_type = alu_type);
      acc = nir_iadd(&b, acc, ald);

      /* All integer 64-bit image atomics: add/min/max/and/or/xor/xchg/cmpxchg */
      const nir_atomic_op ops[] = {
         nir_atomic_op_iadd,
         nir_atomic_op_imin,
         nir_atomic_op_umin,
         nir_atomic_op_imax,
         nir_atomic_op_umax,
         nir_atomic_op_iand,
         nir_atomic_op_ior,
         nir_atomic_op_ixor,
         nir_atomic_op_xchg,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(ops); ++i) {
         nir_def *c = nir_vec4(&b, nir_iadd_imm(&b, lane, i + 1),
                               nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                               nir_imm_int(&b, 0));
         nir_def *prev = nir_image_deref_atomic(
            &b, 64, img, c, sample, acc, .image_dim = dim, .format = format,
            .atomic_op = ops[i], .access = ACCESS_COHERENT);
         acc = nir_ixor(&b, acc, prev);
      }

      nir_def *swp_coord = nir_vec4(&b, nir_iadd_imm(&b, lane, 12),
                                    nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                                    nir_imm_int(&b, 0));
      nir_def *swp = nir_image_deref_atomic_swap(
         &b, 64, img, swp_coord, sample, acc, nir_iadd_imm(&b, acc, 1),
         .image_dim = dim, .format = format, .atomic_op = nir_atomic_op_cmpxchg,
         .access = ACCESS_COHERENT);
      acc = nir_iadd(&b, acc, swp);

      /* Atomic 64-bit store (ACCESS_ATOMIC) */
      nir_image_deref_store(
         &b, img, swp_coord, sample, acc, lod, .image_dim = dim, .format = format,
         .access = ACCESS_ATOMIC | ACCESS_COHERENT, .src_type = alu_type);
   }

   /* Coherent non-atomic 64-bit imageLoad + imageStore */
   nir_def *coh_load = nir_image_deref_load(
      &b, 4, 64, img, coord, sample, lod, .image_dim = dim, .format = format,
      .access = ACCESS_COHERENT, .dest_type = alu_type);
   acc = nir_iadd(&b, acc, nir_channel(&b, coh_load, 0));
   nir_def *coh_store_v4 = nir_vec4(&b, acc, nir_imm_int64(&b, 0),
                                    nir_imm_int64(&b, 0), nir_imm_int64(&b, 1));
   nir_image_deref_store(
      &b, img, coord, sample, coh_store_v4, lod, .image_dim = dim,
      .format = format, .access = ACCESS_COHERENT, .src_type = alu_type);

   /* Non-atomic 64-bit imageStore */
   nir_def *store_v4 = nir_vec4(&b, acc, nir_imm_int64(&b, 0),
                                nir_imm_int64(&b, 0), nir_imm_int64(&b, 1));
   nir_image_deref_store(
      &b, img, coord, sample, store_v4, lod, .image_dim = dim, .format = format,
      .src_type = alu_type);

   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static void
check_compile_ex(enum agx_chip chip, mesa_shader_stage stage,
                 enum glsl_sampler_dim dim, enum pipe_format format,
                 const struct vk_pipeline_robustness_state *rs)
{
   fake_code_next = 0;

   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);
   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = (chip == AGX_CHIP_G13X) ? 4 : 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   dev->vk.enabled_features.shaderImageInt64Atomics = true;
   simple_mtx_init(&pdev->float64_lock, mtx_plain);

   const unsigned gen = agx_chip_descriptor_generation(chip);
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(gen);
   const uint32_t stride =
      (dim == GLSL_SAMPLER_DIM_BUF && agx_chip_agx3_path(chip))
         ? AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE
         : native.stride;

   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   CHECK(layout);
   layout->descriptor_generation = gen;
   layout->binding_count = 1;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = dim == GLSL_SAMPLER_DIM_BUF
                 ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER
                 : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .array_size = 1,
      .stride = stride,
      .offset = 0,
   };
   struct vk_descriptor_set_layout *layouts[1] = { &layout->vk };

   struct vk_shader_compile_info info = {
      .stage = stage,
      .nir = build_image_atomic64_shader(stage, dim, format),
      .robustness = rs,
      .set_layout_count = 1,
      .set_layouts = layouts,
   };
   struct vk_features vk_feats = {
      .shaderImageInt64Atomics = true,
   };
   struct hk_api_shader *api_shader = NULL;
   VkResult res = hk_compile_shader(dev, &info, NULL, &vk_feats,
                                    &dev->vk.alloc, &api_shader);
   CHECK(res == VK_SUCCESS && api_shader != NULL);

   struct hk_shader *shader = &api_shader->variants[0];
   CHECK(shader->compiled);
   if (chip == AGX_CHIP_G18G)
      CHECK(!shader->info.g18_unlowered_image);
   if (format != PIPE_FORMAT_NONE) {
      CHECK(shader->b.info.uses_global_atomics);
      if (agx_chip_agx3_path(chip))
         CHECK(shader->info.agx3_uses_root);
      CHECK(shader->root_descriptor_size >=
            hk_root_descriptor_offset(shared_atomic64_locks) + sizeof(uint64_t));
   }

   shader->bo = NULL;
   if (shader->only_linked) {
      shader->only_linked->b.bo = NULL;
      if (shader->only_linked->g17p_layout)
         shader->only_linked->g17p_layout->bo = NULL;
      if (shader->only_linked->variant_source)
         shader->only_linked->variant_source->bo = NULL;
   }
   hk_api_shader_destroy(&dev->vk, &api_shader->vk, &dev->vk.alloc);
   ralloc_free(pdev->float64_shader);
   simple_mtx_destroy(&pdev->float64_lock);
   free(layout);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}

static void
check_compile(enum agx_chip chip, mesa_shader_stage stage,
              enum glsl_sampler_dim dim, enum pipe_format format)
{
   check_compile_ex(chip, stage, dim, format, &vk_robustness_disabled);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G13X,
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      check_format_properties(chips[i]);

      /* 2D storage images: R64_UINT, R64_SINT, and formatless (NONE). */
      check_compile(chips[i], MESA_SHADER_COMPUTE, GLSL_SAMPLER_DIM_2D,
                    PIPE_FORMAT_R64_UINT);
      check_compile(chips[i], MESA_SHADER_COMPUTE, GLSL_SAMPLER_DIM_2D,
                    PIPE_FORMAT_R64_SINT);
      check_compile(chips[i], MESA_SHADER_COMPUTE, GLSL_SAMPLER_DIM_2D,
                    PIPE_FORMAT_NONE);
      check_compile(chips[i], MESA_SHADER_FRAGMENT, GLSL_SAMPLER_DIM_2D,
                    PIPE_FORMAT_R64_UINT);

      /* Storage texel buffers: R64_UINT and R64_SINT. */
      check_compile(chips[i], MESA_SHADER_COMPUTE, GLSL_SAMPLER_DIM_BUF,
                    PIPE_FORMAT_R64_UINT);
      check_compile(chips[i], MESA_SHADER_COMPUTE, GLSL_SAMPLER_DIM_BUF,
                    PIPE_FORMAT_R64_SINT);
      check_compile(chips[i], MESA_SHADER_FRAGMENT, GLSL_SAMPLER_DIM_BUF,
                    PIPE_FORMAT_R64_UINT);

      /* Verify robustImageAccess2 lowering (including G17P formatless 64-bit
       * load robustness and 64-bit ACCESS_ATOMIC bounds checks). */
      struct vk_pipeline_robustness_state rs_robust2 = vk_robustness_disabled;
      rs_robust2.images =
         VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2_EXT;
      check_compile_ex(chips[i], MESA_SHADER_COMPUTE, GLSL_SAMPLER_DIM_2D,
                       PIPE_FORMAT_R64_UINT, &rs_robust2);
      check_compile_ex(chips[i], MESA_SHADER_COMPUTE, GLSL_SAMPLER_DIM_2D,
                       PIPE_FORMAT_NONE, &rs_robust2);
      check_compile_ex(chips[i], MESA_SHADER_COMPUTE, GLSL_SAMPLER_DIM_BUF,
                       PIPE_FORMAT_R64_UINT, &rs_robust2);
      check_compile_ex(chips[i], MESA_SHADER_COMPUTE, GLSL_SAMPLER_DIM_3D,
                       PIPE_FORMAT_R64_UINT, &rs_robust2);
      check_compile_ex(chips[i], MESA_SHADER_COMPUTE, GLSL_SAMPLER_DIM_1D,
                       PIPE_FORMAT_R64_UINT, &rs_robust2);
   }

   glsl_type_singleton_decref();
   printf("hk_image_atomic_int64: OK\n");
   return 0;
}
