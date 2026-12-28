/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify AGX3 lazy > 2^28-element texel-buffer twin specialization on
 * G17P/G17S/G18G: instruction-count savings for integer and formatless 32-bit
 * float samplerBuffer and imageBuffer accesses, typed float invariance, twin
 * promotion by the descriptor type of the long view, commutativity with
 * border/minLod/sparse_bda twins, late-descriptor (UPDATE_AFTER_BIND /
 * descriptor buffer) handling, which command buffers are patched for integer
 * accesses only, twins that keep the sampler emulation of a stage that cannot
 * be patched, binary serialize/deserialize promotion and rejection,
 * disable_lazy_long_texel, and AGX2 chip invariance.
 *
 * With the argument "descriptors", instead describe real long views through
 * descriptor sets and descriptor buffers and check which shaders switch, in
 * this run of the program and in the next.
 */

#include <ftw.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_nir.h"
#include "aurora/lib/agx_device.h"
#include "aurora/lib/agx_abi.h"
#include "aurora/vulkan/hk_agx3_vdm_decode.h"
#include "aurora/vulkan/hk_buffer.h"
#include "aurora/vulkan/hk_buffer_view.h"
#include "aurora/vulkan/hk_cmd_buffer.h"
#include "aurora/vulkan/hk_descriptor_set.h"
#include "aurora/vulkan/hk_descriptor_set_layout.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_entrypoints.h"
#include "aurora/vulkan/hk_fs2cs.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_nir_lower_sampler_minmax.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/blob.h"
#include "util/disk_cache.h"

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

/* For a shader with more than one variant. */
static unsigned
total_instrs(struct hk_api_shader *shader)
{
   unsigned total = 0;
   hk_foreach_variant(shader, variant)
      total += variant->b.info.stats.instrs;
   CHECK(total > 0);
   return total;
}

static unsigned
total_all_instrs(struct hk_api_shader *shader)
{
   unsigned total = 0;
   hk_foreach_variant(shader, variant)
      total += variant->b.info.stats.instrs + variant->b.info.stats.preamble_inst;
   CHECK(total > 0);
   return total;
}

static unsigned
binary_bytes(struct hk_api_shader *shader)
{
   return hk_only_variant(shader)->b.info.binary_size;
}

static unsigned
total_binary_bytes(struct hk_api_shader *shader)
{
   unsigned total = 0;
   hk_foreach_variant(shader, variant)
      total += variant->b.info.binary_size;
   CHECK(total > 0);
   return total;
}

static struct hk_descriptor_set_layout *
create_layout(struct hk_physical_device *pdev, uint32_t binding_count,
              const VkDescriptorType *types,
              const VkDescriptorBindingFlags *bflags,
              VkDescriptorSetLayoutCreateFlags lflags)
{
   const size_t size = sizeof(struct hk_descriptor_set_layout) +
                       binding_count *
                          sizeof(struct hk_descriptor_set_binding_layout);
   struct hk_descriptor_set_layout *layout = calloc(1, size);
   CHECK(layout);
   layout->vk.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
   layout->vk.ref_cnt = 1;
   layout->vk.flags = lflags;
   layout->descriptor_generation =
      agx_chip_descriptor_generation(pdev->dev.chip);
   layout->binding_count = binding_count;

   uint32_t offset = 0;
   for (uint32_t i = 0; i < binding_count; ++i) {
      uint32_t stride = 0, alignment = 0;
      hk_descriptor_stride_align_for_type(pdev, types[i], NULL, &stride,
                                          &alignment);
      CHECK(stride > 0);
      offset = align(offset, MAX2(alignment, 1u));
      layout->binding[i].type = types[i];
      layout->binding[i].array_size = 1;
      layout->binding[i].offset = offset;
      layout->binding[i].stride = stride;
      layout->binding[i].flags = bflags ? bflags[i] : 0;
      offset += stride;
   }
   return layout;
}

static void
init_fake_device(enum agx_chip chip, bool sparse_residency,
                 struct hk_instance **instance_out,
                 struct hk_physical_device **pdev_out,
                 struct hk_device **dev_out)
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
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 2;
   pdev->dev.params.num_cores_per_cluster = 8;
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
   dev->vk.enabled_features.customBorderColors = true;
   dev->vk.enabled_features.sparseResidencyBuffer = sparse_residency;
   dev->dev = pdev->dev;
   if (sparse_residency) {
      dev->physical_sparse_map = alloc_fake_bo(&dev->dev, 4096);
   }
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);

   *instance_out = instance;
   *pdev_out = pdev;
   *dev_out = dev;
}

static void
destroy_fake_device(struct hk_instance *instance,
                    struct hk_physical_device *pdev, struct hk_device *dev)
{
   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, false);
   free(dev);
   free(pdev);
   free(instance);
   free_fake_bos();
}

static nir_shader *
build_sampler_buffer_cs(enum glsl_base_type base_type, nir_alu_type dest_type,
                        const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   const struct glsl_type *buf_type =
      glsl_sampler_type(GLSL_SAMPLER_DIM_BUF, false, false, base_type);
   nir_variable *tex_var =
      nir_variable_create(b.shader, nir_var_uniform, buf_type, "tbuf");
   tex_var->data.descriptor_set = 0;
   tex_var->data.binding = 0;

   const struct glsl_type *out_type =
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT);
   nir_variable *out_var =
      nir_variable_create(b.shader, nir_var_image, out_type, "out_img");
   out_var->data.descriptor_set = 0;
   out_var->data.binding = 1;
   out_var->data.image.format = PIPE_FORMAT_R32G32B32A32_FLOAT;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *idx = nir_channel(&b, gid, 0);

   nir_deref_instr *deref = nir_build_deref_var(&b, tex_var);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   tex->op = nir_texop_txf;
   tex->coord_components = 1;
   tex->dest_type = dest_type;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, idx);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_def *val = base_type == GLSL_TYPE_FLOAT ? &tex->def
                                               : nir_u2f32(&b, &tex->def);
   nir_deref_instr *out_deref = nir_build_deref_var(&b, out_var);
   nir_def *coord =
      nir_vec4(&b, idx, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
               nir_imm_int(&b, 0));
   nir_image_deref_store(&b, &out_deref->def, coord, nir_imm_int(&b, 0), val,
                         nir_imm_int(&b, 0), .image_dim = GLSL_SAMPLER_DIM_2D,
                         .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
                         .src_type = nir_type_float32);
   return b.shader;
}

/* A position fetched from a uniform texel buffer (binding 0), plus a sample of
 * a 2D image (binding 1) if told to. */
static nir_shader *
build_sampler_buffer_vs(enum glsl_base_type base_type, nir_alu_type dest_type,
                        bool sample_2d, const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.internal = false;

   nir_variable *tex_var = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_BUF, false, false, base_type), "tbuf");
   tex_var->data.descriptor_set = 0;
   tex_var->data.binding = 0;

   nir_deref_instr *deref = nir_build_deref_var(&b, tex_var);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   tex->op = nir_texop_txf;
   tex->coord_components = 1;
   tex->dest_type = dest_type;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_load_vertex_id(&b));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_def *sum =
      base_type == GLSL_TYPE_FLOAT ? &tex->def : nir_u2f32(&b, &tex->def);

   if (sample_2d) {
      nir_variable *image_var = nir_variable_create(
         b.shader, nir_var_uniform,
         glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
         "tex2d");
      image_var->data.descriptor_set = 0;
      image_var->data.binding = 1;
      nir_deref_instr *image = nir_build_deref_var(&b, image_var);
      nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
      txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
      txl->op = nir_texop_txl;
      txl->coord_components = 2;
      txl->dest_type = nir_type_float32;
      txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &image->def);
      txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &image->def);
      txl->src[2] =
         nir_tex_src_for_ssa(nir_tex_src_coord, nir_channels(&b, sum, 0x3));
      txl->src[3] =
         nir_tex_src_for_ssa(nir_tex_src_lod, nir_channel(&b, sum, 2));
      nir_def_init(&txl->instr, &txl->def, 4, 32);
      nir_builder_instr_insert(&b, &txl->instr);
      sum = nir_fadd(&b, sum, &txl->def);
   }

   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "pos");
   pos->data.location = VARYING_SLOT_POS;
   nir_store_var(&b, pos, sum, 0xf);
   return b.shader;
}

static nir_shader *
build_image_buffer_cs(enum pipe_format format, enum glsl_base_type base_type,
                      nir_alu_type data_type, const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   const struct glsl_type *img_type =
      glsl_image_type(GLSL_SAMPLER_DIM_BUF, false, base_type);
   nir_variable *img_var =
      nir_variable_create(b.shader, nir_var_image, img_type, "ibuf");
   img_var->data.descriptor_set = 0;
   img_var->data.binding = 0;
   img_var->data.image.format = format;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *idx = nir_channel(&b, gid, 0);
   nir_def *coord =
      nir_vec4(&b, idx, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
               nir_imm_int(&b, 0));

   nir_deref_instr *deref = nir_build_deref_var(&b, img_var);
   nir_def *loaded = nir_image_deref_load(
      &b, 4, 32, &deref->def, coord, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
      .image_dim = GLSL_SAMPLER_DIM_BUF, .format = format,
      .dest_type = data_type);
   nir_def *next = base_type == GLSL_TYPE_FLOAT
                      ? nir_fadd_imm(&b, loaded, 1.0f)
                      : nir_iadd_imm(&b, loaded, 1);
   nir_image_deref_store(&b, &deref->def, coord, nir_imm_int(&b, 0), next,
                         nir_imm_int(&b, 0), .image_dim = GLSL_SAMPLER_DIM_BUF,
                         .format = format, .src_type = data_type);
   return b.shader;
}

static nir_shader *
build_combined_2d_and_typed_tbuf_fs(enum glsl_base_type base_type,
                                    nir_alu_type dest_type)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "combined_2d_tbuf_fs");
   b.shader->info.internal = false;

   const struct glsl_type *buf_type =
      glsl_sampler_type(GLSL_SAMPLER_DIM_BUF, false, false, base_type);
   nir_variable *tbuf_var =
      nir_variable_create(b.shader, nir_var_uniform, buf_type, "tbuf");
   tbuf_var->data.descriptor_set = 0;
   tbuf_var->data.binding = 0;

   const struct glsl_type *sampler_type =
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT);
   nir_variable *tex_var =
      nir_variable_create(b.shader, nir_var_uniform, sampler_type, "tex2d");
   tex_var->data.descriptor_set = 0;
   tex_var->data.binding = 1;

   nir_variable *in_uv = nir_variable_create(b.shader, nir_var_shader_in,
                                             glsl_vec2_type(), "uv");
   in_uv->data.location = VARYING_SLOT_VAR0;
   nir_def *uv = nir_load_var(&b, in_uv);

   nir_deref_instr *tbuf_deref = nir_build_deref_var(&b, tbuf_var);
   nir_tex_instr *txf = nir_tex_instr_create(b.shader, 2);
   txf->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   txf->op = nir_texop_txf;
   txf->coord_components = 1;
   txf->dest_type = dest_type;
   txf->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tbuf_deref->def);
   txf->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_f2u32(&b, nir_channel(&b, uv, 0)));
   nir_def_init(&txf->instr, &txf->def, 4, 32);
   nir_builder_instr_insert(&b, &txf->instr);

   nir_deref_instr *tex_deref = nir_build_deref_var(&b, tex_var);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->op = nir_texop_tex;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tex_deref->def);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &tex_deref->def);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_def *texel =
      base_type == GLSL_TYPE_FLOAT ? &txf->def : nir_u2f32(&b, &txf->def);
   nir_def *sum = nir_fadd(&b, &tex->def, texel);
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, sum, 0xf);
   return b.shader;
}

static nir_shader *
build_combined_2d_and_tbuf_fs(void)
{
   return build_combined_2d_and_typed_tbuf_fs(GLSL_TYPE_UINT, nir_type_uint32);
}

static struct hk_api_shader *
compile_before(struct hk_device *dev, nir_shader *nir,
               struct hk_descriptor_set_layout *layout,
               VkShaderStageFlags next_stage_mask)
{
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};
   struct vk_shader_compile_info info = {
      .stage = nir->info.stage,
      .next_stage_mask = next_stage_mask,
      .nir = nir,
      .robustness = &dev->vk.robustness_state,
      .set_layout_count = layout ? 1 : 0,
      .set_layouts = layout ? layouts : NULL,
   };
   struct hk_api_shader *shader = NULL;
   VkResult res = hk_compile_shader(dev, &info, NULL, &dev->vk.enabled_features,
                                    NULL, &shader);
   CHECK(res == VK_SUCCESS && shader != NULL);
   return shader;
}

static struct hk_api_shader *
compile_one(struct hk_device *dev, nir_shader *nir,
            struct hk_descriptor_set_layout *layout)
{
   return compile_before(
      dev, nir, layout,
      nir->info.stage == MESA_SHADER_VERTEX ? VK_SHADER_STAGE_FRAGMENT_BIT : 0);
}

static void
serialize_shader(struct hk_device *dev, struct hk_api_shader *shader,
                 struct blob *blob)
{
   blob_init(blob);
   CHECK(shader->vk.ops->serialize(&dev->vk, &shader->vk, blob));
   CHECK(!blob->out_of_memory && blob->size > 0);
}

static VkResult
deserialize_shader(struct hk_device *dev, const struct blob *blob,
                   struct hk_api_shader **out)
{
   *out = NULL;
   struct blob_reader reader;
   blob_reader_init(&reader, blob->data, blob->size);
   struct vk_shader *vk_s = NULL;
   VkResult res = dev->vk.shader_ops->deserialize(
      &dev->vk, &reader, hk_shader_binary_version(dev->dev.chip), NULL, &vk_s);
   if (res == VK_SUCCESS) {
      CHECK(!reader.overrun && reader.current == reader.end && vk_s != NULL);
      *out = container_of(vk_s, struct hk_api_shader, vk);
   }
   return res;
}

static void
check_m5_sampler_and_image_buffers(void)
{
   struct hk_instance *instance = NULL;
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = NULL;
   init_fake_device(AGX_CHIP_G17S, false, &instance, &pdev, &dev);

   const VkDescriptorType tbuf_types[2] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
   };
   struct hk_descriptor_set_layout *tbuf_layout =
      create_layout(pdev, 2, tbuf_types, NULL, 0);

   const VkDescriptorType ibuf_types[1] = {
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
   };
   struct hk_descriptor_set_layout *ibuf_layout =
      create_layout(pdev, 1, ibuf_types, NULL, 0);

   /* 1. Integer usamplerBuffer: deferred when long_texel_buffer == 0,
    * strictly smaller than eager, and promotes identically. */
   p_atomic_set(&pdev->long_texel_buffer, 0);
   struct hk_api_shader *s_uint_lazy = compile_one(
      dev, build_sampler_buffer_cs(GLSL_TYPE_UINT, nir_type_uint32, "uint_tbuf"),
      tbuf_layout);
   CHECK(s_uint_lazy->long_texel_source != NULL &&
         !s_uint_lazy->long_texel_lowered);
   CHECK(!s_uint_lazy->late_desc_lazy_twin);

   p_atomic_set(&pdev->long_texel_buffer, 1);
   struct hk_api_shader *s_uint_eager = compile_one(
      dev, build_sampler_buffer_cs(GLSL_TYPE_UINT, nir_type_uint32, "uint_tbuf"),
      tbuf_layout);
   CHECK(s_uint_eager->long_texel_source == NULL &&
         s_uint_eager->long_texel_lowered);
   CHECK(instrs(s_uint_lazy) < instrs(s_uint_eager));
   CHECK(binary_bytes(s_uint_lazy) < binary_bytes(s_uint_eager));

   struct hk_api_shader *s_uint_twin = hk_long_texel_twin(dev, s_uint_lazy);
   CHECK(s_uint_twin != NULL && s_uint_twin != s_uint_lazy);
   CHECK(s_uint_twin->long_texel_lowered && s_uint_twin->long_texel_source == NULL);
   CHECK(instrs(s_uint_twin) == instrs(s_uint_eager));
   CHECK(binary_bytes(s_uint_twin) == binary_bytes(s_uint_eager));

   /* 2. 32-bit float samplerBuffer: the bound view can be R32_UINT, so it is
    * tracked and lowered like an integer one. */
   p_atomic_set(&pdev->long_texel_buffer, 0);
   struct hk_api_shader *s_flt = compile_one(
      dev, build_sampler_buffer_cs(GLSL_TYPE_FLOAT, nir_type_float32, "flt_tbuf"),
      tbuf_layout);
   CHECK(s_flt->long_texel_source != NULL && !s_flt->long_texel_lowered);

   p_atomic_set(&pdev->long_texel_buffer, HK_LONG_TEXEL_SAMPLED);
   struct hk_api_shader *s_flt_eager = compile_one(
      dev, build_sampler_buffer_cs(GLSL_TYPE_FLOAT, nir_type_float32, "flt_tbuf"),
      tbuf_layout);
   CHECK(s_flt_eager->long_texel_source == NULL &&
         s_flt_eager->long_texel_lowered);
   /* 32-bit float long views remap onto the fast raw path inside the uniform
    * preamble, adding zero instructions to the main shader. */
   CHECK(instrs(s_flt) == instrs(s_flt_eager));
   CHECK(total_all_instrs(s_flt) < total_all_instrs(s_flt_eager));
   CHECK(binary_bytes(s_flt) < binary_bytes(s_flt_eager));

   struct hk_api_shader *s_flt_twin = hk_long_texel_twin(dev, s_flt);
   CHECK(s_flt_twin != NULL && s_flt_twin->long_texel_lowered &&
         s_flt_twin->long_texel_source == NULL);
   CHECK(instrs(s_flt_twin) == instrs(s_flt_eager));
   CHECK(binary_bytes(s_flt_twin) == binary_bytes(s_flt_eager));

   /* 3. Formatless uint and float, and typed R32_UINT, storage texel buffers
    * (load + store). */
   const struct {
      enum pipe_format format;
      enum glsl_base_type base_type;
      nir_alu_type data_type;
   } images[] = {
      {PIPE_FORMAT_NONE, GLSL_TYPE_UINT, nir_type_uint32},
      {PIPE_FORMAT_R32_UINT, GLSL_TYPE_UINT, nir_type_uint32},
      {PIPE_FORMAT_NONE, GLSL_TYPE_FLOAT, nir_type_float32},
   };
   for (unsigned f = 0; f < ARRAY_SIZE(images); ++f) {
      p_atomic_set(&pdev->long_texel_buffer, 0);
      struct hk_api_shader *img_lazy = compile_one(
         dev, build_image_buffer_cs(images[f].format, images[f].base_type,
                                    images[f].data_type, "img"),
         ibuf_layout);
      CHECK(img_lazy->long_texel_source != NULL && !img_lazy->long_texel_lowered);

      p_atomic_set(&pdev->long_texel_buffer, HK_LONG_TEXEL_STORAGE);
      struct hk_api_shader *img_eager = compile_one(
         dev, build_image_buffer_cs(images[f].format, images[f].base_type,
                                    images[f].data_type, "img"),
         ibuf_layout);
      CHECK(img_eager->long_texel_source == NULL && img_eager->long_texel_lowered);
      if (images[f].format == PIPE_FORMAT_NONE &&
          images[f].data_type == nir_type_uint32) {
         CHECK(instrs(img_lazy) < instrs(img_eager));
      } else {
         CHECK(instrs(img_lazy) == instrs(img_eager));
         CHECK(total_all_instrs(img_lazy) < total_all_instrs(img_eager));
         CHECK(binary_bytes(img_lazy) < binary_bytes(img_eager));
      }

      struct hk_api_shader *img_twin = hk_long_texel_twin(dev, img_lazy);
      CHECK(img_twin != NULL && img_twin->long_texel_lowered &&
            img_twin->long_texel_source == NULL);
      CHECK(instrs(img_twin) == instrs(img_eager));

      hk_api_shader_destroy(&dev->vk, &img_lazy->vk, NULL);
      hk_api_shader_destroy(&dev->vk, &img_eager->vk, NULL);
   }

   /* 4. An imageBuffer that declares a float format cannot be bound to an
    * integer view: never deferred. */
   p_atomic_set(&pdev->long_texel_buffer, 0);
   struct hk_api_shader *fimg = compile_one(
      dev,
      build_image_buffer_cs(PIPE_FORMAT_R32_FLOAT, GLSL_TYPE_FLOAT,
                            nir_type_float32, "fimg"),
      ibuf_layout);
   CHECK(fimg->long_texel_source == NULL && !fimg->long_texel_lowered);

   /* 5. Serialize/deserialize round-trip, eager promotion, demotion refusal,
    *    and disable_lazy_long_texel escape hatch. */
   struct blob lazy_blob, eager_blob;
   serialize_shader(dev, s_uint_lazy, &lazy_blob);
   serialize_shader(dev, s_uint_eager, &eager_blob);

   p_atomic_set(&pdev->long_texel_buffer, 0);
   struct hk_api_shader *d_lazy_at_0 = NULL;
   CHECK(deserialize_shader(dev, &lazy_blob, &d_lazy_at_0) == VK_SUCCESS);
   CHECK(d_lazy_at_0->long_texel_source != NULL &&
         !d_lazy_at_0->long_texel_lowered);

   struct hk_api_shader *d_eager_at_0 = NULL;
   CHECK(deserialize_shader(dev, &eager_blob, &d_eager_at_0) ==
         VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   p_atomic_set(&pdev->long_texel_buffer, 1);
   struct hk_api_shader *d_lazy_at_1 = NULL;
   CHECK(deserialize_shader(dev, &lazy_blob, &d_lazy_at_1) == VK_SUCCESS);
   CHECK(d_lazy_at_1->long_texel_lowered &&
         d_lazy_at_1->long_texel_source == NULL);
   CHECK(instrs(d_lazy_at_1) == instrs(s_uint_eager));

   struct hk_api_shader *d_eager_at_1 = NULL;
   CHECK(deserialize_shader(dev, &eager_blob, &d_eager_at_1) == VK_SUCCESS);
   CHECK(d_eager_at_1->long_texel_lowered &&
         d_eager_at_1->long_texel_source == NULL);

   /* disable_lazy_long_texel accepts lowered binaries and promotes lazy ones. */
   p_atomic_set(&pdev->long_texel_buffer, 0);
   dev->disable_lazy_long_texel = true;
   struct hk_api_shader *d_disabled_eager = NULL;
   CHECK(deserialize_shader(dev, &eager_blob, &d_disabled_eager) == VK_SUCCESS);
   CHECK(d_disabled_eager->long_texel_lowered &&
         !d_disabled_eager->long_texel_source);
   struct hk_api_shader *d_disabled_promote = NULL;
   CHECK(deserialize_shader(dev, &lazy_blob, &d_disabled_promote) == VK_SUCCESS);
   CHECK(d_disabled_promote->long_texel_lowered &&
         !d_disabled_promote->long_texel_source);
   struct hk_api_shader *fresh_disabled = compile_one(
      dev, build_sampler_buffer_cs(GLSL_TYPE_UINT, nir_type_uint32, "uint_dis"),
      tbuf_layout);
   CHECK(!fresh_disabled->long_texel_source &&
         !fresh_disabled->long_texel_lowered);
   CHECK(instrs(fresh_disabled) == instrs(s_uint_eager));
   dev->disable_lazy_long_texel = false;

   blob_finish(&lazy_blob);
   blob_finish(&eager_blob);
   hk_api_shader_destroy(&dev->vk, &d_lazy_at_0->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &d_lazy_at_1->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &d_eager_at_1->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &d_disabled_eager->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &d_disabled_promote->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &fresh_disabled->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &fimg->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &s_flt->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &s_flt_eager->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &s_uint_lazy->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &s_uint_eager->vk, NULL);
   free(ibuf_layout);
   free(tbuf_layout);
   destroy_fake_device(instance, pdev, dev);
}

static void
check_late_descriptors(void)
{
   struct hk_instance *instance = NULL;
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = NULL;
   init_fake_device(AGX_CHIP_G17S, false, &instance, &pdev, &dev);

   const VkDescriptorType types[2] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
   };
   const VkDescriptorBindingFlags uab_flags[2] = {
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT, 0,
   };
   struct hk_descriptor_set_layout *uab_layout =
      create_layout(pdev, 2, types, uab_flags, 0);
   struct hk_descriptor_set_layout *db_layout = create_layout(
      pdev, 2, types, NULL,
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT);

   struct hk_descriptor_set_layout *layouts[2] = {uab_layout, db_layout};
   for (unsigned i = 0; i < 2; ++i) {
      p_atomic_set(&pdev->long_texel_buffer, 0);
      struct hk_api_shader *s = compile_one(
         dev, build_sampler_buffer_cs(GLSL_TYPE_UINT, nir_type_uint32, "late"),
         layouts[i]);
      CHECK(s->long_texel_source != NULL && !s->long_texel_lowered);
      CHECK(s->late_desc_lazy_twin && s->lazy_twin_ref != NULL);

      struct blob blob;
      serialize_shader(dev, s, &blob);
      struct hk_api_shader *d = NULL;
      CHECK(deserialize_shader(dev, &blob, &d) == VK_SUCCESS);
      CHECK(d->long_texel_source != NULL && d->late_desc_lazy_twin &&
            d->lazy_twin_ref != NULL);

      struct hk_api_shader *full = hk_resolve_emulation_twin(dev, d, true);
      CHECK(full != NULL && full->long_texel_lowered &&
            full->long_texel_source == NULL);

      /* Disabling late-desc lazy twins compiles eagerly and refuses the
       * late-desc binary. */
      dev->disable_late_desc_lazy_twins = true;
      struct hk_api_shader *refused = NULL;
      CHECK(deserialize_shader(dev, &blob, &refused) ==
            VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      struct hk_api_shader *eager = compile_one(
         dev, build_sampler_buffer_cs(GLSL_TYPE_UINT, nir_type_uint32, "late_e"),
         layouts[i]);
      CHECK(!eager->late_desc_lazy_twin && !eager->long_texel_source);
      dev->disable_late_desc_lazy_twins = false;

      blob_finish(&blob);
      hk_api_shader_destroy(&dev->vk, &eager->vk, NULL);
      hk_api_shader_destroy(&dev->vk, &d->vk, NULL);
      hk_api_shader_destroy(&dev->vk, &s->vk, NULL);
   }

   free(db_layout);
   free(uab_layout);
   destroy_fake_device(instance, pdev, dev);
}

static void
check_twin_composition(void)
{
   struct hk_instance *instance = NULL;
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = NULL;
   init_fake_device(AGX_CHIP_G17S, true, &instance, &pdev, &dev);

   const VkDescriptorType types[2] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(pdev, 2, types, NULL, 0);

   p_atomic_set(&pdev->long_texel_buffer, 0);
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->sparse_bda_residency, 0);

   struct hk_api_shader *s1 =
      compile_one(dev, build_combined_2d_and_tbuf_fs(), layout);
   struct hk_api_shader *s2 =
      compile_one(dev, build_combined_2d_and_tbuf_fs(), layout);
   struct hk_api_shader *s3 =
      compile_one(dev, build_combined_2d_and_tbuf_fs(), layout);
   struct hk_api_shader *s4 =
      compile_one(dev, build_combined_2d_and_tbuf_fs(), layout);
   struct hk_api_shader *s5 =
      compile_one(dev, build_combined_2d_and_tbuf_fs(), layout);
   struct hk_api_shader *s6 =
      compile_one(dev, build_combined_2d_and_tbuf_fs(), layout);
   CHECK(s1->long_texel_source && s1->min_lod_source && s1->border_source &&
         s1->sparse_bda_source);

   /* Path A: minLod -> long_texel */
   p_atomic_set(&pdev->min_lod_emulation_mask, s1->min_lod_candidate_mask);
   struct hk_api_shader *a1 = hk_min_lod_twin(dev, s1);
   CHECK(a1 && a1->min_lod_emulating && !a1->min_lod_source &&
         a1->long_texel_source != NULL && !a1->long_texel_lowered);
   p_atomic_set(&pdev->long_texel_buffer, 1);
   struct hk_api_shader *a2 = hk_long_texel_twin(dev, a1);
   CHECK(a2 && a2->min_lod_emulating && a2->long_texel_lowered &&
         !a2->long_texel_source);

   /* Path B: long_texel -> minLod */
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->long_texel_buffer, 1);
   struct hk_api_shader *b1 = hk_long_texel_twin(dev, s2);
   CHECK(b1 && b1->long_texel_lowered && !b1->long_texel_source &&
         b1->min_lod_source != NULL && !b1->min_lod_emulating);
   p_atomic_set(&pdev->min_lod_emulation_mask, b1->min_lod_candidate_mask);
   struct hk_api_shader *b2 = hk_min_lod_twin(dev, b1);
   CHECK(b2 && b2->min_lod_emulating && b2->long_texel_lowered &&
         !b2->long_texel_source);

   /* Path C: sparse_bda -> long_texel */
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->long_texel_buffer, 0);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *c1 = hk_sparse_bda_twin(dev, s3);
   CHECK(c1 && c1->sparse_bda_guarded && !c1->sparse_bda_source &&
         c1->long_texel_source != NULL && !c1->long_texel_lowered);
   p_atomic_set(&pdev->long_texel_buffer, 1);
   struct hk_api_shader *c2 = hk_long_texel_twin(dev, c1);
   CHECK(c2 && c2->sparse_bda_guarded && c2->long_texel_lowered &&
         !c2->long_texel_source);

   /* Path D: long_texel -> sparse_bda */
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   p_atomic_set(&pdev->long_texel_buffer, 1);
   struct hk_api_shader *d1 = hk_long_texel_twin(dev, s4);
   CHECK(d1 && d1->long_texel_lowered && !d1->long_texel_source &&
         d1->sparse_bda_source != NULL && d1->sparse_bda_deferred_long_texel);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *d2 = hk_sparse_bda_twin(dev, d1);
   CHECK(d2 && d2->sparse_bda_guarded && d2->long_texel_lowered &&
         !d2->long_texel_source && !d2->sparse_bda_source);

   /* Path E: border -> long_texel and long_texel -> border */
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->long_texel_buffer, 0);
   p_atomic_set(&pdev->border_emulation, 1);
   struct hk_api_shader *e1 = hk_border_twin(dev, s5);
   CHECK(e1 && e1->border_emulating && !e1->border_source &&
         e1->long_texel_source != NULL && !e1->long_texel_lowered);
   p_atomic_set(&pdev->long_texel_buffer, 1);
   struct hk_api_shader *e2 = hk_long_texel_twin(dev, e1);
   CHECK(e2 && e2->border_emulating && e2->long_texel_lowered &&
         !e2->border_source && !e2->long_texel_source);

   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->long_texel_buffer, 1);
   struct hk_api_shader *f1 = hk_long_texel_twin(dev, s6);
   CHECK(f1 && f1->long_texel_lowered && !f1->long_texel_source &&
         f1->border_source != NULL && !f1->border_emulating);
   p_atomic_set(&pdev->border_emulation, 1);
   struct hk_api_shader *f2 = hk_border_twin(dev, f1);
   CHECK(f2 && f2->border_emulating && f2->long_texel_lowered &&
         !f2->border_source && !f2->long_texel_source);

   /* Path F: deserialize multi-promote (minLod + long_texel keeps border lean
    * unless assume_border_emulation is enabled, which promotes all three). */
   struct blob blob;
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->long_texel_buffer, 0);
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   serialize_shader(dev, s1, &blob);
   p_atomic_set(&pdev->border_emulation, 1);
   p_atomic_set(&pdev->min_lod_emulation_mask, s1->min_lod_candidate_mask);
   p_atomic_set(&pdev->long_texel_buffer, 1);
   struct hk_api_shader *promoted_lean = NULL;
   CHECK(deserialize_shader(dev, &blob, &promoted_lean) == VK_SUCCESS);
   CHECK(!promoted_lean->border_emulating &&
         promoted_lean->border_source != NULL &&
         promoted_lean->min_lod_emulating &&
         promoted_lean->long_texel_lowered &&
         !promoted_lean->min_lod_source && !promoted_lean->long_texel_source);
   hk_api_shader_destroy(&dev->vk, &promoted_lean->vk, NULL);

   instance->drirc.performance.assume_border_emulation = true;
   struct hk_api_shader *promoted = NULL;
   CHECK(deserialize_shader(dev, &blob, &promoted) == VK_SUCCESS);
   instance->drirc.performance.assume_border_emulation = false;
   CHECK(promoted->border_emulating && promoted->min_lod_emulating &&
         promoted->long_texel_lowered && !promoted->border_source &&
         !promoted->min_lod_source && !promoted->long_texel_source);

   blob_finish(&blob);
   hk_api_shader_destroy(&dev->vk, &promoted->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &s1->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &s2->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &s3->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &s4->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &s5->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &s6->vk, NULL);
   free(layout);
   destroy_fake_device(instance, pdev, dev);

   /* Gen4 (G15G) commutativity: lod_bias <-> long_texel in both orders. */
   init_fake_device(AGX_CHIP_G15G, false, &instance, &pdev, &dev);
   layout = create_layout(pdev, 2, types, NULL, 0);
   p_atomic_set(&pdev->long_texel_buffer, 0);
   p_atomic_set(&pdev->lod_bias_emulation, 0);
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);

   struct hk_api_shader *g1 =
      compile_one(dev, build_combined_2d_and_tbuf_fs(), layout);
   struct hk_api_shader *g2 =
      compile_one(dev, build_combined_2d_and_tbuf_fs(), layout);
   CHECK(g1->lod_bias_source != NULL && g1->long_texel_source != NULL);

   /* lod_bias first -> long_texel second */
   p_atomic_set(&pdev->lod_bias_emulation, 1);
   struct hk_api_shader *gb1 = hk_lod_bias_twin(dev, g1);
   CHECK(gb1 && gb1->lod_bias_emulating && !gb1->lod_bias_source &&
         gb1->long_texel_source != NULL && !gb1->long_texel_lowered);
   p_atomic_set(&pdev->long_texel_buffer, 1);
   struct hk_api_shader *gb2 = hk_long_texel_twin(dev, gb1);
   CHECK(gb2 && gb2->lod_bias_emulating && gb2->long_texel_lowered &&
         !gb2->lod_bias_source && !gb2->long_texel_source);

   /* long_texel first -> lod_bias second */
   p_atomic_set(&pdev->lod_bias_emulation, 0);
   p_atomic_set(&pdev->long_texel_buffer, 1);
   struct hk_api_shader *gl1 = hk_long_texel_twin(dev, g2);
   CHECK(gl1 && gl1->long_texel_lowered && !gl1->long_texel_source &&
         gl1->lod_bias_source != NULL && !gl1->lod_bias_emulating);
   p_atomic_set(&pdev->lod_bias_emulation, 1);
   struct hk_api_shader *gl2 = hk_lod_bias_twin(dev, gl1);
   CHECK(gl2 && gl2->lod_bias_emulating && gl2->long_texel_lowered &&
         !gl2->lod_bias_source && !gl2->long_texel_source);

   hk_api_shader_destroy(&dev->vk, &g1->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &g2->vk, NULL);
   free(layout);
   destroy_fake_device(instance, pdev, dev);
}

static void
check_chip_matrix(void)
{
   const enum agx_chip agx3_chips[] = {
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(agx3_chips); ++i) {
      struct hk_instance *instance = NULL;
      struct hk_physical_device *pdev = NULL;
      struct hk_device *dev = NULL;
      init_fake_device(agx3_chips[i], false, &instance, &pdev, &dev);
      const VkDescriptorType types[2] = {
         VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      };
      struct hk_descriptor_set_layout *layout =
         create_layout(pdev, 2, types, NULL, 0);

      p_atomic_set(&pdev->long_texel_buffer, 0);
      struct hk_api_shader *lazy = compile_one(
         dev, build_sampler_buffer_cs(GLSL_TYPE_UINT, nir_type_uint32, "chip"),
         layout);
      CHECK(lazy->long_texel_source != NULL && !lazy->long_texel_lowered);

      p_atomic_set(&pdev->long_texel_buffer, 1);
      struct hk_api_shader *twin = hk_long_texel_twin(dev, lazy);
      CHECK(twin && twin->long_texel_lowered && !twin->long_texel_source);
      CHECK(instrs(lazy) < instrs(twin));

      hk_api_shader_destroy(&dev->vk, &lazy->vk, NULL);
      free(layout);
      destroy_fake_device(instance, pdev, dev);
   }

   /* Non-AGX3 (AGX2): never defers or marks long_texel_lowered. */
   struct hk_instance *instance = NULL;
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = NULL;
   init_fake_device(AGX_CHIP_G14X, false, &instance, &pdev, &dev);
   const VkDescriptorType types[2] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(pdev, 2, types, NULL, 0);
   p_atomic_set(&pdev->long_texel_buffer, 0);
   struct hk_api_shader *s = compile_one(
      dev, build_sampler_buffer_cs(GLSL_TYPE_UINT, nir_type_uint32, "g14x"),
      layout);
   CHECK(s->long_texel_source == NULL && !s->long_texel_lowered);
   hk_api_shader_destroy(&dev->vk, &s->vk, NULL);
   s = compile_one(
      dev, build_sampler_buffer_cs(GLSL_TYPE_FLOAT, nir_type_float32, "g14x_f"),
      layout);
   CHECK(s->long_texel_source == NULL && !s->long_texel_lowered);
   hk_api_shader_destroy(&dev->vk, &s->vk, NULL);
   free(layout);
   destroy_fake_device(instance, pdev, dev);
}

/* A shader that fetches from a uniform texel buffer (binding 0) and stores the
 * bits as integers through a storage one (binding 1). */
static nir_shader *
build_sampler_to_image_buffer_cs(enum glsl_base_type fetch_base_type,
                                 nir_alu_type fetch_type, const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *src = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_BUF, false, false, fetch_base_type),
      "src");
   src->data.descriptor_set = 0;
   src->data.binding = 0;
   nir_variable *dst = nir_variable_create(
      b.shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_UINT), "dst");
   dst->data.descriptor_set = 0;
   dst->data.binding = 1;

   nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_deref_instr *src_deref = nir_build_deref_var(&b, src);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   tex->op = nir_texop_txf;
   tex->coord_components = 1;
   tex->dest_type = fetch_type;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &src_deref->def);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, idx);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_deref_instr *dst_deref = nir_build_deref_var(&b, dst);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_image_deref_store(&b, &dst_deref->def, nir_vec4(&b, idx, zero, zero, zero),
                         zero, &tex->def, zero, .image_dim = GLSL_SAMPLER_DIM_BUF,
                         .format = PIPE_FORMAT_NONE, .src_type = nir_type_uint32);
   return b.shader;
}

/* A formatless store of 16-bit floats, which the lowering widens. */
static nir_shader *
build_half_store_cs(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *dst = nir_variable_create(
      b.shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_FLOAT), "dst");
   dst->data.descriptor_set = 0;
   dst->data.binding = 0;

   nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_deref_instr *deref = nir_build_deref_var(&b, dst);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_image_deref_store(&b, &deref->def, nir_vec4(&b, idx, zero, zero, zero),
                         zero, nir_replicate(&b, nir_u2f16(&b, idx), 4), zero,
                         .image_dim = GLSL_SAMPLER_DIM_BUF,
                         .format = PIPE_FORMAT_NONE, .src_type = nir_type_float16);
   return b.shader;
}

/* A long view of one descriptor type leaves shaders that only access the other
 * type alone, whether they are compiled, resolved or loaded after it. */
static void
check_sampled_and_storage_split(void)
{
   struct hk_instance *instance = NULL;
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = NULL;
   init_fake_device(AGX_CHIP_G17S, false, &instance, &pdev, &dev);

   const VkDescriptorType sampled_types[2] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
   };
   const VkDescriptorType storage_types[1] = {
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
   };
   const VkDescriptorType mixed_types[2] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
   };
   struct hk_descriptor_set_layout *sampled_layout =
      create_layout(pdev, 2, sampled_types, NULL, 0);
   struct hk_descriptor_set_layout *storage_layout =
      create_layout(pdev, 1, storage_types, NULL, 0);
   struct hk_descriptor_set_layout *mixed_layout =
      create_layout(pdev, 2, mixed_types, NULL, 0);

   const uint32_t bits[2] = {HK_LONG_TEXEL_SAMPLED, HK_LONG_TEXEL_STORAGE};
   for (unsigned is_float = 0; is_float < 2; ++is_float) {
      const enum glsl_base_type base = is_float ? GLSL_TYPE_FLOAT : GLSL_TYPE_UINT;
      const nir_alu_type type = is_float ? nir_type_float32 : nir_type_uint32;
      for (unsigned storage = 0; storage < 2; ++storage) {
         struct hk_descriptor_set_layout *layout =
            storage ? storage_layout : sampled_layout;
#define BUILD()                                                                \
   (storage ? build_image_buffer_cs(PIPE_FORMAT_NONE, base, type, "split_rw")  \
            : build_sampler_buffer_cs(base, type, "split_ro"))

         p_atomic_set(&pdev->long_texel_buffer, 0);
         struct hk_api_shader *lazy = compile_one(dev, BUILD(), layout);
         CHECK(lazy->long_texel_source && !lazy->long_texel_lowered);
         CHECK(hk_resolve_emulation_twin(dev, lazy, false) == lazy);
         struct blob lazy_blob;
         serialize_shader(dev, lazy, &lazy_blob);

         /* The other descriptor type: nothing to do. */
         p_atomic_set(&pdev->long_texel_buffer, bits[!storage]);
         CHECK(hk_resolve_emulation_twin(dev, lazy, false) == lazy);
         struct hk_api_shader *other = compile_one(dev, BUILD(), layout);
         CHECK(other->long_texel_source && !other->long_texel_lowered);
         struct hk_api_shader *loaded = NULL;
         CHECK(deserialize_shader(dev, &lazy_blob, &loaded) == VK_SUCCESS);
         CHECK(loaded->long_texel_source && !loaded->long_texel_lowered);
         CHECK(hk_resolve_emulation_twin(dev, loaded, false) == loaded);

         /* Its own type: promoted on every path. */
         p_atomic_set(&pdev->long_texel_buffer, bits[storage]);
         struct hk_api_shader *eager = compile_one(dev, BUILD(), layout);
         CHECK(!eager->long_texel_source && eager->long_texel_lowered);
         struct hk_api_shader *from_loaded =
            hk_resolve_emulation_twin(dev, loaded, false);
         CHECK(from_loaded && from_loaded->long_texel_lowered);
         struct hk_api_shader *twin = hk_resolve_emulation_twin(dev, lazy, false);
         CHECK(twin && twin->long_texel_lowered && !twin->long_texel_source);
         CHECK(instrs(twin) == instrs(eager));
         struct hk_api_shader *promoted = NULL;
         CHECK(deserialize_shader(dev, &lazy_blob, &promoted) == VK_SUCCESS);
         CHECK(promoted->long_texel_lowered && !promoted->long_texel_source);

         /* A lowered binary loads only where its own type is long. */
         struct blob eager_blob;
         serialize_shader(dev, eager, &eager_blob);
         struct hk_api_shader *reloaded = NULL;
         CHECK(deserialize_shader(dev, &eager_blob, &reloaded) == VK_SUCCESS);
         CHECK(reloaded->long_texel_lowered);
         struct hk_api_shader *refused = NULL;
         p_atomic_set(&pdev->long_texel_buffer, bits[!storage]);
         CHECK(deserialize_shader(dev, &eager_blob, &refused) ==
               VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
#undef BUILD

         blob_finish(&eager_blob);
         blob_finish(&lazy_blob);
         hk_api_shader_destroy(&dev->vk, &reloaded->vk, NULL);
         hk_api_shader_destroy(&dev->vk, &promoted->vk, NULL);
         hk_api_shader_destroy(&dev->vk, &eager->vk, NULL);
         hk_api_shader_destroy(&dev->vk, &loaded->vk, NULL);
         hk_api_shader_destroy(&dev->vk, &other->vk, NULL);
         hk_api_shader_destroy(&dev->vk, &lazy->vk, NULL);
      }
   }

   /* A shader that accesses both types switches for either. */
   for (unsigned i = 0; i < 2; ++i) {
      p_atomic_set(&pdev->long_texel_buffer, 0);
      struct hk_api_shader *mixed =
         compile_one(dev,
                     build_sampler_to_image_buffer_cs(
                        GLSL_TYPE_UINT, nir_type_uint32, "split_mixed"),
                     mixed_layout);
      CHECK(mixed->long_texel_source && !mixed->long_texel_lowered);
      p_atomic_set(&pdev->long_texel_buffer, bits[i]);
      struct hk_api_shader *twin = hk_resolve_emulation_twin(dev, mixed, false);
      CHECK(twin && twin != mixed && twin->long_texel_lowered);
      /* One twin covers both, so the second type changes nothing. */
      p_atomic_set(&pdev->long_texel_buffer, bits[0] | bits[1]);
      CHECK(hk_resolve_emulation_twin(dev, mixed, false) == twin);
      CHECK(hk_resolve_emulation_twin(dev, twin, false) == twin);
      hk_api_shader_destroy(&dev->vk, &mixed->vk, NULL);
   }

   /* The scan tracks the store as the lowering sees it. */
   p_atomic_set(&pdev->long_texel_buffer, 0);
   struct hk_api_shader *half =
      compile_one(dev, build_half_store_cs("split_half"), storage_layout);
   CHECK(half->long_texel_source && !half->long_texel_lowered);
   p_atomic_set(&pdev->long_texel_buffer, HK_LONG_TEXEL_STORAGE);
   struct hk_api_shader *half_twin = hk_resolve_emulation_twin(dev, half, false);
   CHECK(half_twin && half_twin->long_texel_lowered);
   CHECK(instrs(half) < instrs(half_twin));
   hk_api_shader_destroy(&dev->vk, &half->vk, NULL);

   free(mixed_layout);
   free(storage_layout);
   free(sampled_layout);
   destroy_fake_device(instance, pdev, dev);
}

/* The shaders of check_late_float_accesses(), each with one kind of access. */
enum late_shader {
   LATE_CS_FETCH,
   LATE_CS_IMAGE,
   LATE_VS_FETCH,
   LATE_SHADER_COUNT,
};

static nir_shader *
build_late_shader(enum late_shader kind, bool integer)
{
   const enum glsl_base_type base = integer ? GLSL_TYPE_UINT : GLSL_TYPE_FLOAT;
   const nir_alu_type type = integer ? nir_type_uint32 : nir_type_float32;
   switch (kind) {
   case LATE_CS_FETCH:
      return build_sampler_buffer_cs(base, type, "late_cs_fetch");
   case LATE_CS_IMAGE:
      return build_image_buffer_cs(PIPE_FORMAT_NONE, base, type,
                                   "late_cs_image");
   case LATE_VS_FETCH:
      return build_sampler_buffer_vs(base, type, false, "late_vs_fetch");
   default:
      CHECK(!"a late shader");
      return NULL;
   }
}

/* A shader that waits for a long view, and whether command buffers that use it
 * are patched. */
static void
check_late(const struct hk_api_shader *shader, bool late)
{
   CHECK(shader->long_texel_source && !shader->long_texel_lowered);
   CHECK(shader->late_desc_lazy_twin == late);
   CHECK((shader->lazy_twin_ref != NULL) == late);
}

/* Recorded command buffers are patched for the integer accesses of a shader
 * with late-bound texel buffers. If it only has float ones, it stays off
 * late_desc_lazy_twin, which would cost it the fast draw paths, and it never
 * gets the long-view fallback before there is a long view, not even in a stage
 * that cannot be patched. It still switches once there is one. */
static void
check_late_float_accesses(bool descriptor_buffer)
{
   struct hk_instance *instance = NULL;
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = NULL;
   init_fake_device(AGX_CHIP_G17S, false, &instance, &pdev, &dev);

   const VkDescriptorBindingFlags uab_flags[2] = {
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
   };
   const VkDescriptorBindingFlags *bflags =
      descriptor_buffer ? NULL : uab_flags;
   const VkDescriptorSetLayoutCreateFlags lflags =
      descriptor_buffer
         ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT
         : 0;

   for (unsigned kind = 0; kind < LATE_SHADER_COUNT; ++kind) {
      const uint32_t bit =
         kind == LATE_CS_IMAGE ? HK_LONG_TEXEL_STORAGE : HK_LONG_TEXEL_SAMPLED;
      const VkDescriptorType types[2] = {
         kind == LATE_CS_IMAGE ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER
                               : VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      };
      struct hk_descriptor_set_layout *layout =
         create_layout(pdev, 2, types, bflags, lflags);

      for (unsigned integer = 0; integer < 2; ++integer) {
         p_atomic_set(&pdev->long_texel_buffer, 0);
         struct hk_api_shader *lazy =
            compile_one(dev, build_late_shader(kind, integer), layout);
         check_late(lazy, integer);
         CHECK(hk_resolve_emulation_twin(dev, lazy, false) == lazy);

         struct blob blob;
         serialize_shader(dev, lazy, &blob);
         struct hk_api_shader *loaded = NULL;
         CHECK(deserialize_shader(dev, &blob, &loaded) == VK_SUCCESS);
         check_late(loaded, integer);

         /* Without patching, only an integer shader pays for the fallback. */
         dev->disable_late_desc_lazy_twins = true;
         struct hk_api_shader *unpatchable =
            compile_one(dev, build_late_shader(kind, integer), layout);
         struct hk_api_shader *reloaded = NULL;
         const VkResult reload = deserialize_shader(dev, &blob, &reloaded);
         dev->disable_late_desc_lazy_twins = false;
         if (integer) {
            CHECK(!unpatchable->long_texel_source &&
                  !unpatchable->late_desc_lazy_twin);
            CHECK(total_instrs(unpatchable) > total_instrs(lazy));
            CHECK(reload == VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
         } else {
            check_late(unpatchable, false);
            CHECK(total_instrs(unpatchable) == total_instrs(lazy));
            CHECK(reload == VK_SUCCESS);
            check_late(reloaded, false);
            hk_api_shader_destroy(&dev->vk, &reloaded->vk, NULL);
         }

         /* The first long view */
         p_atomic_set(&pdev->long_texel_buffer, bit);
         struct hk_api_shader *lowered =
            compile_one(dev, build_late_shader(kind, integer), layout);
         CHECK(lowered->long_texel_lowered && !lowered->long_texel_source &&
               !lowered->late_desc_lazy_twin);
         if (integer) {
            CHECK(total_instrs(lowered) > total_instrs(lazy));
         } else {
            CHECK(total_all_instrs(lowered) > total_all_instrs(lazy));
            CHECK(total_binary_bytes(lowered) > total_binary_bytes(lazy));
         }
         struct hk_api_shader *const bound[] = {lazy, loaded};
         for (unsigned i = 0; i < ARRAY_SIZE(bound); ++i) {
            struct hk_api_shader *twin =
               hk_resolve_emulation_twin(dev, bound[i], false);
            CHECK(twin && twin != bound[i] && twin->long_texel_lowered &&
                  !twin->long_texel_source && !twin->late_desc_lazy_twin);
            CHECK(total_instrs(twin) == total_instrs(lowered));
         }

         blob_finish(&blob);
         hk_api_shader_destroy(&dev->vk, &lowered->vk, NULL);
         hk_api_shader_destroy(&dev->vk, &unpatchable->vk, NULL);
         hk_api_shader_destroy(&dev->vk, &loaded->vk, NULL);
         hk_api_shader_destroy(&dev->vk, &lazy->vk, NULL);
      }

      /* Before these stages a vertex shader cannot be patched. */
      const VkShaderStageFlags next_stages[] = {
         VK_SHADER_STAGE_GEOMETRY_BIT,
         VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
      };
      for (unsigned n = 0; kind == LATE_VS_FETCH && n < ARRAY_SIZE(next_stages);
           ++n) {
         struct hk_api_shader *vs[2], *lowered[2];
         for (unsigned integer = 0; integer < 2; ++integer) {
            p_atomic_set(&pdev->long_texel_buffer, 0);
            vs[integer] = compile_before(dev, build_late_shader(kind, integer),
                                         layout, next_stages[n]);
            p_atomic_set(&pdev->long_texel_buffer, bit);
            lowered[integer] = compile_before(
               dev, build_late_shader(kind, integer), layout, next_stages[n]);
         }
         check_late(vs[0], false);
         CHECK(total_all_instrs(vs[0]) < total_all_instrs(lowered[0]));
         CHECK(total_binary_bytes(vs[0]) < total_binary_bytes(lowered[0]));
         CHECK(!vs[1]->long_texel_source && !vs[1]->late_desc_lazy_twin);
         CHECK(total_instrs(vs[1]) == total_instrs(lowered[1]));
         for (unsigned integer = 0; integer < 2; ++integer) {
            hk_api_shader_destroy(&dev->vk, &lowered[integer]->vk, NULL);
            hk_api_shader_destroy(&dev->vk, &vs[integer]->vk, NULL);
         }
      }
      free(layout);
   }

   /* One integer access is enough, whatever the others are. */
   const VkDescriptorType mixed_types[2] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
   };
   struct hk_descriptor_set_layout *mixed_layout =
      create_layout(pdev, 2, mixed_types, bflags, lflags);
   p_atomic_set(&pdev->long_texel_buffer, 0);
   struct hk_api_shader *mixed =
      compile_one(dev,
                  build_sampler_to_image_buffer_cs(
                     GLSL_TYPE_FLOAT, nir_type_float32, "late_mixed"),
                  mixed_layout);
   check_late(mixed, true);
   hk_api_shader_destroy(&dev->vk, &mixed->vk, NULL);
   free(mixed_layout);

   /* A shader that is late because of its sampler: its twins are too only while
    * they still wait for something that is patched. */
   const VkDescriptorType combined_types[2] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
   };
   struct hk_descriptor_set_layout *combined_layout =
      create_layout(pdev, 2, combined_types, bflags, lflags);
   for (unsigned integer = 0; integer < 2; ++integer) {
      p_atomic_set(&pdev->border_emulation, 0);
      p_atomic_set(&pdev->min_lod_emulation_mask, 0);
      p_atomic_set(&pdev->lod_bias_emulation, 0);
      p_atomic_set(&pdev->minmax_emulation, 0);
      struct hk_api_shader *fs =
         compile_one(dev,
                     build_combined_2d_and_typed_tbuf_fs(
                        integer ? GLSL_TYPE_UINT : GLSL_TYPE_FLOAT,
                        integer ? nir_type_uint32 : nir_type_float32),
                     combined_layout);
      check_late(fs, true);
      CHECK(fs->border_source && fs->min_lod_source);

      p_atomic_set(&pdev->border_emulation, 1);
      struct hk_api_shader *twin = hk_resolve_emulation_twin(dev, fs, false);
      CHECK(twin && twin != fs && !twin->border_source && twin->min_lod_source);
      check_late(twin, true);

      p_atomic_set(&pdev->min_lod_emulation_mask, fs->min_lod_candidate_mask);
      p_atomic_set(&pdev->lod_bias_emulation,
                   HK_LOD_BIAS_EMU_ALL | HK_LOD_BIAS_EMU_NONZERO_ONLY);
      p_atomic_set(&pdev->minmax_emulation, 1);
      twin = hk_resolve_emulation_twin(dev, fs, false);
      CHECK(twin && !twin->border_source && !twin->min_lod_source &&
            !twin->lod_bias_source && !twin->minmax_source);
      check_late(twin, integer);
      hk_api_shader_destroy(&dev->vk, &fs->vk, NULL);
   }
   free(combined_layout);
   destroy_fake_device(instance, pdev, dev);
}

/* A long-texel twin in a stage that cannot be patched, against the shader that
 * is compiled once there is a long view. */
static void
check_unpatchable_twin(struct hk_api_shader *twin, struct hk_api_shader *fresh)
{
   CHECK(twin && twin->long_texel_lowered && !twin->long_texel_source);
   CHECK(!twin->border_source && !twin->minmax_source);
   CHECK(!twin->min_lod_source && !twin->lod_bias_source);
   CHECK(!twin->late_desc_lazy_twin && !twin->lazy_twin_ref);
   CHECK(twin->border_emulating == fresh->border_emulating);
   CHECK(twin->minmax_emulating == fresh->minmax_emulating);
   CHECK(total_instrs(twin) == total_instrs(fresh));
}

#ifdef ENABLE_SHADER_CACHE
static unsigned disk_cache_puts;

__typeof__(disk_cache_put) __real_disk_cache_put, __wrap_disk_cache_put;

void
__wrap_disk_cache_put(struct disk_cache *cache, const cache_key key,
                      const void *data, size_t size,
                      struct cache_item_metadata *metadata)
{
   p_atomic_inc(&disk_cache_puts);
   __real_disk_cache_put(cache, key, data, size, metadata);
}

static int
remove_entry(const char *path, const struct stat *st, int type, struct FTW *ftw)
{
   return remove(path);
}
#endif

/* Before geometry and tessellation, a vertex shader cannot be patched, so it
 * emulates borders and min/max for every sampler that is bound late. If it only
 * fetches floats, it still waits for a long view. The twin that it then switches
 * to must have those emulations too, although no sampler asked for them yet:
 * one that does can be bound after the draw is recorded. */
static void
check_unpatchable_sampler_twins(enum agx_chip chip, bool descriptor_buffer)
{
   struct hk_instance *instance = NULL;
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = NULL;
   init_fake_device(chip, false, &instance, &pdev, &dev);

   const VkDescriptorType types[2] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
   };
   const VkDescriptorBindingFlags uab_flags[2] = {
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
   };
   struct hk_descriptor_set_layout *layout = create_layout(
      pdev, 2, types, descriptor_buffer ? NULL : uab_flags,
      descriptor_buffer
         ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT : 0);
#define BUILD()                                                                \
   build_sampler_buffer_vs(GLSL_TYPE_FLOAT, nir_type_float32, true,            \
                           "unpatchable_sampler_vs")

   /* Where it can be patched, the same shader waits for either emulation. */
   struct hk_api_shader *patchable = compile_one(dev, BUILD(), layout);
   check_late(patchable, true);
   CHECK(patchable->border_source);
   CHECK((patchable->minmax_source != NULL) ==
         !hk_chip_has_native_sampler_minmax(chip));
   hk_api_shader_destroy(&dev->vk, &patchable->vk, NULL);

#ifdef ENABLE_SHADER_CACHE
   char dir[] = "/tmp/hk-long-texel-XXXXXX";
   CHECK(mkdtemp(dir));
   setenv("MESA_SHADER_CACHE_DIR", dir, 1);
   setenv("MESA_SHADER_CACHE_DISABLE", "false", 1);
   struct disk_cache *cache = disk_cache_create("hk-long-texel", "twins", 0);
   CHECK(cache);
#endif

   const VkShaderStageFlags next_stages[] = {
      VK_SHADER_STAGE_GEOMETRY_BIT,
      VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
   };
   for (unsigned n = 0; n < ARRAY_SIZE(next_stages); ++n) {
      p_atomic_set(&pdev->long_texel_buffer, 0);
      struct hk_api_shader *lazy =
         compile_before(dev, BUILD(), layout, next_stages[n]);
      check_late(lazy, false);
      CHECK(!lazy->border_source && !lazy->minmax_source);
      struct blob blob;
      serialize_shader(dev, lazy, &blob);
      struct hk_api_shader *loaded = NULL;
      CHECK(deserialize_shader(dev, &blob, &loaded) == VK_SUCCESS);
      check_late(loaded, false);

      p_atomic_set(&pdev->long_texel_buffer, HK_LONG_TEXEL_SAMPLED);
      struct hk_api_shader *fresh =
         compile_before(dev, BUILD(), layout, next_stages[n]);
      CHECK(total_all_instrs(fresh) > total_all_instrs(lazy));
      CHECK(total_binary_bytes(fresh) > total_binary_bytes(lazy));
      check_unpatchable_twin(fresh, fresh);

      /* At the next bind, and when a pipeline cache is loaded */
      check_unpatchable_twin(hk_resolve_emulation_twin(dev, lazy, false), fresh);
      struct hk_api_shader *promoted = NULL;
      CHECK(deserialize_shader(dev, &blob, &promoted) == VK_SUCCESS);
      check_unpatchable_twin(promoted, fresh);

      /* A binary of the twin loads without a sampler that needs either. */
      struct blob twin_blob;
      serialize_shader(dev, promoted, &twin_blob);
      struct hk_api_shader *reloaded = NULL;
      CHECK(deserialize_shader(dev, &twin_blob, &reloaded) == VK_SUCCESS);
      check_unpatchable_twin(reloaded, fresh);

#ifdef ENABLE_SHADER_CACHE
      /* The disk cache holds the same twin, and the next one comes from it. */
      pdev->vk.disk_cache = cache;
      const unsigned puts = p_atomic_read(&disk_cache_puts);
      struct hk_api_shader *stored = NULL, *cached = NULL;
      CHECK(deserialize_shader(dev, &blob, &stored) == VK_SUCCESS);
      CHECK(p_atomic_read(&disk_cache_puts) == puts + 1);
      disk_cache_wait_for_idle(cache);
      check_unpatchable_twin(hk_resolve_emulation_twin(dev, loaded, false),
                             fresh);
      CHECK(deserialize_shader(dev, &blob, &cached) == VK_SUCCESS);
      check_unpatchable_twin(cached, fresh);
      CHECK(p_atomic_read(&disk_cache_puts) == puts + 1);
      pdev->vk.disk_cache = NULL;
      hk_api_shader_destroy(&dev->vk, &cached->vk, NULL);
      hk_api_shader_destroy(&dev->vk, &stored->vk, NULL);
#endif

      blob_finish(&twin_blob);
      blob_finish(&blob);
      hk_api_shader_destroy(&dev->vk, &reloaded->vk, NULL);
      hk_api_shader_destroy(&dev->vk, &promoted->vk, NULL);
      hk_api_shader_destroy(&dev->vk, &fresh->vk, NULL);
      hk_api_shader_destroy(&dev->vk, &loaded->vk, NULL);
      hk_api_shader_destroy(&dev->vk, &lazy->vk, NULL);
   }
#undef BUILD

#ifdef ENABLE_SHADER_CACHE
   disk_cache_destroy(cache);
   nftw(dir, remove_entry, 8, FTW_DEPTH | FTW_PHYS);
#endif
   free(layout);
   destroy_fake_device(instance, pdev, dev);
}

static nir_shader *
build_fullscreen_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "fs2cs_vs");
   b.shader->info.internal = false;
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *u = nir_u2f32(&b, nir_ishl_imm(&b, nir_iand_imm(&b, vid, 1), 1));
   nir_def *v = nir_u2f32(&b, nir_iand_imm(&b, vid, 2));
   nir_def *pos = nir_vec4(&b, nir_fadd_imm(&b, nir_fmul_imm(&b, u, 2.0f), -1.0f),
                           nir_fadd_imm(&b, nir_fmul_imm(&b, v, 2.0f), -1.0f),
                           nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f));
   nir_io_semantics out_sem = {
      .location = VARYING_SLOT_POS,
      .num_slots = 1,
   };
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .io_semantics = out_sem,
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static nir_shader *
build_uint_tbuf_fs(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.internal = false;

   const struct glsl_type *buf_type =
      glsl_sampler_type(GLSL_SAMPLER_DIM_BUF, false, false, GLSL_TYPE_UINT);
   nir_variable *tbuf_var =
      nir_variable_create(b.shader, nir_var_uniform, buf_type, "tbuf");
   tbuf_var->data.descriptor_set = 0;
   tbuf_var->data.binding = 0;

   nir_def *fc = nir_load_frag_coord(&b);
   nir_deref_instr *deref = nir_build_deref_var(&b, tbuf_var);
   nir_tex_instr *txf = nir_tex_instr_create(b.shader, 2);
   txf->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   txf->op = nir_texop_txf;
   txf->coord_components = 1;
   txf->dest_type = nir_type_uint32;
   txf->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   txf->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_f2u32(&b, nir_channel(&b, fc, 0)));
   nir_def_init(&txf->instr, &txf->def, 4, 32);
   nir_builder_instr_insert(&b, &txf->instr);

   nir_io_semantics out_sem = {
      .location = FRAG_RESULT_DATA0,
      .num_slots = 1,
   };
   nir_store_output(&b, nir_u2f32(&b, &txf->def), nir_imm_int(&b, 0),
                    .io_semantics = out_sem, .write_mask = 0xf,
                    .src_type = nir_type_float32);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static void
check_fs2cs_and_graphics_rebind(void)
{
   struct hk_instance *instance = NULL;
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = NULL;
   init_fake_device(AGX_CHIP_G17S, false, &instance, &pdev, &dev);

   const VkDescriptorType types[1] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
   };
   const VkDescriptorBindingFlags uab_flags[1] = {
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
   };
   struct hk_descriptor_set_layout *static_layout =
      create_layout(pdev, 1, types, NULL, 0);
   struct hk_descriptor_set_layout *uab_layout =
      create_layout(pdev, 1, types, uab_flags, 0);

   p_atomic_set(&pdev->long_texel_buffer, 0);
   struct hk_api_shader *vs =
      compile_one(dev, build_fullscreen_vs(), static_layout);
   struct hk_api_shader *fs_static =
      compile_one(dev, build_uint_tbuf_fs("fs2cs_static"), static_layout);
   struct hk_api_shader *fs_uab =
      compile_one(dev, build_uint_tbuf_fs("fs2cs_uab"), uab_layout);
   CHECK(fs_static->long_texel_source != NULL && !fs_static->late_desc_lazy_twin);
   CHECK(fs_uab->long_texel_source != NULL && fs_uab->late_desc_lazy_twin);
   CHECK(vs->variants[HK_VS_VARIANT_HW].fs2cs_nir != NULL);
   CHECK(fs_static->variants[0].fs2cs_nir != NULL);
   CHECK(fs_uab->variants[0].fs2cs_nir != NULL);

   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   CHECK(cmd);
   cmd->vk.base.device = &dev->vk;
   struct hk_shader *out_vs = NULL, *out_fs = NULL;

   /* Static layout at long_texel_buffer == 0: admitted into FS2CS. */
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_VERTEX, vs);
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, fs_static);
   CHECK(cmd->state.gfx.long_texel_free_stages ==
         BITFIELD_BIT(MESA_SHADER_FRAGMENT));
   CHECK(hk_fs2cs_get_bound_shaders(cmd, &out_vs, &out_fs));

   /* Late-descriptor lazy-twin FS at long_texel_buffer == 0: admitted into
    * FS2CS because FS2CS records an HK_LAZY_TWIN_SITE_FS2CS for submit-time
    * patching if long_texel_buffer activates after vkEndCommandBuffer(). */
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, fs_uab);
   CHECK(hk_fs2cs_get_bound_shaders(cmd, &out_vs, &out_fs));
   CHECK(out_vs == &vs->variants[HK_VS_VARIANT_HW] &&
         out_fs == &fs_uab->variants[0]);

   /* No-op stage unbinds (inactive stages) and identical shader rebinds must
    * not flush a deferred FS2CS draw. */
   cmd->state.fs2cs.pending = true;
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_GEOMETRY, NULL);
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_TESS_CTRL, NULL);
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, fs_uab);
   CHECK(cmd->state.fs2cs.pending);
   cmd->state.fs2cs.pending = false;

   /* A long storage view does not concern a shader that only fetches. */
   p_atomic_set(&pdev->long_texel_buffer, HK_LONG_TEXEL_STORAGE);
   CHECK(hk_fs2cs_get_bound_shaders(cmd, &out_vs, &out_fs));
   CHECK(out_fs == &fs_uab->variants[0]);
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, fs_static);
   CHECK(cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] == fs_static);
   CHECK(cmd->state.gfx.long_texel_free_stages ==
         BITFIELD_BIT(MESA_SHADER_FRAGMENT));
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, fs_uab);

   /* Once long_texel_buffer flips to 1 WITHOUT rebinding, FS2CS promotes the
    * bound shader directly via hk_resolve_emulation_twin() instead of refusing. */
   p_atomic_set(&pdev->long_texel_buffer, 1);
   CHECK(hk_fs2cs_get_bound_shaders(cmd, &out_vs, &out_fs));
   CHECK(cmd->state.gfx.long_texel_free_stages == 0);
   CHECK(cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT]->long_texel_lowered);
   CHECK(out_fs == &cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT]->variants[0]);

   /* Rebinding fs_static at long_texel_buffer == 1 also promotes cleanly. */
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, fs_static);
   CHECK(cmd->state.gfx.long_texel_free_stages == 0);
   CHECK(cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT]->long_texel_lowered);
   CHECK(hk_fs2cs_get_bound_shaders(cmd, &out_vs, &out_fs));

   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, fs_uab);
   CHECK(cmd->state.gfx.long_texel_free_stages == 0);
   CHECK(cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT]->long_texel_lowered);
   CHECK(cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT]->long_texel_source == NULL);
   CHECK(hk_fs2cs_get_bound_shaders(cmd, &out_vs, &out_fs));

   free(cmd);
   hk_api_shader_destroy(&dev->vk, &fs_uab->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &fs_static->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &vs->vk, NULL);
   free(uab_layout);
   free(static_layout);
   destroy_fake_device(instance, pdev, dev);
}

/* Describe a texel buffer view of `elements` R32_UINT texels, through a
 * descriptor set or a descriptor buffer. */
static void
describe_view(struct hk_device *dev, bool descriptor_buffer, bool storage,
              uint64_t elements)
{
   struct hk_buffer buffer = {
      .vk = {
         .base = {
            .type = VK_OBJECT_TYPE_BUFFER,
            .device = &dev->vk,
            .client_visible = true,
         },
         .device_address = dev->dev.main_heap_base + 0x1000,
         .size = elements * 4,
      },
   };

   if (descriptor_buffer) {
      const VkDescriptorAddressInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
         .address = buffer.vk.device_address,
         .range = buffer.vk.size,
         .format = VK_FORMAT_R32_UINT,
      };
      uint8_t packed[AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE] = {0};
      hk_texel_buffer_descriptor(dev, &info, storage, packed);
      struct hk_g17p_buffer_texture_metadata meta;
      memcpy(&meta, packed + AGX_G17P_BUFFER_TEXTURE_METADATA_OFFSET,
             sizeof(meta));
      CHECK(meta.elements == elements);
      return;
   }

   const VkBufferViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
      .buffer = hk_buffer_to_handle(&buffer),
      .format = VK_FORMAT_R32_UINT,
      .range = VK_WHOLE_SIZE,
   };
   VkBufferView view = VK_NULL_HANDLE;
   CHECK(hk_CreateBufferView(hk_device_to_handle(dev), &view_info, NULL,
                             &view) == VK_SUCCESS);

   const VkDescriptorType type = storage
                                    ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER
                                    : VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
   struct hk_descriptor_set_layout *layout = create_layout(
      hk_device_physical(dev), 1, &type, NULL, 0);
   uint8_t mapped[256] = {0};
   CHECK(layout->binding[0].stride <= sizeof(mapped));
   struct hk_descriptor_set set = {
      .base = {
         .type = VK_OBJECT_TYPE_DESCRIPTOR_SET,
         .device = &dev->vk,
         .client_visible = true,
      },
      .layout = layout,
      .mapped_ptr = mapped,
      .size = sizeof(mapped),
   };
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&set),
      .descriptorCount = 1,
      .descriptorType = type,
      .pTexelBufferView = &view,
   };
   hk_UpdateDescriptorSets(hk_device_to_handle(dev), 1, &write, 0, NULL);

   free(layout);
   hk_DestroyBufferView(hk_device_to_handle(dev), view, NULL);
}

/* What hk_CreateBufferView() and hk_texel_buffer_descriptor() need. */
static void
init_texel_heap(struct hk_device *dev)
{
   const uint32_t heap_entries = 1024;
   struct hk_native_texture_descriptor *heap =
      calloc(heap_entries, sizeof(*heap));
   dev->sampled_images.available.word_count = DIV_ROUND_UP(heap_entries, 64u);
   dev->sampled_images.available.words =
      calloc(dev->sampled_images.available.word_count,
             sizeof(*dev->sampled_images.available.words));
   CHECK(heap && dev->sampled_images.available.words);
   simple_mtx_init(&dev->sampled_images.mutex, mtx_plain);
   dev->sampled_images.desc_size = sizeof(*heap);
   dev->sampled_images.alloc = heap_entries;
   dev->sampled_images.max_alloc = heap_entries;
   dev->sampled_images.next_desc = 1;
   dev->sampled_images.map = heap;
   u_rwlock_init(&dev->sparse_buffers.lock);
   rb_tree_init(&dev->sparse_buffers.with_map);
   rb_tree_init(&dev->sparse_buffers.without_map);
   dev->dev.main_heap_base = UINT64_C(0x10000000);
   dev->dev.main_heap_size = UINT64_C(0x10000000);
   CHECK(hk_texel_windows_init(dev) == VK_SUCCESS);
}

static void
finish_texel_heap(struct hk_device *dev)
{
   hk_texel_windows_finish(dev);
   u_rwlock_destroy(&dev->sparse_buffers.lock);
   simple_mtx_destroy(&dev->sampled_images.mutex);
   free(dev->sampled_images.available.words);
   free(dev->sampled_images.replay.words);
   free(dev->sampled_images.map);
}

#define SHORT_ELEMENTS 4096
#define LONG_ELEMENTS  ((UINT64_C(1) << 28) + 64)

/* The descriptors an application writes decide which shaders switch. */
static void
check_described_views(bool descriptor_buffer, bool storage_first)
{
   struct hk_instance *instance = NULL;
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = NULL;
   init_fake_device(AGX_CHIP_G17S, false, &instance, &pdev, &dev);
   init_texel_heap(dev);

   const VkDescriptorType sampled_types[2] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
   };
   const VkDescriptorType storage_types[1] = {
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
   };
   struct hk_descriptor_set_layout *sampled_layout =
      create_layout(pdev, 2, sampled_types, NULL, 0);
   struct hk_descriptor_set_layout *storage_layout =
      create_layout(pdev, 1, storage_types, NULL, 0);

   struct hk_api_shader *shaders[2] = {
      compile_one(dev, build_sampler_buffer_cs(GLSL_TYPE_UINT, nir_type_uint32,
                                               "described_ro"),
                  sampled_layout),
      compile_one(dev, build_image_buffer_cs(PIPE_FORMAT_NONE, GLSL_TYPE_UINT,
                                             nir_type_uint32, "described_rw"),
                  storage_layout),
   };
   CHECK(shaders[0]->long_texel_source && shaders[1]->long_texel_source);

   /* Views the hardware can address need no fallback. */
   for (unsigned storage = 0; storage < 2; ++storage)
      describe_view(dev, descriptor_buffer, storage, SHORT_ELEMENTS);
   for (unsigned i = 0; i < 2; ++i)
      CHECK(hk_resolve_emulation_twin(dev, shaders[i], false) == shaders[i]);

   describe_view(dev, descriptor_buffer, storage_first, LONG_ELEMENTS);
   struct hk_api_shader *hit =
      hk_resolve_emulation_twin(dev, shaders[storage_first], false);
   CHECK(hit && hit->long_texel_lowered && !hit->long_texel_source);
   CHECK(hk_resolve_emulation_twin(dev, shaders[!storage_first], false) ==
         shaders[!storage_first]);

   describe_view(dev, descriptor_buffer, !storage_first, LONG_ELEMENTS);
   for (unsigned i = 0; i < 2; ++i) {
      hit = hk_resolve_emulation_twin(dev, shaders[i], false);
      CHECK(hit && hit->long_texel_lowered && !hit->long_texel_source);
   }

   for (unsigned i = 0; i < 2; ++i)
      hk_api_shader_destroy(&dev->vk, &shaders[i]->vk, NULL);
   free(storage_layout);
   free(sampled_layout);
   finish_texel_heap(dev);
   destroy_fake_device(instance, pdev, dev);
}

#ifdef ENABLE_SHADER_CACHE
/* The next run of a program starts with the types that this one described, in
 * whichever order, so that it takes the lowered binaries this one stored. */
static void
check_next_run(const bool *types, unsigned count)
{
   char dir[] = "/tmp/hk-long-texel-XXXXXX";
   CHECK(mkdtemp(dir));
   setenv("MESA_SHADER_CACHE_DIR", dir, 1);
   setenv("MESA_SHADER_CACHE_DISABLE", "false", 1);

   struct blob binaries[2];
   uint32_t described = 0;
   for (unsigned run = 0; run < 2; ++run) {
      struct hk_instance *instance = NULL;
      struct hk_physical_device *pdev = NULL;
      struct hk_device *dev = NULL;
      init_fake_device(AGX_CHIP_G17S, false, &instance, &pdev, &dev);
      init_texel_heap(dev);
      pdev->vk.disk_cache = disk_cache_create("hk-long-texel", "test", 0);
      pdev->hints_disk_cache = disk_cache_create("hk-long-texel", "hints", 0);
      CHECK(pdev->vk.disk_cache && pdev->hints_disk_cache);
      hk_long_texel_buffer_recall(pdev);
      CHECK(p_atomic_read(&pdev->long_texel_buffer) == described);

      for (unsigned i = 0; i < count; ++i) {
         struct hk_api_shader *shader = NULL;
         if (run == 0) {
            const VkDescriptorType layout_types[2] = {
               types[i] ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER
                        : VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
               VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            };
            struct hk_descriptor_set_layout *layout =
               create_layout(pdev, 2, layout_types, NULL, 0);
            describe_view(dev, false, types[i], LONG_ELEMENTS);
            described |= types[i] ? HK_LONG_TEXEL_STORAGE : HK_LONG_TEXEL_SAMPLED;
            shader = compile_one(
               dev,
               types[i] ? build_image_buffer_cs(PIPE_FORMAT_NONE, GLSL_TYPE_UINT,
                                                nir_type_uint32, "next_rw")
                        : build_sampler_buffer_cs(GLSL_TYPE_UINT, nir_type_uint32,
                                                  "next_ro"),
               layout);
            serialize_shader(dev, shader, &binaries[i]);
            free(layout);
         } else {
            /* Before this run describes any view */
            CHECK(deserialize_shader(dev, &binaries[i], &shader) == VK_SUCCESS);
            blob_finish(&binaries[i]);
         }
         CHECK(shader->long_texel_lowered);
         hk_api_shader_destroy(&dev->vk, &shader->vk, NULL);
      }

      disk_cache_wait_for_idle(pdev->vk.disk_cache);
      disk_cache_destroy(pdev->vk.disk_cache);
      pdev->vk.disk_cache = NULL;
      disk_cache_wait_for_idle(pdev->hints_disk_cache);
      disk_cache_destroy(pdev->hints_disk_cache);
      pdev->hints_disk_cache = NULL;
      finish_texel_heap(dev);
      destroy_fake_device(instance, pdev, dev);
   }
   nftw(dir, remove_entry, 8, FTW_DEPTH | FTW_PHYS);
}
#endif

int
main(int argc, char **argv)
{
   if (argc > 1 && !strcmp(argv[1], "descriptors")) {
      for (unsigned i = 0; i < 4; ++i)
         check_described_views(i & 1, !(i & 2));
#ifdef ENABLE_SHADER_CACHE
      check_next_run((const bool[]){false}, 1);
      check_next_run((const bool[]){true}, 1);
      check_next_run((const bool[]){true, false}, 2);
      check_next_run((const bool[]){false, true}, 2);
#endif
      printf("PASS hk_long_texel_descriptors\n");
      return 0;
   }

   check_m5_sampler_and_image_buffers();
   check_late_descriptors();
   check_twin_composition();
   check_chip_matrix();
   check_sampled_and_storage_split();
   check_late_float_accesses(false);
   check_late_float_accesses(true);
   /* Only the last one has native min/max samplers. */
   const enum agx_chip chips[] = {AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17S};
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      check_unpatchable_sampler_twins(chips[c], false);
      check_unpatchable_sampler_twins(chips[c], true);
   }
   check_fs2cs_and_graphics_rebind();
   printf("PASS hk_lazy_long_texel_test\n");
   return 0;
}
