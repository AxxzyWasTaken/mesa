/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify all three pillars of scoped custom-border emulation and native
 * border-color folding:
 *
 *  1. Pillar 1 (hk_sampler.[ch]):
 *     - hk_fold_custom_border_color() folds bit-exact native float/int
 *       transparent black, opaque black, and opaque white, while failing
 *       closed on -0.0f, NaN, subnormals, non-native colors, missing
 *       custom-border info, incompatible explicit formats, scaled_sampling
 *       opaque black/white, and border-color component mapping on chips
 *       without borderColorSwizzleFromImage (G15P).
 *     - hk_CreateSampler() skips border emulation on folded transparent black
 *       and non-RGBA4 explicit formats, preserves deferred_rgba4_border even
 *       after an unrelated custom-border sampler sets pdev->border_emulation,
 *       and switches to immediate emulation once pdev->has_rgba4_image == 1.
 *  2. Pillar 2 (descriptor-scoped custom-border emulation on G13G, G17P, G17S):
 *     - Fresh compiles and binary serialize/deserialize stay border-lean while
 *       border_emulation == 1 && !assume_border_emulation, recording exact
 *       border_set_mask; assume_border_emulation == true promotes eagerly;
 *       deserialization rejects border_set_mask == 0 and contradictory
 *       has_border_source && border_emulating headers.
 *     - Non-border twin builders (hk_minmax_twin, hk_min_lod_twin) do not
 *       poison the twin with border emulation when border_emulation == 1.
 *     - Descriptor propagation tracks HK_BORDER_SAMPLER_CUSTOM and
 *       HK_BORDER_SAMPLER_DEFERRED_RGBA4 across writes, copies, update
 *       templates, immutable layouts (including blake3 hashing), push
 *       descriptors + hk_meta_begin/end, embedded immutable samplers, and
 *       non-embedded descriptor buffers (hk_GetDescriptorEXT).
 *     - Compute dispatch, graphics bind, and FS2CS promote to hk_border_twin()
 *       only when a bound descriptor set intersects border_set_mask.
 *     - UPDATE_AFTER_BIND submit-time patching on G17P patches only the UAB
 *       site whose set receives a custom border (or deferred RGBA4 once
 *       has_rgba4_image flips 0->1), skips O(1) via border_desc_update_gen /
 *       lazy_twin_border_checked_gen, and leaves ordinary non-UAB sites alone.
 *  3. Pillar 3 (Gen9/Gen10 deferred-RGBA4 alt-clamp1 elision on G17P, G17S):
 *     - COMBINED_IMAGE_SAMPLER and separate SAMPLED_IMAGE + immutable
 *       custom-border SAMPLER elide the Gen9 alt-clamp1 re-sample and Gen10
 *       alt-sampler selection (and shrink compiled instruction counts), while
 *       separate + dynamic SAMPLER and separate + immutable deferred-RGBA4
 *       SAMPLER retain them (with distinct layout blake3 hashes).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_device.h"
#include "aurora/vulkan/hk_agx3_vdm_decode.h"
#include "aurora/vulkan/hk_cmd_buffer.h"
#include "aurora/vulkan/hk_cmd_pool.h"
#include "aurora/vulkan/hk_descriptor_set.h"
#include "aurora/vulkan/hk_descriptor_set_layout.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_entrypoints.h"
#include "aurora/vulkan/hk_fs2cs.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_nir_lower_image_view_min_lod.h"
#include "aurora/vulkan/hk_nir_lower_sampler_minmax.h"
#include "aurora/vulkan/hk_nir_sampler_bias.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_queue.h"
#include "aurora/vulkan/hk_sampler.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/blob.h"
#include "util/half_float.h"
#include "vk_common_entrypoints.h"
#include "vk_pipeline_layout.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct fake_bo_slot {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *data;
};

static struct fake_bo_slot fake_bos[1024];
static unsigned fake_bo_next;

static struct hk_rc_sampler fake_samplers[256];
static unsigned fake_sampler_next;

static void
free_fake_bos(void)
{
   for (unsigned i = 0; i < fake_bo_next; ++i) {
      free(fake_bos[i].data);
      fake_bos[i].data = NULL;
   }
   fake_bo_next = 0;
   fake_sampler_next = 0;
}

static struct agx_bo *
alloc_fake_bo(struct agx_device *dev, size_t size, enum agx_bo_flags flags)
{
   CHECK(fake_bo_next < ARRAY_SIZE(fake_bos));
   const size_t alloc_size = size ? ALIGN_POT(size, 4096) : 4096;
   struct fake_bo_slot *slot = &fake_bos[fake_bo_next++];
   memset(slot, 0, sizeof(*slot));
   slot->data = calloc(1, alloc_size);
   CHECK(slot->data);
   const uint64_t base =
      (flags & (AGX_BO_LOW_VA | AGX_BO_EXEC)) ? dev->shader_base
                                              : dev->shader_base + 0x20000000ull;
   slot->va.addr = base + 0x100000ull + (uint64_t)fake_bo_next * 0x40000ull;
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
__typeof__(hk_sampler_heap_add) __wrap_hk_sampler_heap_add;
__typeof__(hk_sampler_heap_remove) __wrap_hk_sampler_heap_remove;

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint64_t *offset_out)
{
   *offset_out = 0;
   return alloc_fake_bo(&dev->dev, size, AGX_BO_EXEC | AGX_BO_LOW_VA);
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, unsigned size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   (void)align;
   (void)label;
   return alloc_fake_bo(dev, size, flags);
}

VkResult
__wrap_hk_device_ensure_geometry_heap(struct hk_device *dev)
{
   (void)dev;
   return VK_SUCCESS;
}

VkResult
__wrap_hk_sampler_heap_add(struct hk_device *dev,
                           const struct hk_native_sampler_descriptor *desc,
                           struct hk_rc_sampler **out)
{
   (void)dev;
   CHECK(fake_sampler_next < ARRAY_SIZE(fake_samplers));
   struct hk_rc_sampler *rc = &fake_samplers[fake_sampler_next++];
   memset(rc, 0, sizeof(*rc));
   rc->index = fake_sampler_next;
   memcpy(&rc->key, desc->opaque, sizeof(rc->key));
   *out = rc;
   return VK_SUCCESS;
}

void
__wrap_hk_sampler_heap_remove(struct hk_device *dev, struct hk_rc_sampler *rc)
{
   (void)dev;
   CHECK(rc >= &fake_samplers[0] &&
         rc < &fake_samplers[ARRAY_SIZE(fake_samplers)]);
}

static unsigned
cs_instrs(struct hk_api_shader *shader)
{
   return hk_only_variant(shader)->b.info.stats.instrs;
}

static unsigned
shader_total_instrs(const struct hk_shader *shader)
{
   return shader->b.info.stats.instrs + shader->b.info.stats.preamble_inst;
}

static uint64_t
decode_agx3_cdm_program_va(const uint8_t *record)
{
   uint32_t w1, w2, w3;
   memcpy(&w1, record + 4, 4);
   memcpy(&w2, record + 8, 4);
   memcpy(&w3, record + 12, 4);
   w1 = util_le32_to_cpu(w1);
   w2 = util_le32_to_cpu(w2);
   w3 = util_le32_to_cpu(w3);
   return ((uint64_t)w2 << 6) | ((uint64_t)((w1 >> 22) & 0x3u) << 38) |
          ((uint64_t)(w3 & 0xffu) << 40);
}

static nir_shader *
build_combined_2d_cs(unsigned desc_set)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "scoped border combined cs");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "combined_sampler");
   tex->data.descriptor_set = desc_set;
   tex->data.binding = 0;

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *uv = nir_fmul_imm(&b, nir_u2f32(&b, nir_vec2(&b, tid, tid)), 0.0625f);
   nir_deref_instr *deref = nir_build_deref_var(&b, tex);
   nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
   txl->op = nir_texop_txl;
   txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txl->coord_components = 2;
   txl->dest_type = nir_type_float32;
   txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   txl->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&txl->instr, &txl->def, 4, 32);
   nir_builder_instr_insert(&b, &txl->instr);

   nir_def *out_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                             .base = 0, .range = 8);
   nir_def *addr = nir_iadd(&b, out_ptr, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2));
   nir_deref_instr *dst = nir_build_deref_cast_with_alignment(
      &b, addr, nir_var_mem_global, glsl_uint_type(), 0, 4, 0);
   nir_store_deref(&b, dst, nir_f2u32(&b, nir_channel(&b, &txl->def, 0)), 1);
   return b.shader;
}

static nir_shader *
build_separate_2d_cs(unsigned desc_set)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "scoped border separate cs");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_texture_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT), "tex");
   tex->data.descriptor_set = desc_set;
   tex->data.binding = 0;

   nir_variable *samp = nir_variable_create(
      b.shader, nir_var_uniform, glsl_bare_sampler_type(), "samp");
   samp->data.descriptor_set = desc_set;
   samp->data.binding = 1;

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *uv = nir_fmul_imm(&b, nir_u2f32(&b, nir_vec2(&b, tid, tid)), 0.0625f);
   nir_deref_instr *tex_deref = nir_build_deref_var(&b, tex);
   nir_deref_instr *samp_deref = nir_build_deref_var(&b, samp);
   nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
   txl->op = nir_texop_txl;
   txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txl->coord_components = 2;
   txl->dest_type = nir_type_float32;
   txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tex_deref->def);
   txl->src[1] =
      nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &samp_deref->def);
   txl->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&txl->instr, &txl->def, 4, 32);
   nir_builder_instr_insert(&b, &txl->instr);

   nir_def *out_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                             .base = 0, .range = 8);
   nir_def *addr = nir_iadd(&b, out_ptr, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2));
   nir_deref_instr *dst = nir_build_deref_cast_with_alignment(
      &b, addr, nir_var_mem_global, glsl_uint_type(), 0, 4, 0);
   nir_store_deref(&b, dst, nir_f2u32(&b, nir_channel(&b, &txl->def, 0)), 1);
   return b.shader;
}

static nir_shader *
build_plain_fullscreen_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "scoped border vs");
   b.shader->info.internal = false;
   nir_def *vid = nir_u2f32(&b, nir_load_vertex_id(&b));
   nir_def *pos = nir_vec4(&b, vid, vid, nir_imm_float(&b, 0.0f),
                           nir_imm_float(&b, 1.0f));
   nir_store_output(&b, pos, nir_imm_int(&b, 0),
                    .io_semantics.location = VARYING_SLOT_POS,
                    .io_semantics.num_slots = 1, .write_mask = 0xf);
   return b.shader;
}

static nir_shader *
build_combined_2d_fs(unsigned desc_set)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "scoped border combined fs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "combined_sampler");
   tex->data.descriptor_set = desc_set;
   tex->data.binding = 0;

   nir_def *xy = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
   nir_def *uv = nir_fmul_imm(&b, xy, 0.0078125f);
   nir_deref_instr *deref = nir_build_deref_var(&b, tex);
   nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
   txl->op = nir_texop_txl;
   txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txl->coord_components = 2;
   txl->dest_type = nir_type_float32;
   txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   txl->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&txl->instr, &txl->def, 4, 32);
   nir_builder_instr_insert(&b, &txl->instr);

   nir_store_output(&b, &txl->def, nir_imm_int(&b, 0),
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .io_semantics.num_slots = 1, .write_mask = 0xf);
   return b.shader;
}

static nir_shader *
build_separate_2d_fs(unsigned desc_set)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "scoped border separate fs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_texture_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT), "tex");
   tex->data.descriptor_set = desc_set;
   tex->data.binding = 0;

   nir_variable *samp = nir_variable_create(
      b.shader, nir_var_uniform, glsl_bare_sampler_type(), "samp");
   samp->data.descriptor_set = desc_set;
   samp->data.binding = 1;

   nir_def *xy = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
   nir_def *uv = nir_fmul_imm(&b, xy, 0.0078125f);
   nir_deref_instr *tex_deref = nir_build_deref_var(&b, tex);
   nir_deref_instr *samp_deref = nir_build_deref_var(&b, samp);
   nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
   txl->op = nir_texop_txl;
   txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txl->coord_components = 2;
   txl->dest_type = nir_type_float32;
   txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tex_deref->def);
   txl->src[1] =
      nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &samp_deref->def);
   txl->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&txl->instr, &txl->def, 4, 32);
   nir_builder_instr_insert(&b, &txl->instr);

   nir_store_output(&b, &txl->def, nir_imm_int(&b, 0),
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .io_semantics.num_slots = 1, .write_mask = 0xf);
   return b.shader;
}

static struct hk_api_shader *
compile_stage(struct hk_device *dev, mesa_shader_stage stage, nir_shader *nir,
              uint32_t set_layout_count,
              struct vk_descriptor_set_layout *const *set_layouts)
{
   struct vk_shader_compile_info info = {
      .stage = stage,
      .nir = nir,
      .robustness = &vk_robustness_disabled,
      .set_layout_count = set_layout_count,
      .set_layouts = set_layouts,
   };
   struct vk_shader *vk_shader = NULL;
   VkResult res = hk_device_shader_ops.compile(
      &dev->vk, 1, &info, NULL, &dev->vk.enabled_features, &dev->vk.alloc,
      &vk_shader);
   CHECK(res == VK_SUCCESS && vk_shader != NULL);
   return container_of(vk_shader, struct hk_api_shader, vk);
}

struct scoped_fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct agx_bo *sampler_bo;
   struct agx_bo *ioto_bo;
   struct agx_bo *main_bo;
   struct agx_bo *root_bo;
   struct agx_bo *usc_bo;
   struct agx_bo *cdm_bo;
   struct hk_cs cs;
};

static void
fixture_init(struct scoped_fixture *f, enum agx_chip chip)
{
   memset(f, 0, sizeof(*f));
   const uint64_t shader_base = UINT64_C(0x1000000000);

   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.base.client_visible = true;
   f->inst.vk.app_info.api_version = VK_API_VERSION_1_4;
   f->inst.vk.alloc = *vk_default_allocator();
   list_inithead(&f->inst.vk.debug_utils.callbacks);
   list_inithead(&f->inst.vk.debug_utils.instance_callbacks);
   list_inithead(&f->inst.vk.debug_report.callbacks);
   mtx_init(&f->inst.vk.debug_utils.callbacks_mutex, mtx_plain);

   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = chip;
   f->pdev.dev.fd = -1;
   f->pdev.dev.shader_base = shader_base;
   f->pdev.dev.params.num_clusters_total = 1;
   f->pdev.dev.params.num_cores_per_cluster = 10;
   f->pdev.dev.params.core_masks[0] = 0x3ff;
   if (agx_chip_g17_m5(chip)) {
      f->pdev.dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_RESOURCES |
                                     DRM_ASAHI_FEATURE_RENDER_RESOURCES |
                                     DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2;
   }
   if (agx_chip_native_g15(chip))
      f->pdev.dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
   f->pdev.vk.properties.subgroupSize = 32;
   f->pdev.vk.properties.minSubgroupSize = 32;
   f->pdev.vk.properties.maxSubgroupSize = 32;
   f->pdev.vk.properties.subgroupSupportedOperations = 0x1ff;
   f->pdev.vk.properties.subgroupSupportedStages =
      VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT |
      VK_SHADER_STAGE_FRAGMENT_BIT;
   f->pdev.vk.properties.maxComputeWorkGroupInvocations = 1024;
   f->pdev.vk.properties.maxComputeWorkGroupSize[0] = 1024;
   f->pdev.vk.properties.maxComputeWorkGroupSize[1] = 1024;
   f->pdev.vk.properties.maxComputeWorkGroupSize[2] = 1024;
   f->pdev.vk.properties.maxComputeSharedMemorySize = 32768;
   memset(&f->pdev.vk.supported_features, 1,
          sizeof(f->pdev.vk.supported_features));
   memset(&f->pdev.vk.supported_extensions, 1,
          sizeof(f->pdev.vk.supported_extensions));

   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.vk.base.device = &f->dev.vk;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.shader_ops = &hk_device_shader_ops;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.vk.robustness_state = vk_robustness_disabled;
   f->dev.vk.enabled_features.customBorderColors = true;
   f->dev.vk.enabled_features.customBorderColorWithoutFormat = true;
   f->dev.vk.enabled_features.samplerFilterMinmax = true;
   f->dev.vk.enabled_features.descriptorBuffer = true;
   f->dev.vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind =
      true;
   f->dev.dev = f->pdev.dev;
   simple_mtx_init(&f->dev.dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&f->dev.dev.bo_mmap_lock, mtx_plain);
   simple_mtx_init(&f->dev.scratch.lock, mtx_plain);
   agx_scratch_init(&f->dev.dev, &f->dev.scratch.vs);
   agx_scratch_init(&f->dev.dev, &f->dev.scratch.fs);
   agx_scratch_init(&f->dev.dev, &f->dev.scratch.cs);
   simple_mtx_init(&f->dev.lazy_twin_patch_lock, mtx_plain);
   u_rwlock_init(&f->dev.host_alias.patch_lock);
   u_rwlock_init(&f->dev.descriptor_buffers.lock);
   list_inithead(&f->dev.descriptor_buffers.list);
   CHECK(hk_init_internal_shaders(&f->dev.prolog_epilog) == VK_SUCCESS);
   hk_cmd_pending_init(&f->dev);
   hk_fs2cs_cache_init(&f->dev);

   f->sampler_bo = alloc_fake_bo(&f->dev.dev, 4096, AGX_BO_LOW_VA);
   f->dev.sampled_images.base_va = UINT64_C(0x71000000);
   f->dev.samplers.table.bo = f->sampler_bo;
   f->dev.rodata.indexed_heap_pointers = UINT64_C(0x72000000);

   f->pool.vk.base.device = &f->dev.vk;
   f->pool.vk.alloc = *vk_default_allocator();
   for (unsigned t = 0; t < HK_CMD_BO_TYPE_COUNT; ++t) {
      list_inithead(&f->pool.free_bos[t]);
      for (unsigned b = 0; b < HK_CMD_SPAN_BUCKET_COUNT; ++b)
         list_inithead(&f->pool.free_spans[t][b]);
   }
   list_inithead(&f->pool.free_ioto_spans);
   list_inithead(&f->pool.free_vdm_spans);
   list_inithead(&f->pool.free_cs);

   vk_object_base_init(&f->dev.vk, &f->cmd.vk.base,
                       VK_OBJECT_TYPE_COMMAND_BUFFER);
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   f->dev.next_pack_gen = 1;
   f->cmd.pack_gen = 1;
   f->cmd.vk.dynamic_graphics_state.vi = &f->cmd.state.gfx._dynamic_vi;
   f->cmd.vk.dynamic_graphics_state.ms.sample_locations =
      &f->cmd.state.gfx._dynamic_sl;
   f->cmd.vk.dynamic_graphics_state.ms.rasterization_samples = 1;
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.vdm_allocations);
   list_inithead(&f->cmd.control_streams);
   util_dynarray_init(&f->cmd.large_bos, NULL);
   util_dynarray_init(&f->cmd.alias_sites, NULL);
   util_dynarray_init(&f->cmd.sparse_sites, NULL);
   f->cmd.lazy_twin_sites = (struct hk_lazy_twin_site_store){0};
   util_dynarray_init(&f->cmd.lazy_twin_refs, NULL);
   util_dynarray_init(&f->cmd.lazy_twin_bos, NULL);
   util_dynarray_init(&f->cmd.lazy_twin_border_uab_sets, NULL);
   util_dynarray_init(&f->cmd.lazy_twin_minmax_uab_sets, NULL);
   util_dynarray_init(&f->cmd.meta_push_saves, NULL);

   f->ioto_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->main_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->root_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->usc_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->cdm_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);

   f->cmd.ioto = (struct hk_ioto_arena){
      .bo = f->ioto_bo,
      .map = f->ioto_bo->_map,
      .base = f->ioto_bo->va->addr,
      .capacity = f->ioto_bo->size,
   };
   f->cmd.uploader.main = (struct hk_uploader){
      .map = f->main_bo->_map,
      .base = f->main_bo->va->addr,
      .capacity = f->main_bo->size,
   };
   list_inithead(&f->cmd.uploader.main.bos);
   f->cmd.uploader.root = (struct hk_uploader){
      .map = f->root_bo->_map,
      .base = f->root_bo->va->addr,
      .capacity = f->root_bo->size,
   };
   list_inithead(&f->cmd.uploader.root.bos);
   f->cmd.uploader.usc = (struct hk_uploader){
      .map = f->usc_bo->_map,
      .base = f->usc_bo->va->addr,
      .capacity = f->usc_bo->size,
   };
   list_inithead(&f->cmd.uploader.usc.bos);

   f->cs.cmd = &f->cmd;
   f->cs.type = HK_CS_CDM;
   f->cs.start = f->cdm_bo->_map;
   f->cs.current = f->cs.start;
   f->cs.end = (uint8_t *)f->cdm_bo->_map + f->cdm_bo->size;
   f->cs.chunk.cpu = f->cdm_bo->_map;
   f->cs.chunk.gpu = f->cdm_bo->va->addr;
   util_dynarray_init(&f->cs.compute_resources, NULL);
   util_dynarray_init(&f->cs.pending_indirect, NULL);
   list_addtail(&f->cs.node, &f->cmd.control_streams);
   f->cmd.current_cs.cs = &f->cs;
}

static void
fixture_finish(struct scoped_fixture *f)
{
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   util_dynarray_fini(&f->cmd.large_bos);
   util_dynarray_fini(&f->cmd.alias_sites);
   util_dynarray_fini(&f->cmd.sparse_sites);
   free(f->cmd.lazy_twin_sites.chunks);
   f->cmd.lazy_twin_sites = (struct hk_lazy_twin_site_store){0};
   for (uint32_t i = 0; i < f->pool.num_free_lazy_twin_chunks; ++i) {
      free(f->pool.free_lazy_twin_chunks[i]);
      f->pool.free_lazy_twin_chunks[i] = NULL;
   }
   f->pool.num_free_lazy_twin_chunks = 0;
   util_dynarray_fini(&f->cmd.lazy_twin_refs);
   util_dynarray_fini(&f->cmd.lazy_twin_bos);
   util_dynarray_fini(&f->cmd.lazy_twin_border_uab_sets);
   util_dynarray_fini(&f->cmd.lazy_twin_minmax_uab_sets);
   util_dynarray_fini(&f->cmd.meta_push_saves);
   for (unsigned s = 0; s < HK_MAX_SETS; ++s) {
      if (f->cmd.state.cs.descriptors.push[s])
         vk_free(&f->pool.vk.alloc, f->cmd.state.cs.descriptors.push[s]);
      if (f->cmd.state.gfx.descriptors.push[s])
         vk_free(&f->pool.vk.alloc, f->cmd.state.gfx.descriptors.push[s]);
   }
   util_dynarray_fini(&f->cs.compute_resources);
   util_dynarray_fini(&f->cs.pending_indirect);
   hk_fs2cs_cache_finish(&f->dev);
   hk_cmd_pending_finish(&f->dev);
   hk_destroy_internal_shaders(&f->dev, &f->dev.prolog_epilog, true);
   u_rwlock_destroy(&f->dev.descriptor_buffers.lock);
   u_rwlock_destroy(&f->dev.host_alias.patch_lock);
   simple_mtx_destroy(&f->dev.lazy_twin_patch_lock);
   simple_mtx_destroy(&f->dev.scratch.lock);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   mtx_destroy(&f->inst.vk.debug_utils.callbacks_mutex);
   vk_object_base_finish(&f->cmd.vk.base);
   vk_object_base_finish(&f->dev.vk.base);
   vk_object_base_finish(&f->pdev.vk.base);
   vk_object_base_finish(&f->inst.vk.base);
   free_fake_bos();
}

static VkSampler
create_border_sampler(struct hk_device *dev, VkBorderColor border_color,
                      const VkClearColorValue *custom_color, VkFormat format)
{
   VkSamplerCustomBorderColorCreateInfoEXT cbc;
   memset(&cbc, 0, sizeof(cbc));
   cbc.sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT;
   if (custom_color)
      cbc.customBorderColor = *custom_color;
   cbc.format = format;
   const VkSamplerCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .pNext = custom_color ? &cbc : NULL,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .maxAnisotropy = 1.0f,
      .borderColor = border_color,
   };
   VkSampler samp = VK_NULL_HANDLE;
   CHECK(hk_CreateSampler(hk_device_to_handle(dev), &info, NULL, &samp) ==
         VK_SUCCESS);
   return samp;
}

static VkSampler
create_compare_border_sampler(struct hk_device *dev, VkBorderColor border_color,
                              const VkClearColorValue *custom_color,
                              VkFormat format)
{
   VkSamplerCustomBorderColorCreateInfoEXT cbc;
   memset(&cbc, 0, sizeof(cbc));
   cbc.sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT;
   if (custom_color)
      cbc.customBorderColor = *custom_color;
   cbc.format = format;
   const VkSamplerCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .pNext = custom_color ? &cbc : NULL,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .maxAnisotropy = 1.0f,
      .compareEnable = VK_TRUE,
      .compareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
      .borderColor = border_color,
   };
   VkSampler samp = VK_NULL_HANDLE;
   CHECK(hk_CreateSampler(hk_device_to_handle(dev), &info, NULL, &samp) ==
         VK_SUCCESS);
   return samp;
}

static VkDescriptorSetLayout
create_set_layout(struct hk_device *dev, VkDescriptorType type,
                  VkDescriptorSetLayoutCreateFlags flags,
                  VkDescriptorBindingFlags binding_flags,
                  const VkSampler *immutable_sampler)
{
   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = type,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_ALL,
      .pImmutableSamplers = immutable_sampler,
   };
   const VkDescriptorSetLayoutBindingFlagsCreateInfo bf = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = 1,
      .pBindingFlags = &binding_flags,
   };
   const VkDescriptorSetLayoutCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = binding_flags ? &bf : NULL,
      .flags = flags,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   VkDescriptorSetLayout layout = VK_NULL_HANDLE;
   CHECK(hk_CreateDescriptorSetLayout(hk_device_to_handle(dev), &ci, NULL,
                                      &layout) == VK_SUCCESS);
   return layout;
}

static VkDescriptorSetLayout
create_separate_set_layout(struct hk_device *dev,
                           VkDescriptorSetLayoutCreateFlags flags,
                           VkDescriptorBindingFlags binding_flags,
                           const VkSampler *immutable_sampler)
{
   const VkDescriptorSetLayoutBinding bindings[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_ALL,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_ALL,
         .pImmutableSamplers = immutable_sampler,
      },
   };
   const VkDescriptorBindingFlags bflags[2] = {binding_flags, binding_flags};
   const VkDescriptorSetLayoutBindingFlagsCreateInfo bf = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = 2,
      .pBindingFlags = bflags,
   };
   const VkDescriptorSetLayoutCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = binding_flags ? &bf : NULL,
      .flags = flags,
      .bindingCount = 2,
      .pBindings = bindings,
   };
   VkDescriptorSetLayout layout = VK_NULL_HANDLE;
   CHECK(hk_CreateDescriptorSetLayout(hk_device_to_handle(dev), &ci, NULL,
                                      &layout) == VK_SUCCESS);
   return layout;
}

static VkPipelineLayout
create_pipeline_layout(struct hk_device *dev, uint32_t count,
                       const VkDescriptorSetLayout *layouts)
{
   const VkPipelineLayoutCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = count,
      .pSetLayouts = layouts,
   };
   VkPipelineLayout pl = VK_NULL_HANDLE;
   CHECK(vk_common_CreatePipelineLayout(hk_device_to_handle(dev), &ci, NULL,
                                        &pl) == VK_SUCCESS);
   return pl;
}

static void
write_sampler_to_binding(struct hk_device *dev, VkDescriptorSet set,
                         uint32_t binding, VkDescriptorType type,
                         VkSampler sampler)
{
   const VkDescriptorImageInfo img = {
      .sampler = sampler,
      .imageView = VK_NULL_HANDLE,
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkWriteDescriptorSet w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .dstBinding = binding,
      .descriptorCount = 1,
      .descriptorType = type,
      .pImageInfo = &img,
   };
   hk_UpdateDescriptorSets(hk_device_to_handle(dev), 1, &w, 0, NULL);
}

static VkBorderColor
fold_helper(enum agx_chip chip, bool scaled_sampling, VkBorderColor color,
            const uint32_t words[4], VkFormat format, bool with_swizzle_mapping)
{
   const VkSamplerBorderColorComponentMappingCreateInfoEXT map = {
      .sType =
         VK_STRUCTURE_TYPE_SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT,
      .components =
         {
            .r = VK_COMPONENT_SWIZZLE_B,
            .g = VK_COMPONENT_SWIZZLE_G,
            .b = VK_COMPONENT_SWIZZLE_R,
            .a = VK_COMPONENT_SWIZZLE_A,
         },
   };
   const VkSamplerCustomBorderColorCreateInfoEXT cbc = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
      .pNext = with_swizzle_mapping ? &map : NULL,
      .customBorderColor = {.uint32 = {words[0], words[1], words[2], words[3]}},
      .format = format,
   };
   const VkSamplerCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .pNext = &cbc,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .borderColor = color,
   };
   return hk_fold_custom_border_color(chip, scaled_sampling, &ci);
}

static VkBorderColor
fold_compare_helper(enum agx_chip chip, bool scaled_sampling,
                    const uint32_t words[4], VkFormat format,
                    bool with_swizzle_mapping, VkComponentSwizzle swiz_r)
{
   const VkSamplerBorderColorComponentMappingCreateInfoEXT map = {
      .sType =
         VK_STRUCTURE_TYPE_SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT,
      .components =
         {
            .r = swiz_r,
            .g = VK_COMPONENT_SWIZZLE_G,
            .b = VK_COMPONENT_SWIZZLE_B,
            .a = VK_COMPONENT_SWIZZLE_A,
         },
   };
   const VkSamplerCustomBorderColorCreateInfoEXT cbc = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
      .pNext = with_swizzle_mapping ? &map : NULL,
      .customBorderColor = {.uint32 = {words[0], words[1], words[2], words[3]}},
      .format = format,
   };
   const VkSamplerCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .pNext = &cbc,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .compareEnable = VK_TRUE,
      .compareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
      .borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
   };
   return hk_fold_custom_border_color(chip, scaled_sampling, &ci);
}

static void
test_unused_invalid_border_color(void)
{
   struct scoped_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, AGX_CHIP_G17P);
   VkDevice vk_dev = hk_device_to_handle(&f->dev);

   const VkBorderColor unused_colors[] = {
      (VkBorderColor)6, VK_BORDER_COLOR_MAX_ENUM,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(unused_colors); i++) {
      VkSamplerCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
         .magFilter = VK_FILTER_NEAREST,
         .minFilter = VK_FILTER_NEAREST,
         .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
         .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
         .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .addressModeW = VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
         .borderColor = unused_colors[i],
      };
      struct vk_sampler_state state;
      vk_sampler_state_init(&state, &ci);
      CHECK(state.border_color == VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK);
      VkFormat format = VK_FORMAT_R8_UNORM;
      VkClearColorValue value = vk_sampler_border_color_value(&ci, &format);
      CHECK(format == VK_FORMAT_UNDEFINED);
      for (unsigned j = 0; j < 4; j++) {
         CHECK(value.uint32[j] == 0);
         CHECK(state.border_color_value.uint32[j] == 0);
      }

      VkSampler sampler;
      CHECK(hk_CreateSampler(vk_dev, &ci, NULL, &sampler) == VK_SUCCESS);
      struct hk_sampler *hs = hk_sampler_from_handle(sampler);
      CHECK(hs->vk.border_color == VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK);
      CHECK(!hs->has_border && !hs->deferred_rgba4_border);
      CHECK(p_atomic_read(&f->pdev.border_emulation) == 0);
      hk_DestroySampler(vk_dev, sampler, NULL);

      /* Valid values keep their identity even when unused. */
      ci.borderColor = VK_BORDER_COLOR_INT_OPAQUE_WHITE;
      vk_sampler_state_init(&state, &ci);
      CHECK(state.border_color == VK_BORDER_COLOR_INT_OPAQUE_WHITE);
      CHECK(state.border_color_value.uint32[3] == 1);
      ci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
      CHECK(vk_sampler_effective_border_color(&ci) ==
            VK_BORDER_COLOR_INT_OPAQUE_WHITE);
   }

   fixture_finish(f);
   free(f);
}

static void
test_fold_custom_border_color_and_sampler_creation(void)
{
   const uint32_t f_trans[4] = {0x00000000u, 0x00000000u, 0x00000000u,
                                0x00000000u};
   const uint32_t f_opaque_black[4] = {0x00000000u, 0x00000000u, 0x00000000u,
                                       0x3f800000u};
   const uint32_t f_opaque_white[4] = {0x3f800000u, 0x3f800000u, 0x3f800000u,
                                       0x3f800000u};
   const uint32_t f_neg_zero[4] = {0x80000000u, 0x00000000u, 0x00000000u,
                                   0x00000000u};
   const uint32_t f_nan[4] = {0x7fc00000u, 0x00000000u, 0x00000000u,
                              0x00000000u};
   const uint32_t f_subnormal[4] = {0x00000001u, 0x00000000u, 0x00000000u,
                                    0x00000000u};
   const uint32_t f_half[4] = {0x3f000000u, 0x00000000u, 0x00000000u,
                               0x3f800000u};

   const uint32_t i_trans[4] = {0u, 0u, 0u, 0u};
   const uint32_t i_opaque_black[4] = {0u, 0u, 0u, 1u};
   const uint32_t i_opaque_white[4] = {1u, 1u, 1u, 1u};
   const uint32_t i_custom[4] = {2u, 0u, 0u, 1u};
   const uint32_t i_neg[4] = {0u, 0u, 0u, UINT32_MAX};

   /* Non-custom border colors and missing custom-border pNext pass through. */
   const VkSamplerCreateInfo plain_ci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
   };
   CHECK(hk_fold_custom_border_color(AGX_CHIP_G17P, false, &plain_ci) ==
         VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK);
   const VkSamplerCreateInfo no_pnext_f = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
   };
   CHECK(hk_fold_custom_border_color(AGX_CHIP_G17P, false, &no_pnext_f) ==
         VK_BORDER_COLOR_FLOAT_CUSTOM_EXT);
   const VkSamplerCreateInfo no_pnext_i = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .borderColor = VK_BORDER_COLOR_INT_CUSTOM_EXT,
   };
   CHECK(hk_fold_custom_border_color(AGX_CHIP_G17P, false, &no_pnext_i) ==
         VK_BORDER_COLOR_INT_CUSTOM_EXT);

   /* Float custom borders: bit-exact folding and scaled_sampling gating. */
   CHECK(fold_helper(AGX_CHIP_G17P, false, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                     f_trans, VK_FORMAT_UNDEFINED, false) ==
         VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK);
   CHECK(fold_helper(AGX_CHIP_G17P, true, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                     f_trans, VK_FORMAT_UNDEFINED, false) ==
         VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK);
   CHECK(fold_helper(AGX_CHIP_G17P, true, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                     f_trans, VK_FORMAT_R8G8B8A8_USCALED, false) ==
         VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK);

   CHECK(fold_helper(AGX_CHIP_G17P, false, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                     f_opaque_black, VK_FORMAT_UNDEFINED, false) ==
         VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK);
   CHECK(fold_helper(AGX_CHIP_G17P, false, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                     f_opaque_white, VK_FORMAT_UNDEFINED, false) ==
         VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE);
   /* With scaled_sampling == true, opaque black/white must fail closed for
    * UNDEFINED or scaled formats, yet still fold for explicit non-scaled UNORM. */
   CHECK(fold_helper(AGX_CHIP_G17P, true, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                     f_opaque_black, VK_FORMAT_UNDEFINED, false) ==
         VK_BORDER_COLOR_FLOAT_CUSTOM_EXT);
   CHECK(fold_helper(AGX_CHIP_G17P, true, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                     f_opaque_white, VK_FORMAT_UNDEFINED, false) ==
         VK_BORDER_COLOR_FLOAT_CUSTOM_EXT);
   CHECK(fold_helper(AGX_CHIP_G17P, true, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                     f_opaque_black, VK_FORMAT_R8G8B8A8_USCALED, false) ==
         VK_BORDER_COLOR_FLOAT_CUSTOM_EXT);
   CHECK(fold_helper(AGX_CHIP_G17P, true, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                     f_opaque_white, VK_FORMAT_R8G8B8A8_USCALED, false) ==
         VK_BORDER_COLOR_FLOAT_CUSTOM_EXT);
   CHECK(fold_helper(AGX_CHIP_G17P, true, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                     f_opaque_black, VK_FORMAT_R8G8B8A8_UNORM, false) ==
         VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK);
   CHECK(fold_helper(AGX_CHIP_G17P, true, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                     f_opaque_white, VK_FORMAT_R8G8B8A8_UNORM, false) ==
         VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE);

   /* Bit-exact float rejections and pure-integer explicit format rejection. */
   CHECK(fold_helper(AGX_CHIP_G17P, false, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                     f_neg_zero, VK_FORMAT_UNDEFINED, false) ==
         VK_BORDER_COLOR_FLOAT_CUSTOM_EXT);
   CHECK(fold_helper(AGX_CHIP_G17P, false, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                     f_nan, VK_FORMAT_UNDEFINED, false) ==
         VK_BORDER_COLOR_FLOAT_CUSTOM_EXT);
   CHECK(fold_helper(AGX_CHIP_G17P, false, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                     f_subnormal, VK_FORMAT_UNDEFINED, false) ==
         VK_BORDER_COLOR_FLOAT_CUSTOM_EXT);
   CHECK(fold_helper(AGX_CHIP_G17P, false, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                     f_half, VK_FORMAT_UNDEFINED, false) ==
         VK_BORDER_COLOR_FLOAT_CUSTOM_EXT);
   CHECK(fold_helper(AGX_CHIP_G17P, false, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                     f_trans, VK_FORMAT_R32_UINT, false) ==
         VK_BORDER_COLOR_FLOAT_CUSTOM_EXT);

   /* Integer custom borders and format checks. */
   CHECK(fold_helper(AGX_CHIP_G17S, false, VK_BORDER_COLOR_INT_CUSTOM_EXT,
                     i_trans, VK_FORMAT_UNDEFINED, false) ==
         VK_BORDER_COLOR_INT_TRANSPARENT_BLACK);
   CHECK(fold_helper(AGX_CHIP_G17S, false, VK_BORDER_COLOR_INT_CUSTOM_EXT,
                     i_opaque_black, VK_FORMAT_UNDEFINED, false) ==
         VK_BORDER_COLOR_INT_OPAQUE_BLACK);
   CHECK(fold_helper(AGX_CHIP_G17S, false, VK_BORDER_COLOR_INT_CUSTOM_EXT,
                     i_opaque_white, VK_FORMAT_UNDEFINED, false) ==
         VK_BORDER_COLOR_INT_OPAQUE_WHITE);
   CHECK(fold_helper(AGX_CHIP_G17S, false, VK_BORDER_COLOR_INT_CUSTOM_EXT,
                     i_custom, VK_FORMAT_UNDEFINED, false) ==
         VK_BORDER_COLOR_INT_CUSTOM_EXT);
   CHECK(fold_helper(AGX_CHIP_G17S, false, VK_BORDER_COLOR_INT_CUSTOM_EXT,
                     i_neg, VK_FORMAT_UNDEFINED, false) ==
         VK_BORDER_COLOR_INT_CUSTOM_EXT);
   CHECK(fold_helper(AGX_CHIP_G17S, false, VK_BORDER_COLOR_INT_CUSTOM_EXT,
                     i_opaque_black, VK_FORMAT_R32_UINT, false) ==
         VK_BORDER_COLOR_INT_OPAQUE_BLACK);
   CHECK(fold_helper(AGX_CHIP_G17S, false, VK_BORDER_COLOR_INT_CUSTOM_EXT,
                     i_opaque_black, VK_FORMAT_R8G8B8A8_USCALED, false) ==
         VK_BORDER_COLOR_INT_OPAQUE_BLACK);
   CHECK(fold_helper(AGX_CHIP_G17S, false, VK_BORDER_COLOR_INT_CUSTOM_EXT,
                     i_opaque_white, VK_FORMAT_S8_UINT, false) ==
         VK_BORDER_COLOR_INT_OPAQUE_WHITE);
   CHECK(fold_helper(AGX_CHIP_G17S, false, VK_BORDER_COLOR_INT_CUSTOM_EXT,
                     i_trans, VK_FORMAT_R8G8B8A8_UNORM, false) ==
         VK_BORDER_COLOR_INT_CUSTOM_EXT);

   /* Component-mapping fail-closed on chips without borderColorSwizzleFromImage
    * (G15P), vs folding on G13G / G17P / G17S. */
   CHECK(!agx_chip_has_border_color_swizzle_from_image(AGX_CHIP_G15P));
   CHECK(fold_helper(AGX_CHIP_G15P, false, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                     f_trans, VK_FORMAT_UNDEFINED, true) ==
         VK_BORDER_COLOR_FLOAT_CUSTOM_EXT);
   CHECK(fold_helper(AGX_CHIP_G15P, false, VK_BORDER_COLOR_INT_CUSTOM_EXT,
                     i_opaque_black, VK_FORMAT_UNDEFINED, true) ==
         VK_BORDER_COLOR_INT_CUSTOM_EXT);
   const enum agx_chip swizzle_chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(swizzle_chips); ++i) {
      CHECK(agx_chip_has_border_color_swizzle_from_image(swizzle_chips[i]));
      CHECK(fold_helper(swizzle_chips[i], false,
                        VK_BORDER_COLOR_FLOAT_CUSTOM_EXT, f_trans,
                        VK_FORMAT_UNDEFINED, true) ==
            VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK);
      CHECK(fold_helper(swizzle_chips[i], false, VK_BORDER_COLOR_INT_CUSTOM_EXT,
                        i_opaque_black, VK_FORMAT_UNDEFINED, true) ==
            VK_BORDER_COLOR_INT_OPAQUE_BLACK);
   }

   /* Depth comparison single-channel custom border folding: Dref compares only
    * against border channel 0 (R), so {1,0,0,0}, {1,1,1,0}, and {-0.0,1,1,1}
    * fold when compareEnable is true and R is unswizzled, while non-compare,
    * non-0/1 values, swizzled R, pure-integer formats, and G15P with mapping
    * fail closed. */
   const uint32_t f_shadow_one_zero[4] = {0x3f800000u, 0x00000000u,
                                          0x00000000u, 0x00000000u};
   const uint32_t f_shadow_one_rgb[4] = {0x3f800000u, 0x3f800000u,
                                         0x3f800000u, 0x00000000u};
   const uint32_t f_shadow_neg0[4] = {0x80000000u, 0x3f800000u, 0x3f800000u,
                                      0x3f800000u};
   const uint32_t f_shadow_pos0[4] = {0x00000000u, 0x3f800000u, 0x00000000u,
                                      0x00000000u};
   CHECK(fold_helper(AGX_CHIP_G17S, false, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                     f_shadow_one_zero, VK_FORMAT_UNDEFINED, false) ==
         VK_BORDER_COLOR_FLOAT_CUSTOM_EXT);
   CHECK(fold_compare_helper(AGX_CHIP_G17S, false, f_shadow_one_zero,
                             VK_FORMAT_UNDEFINED, false,
                             VK_COMPONENT_SWIZZLE_IDENTITY) ==
         VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE);
   CHECK(fold_compare_helper(AGX_CHIP_G17S, false, f_shadow_one_rgb,
                             VK_FORMAT_D32_SFLOAT, false,
                             VK_COMPONENT_SWIZZLE_IDENTITY) ==
         VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE);
   CHECK(fold_compare_helper(AGX_CHIP_G17S, false, f_shadow_neg0,
                             VK_FORMAT_D16_UNORM, false,
                             VK_COMPONENT_SWIZZLE_IDENTITY) ==
         VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK);
   CHECK(fold_compare_helper(AGX_CHIP_G17S, false, f_shadow_pos0,
                             VK_FORMAT_UNDEFINED, false,
                             VK_COMPONENT_SWIZZLE_IDENTITY) ==
         VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK);
   CHECK(fold_compare_helper(AGX_CHIP_G17S, false, f_opaque_black,
                             VK_FORMAT_UNDEFINED, false,
                             VK_COMPONENT_SWIZZLE_IDENTITY) ==
         VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK);
   CHECK(fold_compare_helper(AGX_CHIP_G17S, false, f_shadow_one_zero,
                             VK_FORMAT_UNDEFINED, true,
                             VK_COMPONENT_SWIZZLE_IDENTITY) ==
         VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE);
   CHECK(fold_compare_helper(AGX_CHIP_G17S, false, f_shadow_one_zero,
                             VK_FORMAT_UNDEFINED, true,
                             VK_COMPONENT_SWIZZLE_R) ==
         VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE);
   /* Negative controls for comparison border folding. */
   CHECK(fold_compare_helper(AGX_CHIP_G17S, false, f_half, VK_FORMAT_UNDEFINED,
                             false, VK_COMPONENT_SWIZZLE_IDENTITY) ==
         VK_BORDER_COLOR_FLOAT_CUSTOM_EXT);
   CHECK(fold_compare_helper(AGX_CHIP_G17S, false, f_nan, VK_FORMAT_UNDEFINED,
                             false, VK_COMPONENT_SWIZZLE_IDENTITY) ==
         VK_BORDER_COLOR_FLOAT_CUSTOM_EXT);
   CHECK(fold_compare_helper(AGX_CHIP_G17S, false, f_subnormal,
                             VK_FORMAT_UNDEFINED, false,
                             VK_COMPONENT_SWIZZLE_IDENTITY) ==
         VK_BORDER_COLOR_FLOAT_CUSTOM_EXT);
   CHECK(fold_compare_helper(AGX_CHIP_G17S, false, f_shadow_one_zero,
                             VK_FORMAT_UNDEFINED, true,
                             VK_COMPONENT_SWIZZLE_B) ==
         VK_BORDER_COLOR_FLOAT_CUSTOM_EXT);
   CHECK(fold_compare_helper(AGX_CHIP_G15P, false, f_shadow_one_zero,
                             VK_FORMAT_UNDEFINED, true,
                             VK_COMPONENT_SWIZZLE_R) ==
         VK_BORDER_COLOR_FLOAT_CUSTOM_EXT);
   CHECK(fold_compare_helper(AGX_CHIP_G17P, true, f_shadow_one_zero,
                             VK_FORMAT_UNDEFINED, false,
                             VK_COMPONENT_SWIZZLE_IDENTITY) ==
         VK_BORDER_COLOR_FLOAT_CUSTOM_EXT);
   CHECK(fold_compare_helper(AGX_CHIP_G17P, true, f_shadow_neg0,
                             VK_FORMAT_UNDEFINED, false,
                             VK_COMPONENT_SWIZZLE_IDENTITY) ==
         VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK);
   CHECK(fold_compare_helper(AGX_CHIP_G17S, false, f_shadow_one_zero,
                             VK_FORMAT_S8_UINT, false,
                             VK_COMPONENT_SWIZZLE_IDENTITY) ==
         VK_BORDER_COLOR_FLOAT_CUSTOM_EXT);

   /* Comparison samplers never sample RGBA4 and fold single-channel 0/1 shadow
    * borders across AGX2, Gen9 Gen4 (M3), Gen9 HAL200 (M4/A18 Pro), and Gen10
    * (M5/M6), keeping border_emulation == 0 until a genuine custom border is
    * created. */
   const enum agx_chip compare_chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G15G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };
   for (unsigned c = 0; c < ARRAY_SIZE(compare_chips); ++c) {
      struct scoped_fixture *f = calloc(1, sizeof(*f));
      CHECK(f);
      fixture_init(f, compare_chips[c]);
      VkDevice vk_dev = hk_device_to_handle(&f->dev);

      const VkClearColorValue c_one = {.float32 = {1.0f, 0.0f, 0.0f, 0.0f}};
      const VkClearColorValue c_opblk = {.float32 = {0.0f, 0.0f, 0.0f, 1.0f}};
      const VkClearColorValue c_half = {.float32 = {0.5f, 0.0f, 0.0f, 0.0f}};

      VkSampler s_cmp_opblk = create_compare_border_sampler(
         &f->dev, VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, NULL,
         VK_FORMAT_UNDEFINED);
      VkSampler s_cmp_custom_opblk = create_compare_border_sampler(
         &f->dev, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT, &c_opblk,
         VK_FORMAT_UNDEFINED);
      VkSampler s_cmp_one = create_compare_border_sampler(
         &f->dev, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT, &c_one,
         VK_FORMAT_UNDEFINED);
      CHECK(!hk_sampler_from_handle(s_cmp_opblk)->has_border &&
            !hk_sampler_from_handle(s_cmp_opblk)->deferred_rgba4_border);
      CHECK(!hk_sampler_from_handle(s_cmp_custom_opblk)->has_border &&
            !hk_sampler_from_handle(s_cmp_custom_opblk)->deferred_rgba4_border);
      CHECK(!hk_sampler_from_handle(s_cmp_one)->has_border &&
            !hk_sampler_from_handle(s_cmp_one)->deferred_rgba4_border);
      CHECK(p_atomic_read(&f->pdev.border_emulation) == 0);
      CHECK(p_atomic_read(&f->pdev.has_rgba4_border_sampler) == 0);

      /* Genuine non-0/1 comparison custom border still enables emulation. */
      VkSampler s_cmp_half = create_compare_border_sampler(
         &f->dev, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT, &c_half,
         VK_FORMAT_UNDEFINED);
      CHECK(hk_sampler_from_handle(s_cmp_half)->has_border &&
            !hk_sampler_from_handle(s_cmp_half)->deferred_rgba4_border);
      CHECK(p_atomic_read(&f->pdev.border_emulation) == 1);

      hk_DestroySampler(vk_dev, s_cmp_opblk, NULL);
      hk_DestroySampler(vk_dev, s_cmp_custom_opblk, NULL);
      hk_DestroySampler(vk_dev, s_cmp_one, NULL);
      hk_DestroySampler(vk_dev, s_cmp_half, NULL);
      fixture_finish(f);
      free(f);
   }

   /* hk_CreateSampler() integration on Gen9 Gen4 (G15G), Gen9 HAL200 (G17P),
    * and Gen10 (G17S). */
   const enum agx_chip deferred_chips[] = {
      AGX_CHIP_G15G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
   };
   for (unsigned c = 0; c < ARRAY_SIZE(deferred_chips); ++c) {
      struct scoped_fixture *f = calloc(1, sizeof(*f));
      CHECK(f);
      fixture_init(f, deferred_chips[c]);
      VkDevice vk_dev = hk_device_to_handle(&f->dev);

      const VkClearColorValue c_trans = {.float32 = {0.0f, 0.0f, 0.0f, 0.0f}};
      const VkClearColorValue c_opblk = {.float32 = {0.0f, 0.0f, 0.0f, 1.0f}};
      const VkClearColorValue c_real = {.float32 = {0.25f, 0.5f, 0.75f, 1.0f}};
      const VkClearColorValue ci_opblk = {.uint32 = {0u, 0u, 0u, 1u}};

      /* Folded transparent black never sets has_border or border_emulation. */
      VkSampler s_trans = create_border_sampler(
         &f->dev, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT, &c_trans,
         VK_FORMAT_UNDEFINED);
      struct hk_sampler *hs_trans = hk_sampler_from_handle(s_trans);
      CHECK(!hs_trans->has_border && !hs_trans->deferred_rgba4_border);
      CHECK(p_atomic_read(&f->pdev.border_emulation) == 0);
      CHECK(p_atomic_read(&f->pdev.has_rgba4_border_sampler) == 0);

      /* Folded opaque black with explicit non-RGBA4 format clears
       * workaround_rgba4 and avoids border emulation completely. */
      VkSampler s_unorm = create_border_sampler(
         &f->dev, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT, &c_opblk,
         VK_FORMAT_R8G8B8A8_UNORM);
      struct hk_sampler *hs_unorm = hk_sampler_from_handle(s_unorm);
      CHECK(!hs_unorm->has_border && !hs_unorm->deferred_rgba4_border);
      CHECK(p_atomic_read(&f->pdev.border_emulation) == 0);
      CHECK(p_atomic_read(&f->pdev.has_rgba4_border_sampler) == 0);

      /* Explicit R32_UINT clears int_border_custom even when scaled_sampling
       * is active; explicit USCALED keeps int_border_custom. */
      f->pdev.scaled_sampling = true;
      VkSampler s_u32 = create_border_sampler(
         &f->dev, VK_BORDER_COLOR_INT_CUSTOM_EXT, &ci_opblk,
         VK_FORMAT_R32_UINT);
      struct hk_sampler *hs_u32 = hk_sampler_from_handle(s_u32);
      CHECK(!hs_u32->has_border && !hs_u32->deferred_rgba4_border);
      CHECK(p_atomic_read(&f->pdev.border_emulation) == 0);
      f->pdev.scaled_sampling = false;

      /* Explicit RGBA4 format preserves deferred_rgba4_border while
       * has_rgba4_image == 0 without turning on border_emulation. */
      VkSampler s_rgba4 = create_border_sampler(
         &f->dev, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT, &c_opblk,
         VK_FORMAT_R4G4B4A4_UNORM_PACK16);
      struct hk_sampler *hs_rgba4 = hk_sampler_from_handle(s_rgba4);
      CHECK(hs_rgba4->has_border && hs_rgba4->deferred_rgba4_border);
      CHECK(p_atomic_read(&f->pdev.has_rgba4_border_sampler) == 1);
      CHECK(p_atomic_read(&f->pdev.border_emulation) == 0);

      /* So does every other format that reads alpha from a channel other than
       * the one native OPAQUE_BLACK sets, and no format that reads it there. */
      static const struct {
         VkFormat format;
         bool emulate;
      } opblk_formats[] = {
         {VK_FORMAT_B4G4R4A4_UNORM_PACK16, true},
         {VK_FORMAT_R5G5B5A1_UNORM_PACK16, true},
         {VK_FORMAT_B5G5R5A1_UNORM_PACK16, true},
         {VK_FORMAT_A4R4G4B4_UNORM_PACK16, false},
         {VK_FORMAT_A4B4G4R4_UNORM_PACK16, false},
         {VK_FORMAT_A1R5G5B5_UNORM_PACK16, false},
         {VK_FORMAT_A1B5G5R5_UNORM_PACK16, false},
         {VK_FORMAT_R5G6B5_UNORM_PACK16, false},
         {VK_FORMAT_B8G8R8A8_UNORM, false},
         {VK_FORMAT_A2R10G10B10_UNORM_PACK32, false},
         {VK_FORMAT_D32_SFLOAT, false},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(opblk_formats); ++i) {
         VkSampler s = create_border_sampler(
            &f->dev, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT, &c_opblk,
            opblk_formats[i].format);
         const struct hk_sampler *hs = hk_sampler_from_handle(s);
         CHECK(hs->has_border == opblk_formats[i].emulate);
         CHECK(hs->deferred_rgba4_border == opblk_formats[i].emulate);
         hk_DestroySampler(vk_dev, s, NULL);
      }
      CHECK(p_atomic_read(&f->pdev.border_emulation) == 0);

      /* Unrelated custom-border sampler flips border_emulation = 1, yet a
       * subsequent FLOAT_OPAQUE_BLACK sampler MUST still stay
       * deferred_rgba4_border while has_rgba4_image == 0. */
      VkSampler s_custom = create_border_sampler(
         &f->dev, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT, &c_real,
         VK_FORMAT_UNDEFINED);
      struct hk_sampler *hs_custom = hk_sampler_from_handle(s_custom);
      CHECK(hs_custom->has_border && !hs_custom->deferred_rgba4_border);
      CHECK(p_atomic_read(&f->pdev.border_emulation) == 1);

      VkSampler s_defer_after = create_border_sampler(
         &f->dev, VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, NULL,
         VK_FORMAT_UNDEFINED);
      struct hk_sampler *hs_defer_after = hk_sampler_from_handle(s_defer_after);
      CHECK(hs_defer_after->has_border &&
            hs_defer_after->deferred_rgba4_border);

      /* Once has_rgba4_image == 1, a new FLOAT_OPAQUE_BLACK sampler is
       * materialized immediately (deferred_rgba4_border == false). */
      p_atomic_set(&f->pdev.has_rgba4_image, 1);
      VkSampler s_eager_rgba4 = create_border_sampler(
         &f->dev, VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, NULL,
         VK_FORMAT_UNDEFINED);
      struct hk_sampler *hs_eager_rgba4 = hk_sampler_from_handle(s_eager_rgba4);
      CHECK(hs_eager_rgba4->has_border &&
            !hs_eager_rgba4->deferred_rgba4_border);

      hk_DestroySampler(vk_dev, s_trans, NULL);
      hk_DestroySampler(vk_dev, s_unorm, NULL);
      hk_DestroySampler(vk_dev, s_u32, NULL);
      hk_DestroySampler(vk_dev, s_rgba4, NULL);
      hk_DestroySampler(vk_dev, s_custom, NULL);
      hk_DestroySampler(vk_dev, s_defer_after, NULL);
      hk_DestroySampler(vk_dev, s_eager_rgba4, NULL);
      fixture_finish(f);
      free(f);
   }
}

static void
test_chip_scoped_custom_border(enum agx_chip chip)
{
   struct scoped_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);
   VkDevice vk_dev = hk_device_to_handle(&f->dev);
   VkCommandBuffer vk_cmd = hk_cmd_buffer_to_handle(&f->cmd);
   const bool has_deferred_rgba4 =
      agx_chip_native_agx3(chip) ||
      agx_chip_gen10_deferred_border_sampler(chip);

   /* 1. Sampler creation: native vs genuine custom border vs deferred RGBA4. */
   VkSampler normal_samp = create_border_sampler(
      &f->dev, VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, NULL,
      VK_FORMAT_UNDEFINED);
   CHECK(!hk_sampler_from_handle(normal_samp)->has_border);
   CHECK(p_atomic_read(&f->pdev.border_emulation) == 0);

   const VkClearColorValue custom_val = {.float32 = {0.25f, 0.5f, 0.75f, 1.0f}};
   VkSampler custom_samp = create_border_sampler(
      &f->dev, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT, &custom_val,
      VK_FORMAT_UNDEFINED);
   CHECK(hk_sampler_from_handle(custom_samp)->has_border);
   CHECK(!hk_sampler_from_handle(custom_samp)->deferred_rgba4_border);
   CHECK(p_atomic_read(&f->pdev.border_emulation) == 1);
   CHECK(p_atomic_read(&f->pdev.border_desc_buffer_used) == 0);

   VkSampler defer_samp = create_border_sampler(
      &f->dev, VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, NULL, VK_FORMAT_UNDEFINED);
   CHECK(hk_sampler_from_handle(defer_samp)->has_border);
   CHECK(hk_sampler_from_handle(defer_samp)->deferred_rgba4_border ==
         has_deferred_rgba4);

   /* 2. Fresh compile and binary serialize/deserialize while
    *    border_emulation == 1 && !assume_border_emulation: must stay lean and
    *    record exact border_set_mask. */
   VkDescriptorSetLayout ord_layout = create_set_layout(
      &f->dev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 0, 0, NULL);
   VkDescriptorSetLayout two_vk_layouts[2] = {ord_layout, ord_layout};
   struct vk_descriptor_set_layout *two_layouts[2] = {
      vk_descriptor_set_layout_from_handle(ord_layout),
      vk_descriptor_set_layout_from_handle(ord_layout),
   };

   p_atomic_set(&f->pdev.border_emulation, 0);
   struct hk_api_shader *cs_ref_lean = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_combined_2d_cs(1), 2, two_layouts);
   const unsigned lean_cs_instrs = cs_instrs(cs_ref_lean);

   p_atomic_set(&f->pdev.border_emulation, 1);
   struct hk_api_shader *cs_set1 = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_combined_2d_cs(1), 2, two_layouts);
   struct hk_api_shader *vs_plain = compile_stage(
      &f->dev, MESA_SHADER_VERTEX, build_plain_fullscreen_vs(), 2, two_layouts);
   struct hk_api_shader *fs_set0 = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT, build_combined_2d_fs(0), 2, two_layouts);

   CHECK(!cs_set1->border_emulating);
   CHECK(cs_set1->border_source != NULL);
   CHECK(cs_set1->border_set_mask == BITFIELD_BIT(1));
   CHECK(cs_instrs(cs_set1) == lean_cs_instrs);

   CHECK(!fs_set0->border_emulating);
   CHECK(fs_set0->border_source != NULL);
   CHECK(fs_set0->border_set_mask == BITFIELD_BIT(0));

   CHECK(!vs_plain->border_emulating);
   CHECK(vs_plain->border_source == NULL);
   CHECK(vs_plain->border_set_mask == 0);

   /* Serialize + deserialize while border_emulation == 1: stays lean, preserves
    * border_set_mask, rejects corrupted headers, and eagerly promotes when
    * assume_border_emulation == true. */
   {
      struct blob b;
      blob_init(&b);
      CHECK(cs_set1->vk.ops->serialize(&f->dev.vk, &cs_set1->vk, &b));

      struct blob_reader r;
      blob_reader_init(&r, b.data, b.size);
      struct vk_shader *vk_deser = NULL;
      CHECK(hk_device_shader_ops.deserialize(&f->dev.vk, &r,
                                             hk_shader_binary_version(chip),
                                             &f->dev.vk.alloc,
                                             &vk_deser) == VK_SUCCESS);
      struct hk_api_shader *cs_deser =
         container_of(vk_deser, struct hk_api_shader, vk);
      CHECK(!cs_deser->border_emulating);
      CHECK(cs_deser->border_source != NULL);
      CHECK(cs_deser->border_set_mask == BITFIELD_BIT(1));
      CHECK(cs_instrs(cs_deser) == lean_cs_instrs);
      hk_api_shader_destroy(&f->dev.vk, &cs_deser->vk, &f->dev.vk.alloc);

      /* Locate serialized border_set_mask field and verify invalid headers fail
       * deserialization cleanly. */
      struct blob_reader probe;
      blob_reader_init(&probe, b.data, b.size);
      (void)blob_read_uint8(&probe); /* stage */
      const uint8_t vf1 = blob_read_uint8(&probe);
      (void)blob_read_uint8(&probe); /* vf2 */
      (void)blob_read_uint8(&probe); /* vf3 */
      const uint8_t vf4 = blob_read_uint8(&probe);
      (void)blob_read_uint8(&probe); /* vf5 */
      (void)blob_read_uint8(&probe); /* vf6 */
      CHECK((vf1 & 8u) != 0);
      CHECK((vf1 & 16u) == 0);
      if (vf4 & 3u) {
         (void)blob_read_uint32(&probe);
         (void)blob_read_uint32(&probe);
      }
      const size_t mask_off =
         ALIGN_POT((size_t)(probe.current - b.data), sizeof(uint16_t));
      uint16_t orig_mask = 0;
      memcpy(&orig_mask, b.data + mask_off, sizeof(orig_mask));
      CHECK(orig_mask == BITFIELD_BIT(1));

      /* border_set_mask == 0 with has_border_source must be rejected. */
      const uint16_t zero_mask = 0;
      memcpy(b.data + mask_off, &zero_mask, sizeof(zero_mask));
      blob_reader_init(&r, b.data, b.size);
      vk_deser = NULL;
      CHECK(hk_device_shader_ops.deserialize(&f->dev.vk, &r,
                                             hk_shader_binary_version(chip),
                                             &f->dev.vk.alloc, &vk_deser) ==
            VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      CHECK(vk_deser == NULL);
      memcpy(b.data + mask_off, &orig_mask, sizeof(orig_mask));

      /* Contradictory has_border_source && border_emulating must be rejected. */
      b.data[1] |= 16u;
      blob_reader_init(&r, b.data, b.size);
      vk_deser = NULL;
      CHECK(hk_device_shader_ops.deserialize(&f->dev.vk, &r,
                                             hk_shader_binary_version(chip),
                                             &f->dev.vk.alloc, &vk_deser) ==
            VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      CHECK(vk_deser == NULL);
      b.data[1] = vf1;

      /* assume_border_emulation == true eagerly compiles and deserializes. */
      f->inst.drirc.performance.assume_border_emulation = true;
      struct hk_api_shader *cs_eager = compile_stage(
         &f->dev, MESA_SHADER_COMPUTE, build_combined_2d_cs(1), 2, two_layouts);
      CHECK(cs_eager->border_emulating && cs_eager->border_source == NULL);
      CHECK(cs_instrs(cs_eager) > lean_cs_instrs);

      blob_reader_init(&r, b.data, b.size);
      vk_deser = NULL;
      CHECK(hk_device_shader_ops.deserialize(&f->dev.vk, &r,
                                             hk_shader_binary_version(chip),
                                             &f->dev.vk.alloc,
                                             &vk_deser) == VK_SUCCESS);
      cs_deser = container_of(vk_deser, struct hk_api_shader, vk);
      CHECK(cs_deser->border_emulating && cs_deser->border_source == NULL);
      CHECK(cs_instrs(cs_deser) > lean_cs_instrs);
      hk_api_shader_destroy(&f->dev.vk, &cs_deser->vk, &f->dev.vk.alloc);
      hk_api_shader_destroy(&f->dev.vk, &cs_eager->vk, &f->dev.vk.alloc);
      f->inst.drirc.performance.assume_border_emulation = false;

      blob_finish(&b);
   }

   /* 3. Non-poisoning twin builders while border_emulation == 1:
    *    hk_minmax_twin() and hk_min_lod_twin() must keep !border_emulating,
    *    border_source != NULL, and exact border_set_mask. */
   if (!hk_chip_has_native_sampler_minmax(chip)) {
      p_atomic_set(&f->pdev.minmax_emulation, 1);
      struct hk_api_shader *cs_mm = hk_minmax_twin(&f->dev, cs_set1);
      CHECK(cs_mm && cs_mm != cs_set1);
      CHECK(cs_mm->minmax_emulating);
      CHECK(!cs_mm->border_emulating);
      CHECK(cs_mm->border_source != NULL);
      CHECK(cs_mm->border_set_mask == BITFIELD_BIT(1));
      struct hk_api_shader *cs_mm_b = hk_border_twin(&f->dev, cs_mm);
      CHECK(cs_mm_b && cs_mm_b != cs_mm);
      CHECK(cs_mm_b->minmax_emulating && cs_mm_b->border_emulating);
      p_atomic_set(&f->pdev.minmax_emulation, 0);
   }
   {
      f->inst.drirc.misc.image_view_min_lod = true;
      f->dev.vk.enabled_features.minLod = true;
      p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
      struct hk_api_shader *cs_ml = compile_stage(
         &f->dev, MESA_SHADER_COMPUTE, build_combined_2d_cs(1), 2, two_layouts);
      CHECK(!cs_ml->border_emulating && cs_ml->border_source != NULL &&
            cs_ml->border_set_mask == BITFIELD_BIT(1));
      CHECK(!cs_ml->min_lod_emulating && cs_ml->min_lod_source != NULL);

      p_atomic_set(&f->pdev.min_lod_emulation_mask,
                   HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D,
                                        HK_MIN_LOD_TYPE_FLOAT));
      struct hk_api_shader *cs_ml_twin = hk_min_lod_twin(&f->dev, cs_ml);
      CHECK(cs_ml_twin && cs_ml_twin != cs_ml);
      CHECK(cs_ml_twin->min_lod_emulating);
      CHECK(!cs_ml_twin->border_emulating);
      CHECK(cs_ml_twin->border_source != NULL);
      CHECK(cs_ml_twin->border_set_mask == BITFIELD_BIT(1));
      struct hk_api_shader *cs_ml_b = hk_border_twin(&f->dev, cs_ml_twin);
      CHECK(cs_ml_b && cs_ml_b != cs_ml_twin);
      CHECK(cs_ml_b->min_lod_emulating && cs_ml_b->border_emulating);

      hk_api_shader_destroy(&f->dev.vk, &cs_ml->vk, &f->dev.vk.alloc);
      p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
      f->dev.vk.enabled_features.minLod = false;
      f->inst.drirc.misc.image_view_min_lod = false;
   }

   /* 4. Descriptor propagation: immutable-sampler layout flags/hashes, ordinary
    *    write, copy, template, immutable set, push + meta save/restore,
    *    embedded immutable samplers, and non-embedded descriptor buffers. */
   VkDescriptorSetLayout imm_norm_layout = create_set_layout(
      &f->dev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 0, 0, &normal_samp);
   VkDescriptorSetLayout imm_custom_layout = create_set_layout(
      &f->dev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 0, 0, &custom_samp);
   VkDescriptorSetLayout imm_sep_custom_layout = create_set_layout(
      &f->dev, VK_DESCRIPTOR_TYPE_SAMPLER, 0, 0, &custom_samp);
   VkDescriptorSetLayout imm_sep_defer_layout = create_set_layout(
      &f->dev, VK_DESCRIPTOR_TYPE_SAMPLER, 0, 0, &defer_samp);

   struct hk_descriptor_set_layout *hk_imm_norm =
      vk_to_hk_descriptor_set_layout(
         vk_descriptor_set_layout_from_handle(imm_norm_layout));
   struct hk_descriptor_set_layout *hk_imm_custom =
      vk_to_hk_descriptor_set_layout(
         vk_descriptor_set_layout_from_handle(imm_custom_layout));
   struct hk_descriptor_set_layout *hk_imm_sep_custom =
      vk_to_hk_descriptor_set_layout(
         vk_descriptor_set_layout_from_handle(imm_sep_custom_layout));
   struct hk_descriptor_set_layout *hk_imm_sep_defer =
      vk_to_hk_descriptor_set_layout(
         vk_descriptor_set_layout_from_handle(imm_sep_defer_layout));

   CHECK(hk_imm_norm->immutable_border_sampler_flags == 0);
   CHECK(hk_imm_custom->immutable_border_sampler_flags ==
         HK_BORDER_SAMPLER_CUSTOM);
   CHECK(hk_imm_sep_custom->immutable_border_sampler_flags ==
         HK_BORDER_SAMPLER_CUSTOM);
   CHECK(hk_imm_sep_defer->immutable_border_sampler_flags ==
         (has_deferred_rgba4 ? HK_BORDER_SAMPLER_DEFERRED_RGBA4
                             : HK_BORDER_SAMPLER_CUSTOM));

   CHECK(memcmp(hk_imm_norm->vk.blake3, hk_imm_custom->vk.blake3,
                sizeof(hk_imm_norm->vk.blake3)) != 0);
   if (has_deferred_rgba4) {
      CHECK(memcmp(hk_imm_sep_custom->vk.blake3, hk_imm_sep_defer->vk.blake3,
                   sizeof(hk_imm_sep_custom->vk.blake3)) != 0);
   }

   /* Immutable native transparent-black sampler elides border emulation;
    * immutable custom-border sampler preserves border_source + mask. */
   {
      struct vk_descriptor_set_layout *l_norm[1] = {&hk_imm_norm->vk};
      struct vk_descriptor_set_layout *l_custom[1] = {&hk_imm_custom->vk};
      struct hk_api_shader *cs_imm_norm = compile_stage(
         &f->dev, MESA_SHADER_COMPUTE, build_combined_2d_cs(0), 1, l_norm);
      struct hk_api_shader *cs_imm_custom = compile_stage(
         &f->dev, MESA_SHADER_COMPUTE, build_combined_2d_cs(0), 1, l_custom);
      CHECK(cs_imm_norm->border_source == NULL &&
            cs_imm_norm->border_set_mask == 0);
      CHECK(cs_imm_custom->border_source != NULL &&
            cs_imm_custom->border_set_mask == BITFIELD_BIT(0));
      hk_api_shader_destroy(&f->dev.vk, &cs_imm_norm->vk, &f->dev.vk.alloc);
      hk_api_shader_destroy(&f->dev.vk, &cs_imm_custom->vk, &f->dev.vk.alloc);
   }

   VkDescriptorSetLayout push_layout = create_set_layout(
      &f->dev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT, 0, NULL);
   VkDescriptorSetLayout samp_ord_layout =
      create_set_layout(&f->dev, VK_DESCRIPTOR_TYPE_SAMPLER, 0, 0, NULL);

   VkDescriptorSetLayout embed_norm_layout = create_set_layout(
      &f->dev, VK_DESCRIPTOR_TYPE_SAMPLER,
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT |
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT,
      0, &normal_samp);
   VkDescriptorSetLayout embed_custom_layout = create_set_layout(
      &f->dev, VK_DESCRIPTOR_TYPE_SAMPLER,
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT |
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT,
      0, &custom_samp);
   VkDescriptorSetLayout embed_defer_layout = create_set_layout(
      &f->dev, VK_DESCRIPTOR_TYPE_SAMPLER,
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT |
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT,
      0, &defer_samp);
   VkDescriptorSetLayout desc_buf_layout = create_set_layout(
      &f->dev, VK_DESCRIPTOR_TYPE_SAMPLER,
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0, NULL);

   /* Embedded immutable samplers must NOT globally flag border_desc_buffer_used. */
   CHECK(p_atomic_read(&f->pdev.border_desc_buffer_used) == 0);

   const VkDescriptorPoolSize pool_sizes[3] = {
      {.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 16},
      {.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .descriptorCount = 16},
      {.type = VK_DESCRIPTOR_TYPE_SAMPLER, .descriptorCount = 16},
   };
   const VkDescriptorPoolCreateInfo pool_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
      .maxSets = 16,
      .poolSizeCount = 3,
      .pPoolSizes = pool_sizes,
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   CHECK(hk_CreateDescriptorPool(vk_dev, &pool_ci, NULL, &dpool) == VK_SUCCESS);

   VkDescriptorSetLayout alloc_layouts[6] = {
      ord_layout,        ord_layout,      ord_layout,
      imm_custom_layout, ord_layout,      samp_ord_layout,
   };
   VkDescriptorSet dsets[6] = {0};
   const VkDescriptorSetAllocateInfo alloc_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool,
      .descriptorSetCount = 6,
      .pSetLayouts = alloc_layouts,
   };
   CHECK(hk_AllocateDescriptorSets(vk_dev, &alloc_info, dsets) == VK_SUCCESS);
   struct hk_descriptor_set *set_norm = hk_descriptor_set_from_handle(dsets[0]);
   struct hk_descriptor_set *set_custom =
      hk_descriptor_set_from_handle(dsets[1]);
   struct hk_descriptor_set *set_copy = hk_descriptor_set_from_handle(dsets[2]);
   struct hk_descriptor_set *set_imm = hk_descriptor_set_from_handle(dsets[3]);
   struct hk_descriptor_set *set_tpl = hk_descriptor_set_from_handle(dsets[4]);
   struct hk_descriptor_set *set_defer =
      hk_descriptor_set_from_handle(dsets[5]);

   write_sampler_to_binding(&f->dev, dsets[0], 0,
                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                            normal_samp);
   write_sampler_to_binding(&f->dev, dsets[1], 0,
                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                            custom_samp);
   const VkCopyDescriptorSet copy_info = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = dsets[1],
      .srcBinding = 0,
      .dstSet = dsets[2],
      .dstBinding = 0,
      .descriptorCount = 1,
   };
   hk_UpdateDescriptorSets(vk_dev, 0, NULL, 1, &copy_info);

   const VkDescriptorUpdateTemplateEntry tpl_entry = {
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .offset = 0,
      .stride = sizeof(VkDescriptorImageInfo),
   };
   const VkDescriptorUpdateTemplateCreateInfo tpl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
      .descriptorUpdateEntryCount = 1,
      .pDescriptorUpdateEntries = &tpl_entry,
      .templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET,
      .descriptorSetLayout = ord_layout,
   };
   VkDescriptorUpdateTemplate tpl = VK_NULL_HANDLE;
   CHECK(vk_common_CreateDescriptorUpdateTemplate(vk_dev, &tpl_ci, NULL,
                                                  &tpl) == VK_SUCCESS);
   const VkDescriptorImageInfo tpl_img_custom = {
      .sampler = custom_samp,
      .imageView = VK_NULL_HANDLE,
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   hk_UpdateDescriptorSetWithTemplate(vk_dev, dsets[4], tpl, &tpl_img_custom);
   vk_common_DestroyDescriptorUpdateTemplate(vk_dev, tpl, NULL);

   write_sampler_to_binding(&f->dev, dsets[5], 0, VK_DESCRIPTOR_TYPE_SAMPLER,
                            defer_samp);

   CHECK(set_norm->border_sampler_flags == 0);
   CHECK(set_custom->border_sampler_flags == HK_BORDER_SAMPLER_CUSTOM);
   CHECK(set_copy->border_sampler_flags == HK_BORDER_SAMPLER_CUSTOM);
   CHECK(set_imm->border_sampler_flags == HK_BORDER_SAMPLER_CUSTOM);
   CHECK(set_tpl->border_sampler_flags == HK_BORDER_SAMPLER_CUSTOM);
   CHECK(set_defer->border_sampler_flags ==
         (has_deferred_rgba4 ? HK_BORDER_SAMPLER_DEFERRED_RGBA4
                             : HK_BORDER_SAMPLER_CUSTOM));

   VkPipelineLayout pl_two = create_pipeline_layout(&f->dev, 2, two_vk_layouts);
   VkPipelineLayout pl_push = create_pipeline_layout(&f->dev, 1, &push_layout);
   VkDescriptorSetLayout db_layouts[2] = {embed_norm_layout, desc_buf_layout};
   VkPipelineLayout pl_db = create_pipeline_layout(&f->dev, 2, db_layouts);
   VkPipelineLayout pl_embed_custom =
      create_pipeline_layout(&f->dev, 1, &embed_custom_layout);
   VkPipelineLayout pl_embed_defer =
      create_pipeline_layout(&f->dev, 1, &embed_defer_layout);

   /* 5. Compute dispatch selective promotion: cs_set1 samples ONLY set 1. */
   const VkDescriptorSet bind_s0_custom[2] = {dsets[1], dsets[0]};
   const VkBindDescriptorSetsInfo bind_info_0 = {
      .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .layout = pl_two,
      .firstSet = 0,
      .descriptorSetCount = 2,
      .pDescriptorSets = bind_s0_custom,
   };
   hk_CmdBindDescriptorSets2KHR(vk_cmd, &bind_info_0);
   CHECK(hk_descriptor_state_border_mask(&f->pdev,
                                         &f->cmd.state.cs.descriptors) ==
         BITFIELD_BIT(0));

   hk_cmd_bind_compute_shader(&f->cmd, cs_set1);
   hk_CmdDispatchBase(vk_cmd, 0, 0, 0, 1, 1, 1);
   CHECK(f->cmd.state.cs.shader == cs_set1);
   CHECK(!f->cmd.state.cs.shader->border_emulating);

   /* Bind custom border on set 1 (from vkCopyDescriptorSets!) -> promotes! */
   const VkDescriptorSet bind_s1_custom[2] = {dsets[0], dsets[2]};
   const VkBindDescriptorSetsInfo bind_info_1 = {
      .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .layout = pl_two,
      .firstSet = 0,
      .descriptorSetCount = 2,
      .pDescriptorSets = bind_s1_custom,
   };
   hk_CmdBindDescriptorSets2KHR(vk_cmd, &bind_info_1);
   CHECK(hk_descriptor_state_border_mask(&f->pdev,
                                         &f->cmd.state.cs.descriptors) ==
         BITFIELD_BIT(1));

   hk_CmdDispatchBase(vk_cmd, 0, 0, 0, 1, 1, 1);
   CHECK(f->cmd.state.cs.shader != cs_set1);
   CHECK(f->cmd.state.cs.shader->border_emulating);
   CHECK(cs_instrs(f->cmd.state.cs.shader) > lean_cs_instrs);

   /* 6. Graphics bind + FS2CS selective promotion: fs_set0 samples ONLY set 0. */
   hk_cmd_bind_graphics_shader(&f->cmd, MESA_SHADER_VERTEX, vs_plain);
   hk_cmd_bind_graphics_shader(&f->cmd, MESA_SHADER_FRAGMENT, fs_set0);
   CHECK(f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] == fs_set0);
   CHECK(!f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT]->border_emulating);
   CHECK(f->cmd.state.gfx.border_free_stages &
         BITFIELD_BIT(MESA_SHADER_FRAGMENT));

   const VkBindDescriptorSetsInfo gfx_bind_s1 = {
      .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .layout = pl_two,
      .firstSet = 0,
      .descriptorSetCount = 2,
      .pDescriptorSets = bind_s1_custom,
   };
   hk_CmdBindDescriptorSets2KHR(vk_cmd, &gfx_bind_s1);
   struct hk_shader *vs_s = NULL, *fs_s = NULL;
   CHECK(hk_fs2cs_get_bound_shaders(&f->cmd, &vs_s, &fs_s));
   CHECK(f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] == fs_set0);

   const VkBindDescriptorSetsInfo gfx_bind_s0 = {
      .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .layout = pl_two,
      .firstSet = 0,
      .descriptorSetCount = 2,
      .pDescriptorSets = bind_s0_custom,
   };
   hk_CmdBindDescriptorSets2KHR(vk_cmd, &gfx_bind_s0);
   CHECK(hk_fs2cs_get_bound_shaders(&f->cmd, &vs_s, &fs_s));
   CHECK(f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] != fs_set0);
   CHECK(f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT]->border_emulating);
   CHECK(f->cmd.state.gfx.shaders[MESA_SHADER_VERTEX] == vs_plain);

   /* 7. Push descriptors + hk_meta_begin/end save/restore. */
   const VkDescriptorImageInfo push_img_custom = {
      .sampler = custom_samp,
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkWriteDescriptorSet push_w_custom = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = &push_img_custom,
   };
   const VkPushDescriptorSetInfo push_info_custom = {
      .sType = VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_INFO,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .layout = pl_push,
      .set = 0,
      .descriptorWriteCount = 1,
      .pDescriptorWrites = &push_w_custom,
   };
   hk_CmdPushDescriptorSet2KHR(vk_cmd, &push_info_custom);
   CHECK(hk_descriptor_state_border_mask(&f->pdev,
                                         &f->cmd.state.cs.descriptors) &
         BITFIELD_BIT(0));

   struct hk_meta_save save = {0};
   hk_meta_begin(&f->cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
   const VkDescriptorImageInfo push_img_norm = {
      .sampler = normal_samp,
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkWriteDescriptorSet push_w_norm = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = &push_img_norm,
   };
   const VkPushDescriptorSetInfo push_info_norm = {
      .sType = VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_INFO,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .layout = pl_push,
      .set = 0,
      .descriptorWriteCount = 1,
      .pDescriptorWrites = &push_w_norm,
   };
   hk_CmdPushDescriptorSet2KHR(vk_cmd, &push_info_norm);
   CHECK(!(hk_descriptor_state_border_mask(&f->pdev,
                                           &f->cmd.state.cs.descriptors) &
           BITFIELD_BIT(0)));
   hk_meta_end(&f->cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
   CHECK(hk_descriptor_state_border_mask(&f->pdev,
                                         &f->cmd.state.cs.descriptors) &
         BITFIELD_BIT(0));
   CHECK(f->cmd.state.cs.descriptors.push[0]->border_sampler_flags ==
         HK_BORDER_SAMPLER_CUSTOM);

   /* 8. Embedded immutable samplers vs non-embedded descriptor buffers +
    *    deferred RGBA4 activation on has_rgba4_image 0->1. */
   const VkDescriptorBufferBindingInfoEXT buf_bind = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
      .address = UINT64_C(0x90000000),
      .usage = VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT,
   };
   hk_CmdBindDescriptorBuffersEXT(vk_cmd, 1, &buf_bind);
   const VkBindDescriptorBufferEmbeddedSamplersInfoEXT emb_norm = {
      .sType =
         VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_BUFFER_EMBEDDED_SAMPLERS_INFO_EXT,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .layout = pl_db,
      .set = 0,
   };
   hk_CmdBindDescriptorBufferEmbeddedSamplers2EXT(vk_cmd, &emb_norm);
   const uint32_t buf_idx = 0;
   const VkDeviceSize buf_off = 0;
   const VkSetDescriptorBufferOffsetsInfoEXT set_off = {
      .sType = VK_STRUCTURE_TYPE_SET_DESCRIPTOR_BUFFER_OFFSETS_INFO_EXT,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .layout = pl_db,
      .firstSet = 1,
      .setCount = 1,
      .pBufferIndices = &buf_idx,
      .pOffsets = &buf_off,
   };
   hk_CmdSetDescriptorBufferOffsets2EXT(vk_cmd, &set_off);
   CHECK(hk_descriptor_state_border_mask(&f->pdev,
                                         &f->cmd.state.cs.descriptors) == 0);

   const VkBindDescriptorBufferEmbeddedSamplersInfoEXT emb_custom = {
      .sType =
         VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_BUFFER_EMBEDDED_SAMPLERS_INFO_EXT,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .layout = pl_embed_custom,
      .set = 0,
   };
   hk_CmdBindDescriptorBufferEmbeddedSamplers2EXT(vk_cmd, &emb_custom);
   CHECK(p_atomic_read(&f->pdev.border_desc_buffer_used) == 0);
   CHECK(hk_descriptor_state_border_mask(&f->pdev,
                                         &f->cmd.state.cs.descriptors) ==
         BITFIELD_BIT(0));

   if (has_deferred_rgba4) {
      const VkBindDescriptorBufferEmbeddedSamplersInfoEXT emb_defer = {
         .sType =
            VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_BUFFER_EMBEDDED_SAMPLERS_INFO_EXT,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .layout = pl_embed_defer,
         .set = 0,
      };
      hk_CmdBindDescriptorBufferEmbeddedSamplers2EXT(vk_cmd, &emb_defer);
      CHECK(p_atomic_read(&f->pdev.has_rgba4_image) == 0);
      CHECK(hk_descriptor_state_border_mask(&f->pdev,
                                            &f->cmd.state.cs.descriptors) == 0);
      p_atomic_set(&f->pdev.has_rgba4_image, 1);
      CHECK(hk_descriptor_state_border_mask(&f->pdev,
                                            &f->cmd.state.cs.descriptors) ==
            BITFIELD_BIT(0));
      p_atomic_set(&f->pdev.has_rgba4_image, 0);
   }

   /* Rebind normal embedded sampler on set 0, then call hk_GetDescriptorEXT
    * with custom_samp: ONLY non-embedded set 1 triggers, NOT embedded set 0! */
   hk_CmdBindDescriptorBufferEmbeddedSamplers2EXT(vk_cmd, &emb_norm);
   uint8_t raw_desc[64] = {0};
   const VkDescriptorGetInfoEXT get_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_SAMPLER,
      .data.pSampler = &custom_samp,
   };
   hk_GetDescriptorEXT(vk_dev, &get_info, sizeof(raw_desc), raw_desc);
   CHECK(p_atomic_read(&f->pdev.border_desc_buffer_used) ==
         HK_BORDER_SAMPLER_CUSTOM);
   CHECK(hk_descriptor_state_border_mask(&f->pdev,
                                         &f->cmd.state.cs.descriptors) ==
         BITFIELD_BIT(1));

   /* 9. UAB submit-time lazy-twin patching (G17P), including O(1) gen skip and
    *    deferred RGBA4 activation when has_rgba4_image flips 0->1. */
   if (chip == AGX_CHIP_G17P) {
      hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
      p_atomic_set(&f->pdev.border_emulation, 1);
      p_atomic_set(&f->pdev.minmax_emulation, 0);
      p_atomic_set(&f->pdev.border_desc_buffer_used, 0);
      p_atomic_set(&f->pdev.has_rgba4_image, 0);

      VkDescriptorSetLayout uab_sep_layout = create_separate_set_layout(
         &f->dev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
         VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT, NULL);
      VkDescriptorSetLayout ord_sep_layout =
         create_separate_set_layout(&f->dev, 0, 0, NULL);
      struct vk_descriptor_set_layout *uab_layouts[1] = {
         vk_descriptor_set_layout_from_handle(uab_sep_layout),
      };
      VkPipelineLayout pl_uab =
         create_pipeline_layout(&f->dev, 1, &uab_sep_layout);
      VkPipelineLayout pl_ord_sep =
         create_pipeline_layout(&f->dev, 1, &ord_sep_layout);

      VkDescriptorSetLayout uab_alloc_layouts[4] = {
         uab_sep_layout, uab_sep_layout, uab_sep_layout, ord_sep_layout,
      };
      VkDescriptorSet uab_sets[4] = {0};
      const VkDescriptorSetAllocateInfo uab_ai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 4,
         .pSetLayouts = uab_alloc_layouts,
      };
      CHECK(hk_AllocateDescriptorSets(vk_dev, &uab_ai, uab_sets) == VK_SUCCESS);
      for (unsigned i = 0; i < 4; ++i) {
         write_sampler_to_binding(&f->dev, uab_sets[i], 1,
                                  VK_DESCRIPTOR_TYPE_SAMPLER, normal_samp);
      }

      struct hk_api_shader *uab_cs = compile_stage(
         &f->dev, MESA_SHADER_COMPUTE, build_separate_2d_cs(0), 1, uab_layouts);
      CHECK(uab_cs->late_desc_lazy_twin && uab_cs->border_source != NULL &&
            !uab_cs->border_emulating &&
            uab_cs->border_set_mask == BITFIELD_BIT(0));
      struct hk_shader *uab_s = hk_only_variant(uab_cs);
      CHECK(uab_s && uab_s->only_linked);

      hk_cmd_bind_compute_shader(&f->cmd, uab_cs);
      for (unsigned i = 0; i < 4; ++i) {
         const VkBindDescriptorSetsInfo bind_uab = {
            .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .layout = (i < 3) ? pl_uab : pl_ord_sep,
            .firstSet = 0,
            .descriptorSetCount = 1,
            .pDescriptorSets = &uab_sets[i],
         };
         hk_CmdBindDescriptorSets2KHR(vk_cmd, &bind_uab);
         hk_CmdDispatchBase(vk_cmd, 0, 0, 0, i + 1, 1, 1);
      }

      CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) == 4);
      struct hk_lazy_twin_site *sites =
         hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0);
      for (unsigned i = 0; i < 3; ++i) {
         CHECK(sites[i].border_scoped && sites[i].needs_border &&
               sites[i].border_uab_count == 1);
      }
      CHECK(sites[3].border_scoped && !sites[3].needs_border &&
            sites[3].border_uab_count == 0);

      uint64_t va0[4];
      for (unsigned i = 0; i < 4; ++i) {
         va0[i] = decode_agx3_cdm_program_va(sites[i].record);
         CHECK(va0[i] != 0);
      }

      struct vk_command_buffer *cmd_vk = &f->cmd.vk;
      const uint32_t gen0 = p_atomic_read(&f->cmd.pack_gen);

      /* Submit #1: border_emulation == 1, no UAB set has custom border ->
       * complete no-op and caches lazy_twin_border_checked_gen. */
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0);
      const uint32_t checked1 =
         p_atomic_read(&f->cmd.lazy_twin_border_checked_gen);
      CHECK(checked1 != 0);
      for (unsigned i = 0; i < 4; ++i)
         CHECK(decode_agx3_cdm_program_va(sites[i].record) == va0[i]);

      /* Update ONLY uab_sets[0] with custom_samp -> bumps border_desc_update_gen
       * and Submit #2 patches ONLY Site 0. */
      const uint32_t ugen_before =
         p_atomic_read(&f->pdev.border_desc_update_gen);
      write_sampler_to_binding(&f->dev, uab_sets[0], 1,
                               VK_DESCRIPTOR_TYPE_SAMPLER, custom_samp);
      CHECK(p_atomic_read(&f->pdev.border_desc_update_gen) == ugen_before + 1);
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 1);
      CHECK(sites[0].patched_border && !sites[1].patched_border &&
            !sites[2].patched_border);
      CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 0);
      const uint64_t va0_patched = decode_agx3_cdm_program_va(sites[0].record);
      CHECK(va0_patched != va0[0]);
      CHECK(decode_agx3_cdm_program_va(sites[1].record) == va0[1]);
      CHECK(decode_agx3_cdm_program_va(sites[2].record) == va0[2]);
      CHECK(decode_agx3_cdm_program_va(sites[3].record) == va0[3]);

      /* Idempotent repeat submit without descriptor changes. */
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 1);
      CHECK(p_atomic_read(&f->cmd.lazy_twin_border_checked_gen) != checked1);

      /* Update uab_sets[1] with deferred-RGBA4 sampler while
       * has_rgba4_image == 0 -> Submit #3 must leave Site 1 unpatched. */
      write_sampler_to_binding(&f->dev, uab_sets[1], 1,
                               VK_DESCRIPTOR_TYPE_SAMPLER, defer_samp);
      CHECK(hk_descriptor_set_from_handle(uab_sets[1])->border_sampler_flags ==
            HK_BORDER_SAMPLER_DEFERRED_RGBA4);
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 1);
      CHECK(!sites[1].patched_border);
      CHECK(decode_agx3_cdm_program_va(sites[1].record) == va0[1]);

      /* Flip has_rgba4_image 0->1 and bump border_desc_update_gen (matching
       * hk_image_view.c) -> Submit #4 patches ONLY Site 1! */
      __atomic_store_n(&f->pdev.has_rgba4_image, 1u, __ATOMIC_RELEASE);
      __atomic_fetch_add(&f->pdev.border_desc_update_gen, 1u, __ATOMIC_ACQ_REL);
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 2);
      CHECK(sites[1].patched_border && !sites[2].patched_border);
      CHECK(decode_agx3_cdm_program_va(sites[1].record) != va0[1]);
      CHECK(decode_agx3_cdm_program_va(sites[2].record) == va0[2]);
      CHECK(decode_agx3_cdm_program_va(sites[3].record) == va0[3]);
      CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 0);

      /* Finally update uab_sets[2] with custom_samp -> Submit #5 patches Site 2
       * and marks lazy_twin_patched_border == 1 while ordinary Site 3 stays
       * untouched. */
      write_sampler_to_binding(&f->dev, uab_sets[2], 1,
                               VK_DESCRIPTOR_TYPE_SAMPLER, custom_samp);
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 3);
      CHECK(sites[2].patched_border);
      CHECK(decode_agx3_cdm_program_va(sites[2].record) != va0[2]);
      CHECK(decode_agx3_cdm_program_va(sites[3].record) == va0[3]);
      CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);

      hk_api_shader_destroy(&f->dev.vk, &uab_cs->vk, &f->dev.vk.alloc);
      vk_common_DestroyPipelineLayout(vk_dev, pl_uab, NULL);
      vk_common_DestroyPipelineLayout(vk_dev, pl_ord_sep, NULL);
      vk_common_DestroyDescriptorSetLayout(vk_dev, uab_sep_layout, NULL);
      vk_common_DestroyDescriptorSetLayout(vk_dev, ord_sep_layout, NULL);
   }

   hk_api_shader_destroy(&f->dev.vk, &cs_ref_lean->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &cs_set1->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &vs_plain->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_set0->vk, &f->dev.vk.alloc);

   vk_common_DestroyPipelineLayout(vk_dev, pl_two, NULL);
   vk_common_DestroyPipelineLayout(vk_dev, pl_push, NULL);
   vk_common_DestroyPipelineLayout(vk_dev, pl_db, NULL);
   vk_common_DestroyPipelineLayout(vk_dev, pl_embed_custom, NULL);
   vk_common_DestroyPipelineLayout(vk_dev, pl_embed_defer, NULL);
   hk_DestroyDescriptorPool(vk_dev, dpool, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, ord_layout, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, imm_norm_layout, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, imm_custom_layout, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, imm_sep_custom_layout, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, imm_sep_defer_layout, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, push_layout, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, samp_ord_layout, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, embed_norm_layout, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, embed_custom_layout, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, embed_defer_layout, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, desc_buf_layout, NULL);
   hk_DestroySampler(vk_dev, normal_samp, NULL);
   hk_DestroySampler(vk_dev, custom_samp, NULL);
   hk_DestroySampler(vk_dev, defer_samp, NULL);

   fixture_finish(f);
   free(f);
}

static void
count_fs_nir_border_ops(const struct hk_api_shader *fs, uint32_t alt_iand_mask,
                        unsigned *txl_out, unsigned *alt_iand_out)
{
   const struct hk_shader *s = &fs->variants[0];
   CHECK(s->fs2cs_nir != NULL && s->fs2cs_nir_size > 0);
   nir_shader *nir = hk_deserialize_nested_nir(NULL, s->fs2cs_nir,
                                               s->fs2cs_nir_size,
                                               MESA_SHADER_FRAGMENT);
   CHECK(nir != NULL);

   unsigned txl = 0;
   unsigned alt_iand = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               if (nir_instr_as_tex(instr)->op == nir_texop_txl)
                  ++txl;
            } else if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_iand) {
                  for (unsigned k = 0; k < 2; ++k) {
                     if (nir_src_is_const(alu->src[k].src) &&
                         nir_src_as_uint(alu->src[k].src) == alt_iand_mask) {
                        ++alt_iand;
                        break;
                     }
                  }
               }
            }
         }
      }
   }

   ralloc_free(nir);
   *txl_out = txl;
   *alt_iand_out = alt_iand;
}

static void
test_deferred_rgba4_alt_elision(enum agx_chip chip)
{
   struct scoped_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);
   VkDevice vk_dev = hk_device_to_handle(&f->dev);
   const bool gen10 = agx_chip_gen10_deferred_border_sampler(chip);
   const uint32_t alt_mask =
      gen10 ? (0x8000u | HK_BORDER_CLAMP_1_ALT_BIT) : HK_BORDER_CLAMP_1_ALT_BIT;

   const VkClearColorValue custom_val = {.float32 = {0.25f, 0.5f, 0.75f, 1.0f}};
   VkSampler native_samp = create_border_sampler(
      &f->dev, VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, NULL,
      VK_FORMAT_UNDEFINED);
   VkSampler custom_samp = create_border_sampler(
      &f->dev, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT, &custom_val,
      VK_FORMAT_UNDEFINED);
   VkSampler defer_samp = create_border_sampler(
      &f->dev, VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, NULL, VK_FORMAT_UNDEFINED);

   CHECK(!hk_sampler_from_handle(native_samp)->has_border);
   CHECK(hk_sampler_from_handle(custom_samp)->has_border &&
         !hk_sampler_from_handle(custom_samp)->deferred_rgba4_border);
   CHECK(hk_sampler_from_handle(defer_samp)->has_border &&
         hk_sampler_from_handle(defer_samp)->deferred_rgba4_border);

   /* (a) COMBINED_IMAGE_SAMPLER (dynamic)
    * (b) SAMPLED_IMAGE + dynamic SAMPLER
    * (c) SAMPLED_IMAGE + immutable custom-border SAMPLER (!deferred_rgba4)
    * (d) SAMPLED_IMAGE + immutable deferred-RGBA4 SAMPLER (deferred_rgba4)
    * (e) SAMPLED_IMAGE + immutable native transparent-black SAMPLER */
   VkDescriptorSetLayout layout_a = create_set_layout(
      &f->dev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 0, 0, NULL);
   VkDescriptorSetLayout layout_b =
      create_separate_set_layout(&f->dev, 0, 0, NULL);
   VkDescriptorSetLayout layout_c =
      create_separate_set_layout(&f->dev, 0, 0, &custom_samp);
   VkDescriptorSetLayout layout_d =
      create_separate_set_layout(&f->dev, 0, 0, &defer_samp);
   VkDescriptorSetLayout layout_e =
      create_separate_set_layout(&f->dev, 0, 0, &native_samp);

   struct vk_descriptor_set_layout *vk_la[1] = {
      vk_descriptor_set_layout_from_handle(layout_a),
   };
   struct vk_descriptor_set_layout *vk_lb[1] = {
      vk_descriptor_set_layout_from_handle(layout_b),
   };
   struct vk_descriptor_set_layout *vk_lc[1] = {
      vk_descriptor_set_layout_from_handle(layout_c),
   };
   struct vk_descriptor_set_layout *vk_ld[1] = {
      vk_descriptor_set_layout_from_handle(layout_d),
   };
   struct vk_descriptor_set_layout *vk_le[1] = {
      vk_descriptor_set_layout_from_handle(layout_e),
   };

   /* Layouts (c), (d), and (e) differ only in immutable sampler border state
    * and MUST hash distinctly so shader caches never alias them. */
   CHECK(memcmp(vk_lc[0]->blake3, vk_ld[0]->blake3,
                sizeof(vk_lc[0]->blake3)) != 0);
   CHECK(memcmp(vk_lc[0]->blake3, vk_le[0]->blake3,
                sizeof(vk_lc[0]->blake3)) != 0);
   CHECK(memcmp(vk_ld[0]->blake3, vk_le[0]->blake3,
                sizeof(vk_ld[0]->blake3)) != 0);

   struct hk_api_shader *fs_a =
      compile_stage(&f->dev, MESA_SHADER_FRAGMENT, build_combined_2d_fs(0), 1,
                    vk_la);
   struct hk_api_shader *fs_b =
      compile_stage(&f->dev, MESA_SHADER_FRAGMENT, build_separate_2d_fs(0), 1,
                    vk_lb);
   struct hk_api_shader *fs_c =
      compile_stage(&f->dev, MESA_SHADER_FRAGMENT, build_separate_2d_fs(0), 1,
                    vk_lc);
   struct hk_api_shader *fs_d =
      compile_stage(&f->dev, MESA_SHADER_FRAGMENT, build_separate_2d_fs(0), 1,
                    vk_ld);
   struct hk_api_shader *fs_e =
      compile_stage(&f->dev, MESA_SHADER_FRAGMENT, build_separate_2d_fs(0), 1,
                    vk_le);

   CHECK(fs_a->border_source != NULL && fs_a->border_set_mask == BITFIELD_BIT(0));
   CHECK(fs_b->border_source != NULL && fs_b->border_set_mask == BITFIELD_BIT(0));
   CHECK(fs_c->border_source != NULL && fs_c->border_set_mask == BITFIELD_BIT(0));
   CHECK(fs_d->border_source != NULL && fs_d->border_set_mask == BITFIELD_BIT(0));
   CHECK(fs_e->border_source == NULL && fs_e->border_set_mask == 0);

   struct hk_api_shader *fs_twin_a = hk_border_twin(&f->dev, fs_a);
   struct hk_api_shader *fs_twin_b = hk_border_twin(&f->dev, fs_b);
   struct hk_api_shader *fs_twin_c = hk_border_twin(&f->dev, fs_c);
   struct hk_api_shader *fs_twin_d = hk_border_twin(&f->dev, fs_d);
   CHECK(fs_twin_a && fs_twin_b && fs_twin_c && fs_twin_d);

   unsigned txl = 0, alt_iand = 0;
   count_fs_nir_border_ops(fs_twin_a, alt_mask, &txl, &alt_iand);
   CHECK(txl == 2 && alt_iand == 0);

   count_fs_nir_border_ops(fs_twin_b, alt_mask, &txl, &alt_iand);
   CHECK(txl == (gen10 ? 2u : 3u) && alt_iand == 1);

   count_fs_nir_border_ops(fs_twin_c, alt_mask, &txl, &alt_iand);
   CHECK(txl == 2 && alt_iand == 0);

   count_fs_nir_border_ops(fs_twin_d, alt_mask, &txl, &alt_iand);
   CHECK(txl == (gen10 ? 2u : 3u) && alt_iand == 1);

   count_fs_nir_border_ops(fs_e, alt_mask, &txl, &alt_iand);
   CHECK(txl == 1 && alt_iand == 0);

   /* On Gen10, deferred RGBA4 alt-sampler selection is a uniform select
    * feeding the original sample, so the constant program (preamble) hoists it
    * out of main. On Gen9, it adds a conditional texture sample in main. */
   CHECK(shader_total_instrs(&fs_twin_b->variants[0]) >
         shader_total_instrs(&fs_twin_c->variants[0]));
   CHECK(shader_total_instrs(&fs_twin_d->variants[0]) >
         shader_total_instrs(&fs_twin_c->variants[0]));
   if (!gen10) {
      CHECK(fs_twin_b->variants[0].b.info.stats.instrs >
            fs_twin_c->variants[0].b.info.stats.instrs);
      CHECK(fs_twin_d->variants[0].b.info.stats.instrs >
            fs_twin_c->variants[0].b.info.stats.instrs);
   }

   /* Same compiled-size proof for compute border twins. */
   struct hk_api_shader *cs_b =
      compile_stage(&f->dev, MESA_SHADER_COMPUTE, build_separate_2d_cs(0), 1,
                    vk_lb);
   struct hk_api_shader *cs_c =
      compile_stage(&f->dev, MESA_SHADER_COMPUTE, build_separate_2d_cs(0), 1,
                    vk_lc);
   struct hk_api_shader *cs_d =
      compile_stage(&f->dev, MESA_SHADER_COMPUTE, build_separate_2d_cs(0), 1,
                    vk_ld);
   struct hk_api_shader *cs_e =
      compile_stage(&f->dev, MESA_SHADER_COMPUTE, build_separate_2d_cs(0), 1,
                    vk_le);
   CHECK(cs_b->border_source != NULL && cs_c->border_source != NULL &&
         cs_d->border_source != NULL && cs_e->border_source == NULL);

   struct hk_api_shader *cs_twin_b = hk_border_twin(&f->dev, cs_b);
   struct hk_api_shader *cs_twin_c = hk_border_twin(&f->dev, cs_c);
   struct hk_api_shader *cs_twin_d = hk_border_twin(&f->dev, cs_d);
   CHECK(cs_twin_b && cs_twin_c && cs_twin_d);
   CHECK(shader_total_instrs(hk_only_variant(cs_twin_b)) >
         shader_total_instrs(hk_only_variant(cs_twin_c)));
   CHECK(shader_total_instrs(hk_only_variant(cs_twin_d)) >
         shader_total_instrs(hk_only_variant(cs_twin_c)));
   if (!gen10) {
      CHECK(cs_instrs(cs_twin_b) > cs_instrs(cs_twin_c));
      CHECK(cs_instrs(cs_twin_d) > cs_instrs(cs_twin_c));
   }

   hk_api_shader_destroy(&f->dev.vk, &fs_a->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_b->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_c->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_d->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_e->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &cs_b->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &cs_c->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &cs_d->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &cs_e->vk, &f->dev.vk.alloc);

   vk_common_DestroyDescriptorSetLayout(vk_dev, layout_a, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, layout_b, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, layout_c, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, layout_d, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, layout_e, NULL);
   hk_DestroySampler(vk_dev, native_samp, NULL);
   hk_DestroySampler(vk_dev, custom_samp, NULL);
   hk_DestroySampler(vk_dev, defer_samp, NULL);

   fixture_finish(f);
   free(f);
}

static void
test_gen4_m3_deferred_rgba4_lod_bias_layout(void)
{
   struct scoped_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, AGX_CHIP_G15G);
   VkDevice vk_dev = hk_device_to_handle(&f->dev);

   CHECK(agx_chip_native_agx3(AGX_CHIP_G15G));
   CHECK(!agx_chip_sampler_has_lod_bias(AGX_CHIP_G15G));

   /* Standalone deferred FLOAT_OPAQUE_BLACK sampler with non-zero mipLodBias
    * on Gen4 native AGX3 (M3) must preserve software lod_bias_fp16 while
    * carrying the alternate OPAQUE_WHITE clamp-to-1 heap index in min_lod_fp16. */
   const VkSamplerCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .mipLodBias = -1.5f,
      .maxAnisotropy = 1.0f,
      .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
   };
   VkSampler samp = VK_NULL_HANDLE;
   CHECK(hk_CreateSampler(vk_dev, &ci, NULL, &samp) == VK_SUCCESS);
   struct hk_sampler *hs = hk_sampler_from_handle(samp);
   CHECK(hs->has_border && hs->deferred_rgba4_border);
   CHECK(hs->rgba4_clamp_1_hw != NULL && hs->rgba4_clamp_1_unbiased == NULL);
   CHECK(p_atomic_read(&f->pdev.has_rgba4_border_sampler) == 1);
   CHECK(p_atomic_read(&f->pdev.border_emulation) == 0);

   const uint16_t expected_bias = _mesa_float_to_half(-1.5f);
   CHECK(hs->lod_bias_fp16 == expected_bias);

   /* Verify descriptor bytes via hk_GetDescriptorEXT. */
   struct hk_sampled_image_descriptor raw = {0};
   const VkDescriptorGetInfoEXT get_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_SAMPLER,
      .data.pSampler = &samp,
   };
   hk_GetDescriptorEXT(vk_dev, &get_info, sizeof(raw), &raw);
   CHECK(raw.sw.sampler_index == hs->planes[0].hw->index);
   CHECK(raw.sw.clamp_0_sampler_index_or_negative ==
         (int16_t)(hs->planes[1].hw->index | HK_BORDER_CLAMP_1_ALT_BIT));
   CHECK(raw.sw.lod_bias_fp16 == expected_bias);
   CHECK(raw.sw.min_lod_fp16 == hs->rgba4_clamp_1_hw->index);

   /* Verify descriptor bytes via hk_UpdateDescriptorSets into a real set. */
   VkDescriptorSetLayout sep_layout =
      create_separate_set_layout(&f->dev, 0, 0, NULL);
   const VkDescriptorPoolSize pool_sizes[2] = {
      {.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .descriptorCount = 2},
      {.type = VK_DESCRIPTOR_TYPE_SAMPLER, .descriptorCount = 2},
   };
   const VkDescriptorPoolCreateInfo pool_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 2,
      .poolSizeCount = 2,
      .pPoolSizes = pool_sizes,
   };
   VkDescriptorPool pool = VK_NULL_HANDLE;
   CHECK(hk_CreateDescriptorPool(vk_dev, &pool_ci, NULL, &pool) == VK_SUCCESS);
   VkDescriptorSet set = VK_NULL_HANDLE;
   const VkDescriptorSetAllocateInfo set_ai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &sep_layout,
   };
   CHECK(hk_AllocateDescriptorSets(vk_dev, &set_ai, &set) == VK_SUCCESS);
   write_sampler_to_binding(&f->dev, set, 1, VK_DESCRIPTOR_TYPE_SAMPLER, samp);
   struct hk_descriptor_set *hset = hk_descriptor_set_from_handle(set);
   const struct hk_descriptor_set_layout *hlayout = hset->layout;
   CHECK(hlayout->sampler_lod_bias_in_desc);
   struct hk_sampled_image_descriptor set_desc = {0};
   memcpy(&set_desc, (const uint8_t *)hset->mapped_ptr + hlayout->binding[1].offset,
          sizeof(set_desc));
   CHECK(set_desc.sw.sampler_index == hs->planes[0].hw->index);
   CHECK(set_desc.sw.clamp_0_sampler_index_or_negative ==
         (int16_t)(hs->planes[1].hw->index | HK_BORDER_CLAMP_1_ALT_BIT));
   CHECK(set_desc.sw.lod_bias_fp16 == expected_bias);
   CHECK(set_desc.sw.min_lod_fp16 == hs->rgba4_clamp_1_hw->index);

   /* Verify border+lod-bias twin lowering on M3 reads native.min_lod for the
    * deferred alt sampler while preserving native.lod_bias loads for Gen4 bias. */
   p_atomic_set(&f->pdev.has_rgba4_image, 1);
   p_atomic_set(&f->pdev.border_emulation, 1);
   struct vk_descriptor_set_layout *vk_layouts[1] = {
      vk_descriptor_set_layout_from_handle(sep_layout),
   };
   struct hk_api_shader *fs = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT, build_separate_2d_fs(0), 1, vk_layouts);
   CHECK(fs->border_source != NULL && fs->lod_bias_emulating);
   struct hk_api_shader *fs_twin = hk_border_twin(&f->dev, fs);
   CHECK(fs_twin && fs_twin != fs && fs_twin->border_emulating);
   unsigned txl = 0, alt_iand = 0;
   count_fs_nir_border_ops(fs_twin, HK_BORDER_CLAMP_1_ALT_BIT, &txl, &alt_iand);
   CHECK(txl == 3 && alt_iand == 1);

   /* Verify hk_nir_lower_descriptors() reads native.min_lod for
    * HK_TEXTURE_FLAG_CLAMP_TO_1_ALT when sampler_has_lod_bias == false (M3),
    * versus native.lod_bias when sampler_has_lod_bias == true (M4/A18 Pro). */
   const struct hk_sampled_image_descriptor_layout native9 =
      hk_sampled_image_descriptor_layout(9);
   for (unsigned has_hw_bias = 0; has_hw_bias < 2; ++has_hw_bias) {
      nir_shader *s = build_separate_2d_fs(0);
      nir_foreach_function_impl(impl, s) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_tex) {
                  nir_instr_as_tex(instr)->backend_flags |=
                     HK_TEXTURE_FLAG_CLAMP_TO_1_ALT;
               }
            }
         }
      }
      CHECK(hk_nir_lower_descriptors(s, &f->dev.vk.robustness_state, 1,
                                     vk_layouts, false, false, 0, false,
                                     has_hw_bias != 0, false, false, false,
                                     false, false));
      nir_opt_constant_folding(s);
      const uint64_t want_off =
         hlayout->binding[1].offset +
         (has_hw_bias ? native9.lod_bias : native9.min_lod);
      const uint64_t other_off =
         hlayout->binding[1].offset +
         (has_hw_bias ? native9.min_lod : native9.lod_bias);
      bool saw_want = false, saw_other = false;
      nir_foreach_function_impl(impl, s) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_load_global_constant_offset ||
                   intr->def.bit_size != 16 ||
                   !nir_src_is_const(intr->src[1]))
                  continue;
               const uint64_t off = nir_src_as_uint(intr->src[1]);
               if (off == want_off)
                  saw_want = true;
               if (off == other_off)
                  saw_other = true;
            }
         }
      }
      CHECK(saw_want && !saw_other);
      ralloc_free(s);
   }

   hk_api_shader_destroy(&f->dev.vk, &fs->vk, &f->dev.vk.alloc);
   hk_DestroyDescriptorPool(vk_dev, pool, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, sep_layout, NULL);
   hk_DestroySampler(vk_dev, samp, NULL);
   fixture_finish(f);
   free(f);
}

int
main(void)
{
   test_unused_invalid_border_color();
   test_fold_custom_border_color_and_sampler_creation();
   test_gen4_m3_deferred_rgba4_lod_bias_layout();
   test_chip_scoped_custom_border(AGX_CHIP_G13G);
   test_chip_scoped_custom_border(AGX_CHIP_G15G);
   test_chip_scoped_custom_border(AGX_CHIP_G17P);
   test_chip_scoped_custom_border(AGX_CHIP_G17S);
   test_deferred_rgba4_alt_elision(AGX_CHIP_G15G);
   test_deferred_rgba4_alt_elision(AGX_CHIP_G17P);
   test_deferred_rgba4_alt_elision(AGX_CHIP_G17S);
   return 0;
}
