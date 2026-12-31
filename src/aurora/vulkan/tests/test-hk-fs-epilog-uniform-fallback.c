/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify AGX3 fragment epilog uniform placement when main-shader uniforms
 * leave no room for relocated eMRT spill-table or blend-constant uniforms:
 *
 *  1. Spilled MRTs (6 RTs including integer RT5 R32G32B32A32_UINT) + blend
 *     constants + saturated main FS uniforms (push_count 502..512):
 *     hk_fill_fast_link_key_fs() succeeds (never VK_ERROR_FEATURE_NOT_PRESENT),
 *     places emrt_heap_base in the free halves 8..11 gap, sets
 *     blend_const_from_root = true, compiles both the monolithic FS path and
 *     the split-epilog fallback (when g17p_mono_nir == NULL), and emits
 *     disjoint Ioto uniform ranges with ROOT + SPILLED_RTS and no BLEND_CONST.
 *  2. Spilled MRTs without blend constants on HAL300 chips (G17G, G17S, G18G)
 *     when push_count is 253..512: places emrt_heap_base = 8 (<= 252 hardware
 *     limit for imgwci) while preserving relocated placement when push_count
 *     leaves room below 252.
 *  3. Non-spilling shaders with indexed or combined sampler pointers occupying
 *     halves 0..7 + blend constants + saturated push_count (505..512) + 6 RTs
 *     (including integer RT5) or 1 RT: falls back cleanly to root-table blend
 *     constants for both monolithic and split linking with disjoint Ioto ranges.
 *  4. Dynamic blend constants (vkCmdSetBlendConstants): root-backed linked FS
 *     never uses hk_agx3_try_blend_const_only_fs_program(), and
 *     hk_root_matches_for_fragment() detects changes to draw.blend_constant[].
 *  5. Non-NULL fragment prolog (partial sample_mask) combined with
 *     blend_const_from_root succeeds for both monolithic and split linking.
 *  6. Classic AGX2 chips (G13G, G14G) remain on the standard ABI with
 *     blend_const_from_root == false.
 *  7. A fragment shader with ray queries on the M5's intersector has the heap
 *     pointers in halves 40..47, above the query state. The spill table and
 *     the blend constants stay clear of both, however few uniforms the main
 *     shader has.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_device.h"
#include "aurora/vulkan/hk_cmd_buffer.h"
#include "aurora/vulkan/hk_cmd_pool.h"
#include "aurora/vulkan/hk_descriptor_set.h"
#include "aurora/vulkan/hk_descriptor_set_layout.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_image_view.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_nir_vertex_preamble.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/hash_table.h"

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

static void
free_fake_bos(void)
{
   for (unsigned i = 0; i < fake_bo_next; ++i) {
      free(fake_bos[i].data);
      fake_bos[i].data = NULL;
   }
   fake_bo_next = 0;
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
   slot->bo.flags = flags;
   p_atomic_set(&slot->bo.refcnt, 2);
   return &slot->bo;
}

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);
VkResult __wrap_hk_device_ensure_geometry_heap(struct hk_device *dev);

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

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   (void)bo;
}

VkResult
__wrap_hk_device_ensure_geometry_heap(struct hk_device *dev)
{
   (void)dev;
   return VK_SUCCESS;
}

struct test_fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct hk_cs gfx_cs;
   struct agx_bo *sampler_bo;
   struct agx_bo *ioto_bo;
   struct agx_bo *main_bo;
   struct agx_bo *root_bo;
   struct agx_bo *usc_bo;
   struct agx_bo *vdm_bo;
};

static void
fixture_init(struct test_fixture *f, enum agx_chip chip)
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
   if (agx_chip_is_agx3d(chip)) {
      f->pdev.dev.params.features |= DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES |
                                     DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH;
   }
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
   f->dev.dev = f->pdev.dev;
   simple_mtx_init(&f->dev.dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&f->dev.dev.bo_mmap_lock, mtx_plain);
   simple_mtx_init(&f->dev.scratch.lock, mtx_plain);
   agx_scratch_init(&f->dev.dev, &f->dev.scratch.vs);
   agx_scratch_init(&f->dev.dev, &f->dev.scratch.fs);
   agx_scratch_init(&f->dev.dev, &f->dev.scratch.cs);
   simple_mtx_init(&f->dev.lazy_twin_patch_lock, mtx_plain);
   u_rwlock_init(&f->dev.host_alias.patch_lock);
   CHECK(hk_init_internal_shaders(&f->dev.prolog_epilog) == VK_SUCCESS);
   hk_cmd_pending_init(&f->dev);

   f->sampler_bo = alloc_fake_bo(&f->dev.dev, 4096, AGX_BO_LOW_VA);
   f->dev.sampled_images.base_va = UINT64_C(0x71000000);
   f->dev.samplers.table.bo = f->sampler_bo;
   f->dev.samplers.table.alloc = 16;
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
   util_dynarray_init(&f->cmd.lazy_twin_bos, NULL);
   util_dynarray_init(&f->cmd.lazy_twin_border_uab_sets, NULL);
   util_dynarray_init(&f->cmd.lazy_twin_minmax_uab_sets, NULL);

   f->ioto_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->main_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->root_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->usc_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->vdm_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);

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

   f->gfx_cs.cmd = &f->cmd;
   f->gfx_cs.type = HK_CS_VDM;
   f->gfx_cs.start = f->vdm_bo->_map;
   f->gfx_cs.current = f->vdm_bo->_map;
   f->gfx_cs.end = (uint8_t *)f->vdm_bo->_map + f->vdm_bo->size;
   f->gfx_cs.chunk.cpu = f->vdm_bo->_map;
   f->gfx_cs.chunk.gpu = f->vdm_bo->va->addr;
   util_dynarray_init(&f->gfx_cs.render_resources, NULL);
   list_addtail(&f->gfx_cs.node, &f->cmd.control_streams);
   f->cmd.current_cs.gfx = &f->gfx_cs;
}

static void
fixture_finish(struct test_fixture *f)
{
   hk_cmd_pending_finish(&f->dev);
   hk_destroy_internal_shaders(&f->dev, &f->dev.prolog_epilog, true);
   agx_scratch_fini(&f->dev.scratch.vs);
   agx_scratch_fini(&f->dev.scratch.fs);
   agx_scratch_fini(&f->dev.scratch.cs);
   util_dynarray_fini(&f->gfx_cs.render_resources);
   hk_gfx_free_caches(&f->cmd.state.gfx);
   util_dynarray_fini(&f->cmd.large_bos);
   util_dynarray_fini(&f->cmd.alias_sites);
   util_dynarray_fini(&f->cmd.sparse_sites);
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   free(f->cmd.lazy_twin_sites.chunks);
   util_dynarray_fini(&f->cmd.lazy_twin_bos);
   util_dynarray_fini(&f->cmd.lazy_twin_border_uab_sets);
   util_dynarray_fini(&f->cmd.lazy_twin_minmax_uab_sets);
   free_fake_bos();
}

static struct hk_descriptor_set_layout *
create_sampler_layout(struct hk_physical_device *pdev)
{
   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   CHECK(layout);
   vk_object_base_init(NULL, &layout->vk.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
   layout->descriptor_generation = agx_chip_descriptor_generation(pdev->dev.chip);
   layout->native_sampler_indices = agx_chip_agx3_path(pdev->dev.chip);
   layout->binding_count = 1;
   uint32_t stride = 0, alignment = 0;
   hk_descriptor_stride_align_for_type(
      pdev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, NULL, &stride,
      &alignment);
   CHECK(stride > 0 && alignment > 0);
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .array_size = 1,
      .offset = 0,
      .stride = stride,
   };
   layout->non_variable_descriptor_buffer_size = stride;
   layout->max_buffer_size = stride;
   return layout;
}

static nir_shader *
build_simple_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "epilog_fallback_vs");
   b.shader->info.internal = false;

   nir_variable *pos =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "pos");
   pos->data.location = VARYING_SLOT_POS;

   nir_variable *uv =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec2_type(), "uv");
   uv->data.location = VARYING_SLOT_VAR0;

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *f = nir_fmul_imm(&b, nir_u2f32(&b, vid), 0.25f);
   nir_store_var(&b, pos, nir_vec4(&b, f, f, nir_imm_float(&b, 0.0f),
                                   nir_imm_float(&b, 1.0f)), 0xf);
   nir_store_var(&b, uv, nir_vec2(&b, f, f), 0x3);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

/* Build a fragment shader writing `rt_count` render targets (with optional
 * sampled 2D texture fetch and optional integer RT5 output). */
static nir_shader *
build_mrt_fs(const char *name, unsigned rt_count, bool int_rt5,
             bool with_sampler)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.internal = false;

   nir_variable *in_uv =
      nir_variable_create(b.shader, nir_var_shader_in, glsl_vec2_type(), "uv");
   in_uv->data.location = VARYING_SLOT_VAR0;
   in_uv->data.interpolation = INTERP_MODE_SMOOTH;
   nir_def *uv = nir_load_var(&b, in_uv);

   nir_def *col;
   if (with_sampler) {
      nir_variable *tex = nir_variable_create(
         b.shader, nir_var_uniform,
         glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
         "tex0");
      tex->data.descriptor_set = 0;
      tex->data.binding = 0;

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
      col = &txl->def;
   } else {
      nir_def *push = nir_load_push_constant(&b, 4, 32, nir_imm_int(&b, 0),
                                             .base = 0, .range = 16);
      col = nir_fadd(&b, push,
                     nir_vec4(&b, nir_channel(&b, uv, 0),
                              nir_channel(&b, uv, 1), nir_imm_float(&b, 0.5f),
                              nir_imm_float(&b, 1.0f)));
   }

   for (unsigned rt = 0; rt < rt_count; ++rt) {
      const bool is_uint = int_rt5 && rt == 5;
      nir_variable *out = nir_variable_create(
         b.shader, nir_var_shader_out,
         is_uint ? glsl_uvec4_type() : glsl_vec4_type(), "rt");
      out->data.location = FRAG_RESULT_DATA0 + rt;
      nir_def *val = is_uint ? nir_f2u32(&b, col) : col;
      nir_store_var(&b, out, val, 0xf);
   }
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static struct hk_api_shader *
compile_stage(struct hk_device *dev, mesa_shader_stage stage, nir_shader *nir,
              uint32_t set_count, struct vk_descriptor_set_layout **layouts)
{
   struct vk_shader_compile_info info = {
      .stage = stage,
      .next_stage_mask =
         stage == MESA_SHADER_VERTEX ? VK_SHADER_STAGE_FRAGMENT_BIT : 0,
      .nir = nir,
      .set_layout_count = set_count,
      .set_layouts = layouts,
      .robustness = &vk_robustness_disabled,
   };
   struct vk_features feats = {0};
   struct hk_api_shader *api = NULL;
   CHECK(hk_compile_shader(dev, &info, NULL, &feats, &dev->vk.alloc, &api) ==
         VK_SUCCESS);
   CHECK(api != NULL);
   return api;
}

static struct agx_tilebuffer_layout
build_mrt_tilebuffer(enum agx_chip chip, unsigned rt_count, unsigned samples,
                     bool int_rt5, bool force_resident)
{
   const bool g18_raw32 =
      agx_chip_is_agx3d(chip) && force_resident && int_rt5 && rt_count >= 2 &&
      samples == 1;
   enum pipe_format formats[HK_MAX_RTS];
   for (unsigned rt = 0; rt < HK_MAX_RTS; ++rt) {
      if (int_rt5 && rt == 5)
         formats[rt] = PIPE_FORMAT_R32G32B32A32_UINT;
      else if (force_resident && !g18_raw32)
         formats[rt] = PIPE_FORMAT_R8G8B8A8_UNORM;
      else
         formats[rt] = PIPE_FORMAT_R32G32B32A32_FLOAT;
   }

   struct agx_tilebuffer_layout tib;
   if (agx_chip_is_agx3d(chip)) {
      if (g18_raw32) {
         tib = agx_build_tilebuffer_layout_resident(formats, rt_count, samples,
                                                    false, 128, 131072, 1024, 0);
      } else if (samples == 1 &&
                 agx_g18g_native_mixed_layered_tile_bytes(
                    formats, rt_count, samples, false, false)) {
         tib = agx_build_tilebuffer_layout_g18_mixed_layered(formats, rt_count,
                                                             false);
      } else if (samples > 1) {
         tib = agx_build_tilebuffer_layout_resident(formats, rt_count, samples,
                                                    false, 48, 98304, 2048, 0);
      } else {
         tib = agx_build_tilebuffer_layout_resident(formats, rt_count, samples,
                                                    false, 64, 65536, 2048, 0);
      }
   } else if (agx_chip_hal300_path(chip)) {
      tib = agx_build_tilebuffer_layout_resident(
         formats, rt_count, samples, false, AGX_MAX_RENDER_TARGETS * 16, 65536,
         2048, 0);
   } else if (agx_chip_agx3_path(chip)) {
      tib = agx_build_tilebuffer_layout_with_limits_resident(
         formats, rt_count, samples, false, AGX_G17P_MAX_BYTES_PER_SAMPLE,
         AGX_NATIVE_TILE_BUFFER_BYTES, 2048, 0);
   } else {
      tib = agx_build_tilebuffer_layout(formats, rt_count, samples, false);
   }

   /* Single-sample 6-RT passes fit in native 32/64 KiB tile buffers unless
    * forced to rt0-resident spilling (e.g. mixed-tile / EMRT fallback). */
   if (!force_resident && !agx_tilebuffer_spills(&tib) &&
       agx_chip_agx3_path(chip)) {
      tib = agx_build_tilebuffer_layout_rt0_resident(
         formats, rt_count, samples,
         agx_chip_hal300_path(chip) ? 65536 : AGX_NATIVE_TILE_BUFFER_BYTES,
         2048);
   }
   return tib;
}

static void
check_disjoint_ranges(const struct agx3_ioto_uniform_range *ranges,
                      size_t count)
{
   for (size_t i = 0; i < count; ++i) {
      CHECK(ranges[i].size_halfs > 0);
      CHECK((uint32_t)ranges[i].start_halfs + ranges[i].size_halfs <= 512);
      for (size_t j = i + 1; j < count; ++j) {
         const uint32_t a0 = ranges[i].start_halfs;
         const uint32_t a1 = a0 + ranges[i].size_halfs;
         const uint32_t b0 = ranges[j].start_halfs;
         const uint32_t b1 = b0 + ranges[j].size_halfs;
         if (a0 < b1 && b0 < a1) {
            fprintf(stderr,
                    "FAIL: overlapping uniform ranges [%u..%u) and [%u..%u)\n",
                    a0, a1, b0, b1);
            abort();
         }
      }
   }
}

static void
setup_render_state(struct test_fixture *f, enum agx_chip chip,
                   struct hk_image_view *rt, unsigned rt_count,
                   unsigned samples, bool int_rt5, bool force_resident,
                   bool blend_const, uint32_t sample_mask)
{
   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   struct vk_dynamic_graphics_state *dyn = &f->cmd.vk.dynamic_graphics_state;
   struct hk_shader *hw_vs =
      &gfx->shaders[MESA_SHADER_VERTEX]->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs =
      hk_fs_variant(gfx->shaders[MESA_SHADER_FRAGMENT], samples);

   gfx->topology = AGX_PRIMITIVE_TRIANGLES;
   gfx->object_type = AGX_OBJECT_TYPE_TRIANGLE;
   agx_assign_uvs(&gfx->linked_varyings, &hw_vs->info.uvs,
                  fs->info.fs.interp.flat |
                     BITFIELD64_BIT(AGX_LINE_STIPPLE_SLOT),
                  fs->info.fs.interp.linear);
   gfx->linked_varyings_vs = hw_vs;
   gfx->linked_varyings_flat = fs->info.fs.interp.flat;
   gfx->linked_varyings_linear = fs->info.fs.interp.linear;

   gfx->render.tilebuffer =
      build_mrt_tilebuffer(chip, rt_count, samples, int_rt5, force_resident);
   gfx->render.g17p_rt0_layout_supported = true;
   gfx->render.color_att_count = rt_count;
   const uint32_t all_rts = BITFIELD_MASK(rt_count);
   gfx->render.active_color_mask = all_rts;
   gfx->effective_fragment_pass_type = AGX_PASS_TYPE_OPAQUE;

   dyn->ms.rasterization_samples = samples;
   dyn->ms.sample_mask = sample_mask;
   dyn->cb.attachment_count = rt_count;
   dyn->cb.color_write_enables = all_rts;
   dyn->cb.blend_constants[0] = 0.25f;
   dyn->cb.blend_constants[1] = 0.50f;
   dyn->cb.blend_constants[2] = 0.75f;
   dyn->cb.blend_constants[3] = 1.00f;

   for (unsigned i = 0; i < ARRAY_SIZE(dyn->cal.color_map); ++i)
      dyn->cal.color_map[i] = i < rt_count ? i : MESA_VK_ATTACHMENT_UNUSED;

   const bool g18_raw32 =
      agx_chip_is_agx3d(chip) && force_resident && int_rt5 && rt_count >= 2 &&
      samples == 1;
   for (unsigned i = 0; i < rt_count; ++i) {
      const bool is_uint = int_rt5 && i == 5;
      gfx->render.color_att[i].iview = rt;
      gfx->render.color_att[i].vk_format =
         is_uint ? VK_FORMAT_R32G32B32A32_UINT
         : (force_resident && !g18_raw32) ? VK_FORMAT_R8G8B8A8_UNORM
                                          : VK_FORMAT_R32G32B32A32_SFLOAT;
      const bool enable_blend = blend_const && !is_uint;
      dyn->cb.attachments[i] = (struct vk_color_blend_attachment_state){
         .blend_enable = enable_blend,
         .src_color_blend_factor = enable_blend ? VK_BLEND_FACTOR_CONSTANT_COLOR
                                                : VK_BLEND_FACTOR_ONE,
         .src_alpha_blend_factor = enable_blend ? VK_BLEND_FACTOR_CONSTANT_ALPHA
                                                : VK_BLEND_FACTOR_ONE,
         .dst_color_blend_factor = VK_BLEND_FACTOR_ONE,
         .dst_alpha_blend_factor = VK_BLEND_FACTOR_ONE,
         .color_blend_op = VK_BLEND_OP_ADD,
         .alpha_blend_op = VK_BLEND_OP_ADD,
         .write_mask = 0xf,
      };
   }

   memcpy(gfx->descriptors.root.draw.blend_constant, dyn->cb.blend_constants,
          sizeof(gfx->descriptors.root.draw.blend_constant));
}

static void
clear_linked_cache(struct hk_shader *fs)
{
   if (fs->linked.ht)
      _mesa_hash_table_clear(fs->linked.ht, NULL);
}

static void
verify_ioto_ranges(struct test_fixture *f, struct hk_shader *fs,
                   struct hk_linked_shader *linked, bool expect_spilled,
                   uint16_t expect_emrt_base, bool expect_root,
                   bool expect_blend_const)
{
   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   hk_root_mark_dirty(&gfx->descriptors);
   gfx->root =
      hk_cmd_buffer_upload_root(&f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gfx->root != 0);
   hk_root_mark_clean(&gfx->descriptors);

   struct hk_shader *src = hk_linked_shader_source(fs, linked);
   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   size_t count = 0;
   CHECK(hk_g17p_graphics_uniform_ranges(&f->cmd, src, linked, gfx->root,
                                         ranges, &count, sources));
   CHECK(count > 0 && count <= HK_AGX3_G17P_GRAPHICS_MAX_RANGES);
   check_disjoint_ranges(ranges, count);

   bool saw_spilled = false;
   bool saw_root = false;
   bool saw_blend = false;
   for (size_t i = 0; i < count; ++i) {
      if (sources[i] == HK_IOTO_RANGE_SOURCE_SPILLED_RTS) {
         saw_spilled = true;
         CHECK(ranges[i].start_halfs == expect_emrt_base);
         CHECK(ranges[i].size_halfs == 4);
      } else if (sources[i] == HK_IOTO_RANGE_SOURCE_ROOT) {
         saw_root = true;
         CHECK(ranges[i].start_halfs == AGX_ABI_FUNI_ROOT);
      } else if (sources[i] == HK_IOTO_RANGE_SOURCE_BLEND_CONST) {
         saw_blend = true;
      }
   }

   CHECK(saw_spilled == expect_spilled);
   if (expect_root)
      CHECK(saw_root);
   CHECK(saw_blend == expect_blend_const);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
}

/* Case 1: Spilled MRTs (6 RTs including RT5 R32G32B32A32_UINT) + constant blend
 * + saturated main FS uniforms (push_count 502..512). Covers both monolithic
 * FS compilation and split-epilog fallback when g17p_mono_nir == NULL. */
static void
test_native_spills_saturated_uniforms(enum agx_chip chip, unsigned samples)
{
   struct test_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   const unsigned rt_count = 6;
   const uint32_t all_samples = BITFIELD_MASK(samples);

   struct hk_api_shader *vs_api =
      compile_stage(&f->dev, MESA_SHADER_VERTEX, build_simple_vs(), 0, NULL);
   struct hk_api_shader *fs_api = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT,
      build_mrt_fs("spilled_6rt_uint5", rt_count, true, false), 0, NULL);
   CHECK(hk_fs_build_sample_variant(&f->dev, fs_api, samples) == VK_SUCCESS);

   struct hk_shader *hw_vs = &vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = hk_fs_variant(fs_api, samples);
   CHECK(fs != NULL);
   CHECK(fs->info.agx3_root_uniform == AGX_ABI_FUNI_ROOT);

   struct hk_image_view *rt = calloc(1, sizeof(*rt));
   CHECK(rt);
   rt->planes[0].emrt_pbe_valid = true;
   rt->planes[0].emrt_read_heap_index = 1;

   f->cmd.state.gfx.shaders[MESA_SHADER_VERTEX] = vs_api;
   f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_api;
   setup_render_state(f, chip, rt, rt_count, samples, true, false, true,
                      all_samples);
   CHECK(agx_tilebuffer_spills(&f->cmd.state.gfx.render.tilebuffer));

   const unsigned saved_push = fs->b.info.push_count;
   const uint16_t saturated[] = {502, 504, 506, 508, 512};

   for (unsigned i = 0; i < ARRAY_SIZE(saturated); ++i) {
      fs->b.info.push_count = saturated[i];
      /* At 502..504, moving emrt_heap_base into the halves 8..11 gap leaves
       * room for uniform-backed blend constants at 502/504. Above 504, fewer
       * than 8 uniform halves remain and blend constants fall back to root. */
      const bool expect_root_blend = saturated[i] > 504;

      /* 1a. Monolithic path (g17p_mono_nir != NULL). */
      clear_linked_cache(fs);
      struct hk_fast_link_key_fs key;
      CHECK(hk_fill_fast_link_key_fs(&f->cmd, fs, hw_vs, &key, true));
      CHECK(key.epilog.native_spills);
      CHECK(key.epilog.emrt_heap_base == 8);
      CHECK(key.epilog.blend_const_from_root == expect_root_blend);
      CHECK(key.epilog.blend_constant_base ==
            (expect_root_blend ? 0 : saturated[i]));
      CHECK(key.epilog.blend_const_root_B ==
            (expect_root_blend ? hk_root_descriptor_offset(draw.blend_constant)
                               : 0));
      CHECK(key.epilog.link.loc_written == BITFIELD_MASK(rt_count));

      struct hk_linked_shader *mono = hk_get_fast_linked(&f->dev, fs, &key);
      CHECK(mono != NULL);
      CHECK(mono->g17p_blend_const_from_root == expect_root_blend);
      CHECK(!expect_root_blend || mono->g17p_prolog_uses_root);
      CHECK(mono->g17p_emrt_heap_base == 8);
      CHECK(mono->g17p_blend_constant_base ==
            (expect_root_blend ? 0 : saturated[i]));
      CHECK(mono->b.bo != NULL && mono->b.size > 0);
      f->cmd.state.gfx.linked[MESA_SHADER_FRAGMENT] = mono;
      verify_ioto_ranges(f, fs, mono, true, 8, expect_root_blend,
                         !expect_root_blend);
      CHECK(hk_upload_usc_words(&f->cmd, fs, mono) != 0);
      CHECK(!vk_command_buffer_has_error(&f->cmd.vk));

      /* 1b. Split-epilog fallback when g17p_mono_nir == NULL (e.g. GPL). */
      void *saved_mono_nir = fs->g17p_mono_nir;
      fs->g17p_mono_nir = NULL;
      clear_linked_cache(fs);
      struct hk_linked_shader *split = hk_get_fast_linked(&f->dev, fs, &key);
      fs->g17p_mono_nir = saved_mono_nir;
      CHECK(split != NULL);
      CHECK(split->g17p_blend_const_from_root == expect_root_blend);
      CHECK(!expect_root_blend || split->g17p_prolog_uses_root);
      CHECK(split->g17p_emrt_heap_base == 8);
      CHECK(split->g17p_blend_constant_base ==
            (expect_root_blend ? 0 : saturated[i]));
      CHECK(split->b.bo != NULL && split->b.size > 0);
      f->cmd.state.gfx.linked[MESA_SHADER_FRAGMENT] = split;
      verify_ioto_ranges(f, fs, split, true, 8, expect_root_blend,
                         !expect_root_blend);
      CHECK(hk_upload_usc_words(&f->cmd, fs, split) != 0);
      CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   }

   /* Case 4 (dynamic blend constants) on the root-backed linked shader. */
   fs->b.info.push_count = 508;
   clear_linked_cache(fs);
   struct hk_fast_link_key_fs dyn_key;
   CHECK(hk_fill_fast_link_key_fs(&f->cmd, fs, hw_vs, &dyn_key, true));
   struct hk_linked_shader *dyn_linked =
      hk_get_fast_linked(&f->dev, fs, &dyn_key);
   CHECK(dyn_linked && dyn_linked->g17p_blend_const_from_root);

   f->cmd.state.gfx.linked[MESA_SHADER_FRAGMENT] = dyn_linked;
   verify_ioto_ranges(f, fs, dyn_linked, true, 8, true, false);
   CHECK(hk_upload_usc_words(&f->cmd, fs, dyn_linked) != 0);
   /* Mutate blend constants and mark only BLEND_CONST dirty: the bypass must
    * decline so the caller uploads a fresh fragment root table. */
   f->cmd.state.gfx.descriptors.root.draw.blend_constant[0] = 0.875f;
   f->cmd.state.gfx.descriptors.root_change.dirty_mask =
      HK_ROOT_DIRTY_BLEND_CONST;
   f->cmd.state.gfx.descriptors.root_change.blend_const_launched = false;
   CHECK(hk_agx3_try_blend_const_only_fs_program(&f->cmd, fs, dyn_linked,
                                                 hw_vs) == 0);

   struct hk_root_descriptor_table root_a = f->cmd.state.gfx.descriptors.root;
   struct hk_root_descriptor_table root_b = root_a;
   const size_t root_sz = sizeof(root_a);
   CHECK(hk_root_matches_for_fragment(&root_a, root_sz, &root_b, root_sz));
   for (unsigned ch = 0; ch < 4; ++ch) {
      root_b = root_a;
      root_b.draw.blend_constant[ch] += 0.125f;
      CHECK(!hk_root_matches_for_fragment(&root_a, root_sz, &root_b, root_sz));
   }

   /* Case 5: Non-NULL prolog (discard rect + partial sample mask) +
    * blend_const_from_root. */
   if (samples > 1) {
      f->cmd.vk.dynamic_graphics_state.ms.sample_mask = 0x3;
      f->cmd.vk.dynamic_graphics_state.dr.enable = true;
      f->cmd.vk.dynamic_graphics_state.dr.rectangle_count = 1;
      clear_linked_cache(fs);
      struct hk_fast_link_key_fs prolog_key;
      CHECK(hk_fill_fast_link_key_fs(&f->cmd, fs, hw_vs, &prolog_key, true));
      CHECK(prolog_key.epilog.blend_const_from_root);
      CHECK(prolog_key.prolog.discard_rects == 1);
      CHECK(prolog_key.prolog.api_sample_mask == 0x3 ||
            prolog_key.epilog.defer_api_sample_mask);
      struct hk_linked_shader *prolog_mono =
         hk_get_fast_linked(&f->dev, fs, &prolog_key);
      CHECK(prolog_mono && prolog_mono->g17p_blend_const_from_root &&
            prolog_mono->g17p_prolog_uses_root);
      f->cmd.state.gfx.linked[MESA_SHADER_FRAGMENT] = prolog_mono;
      verify_ioto_ranges(f, fs, prolog_mono, true, 8, true, false);
      CHECK(hk_upload_usc_words(&f->cmd, fs, prolog_mono) != 0);
      f->cmd.vk.dynamic_graphics_state.dr.enable = false;
      f->cmd.vk.dynamic_graphics_state.dr.rectangle_count = 0;
   }

   fs->b.info.push_count = saved_push;
   free(rt);
   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   fixture_finish(f);
   free(f);
}

/* Case 2: HAL300 (M5/G18G) native_spills without blend constants must keep
 * emrt_heap_base <= 252 when push_count is 253..512, while still using
 * relocated placement above push_count when push_count fits <= 248. */
static void
test_hal300_emrt_252_cap(enum agx_chip chip)
{
   struct test_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   const unsigned rt_count = 6;
   const unsigned samples = 4;
   struct hk_api_shader *vs_api =
      compile_stage(&f->dev, MESA_SHADER_VERTEX, build_simple_vs(), 0, NULL);
   struct hk_api_shader *fs_api = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT,
      build_mrt_fs("spilled_hal300_cap", rt_count, true, false), 0, NULL);
   CHECK(hk_fs_build_sample_variant(&f->dev, fs_api, samples) == VK_SUCCESS);

   struct hk_shader *hw_vs = &vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = hk_fs_variant(fs_api, samples);
   CHECK(fs != NULL);

   struct hk_image_view *rt = calloc(1, sizeof(*rt));
   CHECK(rt);
   rt->planes[0].emrt_pbe_valid = true;
   rt->planes[0].emrt_read_heap_index = 1;

   f->cmd.state.gfx.shaders[MESA_SHADER_VERTEX] = vs_api;
   f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_api;
   setup_render_state(f, chip, rt, rt_count, samples, true, false, false,
                      BITFIELD_MASK(samples));
   CHECK(agx_tilebuffer_spills(&f->cmd.state.gfx.render.tilebuffer));

   const unsigned saved_push = fs->b.info.push_count;

   /* Low push_count: relocated above main uniforms (<= 252). */
   CHECK(saved_push <= 248);
   clear_linked_cache(fs);
   struct hk_fast_link_key_fs low_key;
   CHECK(hk_fill_fast_link_key_fs(&f->cmd, fs, hw_vs, &low_key, true));
   CHECK(low_key.epilog.native_spills);
   CHECK(!low_key.epilog.blend_const_from_root);
   CHECK(low_key.epilog.emrt_heap_base >= saved_push &&
         low_key.epilog.emrt_heap_base <= 252);

   /* High push_count (253..512): must use halves 8..11 (<= 252 hardware cap). */
   const uint16_t high_counts[] = {253, 256, 300, 506, 512};
   for (unsigned i = 0; i < ARRAY_SIZE(high_counts); ++i) {
      fs->b.info.push_count = high_counts[i];
      clear_linked_cache(fs);
      struct hk_fast_link_key_fs key;
      CHECK(hk_fill_fast_link_key_fs(&f->cmd, fs, hw_vs, &key, true));
      CHECK(key.epilog.native_spills);
      CHECK(!key.epilog.blend_const_from_root);
      CHECK(key.epilog.emrt_heap_base == 8);

      struct hk_linked_shader *linked = hk_get_fast_linked(&f->dev, fs, &key);
      CHECK(linked != NULL && linked->g17p_emrt_heap_base == 8);
      CHECK(!linked->g17p_blend_const_from_root);
      CHECK(linked->b.bo != NULL && linked->b.size > 0);
      f->cmd.state.gfx.linked[MESA_SHADER_FRAGMENT] = linked;
      verify_ioto_ranges(f, fs, linked, true, 8, false, false);
   }

   fs->b.info.push_count = saved_push;
   free(rt);
   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   fixture_finish(f);
   free(f);
}

/* Case 3: Non-spilling sampled FS (halves 0..7 occupied by indexed or combined
 * sampler heap pointers) + blend constants + saturated push_count (505..512).
 * Tests both 1 RT and 6 RTs including integer RT5. */
static void
test_sampler_saturated_blend_constants(enum agx_chip chip, unsigned rt_count,
                                       bool int_rt5, bool use_combined)
{
   struct test_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   struct hk_descriptor_set_layout *layout = create_sampler_layout(&f->pdev);
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};

   struct hk_api_shader *vs_api =
      compile_stage(&f->dev, MESA_SHADER_VERTEX, build_simple_vs(), 0, NULL);
   struct hk_api_shader *fs_api = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT,
      build_mrt_fs("sampled_saturated_blend", rt_count, int_rt5, !use_combined),
      use_combined ? 0 : 1, use_combined ? NULL : layouts);
   CHECK(hk_fs_build_sample_variant(&f->dev, fs_api, 1) == VK_SUCCESS);

   struct hk_shader *hw_vs = &vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = hk_fs_variant(fs_api, 1);
   CHECK(fs != NULL);

   /* Prepare set 0 descriptor data so combined-sampler range emission also
    * validates end-to-end when exercising agx3_combined_sampler_valid. */
   struct agx_bo *set_bo = alloc_fake_bo(&f->dev.dev, 4096, AGX_BO_LOW_VA);
   struct hk_descriptor_set set0 = {
      .layout = layout,
      .addr = set_bo->va->addr,
      .mapped_ptr = set_bo->_map,
      .size = 4096,
   };
   f->cmd.state.gfx.descriptors.sets[0] = &set0;
   f->cmd.state.gfx.descriptors.root.sets[0] = set_bo->va->addr;

   const bool saved_combined = fs->info.agx3_combined_sampler_valid;
   const bool saved_indexed = fs->info.agx3_indexed_sampler_valid;
   const uint8_t saved_set_count = fs->info.set_count;
   const unsigned saved_push = fs->b.info.push_count;

   if (use_combined) {
      fs->info.agx3_combined_sampler_valid = true;
      fs->info.agx3_indexed_sampler_valid = false;
      fs->info.set_count = 0;
      fs->info.agx3_combined_sampler.texture_offset_B = 0;
      fs->info.agx3_combined_sampler.sampler_index_offset_B = 32;
   } else {
      fs->info.agx3_combined_sampler_valid = false;
      fs->info.agx3_indexed_sampler_valid = true;
   }

   struct hk_image_view *rt = calloc(1, sizeof(*rt));
   CHECK(rt);
   f->cmd.state.gfx.shaders[MESA_SHADER_VERTEX] = vs_api;
   f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_api;
   setup_render_state(f, chip, rt, rt_count, 1, int_rt5, true, true, 0x1);
   CHECK(!agx_tilebuffer_spills(&f->cmd.state.gfx.render.tilebuffer));

   const uint16_t saturated[] = {505, 506, 512};
   for (unsigned i = 0; i < ARRAY_SIZE(saturated); ++i) {
      fs->b.info.push_count = saturated[i];

      /* 3a. Monolithic path. */
      clear_linked_cache(fs);
      struct hk_fast_link_key_fs key;
      CHECK(hk_fill_fast_link_key_fs(&f->cmd, fs, hw_vs, &key, true));
      CHECK(!key.epilog.native_spills);
      CHECK(key.epilog.blend_const_from_root);
      CHECK(key.epilog.blend_constant_base == 0);
      CHECK(key.epilog.blend_const_root_B ==
            hk_root_descriptor_offset(draw.blend_constant));

      struct hk_linked_shader *mono = hk_get_fast_linked(&f->dev, fs, &key);
      CHECK(mono != NULL);
      CHECK(mono->g17p_blend_const_from_root);
      CHECK(mono->g17p_prolog_uses_root);
      CHECK(mono->b.bo != NULL && mono->b.size > 0);
      f->cmd.state.gfx.linked[MESA_SHADER_FRAGMENT] = mono;
      verify_ioto_ranges(f, fs, mono, false, 0, true, false);
      CHECK(hk_upload_usc_words(&f->cmd, fs, mono) != 0);
      CHECK(!vk_command_buffer_has_error(&f->cmd.vk));

      /* 3b. Split fallback when g17p_mono_nir == NULL. */
      void *saved_mono_nir = fs->g17p_mono_nir;
      fs->g17p_mono_nir = NULL;
      clear_linked_cache(fs);
      struct hk_linked_shader *split = hk_get_fast_linked(&f->dev, fs, &key);
      fs->g17p_mono_nir = saved_mono_nir;
      CHECK(split != NULL);
      CHECK(split->g17p_blend_const_from_root);
      CHECK(split->g17p_prolog_uses_root);
      CHECK(split->b.bo != NULL && split->b.size > 0);
      f->cmd.state.gfx.linked[MESA_SHADER_FRAGMENT] = split;
      verify_ioto_ranges(f, fs, split, false, 0, true, false);
   }

   fs->info.agx3_combined_sampler_valid = saved_combined;
   fs->info.agx3_indexed_sampler_valid = saved_indexed;
   fs->info.set_count = saved_set_count;
   fs->b.info.push_count = saved_push;

   free(rt);
   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   free(layout);
   fixture_finish(f);
   free(f);
}

/* Case 6: Classic AGX2 chips keep standard blend constant ABI untouched. */
static void
test_classic_agx2_unaffected(enum agx_chip chip)
{
   struct test_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   struct hk_api_shader *vs_api =
      compile_stage(&f->dev, MESA_SHADER_VERTEX, build_simple_vs(), 0, NULL);
   struct hk_api_shader *fs_api = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT,
      build_mrt_fs("agx2_blend_const", 6, true, false), 0, NULL);
   CHECK(hk_fs_build_sample_variant(&f->dev, fs_api, 1) == VK_SUCCESS);

   struct hk_shader *hw_vs = &vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = hk_fs_variant(fs_api, 1);
   CHECK(fs != NULL);

   struct hk_image_view *rt = calloc(1, sizeof(*rt));
   CHECK(rt);
   f->cmd.state.gfx.shaders[MESA_SHADER_VERTEX] = vs_api;
   f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_api;
   setup_render_state(f, chip, rt, 6, 1, true, true, true, 0x1);

   struct hk_fast_link_key_fs key;
   CHECK(hk_fill_fast_link_key_fs(&f->cmd, fs, hw_vs, &key, true));
   CHECK(!key.epilog.blend_const_from_root);
   CHECK(key.epilog.blend_const_root_B == 0);
   CHECK(key.epilog.blend_constant_base == 0);

   struct hk_linked_shader *linked = hk_get_fast_linked(&f->dev, fs, &key);
   CHECK(linked != NULL);
   CHECK(!linked->g17p_blend_const_from_root);
   CHECK(linked->b.bo != NULL && linked->b.size > 0);

   free(rt);
   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   fixture_finish(f);
   free(f);
}

/* The smallest fragment shader with a ray query: constant ray, constant
 * acceleration structure, no descriptor and no push constant. */
static nir_shader *
build_ray_fs(unsigned rt_count)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "minimal_ray_query");
   b.shader->info.internal = false;
   nir_variable *var =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q");
   var->data.ray_query = true;
   b.shader->info.ray_queries = 1;

   nir_def *rq = &nir_build_deref_var(&b, var)->def;
   nir_rq_initialize(&b, rq, nir_imm_int64(&b, 0x100000), nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0xff), nir_imm_vec3(&b, 0, 0, -1),
                     nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                     nir_imm_float(&b, 10));
   nir_rq_proceed(&b, 1, rq);
   nir_def *t = nir_rq_load(&b, 1, 32, rq,
                            .ray_query_value =
                               nir_ray_query_value_intersection_t,
                            .committed = true);
   for (unsigned rt = 0; rt < rt_count; ++rt) {
      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "rt");
      out->data.location = FRAG_RESULT_DATA0 + rt;
      nir_store_var(&b, out, nir_replicate(&b, t, 4), 0xf);
   }
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

enum ray_epilog {
   RAY_SPILLS,
   RAY_SPILLS_BLEND_CONST,
   RAY_COMBINED_SAMPLER_BLEND_CONST,
   RAY_INDEXED_SAMPLER_BLEND_CONST,
   RAY_EPILOG_COUNT,
};

/* Case 7: M5 ray queries. The query state is at 0..39 and the heap pointers at
 * 40..47, so nothing that only the epilog reads may start below 48. */
static void
test_m5_ray_query_uniforms(enum agx_chip chip, enum ray_epilog mode)
{
   const bool spills = mode <= RAY_SPILLS_BLEND_CONST;
   const bool blend_const = mode != RAY_SPILLS;
   const unsigned rt_count = spills ? 6 : 1;
   const unsigned heaps_end =
      HK_NATIVE_QUERY_STATE_HALFS + AGX_G17P_TXF_ROOT_HALFS;

   struct test_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);
   f->dev.dev.params.features |= DRM_ASAHI_FEATURE_RAY_QUERY_RESOURCES |
                                 DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   f->dev.m5_native_as = true;
   f->dev.m5_rt.enabled = true;
   f->dev.m5_rt.scs_layout = 0x0123456789abcdefull;
   f->dev.m5_rt.layout.cliques = 64;
   f->dev.m5_rt.layout.levels = 1;
   f->dev.m5_rt.layout.user_B = 32;
   f->dev.m5_rt.layout.driver_B = 256;
   f->dev.m5_rt.stacks_end = 0x10000;
   f->dev.m5_rt.driver_end = 0x20000;
   f->dev.m5_rt.user_start = 0x30000;
   f->dev.m5_rt.as_table_uniform =
      alloc_fake_bo(&f->dev.dev, 4096, AGX_BO_LOW_VA);
   f->dev.m5_as_table_va =
      alloc_fake_bo(&f->dev.dev, 4096, AGX_BO_LOW_VA)->va;
   CHECK(hk_m5_fragment_rq(&f->dev));

   struct hk_api_shader *vs_api =
      compile_stage(&f->dev, MESA_SHADER_VERTEX, build_simple_vs(), 0, NULL);
   struct hk_api_shader *fs_api = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT, build_ray_fs(rt_count), 0, NULL);
   CHECK(hk_fs_build_sample_variant(&f->dev, fs_api, 1) == VK_SUCCESS);

   struct hk_shader *hw_vs = &vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = hk_fs_variant(fs_api, 1);
   CHECK(fs != NULL);

   /* What the compiler reserves is above the heap pointers already. */
   CHECK(fs->info.agx3_gen1_fragment_rq);
   CHECK(fs->info.agx3_root_uniform ==
         HK_NATIVE_QUERY_STATE_HALFS + AGX_ABI_FUNI_ROOT);
   CHECK(fs->b.info.push_count >= fs->info.agx3_root_uniform + 4);

   struct hk_descriptor_set_layout *layout = create_sampler_layout(&f->pdev);
   struct agx_bo *set_bo = alloc_fake_bo(&f->dev.dev, 4096, AGX_BO_LOW_VA);
   struct hk_descriptor_set set0 = {
      .layout = layout,
      .addr = set_bo->va->addr,
      .mapped_ptr = set_bo->_map,
      .size = 4096,
   };
   f->cmd.state.gfx.descriptors.sets[0] = &set0;
   f->cmd.state.gfx.descriptors.root.sets[0] = set_bo->va->addr;

   const bool saved_combined = fs->info.agx3_combined_sampler_valid;
   const bool saved_indexed = fs->info.agx3_indexed_sampler_valid;
   fs->info.agx3_combined_sampler_valid =
      mode == RAY_COMBINED_SAMPLER_BLEND_CONST;
   fs->info.agx3_indexed_sampler_valid =
      mode == RAY_INDEXED_SAMPLER_BLEND_CONST;
   fs->info.agx3_combined_sampler.texture_offset_B = 0;
   fs->info.agx3_combined_sampler.sampler_index_offset_B = 32;

   struct hk_image_view *rt = calloc(1, sizeof(*rt));
   CHECK(rt);
   rt->planes[0].emrt_pbe_valid = true;
   rt->planes[0].emrt_read_heap_index = 1;
   f->cmd.state.gfx.shaders[MESA_SHADER_VERTEX] = vs_api;
   f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_api;
   setup_render_state(f, chip, rt, rt_count, 1, false, !spills, blend_const,
                      0x1);
   CHECK(agx_tilebuffer_spills(&f->cmd.state.gfx.render.tilebuffer) == spills);

   /* The driver's own limit, for counts below what the compiler reserves. */
   const unsigned saved_push = fs->b.info.push_count;
   const unsigned saved_rodata = fs->b.info.rodata.size_16;
   const uint16_t counts[] = {0, 36, 37, 38, 40, 44, 47, 48, 49};
   struct hk_fast_link_key_fs key;
   fs->b.info.rodata.size_16 = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(counts); ++i) {
      fs->b.info.push_count = counts[i];
      const unsigned end = MAX2(heaps_end, ALIGN_POT(counts[i], 2));

      CHECK(hk_fill_fast_link_key_fs(&f->cmd, fs, hw_vs, &key, true));
      CHECK(key.epilog.native_spills == spills);
      CHECK(!key.epilog.blend_const_from_root);
      if (spills)
         CHECK(key.epilog.emrt_heap_base == ALIGN_POT(end, 4));
      if (blend_const)
         CHECK(key.epilog.blend_constant_base ==
               (spills ? key.epilog.emrt_heap_base + 4 : end));
   }
   fs->b.info.push_count = saved_push;
   fs->b.info.rodata.size_16 = saved_rodata;

   /* Every range that the draw publishes, with the shader as compiled. A
    * discard rectangle gives it a prolog that reads the root pointer where the
    * fragment ABI has it, next to the one of the main part. */
   struct vk_dynamic_graphics_state *dyn = &f->cmd.vk.dynamic_graphics_state;
   for (unsigned prolog = 0; prolog < 2; ++prolog) {
      dyn->dr.enable = prolog;
      dyn->dr.rectangle_count = prolog;
      clear_linked_cache(fs);
      CHECK(hk_fill_fast_link_key_fs(&f->cmd, fs, hw_vs, &key, true));
      CHECK(key.prolog.discard_rects == prolog);
      struct hk_linked_shader *linked = hk_get_fast_linked(&f->dev, fs, &key);
      CHECK(linked != NULL);
      CHECK(linked->g17p_prolog_uses_root == prolog);
      f->cmd.state.gfx.linked[MESA_SHADER_FRAGMENT] = linked;
      hk_root_mark_dirty(&f->cmd.state.gfx.descriptors);
      f->cmd.state.gfx.root =
         hk_cmd_buffer_upload_root(&f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(f->cmd.state.gfx.root != 0);
      hk_root_mark_clean(&f->cmd.state.gfx.descriptors);

      struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
      uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
      size_t count = 0;
      CHECK(hk_g17p_graphics_uniform_ranges(
         &f->cmd, hk_linked_shader_source(fs, linked), linked,
         f->cmd.state.gfx.root, ranges, &count, sources));
      check_disjoint_ranges(ranges, count);

      bool query = false, heaps = false, table = false, blend = false;
      unsigned prolog_root = 0;
      for (size_t i = 0; i < count; ++i) {
         query |= ranges[i].address ==
                  f->dev.m5_rt.as_table_uniform->va->addr;
         heaps |= ranges[i].start_halfs == HK_NATIVE_QUERY_STATE_HALFS &&
                  ranges[i].size_halfs == AGX_G17P_TXF_ROOT_HALFS;
         table |= sources[i] == HK_IOTO_RANGE_SOURCE_SPILLED_RTS;
         blend |= sources[i] == HK_IOTO_RANGE_SOURCE_BLEND_CONST;
         prolog_root += sources[i] == HK_IOTO_RANGE_SOURCE_ROOT &&
                        ranges[i].start_halfs == AGX_ABI_FUNI_ROOT;
      }
      CHECK(query);
      CHECK(heaps);
      CHECK(table == spills);
      CHECK(blend == blend_const);
      CHECK(prolog_root == prolog);
   }
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));

   fs->info.agx3_combined_sampler_valid = saved_combined;
   fs->info.agx3_indexed_sampler_valid = saved_indexed;
   free(rt);
   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   free(layout);
   fixture_finish(f);
   free(f);
}

int
main(void)
{
   const enum agx_chip agx3_chips[] = {
      AGX_CHIP_G17P,
      AGX_CHIP_G17G,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(agx3_chips); ++i) {
      const enum agx_chip chip = agx3_chips[i];
      test_native_spills_saturated_uniforms(chip, 1);
      test_native_spills_saturated_uniforms(chip, 4);
      if (agx_chip_hal300_path(chip))
         test_hal300_emrt_252_cap(chip);
      test_sampler_saturated_blend_constants(chip, 1, false, false);
      test_sampler_saturated_blend_constants(chip, 1, false, true);
      test_sampler_saturated_blend_constants(chip, 6, true, false);
      if (agx_chip_g17_m5(chip) && !agx_chip_is_agx3d(chip)) {
         for (unsigned mode = 0; mode < RAY_EPILOG_COUNT; ++mode)
            test_m5_ray_query_uniforms(chip, mode);
      }
      fprintf(stderr, "chip %u: epilog uniform fallback checks OK\n", chip);
   }

   const enum agx_chip agx2_chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G14G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(agx2_chips); ++i) {
      test_classic_agx2_unaffected(agx2_chips[i]);
      fprintf(stderr, "chip %u: classic AGX2 blend constant check OK\n",
              agx2_chips[i]);
   }

   return 0;
}
