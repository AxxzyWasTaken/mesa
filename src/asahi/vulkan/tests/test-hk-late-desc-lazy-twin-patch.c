/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify late-sampled-descriptor (UPDATE_AFTER_BIND / VK_EXT_descriptor_buffer)
 * lazy custom-border and image-view minLod twin compilation plus submit-time
 * command-buffer patching across AGX2 (G14G), native AGX3 (G17P), and M5 (G17S):
 *
 *  1. Before any custom-border sampler or minLod > base image view exists,
 *     late-descriptor CS/VS/FS shaders compile the fast non-emulating twin
 *     (late_desc_lazy_twin == true, zero border/minLod instruction bloat).
 *  2. Recording direct + indirect compute dispatches (including G17P fast
 *     direct-dispatch inline path) BEFORE flipping border_emulation /
 *     min_lod_emulation_mask records exact CDM patch sites; submit-time
 *     hk_submit_patch_lazy_twin_sites() is a no-op until a flag flips, then
 *     cleanly patches every recorded CDM record to the emulating twin's new
 *     program VA / USC address while preserving indirect mode/address words.
 *  3. Simultaneous-use double submit is idempotent (no second patch / pack_gen
 *     bump), and incremental border -> border+minLod upgrades patch cleanly.
 *  4. Graphics VS (AGX2_VDM_VS, AGX3_VDM_VS) and FS (LEGACY_PPP_FS,
 *     HAL200_PPP_FS, HAL300_PPP_FS) patch sites upgrade cleanly on flip.
 *  5. Edge cases: alias_host_wait (vkCmdWaitEvents) eager full patch,
 *     hk_cs_merge_cdm_until() CDM patch-site relocation, and
 *     hk_api_shader_destroy() refcount safety (zero UAF).
 */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asahi/compiler/agx_compile.h"
#include "asahi/lib/agx3_compute_program_core.h"
#include "asahi/lib/agx_device.h"
#include "asahi/lib/agx_ppp_hal200_graphics_core.h"
#include "asahi/lib/agx_ppp_hal300_graphics_core.h"
#include "asahi/lib/agx_vdm_state_core.h"
#include "asahi/vulkan/hk_cmd_buffer.h"
#include "asahi/vulkan/hk_cmd_pool.h"
#include "asahi/vulkan/hk_descriptor_set_layout.h"
#include "asahi/vulkan/hk_device.h"
#include "asahi/vulkan/hk_entrypoints.h"
#include "asahi/vulkan/hk_instance.h"
#include "asahi/vulkan/hk_nir_lower_image_view_min_lod.h"
#include "asahi/vulkan/hk_physical_device.h"
#include "asahi/vulkan/hk_queue.h"
#include "asahi/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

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

static struct fake_bo_slot fake_bos[512];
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
   /* Keep LOW_VA / USC BOs within 32-bit offset from shader_base so both AGX2
    * agx_usc_addr() and AGX3 48-bit Ioto VAs stay valid. */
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
   /* Hold a fixture reference until free_fake_bos() releases storage. */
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

static struct hk_descriptor_set_layout *
create_late_sampler_layout(struct hk_physical_device *pdev,
                           VkDescriptorSetLayoutCreateFlags set_flags,
                           VkDescriptorBindingFlags binding_flags)
{
   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   CHECK(layout);
   vk_object_base_init(NULL, &layout->vk.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
   uint32_t stride = 0, alignment = 0;
   hk_descriptor_stride_align_for_type(
      pdev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, NULL, &stride,
      &alignment);
   CHECK(stride > 0);
   layout->vk.flags = set_flags;
   layout->descriptor_generation = agx_chip_descriptor_generation(pdev->dev.chip);
   layout->binding_count = 1;
   layout->non_variable_descriptor_buffer_size = stride;
   layout->max_buffer_size = stride;
   layout->has_update_after_bind = binding_flags != 0;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .flags = binding_flags,
      .array_size = 1,
      .offset = 0,
      .stride = stride,
   };
   return layout;
}

static nir_shader *
build_sampled_2d_compute_shader_wg(uint16_t wg_x, uint16_t wg_y, uint16_t wg_z)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "late desc lazy twin cs");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = wg_x;
   b.shader->info.workgroup_size[1] = wg_y;
   b.shader->info.workgroup_size[2] = wg_z;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "combined_sampler");
   tex->data.descriptor_set = 0;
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
build_sampled_2d_compute_shader(void)
{
   return build_sampled_2d_compute_shader_wg(32, 1, 1);
}

static nir_shader *
build_sampled_2d_vertex_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "late desc lazy twin vs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "vs_sampler");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_variable *pos =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "pos");
   pos->data.location = VARYING_SLOT_POS;

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *uv = nir_fmul_imm(&b, nir_u2f32(&b, nir_vec2(&b, vid, vid)), 0.125f);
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

   nir_store_var(&b, pos, &txl->def, 0xf);
   return b.shader;
}

static nir_shader *
build_sampled_2d_fragment_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "late desc lazy twin fs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "fs_sampler");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_variable *out =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "col");
   out->data.location = FRAG_RESULT_DATA0;

   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *uv = nir_fmul_imm(&b, nir_trim_vector(&b, fc, 2), 0.015625f);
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

   nir_store_var(&b, out, &txl->def, 0xf);
   return b.shader;
}

static struct hk_api_shader *
compile_stage(struct hk_device *dev, mesa_shader_stage stage, nir_shader *nir,
              uint32_t set_layout_count,
              struct vk_descriptor_set_layout *const *set_layouts)
{
   struct vk_shader_compile_info info = {
      .stage = stage,
      .next_stage_mask =
         stage == MESA_SHADER_VERTEX ? VK_SHADER_STAGE_FRAGMENT_BIT : 0,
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

struct patch_fixture {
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
   struct agx_bo *vdm_bo;
   struct hk_cs cs;
   struct hk_cs gfx_cs;
};

static void
fixture_init(struct patch_fixture *f, enum agx_chip chip)
{
   memset(f, 0, sizeof(*f));
   const uint64_t shader_base = UINT64_C(0x1000000000);

   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.base.client_visible = true;
   f->inst.vk.app_info.api_version = VK_API_VERSION_1_4;
   f->inst.vk.alloc = *vk_default_allocator();
   f->inst.drirc.misc.image_view_min_lod = true;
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
   if (agx_chip_g17_m5(chip))
      f->pdev.dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_RESOURCES;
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
   f->dev.vk.enabled_features.minLod = true;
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
   CHECK(hk_init_internal_shaders(&f->dev.prolog_epilog) == VK_SUCCESS);
   hk_cmd_pending_init(&f->dev);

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
   util_dynarray_init(&f->cmd.lazy_twin_sites, NULL);
   util_dynarray_init(&f->cmd.lazy_twin_bos, NULL);

   f->ioto_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->main_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->root_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->usc_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->cdm_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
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

   f->cs.cmd = &f->cmd;
   f->cs.type = HK_CS_CDM;
   f->cs.start = f->cdm_bo->_map;
   f->cs.current = f->cdm_bo->_map;
   f->cs.end = (uint8_t *)f->cdm_bo->_map + f->cdm_bo->size;
   f->cs.chunk.cpu = f->cdm_bo->_map;
   f->cs.chunk.gpu = f->cdm_bo->va->addr;
   util_dynarray_init(&f->cs.compute_resources, NULL);
   util_dynarray_init(&f->cs.pending_indirect, NULL);
   list_addtail(&f->cs.node, &f->cmd.control_streams);
   f->cmd.current_cs.cs = &f->cs;

   f->gfx_cs.cmd = &f->cmd;
   f->gfx_cs.type = HK_CS_VDM;
   f->gfx_cs.start = f->vdm_bo->_map;
   f->gfx_cs.current = f->vdm_bo->_map;
   f->gfx_cs.end = (uint8_t *)f->vdm_bo->_map + f->vdm_bo->size;
   f->gfx_cs.chunk.cpu = f->vdm_bo->_map;
   f->gfx_cs.chunk.gpu = f->vdm_bo->va->addr;
   list_addtail(&f->gfx_cs.node, &f->cmd.control_streams);
   f->cmd.current_cs.gfx = &f->gfx_cs;
}

static void
fixture_finish(struct patch_fixture *f)
{
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   util_dynarray_fini(&f->cmd.lazy_twin_sites);
   util_dynarray_fini(&f->cmd.lazy_twin_bos);
   util_dynarray_fini(&f->cmd.alias_sites);
   util_dynarray_fini(&f->cmd.sparse_sites);
   util_dynarray_fini(&f->cmd.large_bos);
   util_dynarray_fini(&f->cs.compute_resources);
   util_dynarray_fini(&f->cs.pending_indirect);
   hk_destroy_internal_shaders(&f->dev, &f->dev.prolog_epilog, true);
   u_rwlock_destroy(&f->dev.host_alias.patch_lock);
   simple_mtx_destroy(&f->dev.lazy_twin_patch_lock);
   simple_mtx_destroy(&f->dev.scratch.lock);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   mtx_destroy(&f->inst.vk.debug_utils.callbacks_mutex);
   free_fake_bos();
}

static uint64_t
decode_agx3_cdm_program_va(const uint8_t *rec)
{
   uint32_t w1, w2;
   memcpy(&w1, rec + 4, 4);
   memcpy(&w2, rec + 8, 4);
   w1 = util_le32_to_cpu(w1);
   w2 = util_le32_to_cpu(w2);
   return (((uint64_t)(w1 >> 22) & 0x3ffu) << 38) | ((uint64_t)w2 << 6);
}

static void
test_compute_end_to_end(enum agx_chip chip)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   const uint32_t min_lod_2d_float =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_FLOAT);

   /* Reference eager compile with both border and minLod active. */
   p_atomic_set(&f->pdev.border_emulation, 1);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, min_lod_2d_float);
   struct hk_api_shader *eager = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_sampled_2d_compute_shader(), 1,
      layouts);
   const unsigned eager_instrs = hk_only_variant(eager)->b.info.stats.instrs;

   /* Compile with device flags = 0: must get fast non-emulating lazy twin. */
   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *cs_api = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_sampled_2d_compute_shader(), 1,
      layouts);
   const unsigned fast_instrs = hk_only_variant(cs_api)->b.info.stats.instrs;
   CHECK(cs_api->late_desc_lazy_twin);
   CHECK(cs_api->lazy_twin_ref != NULL);
   CHECK(cs_api->border_source != NULL);
   CHECK(cs_api->min_lod_source != NULL);
   CHECK(!cs_api->border_emulating && !cs_api->min_lod_emulating);
   CHECK(fast_instrs < eager_instrs);

   /* Bind shader + descriptor set buffer address and record TWO direct
    * dispatches (exercising steady-state fast direct dispatch on G17P) plus
    * an indirect dispatch BEFORE any custom-border sampler or minLod view. */
   f->cmd.state.cs.shader = cs_api;
   f->cmd.state.cs.descriptors.root.sets[0] = UINT64_C(0x75000000);
   f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);

   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 4, 1, 1);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 8, 1, 1);

   /* Also record an indirect dispatch (local mode so G17P doesn't need a
    * precompiled grid helper shader in this standalone fixture). */
   struct agx_grid ind = {
      .mode = AGX_CDM_MODE_INDIRECT_LOCAL,
      .ptr = UINT64_C(0x76000000),
   };
   struct hk_shader *cs_s = hk_only_variant(cs_api);
   struct agx_workgroup wg =
      agx_workgroup(cs_s->b.info.workgroup_size[0],
                    cs_s->b.info.workgroup_size[1],
                    cs_s->b.info.workgroup_size[2]);
   if (agx_chip_g17_m5(chip)) {
      hk_dispatch_m5_native(&f->cmd, &f->cs, cs_s, ind, wg);
   } else if (agx_chip_native_agx3(chip)) {
      hk_dispatch_g17p_native(&f->cmd, &f->cs, cs_s, ind, wg);
   } else {
      f->cs.last_agx2_cdm_launch = NULL;
      hk_dispatch_with_local_size(&f->cmd, &f->cs, cs_s, ind, wg);
      CHECK(f->cs.last_agx2_cdm_launch != NULL);
      struct hk_lazy_twin_site site = {
         .kind = HK_LAZY_TWIN_SITE_AGX2_CDM,
         .ref = cs_api->lazy_twin_ref,
         .cs = &f->cs,
         .record = f->cs.last_agx2_cdm_launch,
         .needs_border = true,
         .min_lod_unemulated_mask =
            cs_api->min_lod_candidate_mask & ~cs_api->min_lod_emulated_mask,
         .root_gpu = f->cmd.state.cs.descriptors.uploaded_root.gpu,
         .root_cpu = f->cmd.state.cs.descriptors.uploaded_root.cpu,
         .root_size = f->cmd.state.cs.descriptors.uploaded_root_size,
         .comp = {
            .local_size = {wg.x, wg.y, wg.z},
            .cdm_mode = (uint8_t)ind.mode,
         },
      };
      hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &site);
   }

   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   const unsigned n_sites =
      util_dynarray_num_elements(&f->cmd.lazy_twin_sites,
                                 struct hk_lazy_twin_site);
   CHECK(n_sites == 3);
   CHECK(f->cs.lazy_twin_sites == 3);
   CHECK(f->cmd.lazy_twin_needs_border);
   CHECK((f->cmd.lazy_twin_min_lod_mask & min_lod_2d_float) != 0);

   struct hk_lazy_twin_site *sites = f->cmd.lazy_twin_sites.data;
   uint8_t before[3][40];
   for (unsigned i = 0; i < 3; ++i)
      memcpy(before[i], sites[i].record, 40);

   /* Submitting before any custom-border sampler or minLod view is a no-op. */
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   const uint32_t gen0 = p_atomic_read(&f->cmd.pack_gen);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0);
   CHECK(f->cmd.lazy_twin_bos.size == 0);
   for (unsigned i = 0; i < 3; ++i)
      CHECK(memcmp(before[i], sites[i].record, 40) == 0);

   /* Simulate vkCreateSampler(CUSTOM_BORDER) AFTER CB recording. */
   p_atomic_set(&f->pdev.border_emulation, 1);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) == 0);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 1);
   CHECK(f->cmd.lazy_twin_bos.size > 0);

   uint8_t after_border[3][40];
   for (unsigned i = 0; i < 3; ++i) {
      memcpy(after_border[i], sites[i].record, 40);
      if (agx_chip_is_agx2(chip)) {
         /* AGX2: word 1 (USC pipeline addr) must point to new patch BO. */
         CHECK(memcmp(before[i] + 4, after_border[i] + 4, 4) != 0);
      } else {
         /* AGX3/M5: decoded Ioto program VA must move to new patch BO. */
         const uint64_t va_before = decode_agx3_cdm_program_va(before[i]);
         const uint64_t va_after = decode_agx3_cdm_program_va(after_border[i]);
         CHECK(va_before != 0 && va_after != 0 && va_after != va_before);
         if (sites[i].kind == HK_LAZY_TWIN_SITE_AGX3_CDM_INDIRECT) {
            /* Mode bits (top 5 bits of word 0) and indirect pointer words 4..5
             * must remain intact. */
            uint32_t w0_b, w0_a;
            memcpy(&w0_b, before[i], 4);
            memcpy(&w0_a, after_border[i], 4);
            CHECK((util_le32_to_cpu(w0_b) & ~UINT32_C(0x07ffffff)) ==
                  (util_le32_to_cpu(w0_a) & ~UINT32_C(0x07ffffff)));
            CHECK(memcmp(before[i] + 16, after_border[i] + 16, 8) == 0);
         }
      }
   }

   /* Second submit of an already-patched CB is idempotent (no redundant
    * re-patch). */
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 1);
   for (unsigned i = 0; i < 3; ++i)
      CHECK(memcmp(after_border[i], sites[i].record, 40) == 0);

   /* Later vkCreateImageView(minLod > 0) upgrades the already-patched CB. */
   p_atomic_set(&f->pdev.min_lod_emulation_mask, min_lod_2d_float);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK((p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) &
          min_lod_2d_float) == min_lod_2d_float);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 2);
   for (unsigned i = 0; i < 3; ++i) {
      if (agx_chip_is_agx2(chip)) {
         CHECK(memcmp(after_border[i] + 4, sites[i].record + 4, 4) != 0);
      } else {
         CHECK(decode_agx3_cdm_program_va(after_border[i]) !=
               decode_agx3_cdm_program_va(sites[i].record));
      }
   }

   /* Verify the resolved border+minLod twin matches the eager instruction count. */
   struct hk_api_shader *resolved =
      hk_resolve_emulation_twin(&f->dev, cs_api, false);
   CHECK(resolved && resolved->border_emulating && resolved->min_lod_emulating);
   CHECK(hk_only_variant(resolved)->b.info.stats.instrs == eager_instrs);

   fprintf(stderr,
           "chip %u CS late-desc lazy twin: fast=%u eager=%u (-%u instrs), "
           "patched 3 CDM sites OK\n",
           chip, fast_instrs, eager_instrs, eager_instrs - fast_instrs);

   hk_api_shader_destroy(&f->dev.vk, &cs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &eager->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_graphics_vs_fs_patching(enum agx_chip chip)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};
   const uint32_t min_lod_2d_float =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_FLOAT);

   /* Reference eager compiles. */
   p_atomic_set(&f->pdev.border_emulation, 1);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, min_lod_2d_float);
   struct hk_api_shader *vs_eager = compile_stage(
      &f->dev, MESA_SHADER_VERTEX, build_sampled_2d_vertex_shader(), 1,
      layouts);
   struct hk_api_shader *fs_eager = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT, build_sampled_2d_fragment_shader(), 1,
      layouts);
   const unsigned vs_eager_instrs =
      vs_eager->variants[HK_VS_VARIANT_HW].b.info.stats.instrs;
   const unsigned fs_eager_instrs =
      hk_fs_variant(fs_eager, 1)->b.info.stats.instrs;

   /* Compile VS & FS with device flags = 0 -> fast non-emulating twins. */
   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *vs_api = compile_stage(
      &f->dev, MESA_SHADER_VERTEX, build_sampled_2d_vertex_shader(), 1,
      layouts);
   struct hk_api_shader *fs_api = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT, build_sampled_2d_fragment_shader(), 1,
      layouts);
   const unsigned vs_fast_instrs =
      vs_api->variants[HK_VS_VARIANT_HW].b.info.stats.instrs;
   const unsigned fs_fast_instrs =
      hk_fs_variant(fs_api, 1)->b.info.stats.instrs;
   CHECK(vs_api->late_desc_lazy_twin && vs_api->lazy_twin_ref);
   CHECK(vs_api->border_source && vs_api->min_lod_source);
   CHECK(vs_fast_instrs < vs_eager_instrs);
   CHECK(fs_api->late_desc_lazy_twin && fs_api->lazy_twin_ref);
   CHECK(fs_api->border_source && fs_api->min_lod_source);
   CHECK(fs_fast_instrs < fs_eager_instrs);

   /* Upload a valid graphics root table. */
   struct hk_root_descriptor_table *root_cpu = f->root_bo->_map;
   memset(root_cpu, 0, sizeof(*root_cpu));
   root_cpu->root_desc_addr = f->root_bo->va->addr;
   root_cpu->sets[0] = UINT64_C(0x75000000);

   /* Prepare initial VS and FS stream records and register patch sites. */
   uint8_t vs_rec[AGX_VDM_STATE_UPDATE_LENGTH];
   uint8_t fs_rec[32];
   memset(vs_rec, 0xaa, sizeof(vs_rec));
   memset(fs_rec, 0x55, sizeof(fs_rec));

   struct hk_lazy_twin_site vs_site = {
      .kind = agx_chip_is_agx2(chip) ? HK_LAZY_TWIN_SITE_AGX2_VDM_VS
                                     : HK_LAZY_TWIN_SITE_AGX3_VDM_VS,
      .ref = vs_api->lazy_twin_ref,
      .cs = &f->gfx_cs,
      .record = vs_rec,
      .needs_border = true,
      .min_lod_unemulated_mask =
         vs_api->min_lod_candidate_mask & ~vs_api->min_lod_emulated_mask,
      .root_gpu = f->root_bo->va->addr,
      .root_cpu = root_cpu,
      .root_size = sizeof(*root_cpu),
      .vs = {
         .link_key = {
            .prolog = {
               .hw = true,
               .sw_index_size_B = 0,
            },
         },
         .use_only_linked = false,
         .draw_path = AGX_VDM_STATE_UPDATE_DRAW_DIRECT_NONINDEXED,
         .rasterization_enabled = true,
         .provoking = 0,
         .primitive_id = false,
         .ordinary = true,
         .selector_valid = true,
         .selector = 0,
      },
   };
   hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &vs_site);

   enum pipe_format rt0_fmt = PIPE_FORMAT_R8G8B8A8_UNORM;
   struct agx_tilebuffer_layout tib =
      agx_build_tilebuffer_layout(&rt0_fmt, 1, 1, false);
   struct hk_lazy_twin_site fs_site = {
      .kind = agx_chip_is_agx2(chip)   ? HK_LAZY_TWIN_SITE_LEGACY_PPP_FS
            : agx_chip_g17_m5(chip)    ? HK_LAZY_TWIN_SITE_HAL300_PPP_FS
                                       : HK_LAZY_TWIN_SITE_HAL200_PPP_FS,
      .ref = fs_api->lazy_twin_ref,
      .cs = &f->gfx_cs,
      .record = fs_rec,
      .needs_border = true,
      .min_lod_unemulated_mask =
         fs_api->min_lod_candidate_mask & ~fs_api->min_lod_emulated_mask,
      .root_gpu = f->root_bo->va->addr,
      .root_cpu = root_cpu,
      .root_size = sizeof(*root_cpu),
      .fs = {
         .link_key = {
            .prolog = {
               .api_sample_mask = 0xff,
               .nr_samples = agx_chip_agx3_path(chip) ? 1 : 0,
            },
            .epilog = {
               .link = hk_fs_variant(fs_api, 1)->info.fs.epilog_key,
               .rt_formats = {PIPE_FORMAT_R8G8B8A8_UNORM},
               .blend = {.rt = {{
                  .colormask = 0xf,
                  .mode = agx_pack_blend_standard(
                     PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE,
                     PIPE_BLENDFACTOR_ZERO, PIPE_BLEND_ADD,
                     PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO),
               }}},
               .nr_samples = 1,
               .native_epilog = agx_chip_agx3_path(chip),
               .g17p_tile_formats = agx_chip_agx3_path(chip),
            },
         },
         .samples = 1,
         .pass_type = AGX_PASS_TYPE_OPAQUE,
         .tilebuffer = tib,
         .hal200_fields = {
            .resource_counts = 0,
            .varying_table = 0,
            .stage_program = f->dev.dev.shader_base + 0x10000,
            .stage_program_template = 0,
            .flags = 0,
         },
      },
   };
   hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &fs_site);

   uint8_t vs_before[sizeof(vs_rec)];
   uint8_t fs_before[sizeof(fs_rec)];
   memcpy(vs_before, vs_rec, sizeof(vs_rec));
   memcpy(fs_before, fs_rec, sizeof(fs_rec));

   /* Flip border_emulation = 1 and min_lod_emulation_mask, then patch. */
   p_atomic_set(&f->pdev.border_emulation, 1);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, min_lod_2d_float);
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);

   if (agx_chip_is_agx2(chip)) {
      CHECK(memcmp(vs_before, vs_rec, 8) != 0);
      CHECK(memcmp(fs_before, fs_rec, 8) != 0);
   } else if (agx_chip_g17_m5(chip)) {
      CHECK(memcmp(vs_before, vs_rec, AGX_VDM_STATE_UPDATE_LENGTH) != 0);
      /* HAL300 PPP: bytes 0..11 untouched, bytes 12..23 (staging + pair)
       * patched cleanly. */
      CHECK(memcmp(fs_before, fs_rec, 12) == 0);
      CHECK(memcmp(fs_before + 12, fs_rec + 12, 12) != 0);
   } else {
      CHECK(memcmp(vs_before, vs_rec, AGX_VDM_STATE_UPDATE_LENGTH) != 0);
      CHECK(memcmp(fs_before, fs_rec, 28) != 0);
   }

   fprintf(stderr,
           "chip %u VS/FS late-desc lazy twin: VS %u->%u FS %u->%u, "
           "patched VDM+PPP OK\n",
           chip, vs_fast_instrs, vs_eager_instrs, fs_fast_instrs,
           fs_eager_instrs);

   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &vs_eager->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_eager->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_edge_cases_g17p(void)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, AGX_CHIP_G17P);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *cs_api = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_sampled_2d_compute_shader(), 1,
      layouts);
   CHECK(cs_api->late_desc_lazy_twin && cs_api->lazy_twin_ref);

   f->cmd.state.cs.shader = cs_api;
   f->cmd.state.cs.descriptors.root.sets[0] = UINT64_C(0x75000000);
   f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);

   /* 1. Test hk_cs_merge_cdm_until() moves patch sites to destination CS. */
   struct agx_bo *cdm_b_bo =
      alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   struct hk_cs cs_b = {
      .cmd = &f->cmd,
      .type = HK_CS_CDM,
      .start = cdm_b_bo->_map,
      .current = cdm_b_bo->_map,
      .end = (uint8_t *)cdm_b_bo->_map + cdm_b_bo->size,
      .chunk = {.cpu = cdm_b_bo->_map, .gpu = cdm_b_bo->va->addr},
   };
   util_dynarray_init(&cs_b.compute_resources, NULL);
   util_dynarray_init(&cs_b.pending_indirect, NULL);

   f->cmd.current_cs.cs = &cs_b;
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   CHECK(cs_b.lazy_twin_sites == 1);
   struct hk_lazy_twin_site *site = f->cmd.lazy_twin_sites.data;
   CHECK(site->cs == &cs_b);
   void *old_rec = site->record;

   CHECK(hk_cs_merge_cdm_until(&f->cs, &cs_b, cs_b.current));
   CHECK(f->cs.lazy_twin_sites == 1);
   CHECK(site->cs == &f->cs);
   CHECK(site->record != old_rec);
   CHECK((uint8_t *)site->record >= (uint8_t *)f->cs.start &&
         (uint8_t *)site->record < (uint8_t *)f->cs.current);

   /* 1b. Test hk_cs_merge_cdm_until() jump branch retargets site->cs without
    * moving site->record, and updates a->lazy_twin_sites. */
   struct agx_bo *cdm_jump_bo =
      alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   struct hk_cs cs_jump = {
      .cmd = &f->cmd,
      .type = HK_CS_CDM,
      .start = cdm_jump_bo->_map,
      .current = cdm_jump_bo->_map,
      .end = (uint8_t *)cdm_jump_bo->_map + cdm_jump_bo->size,
      .chunk = {.cpu = cdm_jump_bo->_map, .gpu = cdm_jump_bo->va->addr},
      .addr = cdm_jump_bo->va->addr,
      .stream_linked = true,
   };
   util_dynarray_init(&cs_jump.compute_resources, NULL);
   util_dynarray_init(&cs_jump.pending_indirect, NULL);

   f->cmd.current_cs.cs = &cs_jump;
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   CHECK(cs_jump.lazy_twin_sites == 1);
   struct hk_lazy_twin_site *jump_site =
      util_dynarray_element(&f->cmd.lazy_twin_sites, struct hk_lazy_twin_site,
                            1);
   CHECK(jump_site->cs == &cs_jump);
   void *jump_old_rec = jump_site->record;

   CHECK(hk_cs_merge_cdm_until(&f->cs, &cs_jump, cs_jump.current));
   CHECK(f->cs.stream_linked);
   CHECK(f->cs.lazy_twin_sites == 2);
   CHECK(jump_site->cs == &f->cs);
   CHECK(jump_site->record == jump_old_rec);

   /* 2. Test alias_host_wait eager full patch while device flags are still 0. */
   site = util_dynarray_element(&f->cmd.lazy_twin_sites,
                                struct hk_lazy_twin_site, 0);
   const uint64_t va_before = decode_agx3_cdm_program_va(site->record);
   CHECK(hk_cmd_buffer_patch_lazy_twin_sites(&f->cmd, true) == VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) ==
         f->cmd.lazy_twin_min_lod_mask);
   CHECK(decode_agx3_cdm_program_va(site->record) != va_before);

   /* 2b. Test SIMULTANEOUS_USE CB eagerly patches at vkEndCommandBuffer() and
    * performs zero in-place patching at submit time. */
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   f->cs.lazy_twin_sites = 0;
   f->cs.stream_linked = false;
   f->cs.start = f->cdm_bo->_map;
   f->cs.current = f->cdm_bo->_map;
   f->cs.end = (uint8_t *)f->cdm_bo->_map + f->cdm_bo->size;
   f->cs.chunk.cpu = f->cdm_bo->_map;
   f->cs.chunk.gpu = f->cdm_bo->va->addr;
   f->cmd.current_cs.cs = &f->cs;
   f->cmd.current_cs.gfx = NULL;
   f->cmd.usage_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   f->cmd.vk.state = MESA_VK_COMMAND_BUFFER_STATE_RECORDING;
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   CHECK(util_dynarray_num_elements(&f->cmd.lazy_twin_sites,
                                    struct hk_lazy_twin_site) == 1);
   struct hk_lazy_twin_site *sim_site = f->cmd.lazy_twin_sites.data;
   const uint64_t sim_va_before = decode_agx3_cdm_program_va(sim_site->record);
   CHECK(hk_EndCommandBuffer(hk_cmd_buffer_to_handle(&f->cmd)) == VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) ==
         f->cmd.lazy_twin_min_lod_mask);
   const uint64_t sim_va_after = decode_agx3_cdm_program_va(sim_site->record);
   CHECK(sim_va_after != 0 && sim_va_after != sim_va_before);

   uint8_t sim_rec_snapshot[40];
   memcpy(sim_rec_snapshot, sim_site->record, sizeof(sim_rec_snapshot));
   const uint32_t sim_gen = p_atomic_read(&f->cmd.pack_gen);
   p_atomic_set(&f->pdev.border_emulation, 1);
   p_atomic_set(&f->pdev.min_lod_emulation_mask,
                HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_FLOAT));
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == sim_gen);
   CHECK(memcmp(sim_rec_snapshot, sim_site->record, sizeof(sim_rec_snapshot)) ==
         0);

   /* 2c. Test cross-CB and cross-queue pending host-wait tracking forces full
    * patch until the host-wait submission's timeline point is signalled. */
   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   f->cs.lazy_twin_sites = 0;
   f->cs.current = f->cs.start;
   f->cmd.current_cs.cs = &f->cs;
   f->cmd.usage_flags = 0;
   f->cmd.state.alias_host_wait = false;
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   struct hk_queue q = {0};
   struct hk_queue q_other = {0};
   list_inithead(&f->dev.vk.queues);
   list_addtail(&q.vk.link, &f->dev.vk.queues);
   list_addtail(&q_other.vk.link, &f->dev.vk.queues);
   p_atomic_set(&q.drm.signalled_value, 3);
   p_atomic_set(&q.drm.pending_host_wait_point, 5);
   CHECK(hk_queue_has_pending_host_wait(&f->dev, &q));
   CHECK(hk_queue_has_pending_host_wait(&f->dev, &q_other));
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, true) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) ==
         f->cmd.lazy_twin_min_lod_mask);
   hk_queue_note_signalled(&q, 5);
   CHECK(!hk_queue_has_pending_host_wait(&f->dev, &q_other));
   CHECK(!hk_queue_has_pending_host_wait(&f->dev, &q));
   CHECK(p_atomic_read(&q.drm.pending_host_wait_point) == 0);
   list_inithead(&f->dev.vk.queues);

   /* 3. Test shader destruction before patching (zero UAF). */
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   f->cs.lazy_twin_sites = 0;
   f->cs.current = f->cs.start;
   f->cmd.current_cs.cs = &f->cs;
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   CHECK(util_dynarray_num_elements(&f->cmd.lazy_twin_sites,
                                    struct hk_lazy_twin_site) == 1);
   hk_api_shader_destroy(&f->dev.vk, &cs_api->vk, &f->dev.vk.alloc);

   /* Patching after shader destruction must skip cleanly with zero UAF. */
   p_atomic_set(&f->pdev.border_emulation, 1);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);

   util_dynarray_fini(&cs_jump.compute_resources);
   util_dynarray_fini(&cs_jump.pending_indirect);
   util_dynarray_fini(&cs_b.compute_resources);
   util_dynarray_fini(&cs_b.pending_indirect);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_agx3_no_helper_scratch(enum agx_chip chip)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *cs_api = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_sampled_2d_compute_shader(), 1,
      layouts);
   struct hk_api_shader *vs_api = compile_stage(
      &f->dev, MESA_SHADER_VERTEX, build_sampled_2d_vertex_shader(), 1,
      layouts);
   struct hk_api_shader *fs_api = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT, build_sampled_2d_fragment_shader(), 1,
      layouts);

   /* Pre-resolve emulating twins and force spill sizes on all stages to verify
    * AGX3/M5 patching NEVER sets cs->scratch.{cs,vs,fs}.{main,preamble}. */
   struct hk_api_shader *cs_twin =
      hk_resolve_emulation_twin(&f->dev, cs_api, true);
   struct hk_api_shader *vs_twin =
      hk_resolve_emulation_twin(&f->dev, vs_api, true);
   struct hk_api_shader *fs_twin =
      hk_resolve_emulation_twin(&f->dev, fs_api, true);
   CHECK(cs_twin && vs_twin && fs_twin);
   hk_only_variant(cs_twin)->b.info.scratch_size = 64;
   hk_only_variant(cs_twin)->b.info.preamble_scratch_size = 32;
   vs_twin->variants[HK_VS_VARIANT_HW].b.info.scratch_size = 64;
   vs_twin->variants[HK_VS_VARIANT_HW].b.info.preamble_scratch_size = 32;
   hk_fs_variant(fs_twin, 1)->b.info.scratch_size = 64;
   hk_fs_variant(fs_twin, 1)->b.info.preamble_scratch_size = 32;

   /* Record CS dispatch site. */
   f->cmd.state.cs.shader = cs_api;
   f->cmd.state.cs.descriptors.root.sets[0] = UINT64_C(0x75000000);
   f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);

   /* Record VS and FS sites. */
   struct hk_root_descriptor_table *root_cpu = f->root_bo->_map;
   memset(root_cpu, 0, sizeof(*root_cpu));
   root_cpu->root_desc_addr = f->root_bo->va->addr;
   root_cpu->sets[0] = UINT64_C(0x75000000);
   uint8_t vs_rec[AGX_VDM_STATE_UPDATE_LENGTH];
   uint8_t fs_rec[32];
   memset(vs_rec, 0xaa, sizeof(vs_rec));
   memset(fs_rec, 0x55, sizeof(fs_rec));
   struct hk_lazy_twin_site vs_site = {
      .kind = HK_LAZY_TWIN_SITE_AGX3_VDM_VS,
      .ref = vs_api->lazy_twin_ref,
      .cs = &f->gfx_cs,
      .record = vs_rec,
      .needs_border = true,
      .root_gpu = f->root_bo->va->addr,
      .root_cpu = root_cpu,
      .root_size = sizeof(*root_cpu),
      .vs = {
         .link_key = {.prolog = {.hw = true}},
         .draw_path = AGX_VDM_STATE_UPDATE_DRAW_DIRECT_NONINDEXED,
         .rasterization_enabled = true,
         .ordinary = true,
         .selector_valid = true,
      },
   };
   hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &vs_site);

   enum pipe_format rt0_fmt = PIPE_FORMAT_R8G8B8A8_UNORM;
   struct agx_tilebuffer_layout tib =
      agx_build_tilebuffer_layout(&rt0_fmt, 1, 1, false);
   struct hk_lazy_twin_site fs_site = {
      .kind = agx_chip_g17_m5(chip) ? HK_LAZY_TWIN_SITE_HAL300_PPP_FS
                                    : HK_LAZY_TWIN_SITE_HAL200_PPP_FS,
      .ref = fs_api->lazy_twin_ref,
      .cs = &f->gfx_cs,
      .record = fs_rec,
      .needs_border = true,
      .root_gpu = f->root_bo->va->addr,
      .root_cpu = root_cpu,
      .root_size = sizeof(*root_cpu),
      .fs = {
         .link_key = {
            .prolog = {.api_sample_mask = 0xff, .nr_samples = 1},
            .epilog = {
               .link = hk_fs_variant(fs_api, 1)->info.fs.epilog_key,
               .rt_formats = {PIPE_FORMAT_R8G8B8A8_UNORM},
               .blend = {.rt = {{
                  .colormask = 0xf,
                  .mode = agx_pack_blend_standard(
                     PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE,
                     PIPE_BLENDFACTOR_ZERO, PIPE_BLEND_ADD,
                     PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO),
               }}},
               .nr_samples = 1,
               .native_epilog = true,
               .g17p_tile_formats = true,
            },
         },
         .samples = 1,
         .pass_type = AGX_PASS_TYPE_OPAQUE,
         .tilebuffer = tib,
         .hal200_fields = {
            .stage_program = f->dev.dev.shader_base + 0x10000,
         },
      },
   };
   hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &fs_site);

   p_atomic_set(&f->pdev.border_emulation, 1);
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);

   /* AGX3/M5 must NEVER set helper scratch flags on control streams. */
   CHECK(!f->cs.scratch.cs.main && f->cs.scratch.cs.preamble == 0);
   CHECK(!f->gfx_cs.scratch.vs.main && f->gfx_cs.scratch.vs.preamble == 0);
   CHECK(!f->gfx_cs.scratch.fs.main && f->gfx_cs.scratch.fs.preamble == 0);

   hk_api_shader_destroy(&f->dev.vk, &cs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_g17p_fast_direct_set_rebind(void)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, AGX_CHIP_G17P);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *cs_api = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_sampled_2d_compute_shader(), 1,
      layouts);
   CHECK(cs_api->late_desc_lazy_twin);

   const uint64_t set_a_va = UINT64_C(0x75000000);
   const uint64_t set_b_va = UINT64_C(0x76000000);

   /* Dispatch 1 with descriptor set A: arms the G17P fast direct dispatch
    * cache. Because late_lazy disables want_set_dma, desc_rebind_ready must
    * NOT be falsely armed when set_mask != 0. */
   f->cmd.state.cs.shader = cs_api;
   f->cmd.state.cs.descriptors.root.sets[0] = set_a_va;
   f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 4, 1, 1);

   /* Rebind descriptor set B and dispatch again. */
   f->cmd.state.cs.descriptors.root.sets[0] = set_b_va;
   f->cmd.state.cs.descriptors.non_push_generation++;
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 4, 1, 1);

   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   CHECK(util_dynarray_num_elements(&f->cmd.lazy_twin_sites,
                                    struct hk_lazy_twin_site) == 2);
   struct hk_lazy_twin_site *sites = f->cmd.lazy_twin_sites.data;

   /* Both sites must have their own root_cpu reflecting set A and set B
    * respectively (never stale set A on dispatch 2). */
   CHECK(sites[0].root_cpu != NULL && sites[1].root_cpu != NULL);
   const struct hk_root_descriptor_table *root0 = sites[0].root_cpu;
   const struct hk_root_descriptor_table *root1 = sites[1].root_cpu;
   CHECK(root0->sets[0] == set_a_va);
   CHECK(root1->sets[0] == set_b_va);
   CHECK(sites[0].root_gpu != sites[1].root_gpu);

   /* The emitted CDM program VA for dispatch 2 must differ from dispatch 1's
    * IOTO/root binding (different uploaded root / IOTO table). */
   const uint64_t va0 = decode_agx3_cdm_program_va(sites[0].record);
   const uint64_t va1 = decode_agx3_cdm_program_va(sites[1].record);
   CHECK(va0 != 0 && va1 != 0 && va0 != va1);

   hk_api_shader_destroy(&f->dev.vk, &cs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
decode_cdm_direct_grid_local(enum agx_chip chip, const uint8_t *rec,
                             uint32_t global_out[3], uint32_t local_out[3])
{
   const size_t global_off = agx_chip_is_agx2(chip)
                                ? (chip == AGX_CHIP_G14X ? 12u : 8u)
                                : 16u;
   const size_t local_off = global_off + 12u;
   for (unsigned i = 0; i < 3; ++i) {
      uint32_t g, l;
      memcpy(&g, rec + global_off + i * 4u, 4);
      memcpy(&l, rec + local_off + i * 4u, 4);
      global_out[i] = util_le32_to_cpu(g);
      local_out[i] = util_le32_to_cpu(l);
   }
}

static void
test_compute_workgroup_split_mismatch(enum agx_chip chip)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   /* Case A: original fast shader launches with workgroup-split launch_size
    * (16x16x1 for API 16x32x1), while the compiled emulation twin is unsplit
    * (launch_size == {0,0,0}) and must launch with full 16x32x1. */
   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *cs_split = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE,
      build_sampled_2d_compute_shader_wg(16, 32, 1), 1, layouts);
   CHECK(cs_split->late_desc_lazy_twin);
   struct hk_shader *orig_split = hk_only_variant(cs_split);
   CHECK(orig_split->b.info.workgroup_size[0] == 16 &&
         orig_split->b.info.workgroup_size[1] == 32 &&
         orig_split->b.info.workgroup_size[2] == 1);
   if (agx_chip_native_or_m5(chip)) {
      CHECK(orig_split->b.info.launch_size[0] == 16 &&
            orig_split->b.info.launch_size[1] == 16 &&
            orig_split->b.info.launch_size[2] == 1);
   } else {
      orig_split->b.info.launch_size[0] = 16;
      orig_split->b.info.launch_size[1] = 16;
      orig_split->b.info.launch_size[2] = 1;
   }

   f->cmd.state.cs.shader = cs_split;
   f->cmd.state.cs.descriptors.root.sets[0] = UINT64_C(0x75000000);
   f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);

   /* Two dispatches so G17P exercises both hk_dispatch_g17p_native() and the
    * steady-state fast direct dispatch path. */
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 3, 1, 1);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   CHECK(util_dynarray_num_elements(&f->cmd.lazy_twin_sites,
                                    struct hk_lazy_twin_site) == 2);

   struct hk_lazy_twin_site *sites = f->cmd.lazy_twin_sites.data;
   for (unsigned i = 0; i < 2; ++i) {
      CHECK(sites[i].comp.split_local);
      CHECK(sites[i].comp.local_size[0] == 16 &&
            sites[i].comp.local_size[1] == 32 &&
            sites[i].comp.local_size[2] == 1);
      uint32_t g[3], l[3];
      decode_cdm_direct_grid_local(chip, sites[i].record, g, l);
      CHECK(g[0] == (i == 0 ? 32u : 48u) && g[1] == 32u && g[2] == 1u);
      CHECK(l[0] == 16u && l[1] == 16u && l[2] == 1u);
   }

   /* Flip border_emulation, resolve the twin, and disqualify workgroup
    * splitting on it before submit-time patching. */
   p_atomic_set(&f->pdev.border_emulation, 1);
   struct hk_api_shader *twin_unsplit =
      hk_resolve_emulation_twin(&f->dev, cs_split, false);
   CHECK(twin_unsplit != NULL && twin_unsplit != cs_split);
   struct hk_shader *twin_unsplit_s = hk_only_variant(twin_unsplit);
   twin_unsplit_s->b.info.launch_size[0] = 0;
   twin_unsplit_s->b.info.launch_size[1] = 0;
   twin_unsplit_s->b.info.launch_size[2] = 0;

   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);

   for (unsigned i = 0; i < 2; ++i) {
      uint32_t g[3], l[3];
      decode_cdm_direct_grid_local(chip, sites[i].record, g, l);
      CHECK(g[0] == (i == 0 ? 32u : 48u) && g[1] == 32u && g[2] == 1u);
      CHECK(l[0] == 16u && l[1] == 32u && l[2] == 1u);
   }

   /* Case B (reverse): original fast shader is unsplit (launch_size == {0}),
    * while the emulating twin has launch_size == {16, 16, 1}. Patching must
    * switch the CDM local_size to the twin's split launch_size. */
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   f->cs.lazy_twin_sites = 0;
   f->cs.current = f->cs.start;
   f->cmd.current_cs.cs = &f->cs;
   f->cmd.g17p_cs_fast.valid = false;
   f->cmd.g17p_cs_cache.valid = false;
   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);

   struct hk_api_shader *cs_unsplit = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE,
      build_sampled_2d_compute_shader_wg(16, 32, 1), 1, layouts);
   CHECK(cs_unsplit->late_desc_lazy_twin);
   struct hk_shader *orig_unsplit = hk_only_variant(cs_unsplit);
   orig_unsplit->b.info.launch_size[0] = 0;
   orig_unsplit->b.info.launch_size[1] = 0;
   orig_unsplit->b.info.launch_size[2] = 0;

   f->cmd.state.cs.shader = cs_unsplit;
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 3, 1, 1);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   CHECK(util_dynarray_num_elements(&f->cmd.lazy_twin_sites,
                                    struct hk_lazy_twin_site) == 2);

   sites = f->cmd.lazy_twin_sites.data;
   for (unsigned i = 0; i < 2; ++i) {
      CHECK(!sites[i].comp.split_local);
      uint32_t g[3], l[3];
      decode_cdm_direct_grid_local(chip, sites[i].record, g, l);
      CHECK(g[0] == (i == 0 ? 32u : 48u) && g[1] == 32u && g[2] == 1u);
      CHECK(l[0] == 16u && l[1] == 32u && l[2] == 1u);
   }

   p_atomic_set(&f->pdev.border_emulation, 1);
   struct hk_api_shader *twin_split =
      hk_resolve_emulation_twin(&f->dev, cs_unsplit, false);
   CHECK(twin_split != NULL && twin_split != cs_unsplit);
   struct hk_shader *twin_split_s = hk_only_variant(twin_split);
   twin_split_s->b.info.launch_size[0] = 16;
   twin_split_s->b.info.launch_size[1] = 16;
   twin_split_s->b.info.launch_size[2] = 1;

   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);

   for (unsigned i = 0; i < 2; ++i) {
      uint32_t g[3], l[3];
      decode_cdm_direct_grid_local(chip, sites[i].record, g, l);
      CHECK(g[0] == (i == 0 ? 32u : 48u) && g[1] == 32u && g[2] == 1u);
      CHECK(l[0] == 16u && l[1] == 16u && l[2] == 1u);
   }

   hk_api_shader_destroy(&f->dev.vk, &cs_split->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &cs_unsplit->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_unsignaled_external_wait_patching(void)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, AGX_CHIP_G17P);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *cs_api = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_sampled_2d_compute_shader(), 1,
      layouts);
   CHECK(cs_api->late_desc_lazy_twin);

   struct hk_queue q = {0};
   struct hk_queue q_other = {0};
   list_inithead(&f->dev.vk.queues);
   list_addtail(&q.vk.link, &f->dev.vk.queues);
   list_addtail(&q_other.vk.link, &f->dev.vk.queues);

   f->cmd.state.cs.shader = cs_api;
   f->cmd.state.cs.descriptors.root.sets[0] = UINT64_C(0x75000000);
   f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);
   f->cmd.usage_flags = 0;
   f->cmd.state.alias_host_wait = false;
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   CHECK(util_dynarray_num_elements(&f->cmd.lazy_twin_sites,
                                    struct hk_lazy_twin_site) == 1);

   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   struct vk_queue_submit submit_plain = {
      .command_buffer_count = 1,
      .command_buffers = &cmd_vk,
   };
   bool has_host = true, has_ext = true;
   CHECK(!hk_submit_has_external_wait(&f->dev, &submit_plain));
   CHECK(!hk_submit_forces_full_lazy_twins(&f->dev, &q, &submit_plain,
                                           &has_host, &has_ext));
   CHECK(!has_host && !has_ext);

   /* 1. Direct submit with an unsignaled timeline semaphore wait must set
    *    submit_has_external_wait = true and force full lazy-twin patching. */
   struct vk_sync_type tl_type = {
      .size = sizeof(struct vk_sync),
      .features = VK_SYNC_FEATURE_TIMELINE | VK_SYNC_FEATURE_CPU_WAIT,
   };
   struct vk_sync unsignaled_tl = {
      .type = &tl_type,
      .flags = VK_SYNC_IS_TIMELINE,
   };
   struct vk_sync_wait tl_wait = {
      .sync = &unsignaled_tl,
      .wait_value = 1,
   };
   struct vk_queue_submit submit_wait = {
      .wait_count = 1,
      .waits = &tl_wait,
      .command_buffer_count = 1,
      .command_buffers = &cmd_vk,
   };
   CHECK(hk_submit_has_external_wait(&f->dev, &submit_wait));
   const bool force_direct = hk_submit_forces_full_lazy_twins(
      &f->dev, &q, &submit_wait, &has_host, &has_ext);
   CHECK(force_direct && !has_host && has_ext);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, force_direct) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) ==
         f->cmd.lazy_twin_min_lod_mask);

   /* 2. Subsequent submit on the same or another queue while q's external-wait
    *    timeline point is still unsignaled must also force full patching. */
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   f->cs.lazy_twin_sites = 0;
   f->cs.current = f->cs.start;
   f->cmd.current_cs.cs = &f->cs;
   f->cmd.g17p_cs_fast.valid = false;
   f->cmd.g17p_cs_cache.valid = false;
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);

   p_atomic_set(&q.drm.signalled_value, 4);
   p_atomic_set(&q.drm.pending_external_wait_point, 7);
   CHECK(hk_device_has_pending_external_wait(&f->dev, &q));
   CHECK(hk_device_has_pending_external_wait(&f->dev, &q_other));
   const bool force_cross = hk_submit_forces_full_lazy_twins(
      &f->dev, &q_other, &submit_plain, &has_host, &has_ext);
   CHECK(force_cross && !has_host && !has_ext);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, force_cross) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) ==
         f->cmd.lazy_twin_min_lod_mask);

   /* Once q's pending external-wait timeline point retires, the pending point
    * clears atomically and subsequent submits stop forcing full patching. */
   hk_queue_note_signalled(&q, 7);
   CHECK(!hk_device_has_pending_external_wait(&f->dev, &q_other));
   CHECK(!hk_device_has_pending_external_wait(&f->dev, &q));
   CHECK(p_atomic_read(&q.drm.pending_external_wait_point) == 0);
   CHECK(!hk_submit_forces_full_lazy_twins(&f->dev, &q_other, &submit_plain,
                                           &has_host, &has_ext));

   /* Empty wait-only external wait point also forces full patching across
    * queues until cleared. */
   p_atomic_set(&q.drm.pending_empty_external_wait_point, 2);
   CHECK(hk_device_has_pending_external_wait(&f->dev, &q));
   CHECK(hk_device_has_pending_external_wait(&f->dev, &q_other));
   CHECK(hk_submit_forces_full_lazy_twins(&f->dev, &q_other, &submit_plain,
                                          &has_host, &has_ext));
   p_atomic_set(&q.drm.pending_empty_external_wait_point, 0);
   CHECK(!hk_device_has_pending_external_wait(&f->dev, &q_other));

   list_inithead(&f->dev.vk.queues);
   hk_api_shader_destroy(&f->dev.vk, &cs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_compute_end_to_end(AGX_CHIP_G14G);
   test_compute_end_to_end(AGX_CHIP_G17P);
   test_compute_end_to_end(AGX_CHIP_G17S);
   test_graphics_vs_fs_patching(AGX_CHIP_G14G);
   test_graphics_vs_fs_patching(AGX_CHIP_G17P);
   test_graphics_vs_fs_patching(AGX_CHIP_G17S);
   test_agx3_no_helper_scratch(AGX_CHIP_G17P);
   test_agx3_no_helper_scratch(AGX_CHIP_G17S);
   test_edge_cases_g17p();
   test_g17p_fast_direct_set_rebind();
   test_compute_workgroup_split_mismatch(AGX_CHIP_G14G);
   test_compute_workgroup_split_mismatch(AGX_CHIP_G17P);
   test_compute_workgroup_split_mismatch(AGX_CHIP_G17S);
   test_unsignaled_external_wait_patching();
   glsl_type_singleton_decref();
   printf("PASS hk_late_desc_lazy_twin_patch_test\n");
   return 0;
}
