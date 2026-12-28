/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify M5 (G17G/G17D) lazy two-level store-window twin specialization
 * (NONE -> 2D_ONLY -> FULL), G17S/G17C (M5 Pro/Max) native-layer-operand
 * bypass,
 * instruction-count savings, commutativity with sparse-BDA twins, late-desc
 * (UPDATE_AFTER_BIND) command-buffer patching across both escalations, and
 * binary serialize/deserialize promotion and demotion refusal.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_nir.h"
#include "aurora/lib/agx3_compute_program_core.h"
#include "aurora/lib/agx_device.h"
#include "aurora/vulkan/hk_agx3_vdm_decode.h"
#include "aurora/vulkan/hk_cmd_buffer.h"
#include "aurora/vulkan/hk_descriptor_set_layout.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_entrypoints.h"
#include "aurora/vulkan/hk_instance.h"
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

static struct fake_code_bo fake_code_storage[512];
static unsigned fake_code_next;
static unsigned active_fake_devices;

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
alloc_fake_bo(struct agx_device *dev, size_t size, enum agx_bo_flags flags)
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
   slot->bo.flags = flags;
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
   return VK_SUCCESS;
}

static unsigned
instrs(struct hk_api_shader *shader)
{
   return hk_only_variant(shader)->b.info.stats.instrs;
}

static struct hk_descriptor_set_layout *
create_storage_layout(struct hk_physical_device *pdev,
                      VkDescriptorBindingFlags bflags)
{
   const size_t size = sizeof(struct hk_descriptor_set_layout) +
                       sizeof(struct hk_descriptor_set_binding_layout);
   struct hk_descriptor_set_layout *layout = calloc(1, size);
   CHECK(layout);
   layout->vk.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
   layout->vk.ref_cnt = 1;
   layout->descriptor_generation =
      agx_chip_descriptor_generation(pdev->dev.chip);
   layout->binding_count = 1;
   layout->has_update_after_bind = bflags != 0;

   uint32_t stride = 0, alignment = 0;
   hk_descriptor_stride_align_for_type(pdev, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                       NULL, &stride, &alignment);
   CHECK(stride >= HK_M5_STORE_WINDOW_OFFSET + HK_M5_STORE_WINDOW_SIZE);
   layout->binding[0].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
   layout->binding[0].array_size = 1;
   layout->binding[0].offset = 0;
   layout->binding[0].stride = stride;
   layout->binding[0].flags = bflags;
   layout->non_variable_descriptor_buffer_size = stride;
   layout->max_buffer_size = stride;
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

   vk_object_base_init(NULL, &instance->vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   instance->vk.alloc = *vk_default_allocator();
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);
   mtx_init(&instance->vk.debug_utils.callbacks_mutex, mtx_plain);

   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.fd = -1;
   pdev->dev.params.num_clusters_total = 2;
   pdev->dev.params.num_cores_per_cluster = 8;
   pdev->dev.params.core_masks[0] = 0xff;
   if (agx_chip_g17_m5(chip)) {
      pdev->dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_RESOURCES |
                                   DRM_ASAHI_FEATURE_RENDER_RESOURCES |
                                   DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2;
   }
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages =
      VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
   pdev->vk.properties.maxComputeWorkGroupInvocations = 1024;
   pdev->vk.properties.maxComputeWorkGroupSize[0] = 1024;
   pdev->vk.properties.maxComputeWorkGroupSize[1] = 1024;
   pdev->vk.properties.maxComputeWorkGroupSize[2] = 1024;
   pdev->vk.properties.maxComputeSharedMemorySize = 32768;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat16 = true;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat32 = true;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1,
          sizeof(pdev->vk.supported_extensions));

   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.sparseResidencyBuffer = sparse_residency;
   dev->vk.enabled_features.bufferDeviceAddress = sparse_residency;
   dev->vk.enabled_features.descriptorBindingStorageImageUpdateAfterBind = true;
   if (sparse_residency)
      pdev->dev.params.features |= DRM_ASAHI_FEATURE_SOFT_FAULTS;
   dev->dev = pdev->dev;
   if (sparse_residency)
      dev->physical_sparse_map = alloc_fake_bo(&dev->dev, 4096, 0);
   simple_mtx_init(&dev->dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&dev->dev.bo_mmap_lock, mtx_plain);
   simple_mtx_init(&dev->scratch.lock, mtx_plain);
   simple_mtx_init(&dev->lazy_twin_patch_lock, mtx_plain);
   u_rwlock_init(&dev->host_alias.patch_lock);
   dev->next_pack_gen = 1;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);
   active_fake_devices++;

   *instance_out = instance;
   *pdev_out = pdev;
   *dev_out = dev;
}

static void
destroy_fake_device(struct hk_instance *instance,
                    struct hk_physical_device *pdev, struct hk_device *dev)
{
   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, false);
   u_rwlock_destroy(&dev->host_alias.patch_lock);
   simple_mtx_destroy(&dev->lazy_twin_patch_lock);
   simple_mtx_destroy(&dev->scratch.lock);
   simple_mtx_destroy(&dev->dev.bo_mmap_lock);
   simple_mtx_destroy(&dev->dev.bo_map_lock);
   mtx_destroy(&instance->vk.debug_utils.callbacks_mutex);
   free(dev);
   free(pdev);
   free(instance);
   CHECK(active_fake_devices > 0);
   if (--active_fake_devices == 0)
      free_fake_bos();
}

static nir_shader *
build_storage_cs(enum glsl_sampler_dim dim, bool array, bool do_store,
                 bool do_atomic, bool do_bda, const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   const struct glsl_type *type = glsl_image_type(dim, array, GLSL_TYPE_UINT);
   nir_variable *var =
      nir_variable_create(b.shader, nir_var_image, type, "img");
   var->data.descriptor_set = 0;
   var->data.binding = 0;
   var->data.image.format = PIPE_FORMAT_R32_UINT;

   nir_deref_instr *deref = nir_build_deref_var(&b, var);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *coord = nir_pad_vector(&b, gid, 4);
   nir_def *zero = nir_imm_int(&b, 0);

   if (do_store) {
      nir_image_deref_store(&b, &deref->def, coord, zero,
                            nir_imm_ivec4(&b, 7, 0, 0, 1), zero,
                            .image_dim = dim, .image_array = array,
                            .format = PIPE_FORMAT_R32_UINT,
                            .src_type = nir_type_uint32);
   }
   nir_def *val = nir_imm_int(&b, 1);
   if (do_atomic) {
      val = nir_image_deref_atomic(
         &b, 32, &deref->def, coord, zero, nir_imm_int(&b, 1), .image_dim = dim,
         .image_array = array, .format = PIPE_FORMAT_R32_UINT,
         .atomic_op = nir_atomic_op_iadd);
   }
   if (do_atomic || do_bda) {
      nir_def *out_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                                .base = 0, .range = 8);
      nir_def *off =
         nir_ishl_imm(&b, nir_u2u64(&b, nir_channel(&b, gid, 0)), 2);
      if (do_bda) {
         nir_def *in_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8),
                                                  .base = 8, .range = 8);
         nir_deref_instr *src = nir_build_deref_cast_with_alignment(
            &b, nir_iadd(&b, in_ptr, off), nir_var_mem_global, glsl_uint_type(),
            0, 4, 0);
         val = nir_iadd(&b, val, nir_load_deref(&b, src));
      }
      nir_deref_instr *dst = nir_build_deref_cast_with_alignment(
         &b, nir_iadd(&b, out_ptr, off), nir_var_mem_global, glsl_uint_type(),
         0, 4, 0);
      nir_store_deref(&b, dst, val, 1);
   }
   return b.shader;
}

static struct hk_api_shader *
compile_cs(struct hk_device *dev, nir_shader *nir,
           struct hk_descriptor_set_layout *layout)
{
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_COMPUTE,
      .nir = nir,
      .robustness = &dev->vk.robustness_state,
      .set_layout_count = 1,
      .set_layouts = layouts,
   };
   struct hk_api_shader *shader = NULL;
   VkResult res = hk_compile_shader(dev, &info, NULL, &dev->vk.enabled_features,
                                    NULL, &shader);
   CHECK(res == VK_SUCCESS && shader != NULL);
   return shader;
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

/* M5 Pro (G17S) and M5 Max (G17C) have native layer operands and never pack M5
 * store windows, so layered stores and atomics emit zero store-window overhead
 * and no twin. */
static void
test_native_layer_operand_bypass(enum agx_chip chip)
{
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   init_fake_device(chip, false, &instance, &pdev, &dev);
   struct hk_descriptor_set_layout *layout = create_storage_layout(pdev, 0);

   struct hk_api_shader *s0 = compile_cs(
      dev,
      build_storage_cs(GLSL_SAMPLER_DIM_2D, true, true, true, false, "native_0"),
      layout);
   CHECK(s0->store_window_candidate_mask == 0);
   CHECK(s0->store_window_emulated_mask == 0);
   CHECK(s0->store_window_source == NULL);
   CHECK(s0->fast_bind_only);

   p_atomic_set(&pdev->store_window, HK_STORE_WINDOW_MASK);
   struct hk_api_shader *s1 = compile_cs(
      dev,
      build_storage_cs(GLSL_SAMPLER_DIM_2D, true, true, true, false, "native_1"),
      layout);
   CHECK(s1->store_window_candidate_mask == 0);
   CHECK(s1->store_window_emulated_mask == 0);
   CHECK(s1->store_window_source == NULL);
   CHECK(instrs(s0) == instrs(s1));

   hk_api_shader_destroy(&dev->vk, &s0->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &s1->vk, NULL);
   free(layout);
   destroy_fake_device(instance, pdev, dev);
}

/* G17G / G17D: verify NONE -> 2D_ONLY -> FULL specialization, instruction
 * savings, atomic-only and cube-only immunity to HK_STORE_WINDOW_2D, and
 * non-array 2D invariance. */
static void
test_lazy_escalation(enum agx_chip chip)
{
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   init_fake_device(chip, false, &instance, &pdev, &dev);
   struct hk_descriptor_set_layout *layout = create_storage_layout(pdev, 0);

   struct hk_api_shader *arr_store = compile_cs(
      dev,
      build_storage_cs(GLSL_SAMPLER_DIM_2D, true, true, false, false, "arr_st"),
      layout);
   struct hk_api_shader *arr_atomic = compile_cs(
      dev,
      build_storage_cs(GLSL_SAMPLER_DIM_2D, true, false, true, false, "arr_at"),
      layout);
   struct hk_api_shader *cube_store = compile_cs(
      dev,
      build_storage_cs(GLSL_SAMPLER_DIM_CUBE, false, true, false, false, "cube"),
      layout);
   struct hk_api_shader *plain_2d = compile_cs(
      dev,
      build_storage_cs(GLSL_SAMPLER_DIM_2D, false, true, false, false, "plain2d"),
      layout);

   CHECK(arr_store->store_window_candidate_mask == HK_STORE_WINDOW_MASK);
   CHECK(arr_store->store_window_emulated_mask == 0);
   CHECK(arr_store->store_window_source != NULL);
   CHECK(!arr_store->fast_bind_only);

   CHECK(arr_atomic->store_window_candidate_mask == HK_STORE_WINDOW_TILED);
   CHECK(arr_atomic->store_window_emulated_mask == 0);
   CHECK(arr_atomic->store_window_source != NULL);

   CHECK(cube_store->store_window_candidate_mask == HK_STORE_WINDOW_TILED);
   CHECK(cube_store->store_window_emulated_mask == 0);
   CHECK(cube_store->store_window_source != NULL);

   CHECK(plain_2d->store_window_candidate_mask == 0);
   CHECK(plain_2d->store_window_emulated_mask == 0);
   CHECK(plain_2d->store_window_source == NULL);
   CHECK(plain_2d->fast_bind_only);

   /* Phase 1: HK_STORE_WINDOW_2D activates (one-layer compressed 2D_ARRAY). */
   p_atomic_set(&pdev->store_window, HK_STORE_WINDOW_2D);
   CHECK(hk_api_shader_needs_store_window_twin(pdev, arr_store));
   CHECK(!hk_api_shader_needs_store_window_twin(pdev, arr_atomic));
   CHECK(!hk_api_shader_needs_store_window_twin(pdev, cube_store));
   CHECK(hk_store_window_twin(dev, arr_atomic) == arr_atomic);
   CHECK(hk_store_window_twin(dev, cube_store) == cube_store);

   struct hk_api_shader *arr_2d = hk_store_window_twin(dev, arr_store);
   CHECK(arr_2d && arr_2d != arr_store);
   CHECK(arr_2d->store_window_candidate_mask == HK_STORE_WINDOW_MASK);
   CHECK(arr_2d->store_window_emulated_mask == HK_STORE_WINDOW_2D);
   CHECK(arr_2d->store_window_source != NULL);
   CHECK(!hk_api_shader_needs_store_window_twin(pdev, arr_2d));
   CHECK(hk_store_window_twin(dev, arr_store) == arr_2d);

   /* Phase 2: HK_STORE_WINDOW_TILED activates (>2048-slice tiled window). */
   p_atomic_set(&pdev->store_window, HK_STORE_WINDOW_MASK);
   CHECK(hk_api_shader_needs_store_window_twin(pdev, arr_store));
   CHECK(hk_api_shader_needs_store_window_twin(pdev, arr_2d));
   CHECK(hk_api_shader_needs_store_window_twin(pdev, arr_atomic));
   CHECK(hk_api_shader_needs_store_window_twin(pdev, cube_store));

   struct hk_api_shader *arr_full = hk_store_window_twin(dev, arr_store);
   CHECK(arr_full && arr_full != arr_store && arr_full != arr_2d);
   CHECK(arr_full->store_window_candidate_mask == HK_STORE_WINDOW_MASK);
   CHECK(arr_full->store_window_emulated_mask == HK_STORE_WINDOW_MASK);
   CHECK(arr_full->store_window_source == NULL);
   CHECK(arr_full->fast_bind_only);

   struct hk_api_shader *at_full = hk_store_window_twin(dev, arr_atomic);
   CHECK(at_full && at_full != arr_atomic);
   CHECK(at_full->store_window_emulated_mask == HK_STORE_WINDOW_TILED);
   CHECK(at_full->store_window_source == NULL);

   struct hk_api_shader *cube_full = hk_store_window_twin(dev, cube_store);
   CHECK(cube_full && cube_full != cube_store);
   CHECK(cube_full->store_window_emulated_mask == HK_STORE_WINDOW_TILED);
   CHECK(cube_full->store_window_source == NULL);

   /* Strict instruction-count progression: NONE < 2D_ONLY < FULL. */
   const unsigned n_none = instrs(arr_store);
   const unsigned n_2d = instrs(arr_2d);
   const unsigned n_full = instrs(arr_full);
   CHECK(n_none < n_2d);
   CHECK(n_2d + 20 < n_full);
   CHECK(instrs(arr_atomic) + 20 < instrs(at_full));
   CHECK(instrs(cube_store) + 20 < instrs(cube_full));

   /* Fresh compile under TILED starts directly at FULL with no twin source. */
   struct hk_api_shader *fresh_full = compile_cs(
      dev,
      build_storage_cs(GLSL_SAMPLER_DIM_2D, true, true, false, false, "fresh"),
      layout);
   CHECK(fresh_full->store_window_emulated_mask == HK_STORE_WINDOW_MASK);
   CHECK(fresh_full->store_window_source == NULL);
   CHECK(instrs(fresh_full) == n_full);

   hk_api_shader_destroy(&dev->vk, &arr_store->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &arr_atomic->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &cube_store->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &plain_2d->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &fresh_full->vk, NULL);
   free(layout);
   destroy_fake_device(instance, pdev, dev);
}

/* Commutativity with sparse_bda twins in both orders on G17G. */
static void
test_sparse_bda_commutativity(void)
{
   /* Order A: 2D_ONLY -> sparse_bda -> FULL. */
   {
      struct hk_instance *instance;
      struct hk_physical_device *pdev;
      struct hk_device *dev;
      init_fake_device(AGX_CHIP_G17G, true, &instance, &pdev, &dev);
      struct hk_descriptor_set_layout *layout = create_storage_layout(pdev, 0);

      struct hk_api_shader *s = compile_cs(
         dev,
         build_storage_cs(GLSL_SAMPLER_DIM_2D, true, true, true, true, "comm_a"),
         layout);
      CHECK(s->sparse_bda_source != NULL);
      CHECK(s->store_window_source != NULL);

      p_atomic_set(&pdev->store_window, HK_STORE_WINDOW_2D);
      struct hk_api_shader *t2d = hk_store_window_twin(dev, s);
      CHECK(t2d && t2d != s);
      CHECK(t2d->store_window_emulated_mask == HK_STORE_WINDOW_2D);
      CHECK(t2d->sparse_bda_source != NULL);
      CHECK(t2d->sparse_bda_deferred_store_window);

      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *tsb = hk_sparse_bda_twin(dev, t2d);
      CHECK(tsb && tsb != t2d);
      CHECK(tsb->sparse_bda_guarded);
      CHECK(tsb->sparse_bda_source == NULL);
      CHECK(tsb->store_window_emulated_mask == HK_STORE_WINDOW_2D);
      CHECK(tsb->store_window_source != NULL);

      p_atomic_set(&pdev->store_window, HK_STORE_WINDOW_MASK);
      struct hk_api_shader *tfull = hk_store_window_twin(dev, tsb);
      CHECK(tfull && tfull != tsb);
      CHECK(tfull->sparse_bda_guarded);
      CHECK(tfull->store_window_emulated_mask == HK_STORE_WINDOW_MASK);
      CHECK(tfull->store_window_source == NULL);

      hk_api_shader_destroy(&dev->vk, &s->vk, NULL);
      free(layout);
      destroy_fake_device(instance, pdev, dev);
   }

   /* Order B: sparse_bda -> 2D_ONLY -> FULL. */
   {
      struct hk_instance *instance;
      struct hk_physical_device *pdev;
      struct hk_device *dev;
      init_fake_device(AGX_CHIP_G17G, true, &instance, &pdev, &dev);
      struct hk_descriptor_set_layout *layout = create_storage_layout(pdev, 0);

      struct hk_api_shader *s = compile_cs(
         dev,
         build_storage_cs(GLSL_SAMPLER_DIM_2D, true, true, true, true, "comm_b"),
         layout);
      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *tsb = hk_sparse_bda_twin(dev, s);
      CHECK(tsb && tsb != s);
      CHECK(tsb->sparse_bda_guarded);
      CHECK(tsb->store_window_emulated_mask == 0);
      CHECK(tsb->store_window_source != NULL);

      p_atomic_set(&pdev->store_window, HK_STORE_WINDOW_2D);
      struct hk_api_shader *t2d = hk_store_window_twin(dev, tsb);
      CHECK(t2d && t2d != tsb);
      CHECK(t2d->sparse_bda_guarded);
      CHECK(t2d->store_window_emulated_mask == HK_STORE_WINDOW_2D);
      CHECK(t2d->store_window_source != NULL);

      p_atomic_set(&pdev->store_window, HK_STORE_WINDOW_MASK);
      struct hk_api_shader *tfull = hk_store_window_twin(dev, t2d);
      CHECK(tfull && tfull != t2d);
      CHECK(tfull->sparse_bda_guarded);
      CHECK(tfull->store_window_emulated_mask == HK_STORE_WINDOW_MASK);
      CHECK(tfull->store_window_source == NULL);

      hk_api_shader_destroy(&dev->vk, &s->vk, NULL);
      free(layout);
      destroy_fake_device(instance, pdev, dev);
   }
}

/* Shader binary serialize / deserialize: reject demotion and eagerly promote. */
static void
test_binary_serialization(void)
{
   struct hk_instance *inst0, *inst1, *inst2;
   struct hk_physical_device *pdev0, *pdev1, *pdev2;
   struct hk_device *dev0, *dev1, *dev2;
   init_fake_device(AGX_CHIP_G17G, false, &inst0, &pdev0, &dev0);
   init_fake_device(AGX_CHIP_G17G, false, &inst1, &pdev1, &dev1);
   init_fake_device(AGX_CHIP_G17G, false, &inst2, &pdev2, &dev2);
   p_atomic_set(&pdev1->store_window, HK_STORE_WINDOW_2D);
   p_atomic_set(&pdev2->store_window, HK_STORE_WINDOW_MASK);

   struct hk_descriptor_set_layout *l0 = create_storage_layout(pdev0, 0);
   struct hk_descriptor_set_layout *l1 = create_storage_layout(pdev1, 0);
   struct hk_descriptor_set_layout *l2 = create_storage_layout(pdev2, 0);

   struct hk_api_shader *s_none = compile_cs(
      dev0,
      build_storage_cs(GLSL_SAMPLER_DIM_2D, true, true, false, false, "ser0"),
      l0);
   struct hk_api_shader *s_2d = compile_cs(
      dev1,
      build_storage_cs(GLSL_SAMPLER_DIM_2D, true, true, false, false, "ser1"),
      l1);
   struct hk_api_shader *s_full = compile_cs(
      dev2,
      build_storage_cs(GLSL_SAMPLER_DIM_2D, true, true, false, false, "ser2"),
      l2);
   CHECK(s_none->store_window_emulated_mask == 0);
   CHECK(s_2d->store_window_emulated_mask == HK_STORE_WINDOW_2D);
   CHECK(s_full->store_window_emulated_mask == HK_STORE_WINDOW_MASK);

   struct blob b_none, b_2d, b_full;
   serialize_shader(dev0, s_none, &b_none);
   serialize_shader(dev1, s_2d, &b_2d);
   serialize_shader(dev2, s_full, &b_full);

   struct hk_api_shader *out = NULL;
   /* NONE binary: matches dev0, promotes on dev1 (2D) and dev2 (FULL). */
   CHECK(deserialize_shader(dev0, &b_none, &out) == VK_SUCCESS);
   CHECK(out->store_window_emulated_mask == 0 && out->store_window_source);
   hk_api_shader_destroy(&dev0->vk, &out->vk, NULL);

   CHECK(deserialize_shader(dev1, &b_none, &out) == VK_SUCCESS);
   CHECK(out->store_window_emulated_mask == HK_STORE_WINDOW_2D &&
         out->store_window_source);
   hk_api_shader_destroy(&dev1->vk, &out->vk, NULL);

   CHECK(deserialize_shader(dev2, &b_none, &out) == VK_SUCCESS);
   CHECK(out->store_window_emulated_mask == HK_STORE_WINDOW_MASK &&
         out->store_window_source == NULL);
   hk_api_shader_destroy(&dev2->vk, &out->vk, NULL);

   /* 2D binary: refused on dev0, matches dev1, promotes on dev2 (FULL). */
   CHECK(deserialize_shader(dev0, &b_2d, &out) ==
         VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   CHECK(deserialize_shader(dev1, &b_2d, &out) == VK_SUCCESS);
   CHECK(out->store_window_emulated_mask == HK_STORE_WINDOW_2D &&
         out->store_window_source);
   hk_api_shader_destroy(&dev1->vk, &out->vk, NULL);

   CHECK(deserialize_shader(dev2, &b_2d, &out) == VK_SUCCESS);
   CHECK(out->store_window_emulated_mask == HK_STORE_WINDOW_MASK &&
         out->store_window_source == NULL);
   hk_api_shader_destroy(&dev2->vk, &out->vk, NULL);

   /* FULL binary: refused on dev0 and dev1, matches dev2. */
   CHECK(deserialize_shader(dev0, &b_full, &out) ==
         VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
   CHECK(deserialize_shader(dev1, &b_full, &out) ==
         VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
   CHECK(deserialize_shader(dev2, &b_full, &out) == VK_SUCCESS);
   CHECK(out->store_window_emulated_mask == HK_STORE_WINDOW_MASK &&
         out->store_window_source == NULL);
   hk_api_shader_destroy(&dev2->vk, &out->vk, NULL);

   blob_finish(&b_none);
   blob_finish(&b_2d);
   blob_finish(&b_full);
   hk_api_shader_destroy(&dev0->vk, &s_none->vk, NULL);
   hk_api_shader_destroy(&dev1->vk, &s_2d->vk, NULL);
   hk_api_shader_destroy(&dev2->vk, &s_full->vk, NULL);
   free(l0);
   free(l1);
   free(l2);
   destroy_fake_device(inst2, pdev2, dev2);
   destroy_fake_device(inst1, pdev1, dev1);
   destroy_fake_device(inst0, pdev0, dev0);
}

/* Late-descriptor (UPDATE_AFTER_BIND) command-buffer submit-time patching
 * transitions cleanly from NONE -> 2D_ONLY -> FULL on the same CDM record. */
static void
test_late_desc_cb_patching(void)
{
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   init_fake_device(AGX_CHIP_G17G, false, &instance, &pdev, &dev);
   struct hk_descriptor_set_layout *layout = create_storage_layout(
      pdev, VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT);

   struct hk_api_shader *s = compile_cs(
      dev,
      build_storage_cs(GLSL_SAMPLER_DIM_2D, true, true, false, false, "uab_st"),
      layout);
   CHECK(s->late_desc_lazy_twin);
   CHECK(s->lazy_twin_ref != NULL);
   CHECK(s->store_window_candidate_mask == HK_STORE_WINDOW_MASK);
   CHECK(s->store_window_emulated_mask == 0);
   CHECK(s->store_window_source != NULL);

   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   struct hk_cs *cs = calloc(1, sizeof(*cs));
   CHECK(cmd && cs);
   cmd->vk.base.device = &dev->vk;
   cmd->pack_gen = 1;
   list_inithead(&cmd->control_streams);
   cmd->lazy_twin_sites = (struct hk_lazy_twin_site_store){0};
   util_dynarray_init(&cmd->lazy_twin_refs, NULL);
   util_dynarray_init(&cmd->lazy_twin_bos, NULL);
   util_dynarray_init(&cmd->lazy_twin_border_uab_sets, NULL);
   util_dynarray_init(&cmd->lazy_twin_minmax_uab_sets, NULL);
   cs->cmd = cmd;
   cs->type = HK_CS_CDM;
   util_dynarray_init(&cs->compute_resources, NULL);
   util_dynarray_init(&cs->pending_indirect, NULL);

   uint8_t record[AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE];
   memset(record, 0, sizeof(record));
   uint8_t root_buf[256];
   memset(root_buf, 0, sizeof(root_buf));

   struct hk_lazy_twin_site site = {
      .kind = HK_LAZY_TWIN_SITE_AGX3_CDM_DIRECT,
      .ref = s->lazy_twin_ref,
      .cs = cs,
      .record = record,
      .store_window_unemulated_mask =
         hk_api_shader_store_window_unemulated_mask(s),
      .root_gpu = 0x200000000ull,
      .root_cpu = root_buf,
      .root_size = sizeof(root_buf),
      .comp = {
         .global_size = {32, 1, 1},
         .local_size = {32, 1, 1},
      },
   };
   CHECK(hk_cmd_buffer_add_lazy_twin_site(cmd, &site) == 1);
   CHECK(cmd->lazy_twin_store_window_mask == HK_STORE_WINDOW_MASK);

   /* Before any store-window view exists: no patching. */
   CHECK(hk_cmd_buffer_patch_lazy_twin_sites(cmd, false) == VK_SUCCESS);
   CHECK(p_atomic_read(&cmd->lazy_twin_patched_store_window_mask) == 0);

   /* Escalate to 2D_ONLY: record gets patched to 2D twin. */
   p_atomic_set(&pdev->store_window, HK_STORE_WINDOW_2D);
   CHECK(hk_cmd_buffer_patch_lazy_twin_sites(cmd, false) == VK_SUCCESS);
   CHECK(p_atomic_read(&cmd->lazy_twin_patched_store_window_mask) ==
         HK_STORE_WINDOW_2D);
   uint8_t after_2d[sizeof(record)];
   memcpy(after_2d, record, sizeof(record));
   bool nonzero = false;
   for (unsigned i = 0; i < sizeof(after_2d); ++i)
      nonzero |= after_2d[i] != 0;
   CHECK(nonzero);

   /* Escalate to TILED: same record gets re-patched to FULL twin. */
   p_atomic_set(&pdev->store_window, HK_STORE_WINDOW_MASK);
   CHECK(hk_cmd_buffer_patch_lazy_twin_sites(cmd, false) == VK_SUCCESS);
   CHECK(p_atomic_read(&cmd->lazy_twin_patched_store_window_mask) ==
         HK_STORE_WINDOW_MASK);
   CHECK(memcmp(after_2d, record, sizeof(record)) != 0);

   hk_cmd_buffer_reset_lazy_twin_sites(cmd);
   free(cmd->lazy_twin_sites.chunks);
   cmd->lazy_twin_sites = (struct hk_lazy_twin_site_store){0};
   util_dynarray_fini(&cmd->lazy_twin_refs);
   util_dynarray_fini(&cmd->lazy_twin_bos);
   util_dynarray_fini(&cmd->lazy_twin_border_uab_sets);
   util_dynarray_fini(&cmd->lazy_twin_minmax_uab_sets);
   util_dynarray_fini(&cs->compute_resources);
   util_dynarray_fini(&cs->pending_indirect);
   free(cs);
   free(cmd);
   hk_api_shader_destroy(&dev->vk, &s->vk, NULL);
   free(layout);
   destroy_fake_device(instance, pdev, dev);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_native_layer_operand_bypass(AGX_CHIP_G17S);
   test_native_layer_operand_bypass(AGX_CHIP_G17C);
   test_lazy_escalation(AGX_CHIP_G17G);
   test_lazy_escalation(AGX_CHIP_G17D);
   test_sparse_bda_commutativity();
   test_binary_serialization();
   test_late_desc_cb_patching();
   glsl_type_singleton_decref();
   return 0;
}
