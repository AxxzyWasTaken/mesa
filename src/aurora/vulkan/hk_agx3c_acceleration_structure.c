/*
 * Copyright © 2021 Google
 * Copyright © 2023 Valve Corporation
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * VK_KHR_acceleration_structure for Honeykrisp.
 *
 * The heavy lifting -- Morton codes, the radix sort, PLOC/HPLOC or LBVH
 * construction -- is Mesa's common builder, which produces a driver-neutral
 * binary tree in scratch memory.  All this file adds is the conversion of
 * that tree into the node format the software traversal reads (hk_bvh.h),
 * which happens in one compute dispatch per structure, plus the entry points
 * and the handful of vk_device hooks the common builder calls back into.
 */

#include "hk_acceleration_structure.h"
#include "hk_agx3c_acceleration_structure.h"
#include "hk_agx3_as_layout.h"
#include "compiler/nir/nir_builder.h"
#include "util/cache_ops.h"
#include "util/u_atomic.h"

#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_frame_anatomy.h"
#include "hk_physical_device.h"
#include "hk_query_pool.h"
#include "hk_shader.h"
#include "libagx_dgc.h"
#include "libagx_shaders.h"

#include "vk_acceleration_structure.h"
#include "vk_common_entrypoints.h"
#include "vk_format.h"
#include "vk_meta.h"
#include "vk_pipeline.h"

#include "bvh/hk_build_interface.h"
#include "hk_agx3_as_format.h"

#include "util/u_math.h"

static const uint32_t agx3_range_batch_build_leaf_spv[] = {
#include "bvh/hk_agx3_range_batch_build_leaf.spv.h"
};

static const uint32_t agx3c_leaf_morton_spv[] = {
#include "bvh/hk_agx3c_leaf_morton.spv.h"
};

static const uint32_t encode_spv[] = {
#include "bvh/hk_encode.spv.h"
};

static const uint32_t write_spv[] = {
#include "bvh/hk_bvh_write.spv.h"
};

static const uint32_t agx3_node_spv[] = {
#include "bvh/hk_agx3c_legacy_leaf.spv.h"
};

static const uint32_t agx3_node_pairs_spv[] = {
#include "bvh/hk_agx3c_legacy_leaf_pairs.spv.h"
};

static const uint32_t agx3_envelope_spv[] = {
#include "bvh/hk_agx3c_legacy_envelope.spv.h"
};

static const uint32_t agx3_static_envelopes_spv[] = {
#include "bvh/hk_agx3c_static_envelopes.spv.h"
};

static const uint32_t agx3_plan_spv[] = {
#include "bvh/hk_agx3c_legacy_plan.spv.h"
};

static const uint32_t agx3_plan_batched_spv[] = {
#include "bvh/hk_agx3c_legacy_plan_batched.spv.h"
};

static const uint32_t agx3_plan_pairs_spv[] = {
#include "bvh/hk_agx3c_legacy_plan_pairs.spv.h"
};

static const uint32_t agx3_plan_pairs_batched_spv[] = {
#include "bvh/hk_agx3c_legacy_plan_pairs_batched.spv.h"
};

static const uint32_t agx3_plan_collapse_spv[] = {
#include "bvh/hk_agx3c_legacy_plan_collapse.spv.h"
};

static const uint32_t agx3_plan_collapse_batched_spv[] = {
#include "bvh/hk_agx3c_legacy_plan_collapse_batched.spv.h"
};

static const uint32_t agx3_plan_fused_spv[] = {
#include "bvh/hk_agx3c_legacy_plan_fused.spv.h"
};

static const uint32_t agx3_plan_fused_area_spv[] = {
#include "bvh/hk_agx3c_legacy_plan_fused_area.spv.h"
};

static const uint32_t agx3_plan_fused_pairs_spv[] = {
#include "bvh/hk_agx3c_legacy_plan_fused_pairs.spv.h"
};

static const uint32_t agx3_refit_spv[] = {
#include "bvh/hk_agx3c_legacy_refit.spv.h"
};

static const uint32_t agx3_refit_batched_spv[] = {
#include "bvh/hk_agx3c_legacy_refit_batched.spv.h"
};

static const uint32_t agx3_direct_refit_grid_spv[] = {
#include "bvh/hk_agx3c_legacy_direct_refit_grid.spv.h"
};

static const uint32_t agx3_direct_refit_spv[] = {
#include "bvh/hk_agx3c_legacy_direct_refit.spv.h"
};

static const uint32_t agx3_direct_refit_f32_spv[] = {
#include "bvh/hk_agx3c_legacy_direct_refit_f32.spv.h"
};

static const uint32_t agx3_direct_refit_f16_spv[] = {
#include "bvh/hk_agx3c_legacy_direct_refit_f16.spv.h"
};

static const uint32_t agx3_node_batched_spv[] = {
#include "bvh/hk_agx3c_legacy_leaf_batched.spv.h"
};

const uint32_t *
hk_m5_agx3_node_encoder_spirv(size_t *size_B)
{
   *size_B = sizeof(agx3_node_spv);
   return agx3_node_spv;
}

const uint32_t *
hk_m5_agx3_refit_spirv(size_t *size_B)
{
   *size_B = sizeof(agx3_refit_spv);
   return agx3_refit_spv;
}

const uint32_t *
hk_m5_agx3_plan_spirv(bool fused, bool pairs, bool area_or_collapse,
                      size_t *size_B)
{
   if (fused && pairs) {
      *size_B = sizeof(agx3_plan_fused_pairs_spv);
      return agx3_plan_fused_pairs_spv;
   }
   if (fused) {
      *size_B = area_or_collapse ? sizeof(agx3_plan_fused_area_spv)
                                 : sizeof(agx3_plan_fused_spv);
      return area_or_collapse ? agx3_plan_fused_area_spv : agx3_plan_fused_spv;
   }
   if (area_or_collapse) {
      *size_B = sizeof(agx3_plan_collapse_spv);
      return agx3_plan_collapse_spv;
   }
   *size_B = pairs ? sizeof(agx3_plan_pairs_spv) : sizeof(agx3_plan_spv);
   return pairs ? agx3_plan_pairs_spv : agx3_plan_spv;
}

static void hk_flush_buffer_write_cp(VkCommandBuffer);
static void hk_m5_refit(VkCommandBuffer,
   const struct vk_acceleration_structure_build_state *, unsigned);
static void hk_m5_refit_ptrs(VkCommandBuffer,
   const struct vk_acceleration_structure_build_state *const *, uint32_t,
   unsigned);
static VkResult hk_build_leaves_batched(VkCommandBuffer, struct vk_device *,
   struct vk_meta_device *, const struct vk_acceleration_structure_build_args *,
   struct vk_acceleration_structure_build_state *, uint32_t, uint32_t);


/* Native tables have 16-byte entries and reserve ID zero. Keep the same
 * representable ID range as the old command-pool snapshots, without allocating
 * four GiB of physical memory. Each page is independently mapped once and lives
 * until device destruction; neither command recording nor submission copies or
 * patches the table. Updates of unrelated IDs can proceed while work is pending.
 */
#define HK_M5_AS_TABLE_PAGE_SIZE 0x4000u
#define HK_M5_AS_TABLE_SIZE (UINT64_C(1) << 32)
#define HK_M5_AS_TABLE_MAX_ID (UINT32_MAX / 16u - 1u)

/* Called under m5_as_lock. BO mappings are uncached CPU mappings, like the
 * default descriptor-pool path. Fence the published address before returning
 * from creation, including updates to a descriptor in pending work.
 */
static uint64_t *
hk_m5_as_table_entry(struct hk_device *dev, unsigned id)
{
   unsigned page = id / (HK_M5_AS_TABLE_PAGE_SIZE / 16);
   while (util_dynarray_num_elements(&dev->m5_as_table_pages,
                                     struct agx_bo *) <= page) {
      unsigned next = util_dynarray_num_elements(&dev->m5_as_table_pages,
                                                 struct agx_bo *);
      struct agx_bo *bo = agx_bo_create(&dev->dev, HK_M5_AS_TABLE_PAGE_SIZE,
                                      HK_M5_AS_TABLE_PAGE_SIZE, 0,
                                      "Native AS address table");
      if (!bo)
         return NULL;
      void *map = agx_bo_map(bo);
      if (!map) {
         agx_bo_unreference(&dev->dev, bo);
         return NULL;
      }
      memset(map, 0, HK_M5_AS_TABLE_PAGE_SIZE);
      struct agx_bo **slot = util_dynarray_grow(&dev->m5_as_table_pages,
                                               struct agx_bo *, 1);
      if (!slot) {
         agx_bo_unreference(&dev->dev, bo);
         return NULL;
      }
      const uint64_t address = dev->m5_as_table_va->addr +
                               (uint64_t)next * HK_M5_AS_TABLE_PAGE_SIZE;
      if (agx_bo_bind(&dev->dev, bo, address, HK_M5_AS_TABLE_PAGE_SIZE, 0,
                      DRM_ASAHI_BIND_READ)) {
         /* The reserved slot is uninitialized; roll it back without reading it. */
         dev->m5_as_table_pages.size -= sizeof(*slot);
         agx_bo_unreference(&dev->dev, bo);
         return NULL;
      }
      *slot = bo;
   }
   struct agx_bo *bo = util_dynarray_element(&dev->m5_as_table_pages,
                                             struct agx_bo *, page)[0];
   uint64_t *map = agx_bo_map(bo);
   return map ? map + 2 * (id % (HK_M5_AS_TABLE_PAGE_SIZE / 16)) : NULL;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_m5_backend_CreateAccelerationStructureKHR(VkDevice device,
   const VkAccelerationStructureCreateInfoKHR *info,
   const VkAllocationCallbacks *alloc, VkAccelerationStructureKHR *out)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VkAccelerationStructureCreateInfoKHR native_info;
   const VkDeviceAddress replay_address =
      dev->m5_native_as ? info->deviceAddress : 0;
   if (replay_address) {
      native_info = *info;
      native_info.deviceAddress = 0;
      info = &native_info;
   }
   VkResult result = vk_common_CreateAccelerationStructureKHR(device, info, alloc, out);
   if (result != VK_SUCCESS)
      return result;
   return hk_m5_backend_register_as(device, alloc, out, replay_address);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_m5_backend_CreateAccelerationStructure2KHR(
   VkDevice device, const VkAccelerationStructureCreateInfo2KHR *info,
   const VkAllocationCallbacks *alloc, VkAccelerationStructureKHR *out)
{
   VkResult result =
      vk_common_CreateAccelerationStructure2KHR(device, info, alloc, out);
   if (result != VK_SUCCESS)
      return result;
   return hk_m5_backend_register_as(device, alloc, out, 0);
}

/* Gives a new structure its ID in the native table; destroys it on failure. */
VkResult
hk_m5_backend_register_as(VkDevice device, const VkAllocationCallbacks *alloc,
                          VkAccelerationStructureKHR *out,
                          VkDeviceAddress replay_address)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   if (!dev->m5_native_as)
      return VK_SUCCESS;
   VK_FROM_HANDLE(vk_acceleration_structure, as, *out);
   if (replay_address &&
       ((as->buffer && as->buffer->device_address == 0) ||
        vk_acceleration_structure_get_va(as) != replay_address)) {
      vk_common_DestroyAccelerationStructureKHR(device, *out, alloc);
      *out = VK_NULL_HANDLE;
      return vk_error(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
   }
   bool inserted = false;
   simple_mtx_lock(&dev->m5_as_lock);
   unsigned index = 0;
   util_dynarray_foreach(&dev->m5_ases, struct vk_acceleration_structure *, p) {
      if (!*p)
         break;
      ++index;
   }
   if (index < HK_M5_AS_TABLE_MAX_ID) {
      uint64_t *entry = hk_m5_as_table_entry(dev, index + 1);
      if (entry) {
         /* Vulkan permits AS creation before the buffer's memory binding.
          * Ordinary Honeykrisp buffers acquire their address at that binding,
          * so publish it again then rather than freezing an offset-only VA. */
         /* A structure placed at an address (CreateAccelerationStructure2)
          * has it already. */
         const bool pending = as->buffer && as->buffer->device_address == 0;
         uint32_t *pending_id = pending
            ? util_dynarray_grow(&dev->m5_pending_as_ids, uint32_t, 1) : NULL;
         if (!pending || pending_id) {
            struct vk_acceleration_structure **slot;
            if (index == util_dynarray_num_elements(&dev->m5_ases,
                                                    struct vk_acceleration_structure *))
               slot = util_dynarray_grow(&dev->m5_ases,
                                         struct vk_acceleration_structure *, 1);
            else
               slot = util_dynarray_element(&dev->m5_ases,
                                             struct vk_acceleration_structure *, index);
            if (slot) {
               *slot = as;
               as->driver_resource_id = index + 1;
               if (pending) {
                  *pending_id = index + 1;
                  p_atomic_set(&dev->m5_pending_as_count,
                     util_dynarray_num_elements(&dev->m5_pending_as_ids, uint32_t));
               }
               /* A pending structure has no address until its buffer is
                * bound; hk_m5_as_buffer_bound() publishes it then. */
               *entry = pending ? 0 : ALIGN_POT(vk_acceleration_structure_get_va(as),
                                                UINT64_C(1024));
               util_post_flush_fence();
               inserted = true;
            } else if (pending) {
               /* No ID was stored in the reserved slot. */
               dev->m5_pending_as_ids.size -= sizeof(*pending_id);
            }
         }
      }
   }
   simple_mtx_unlock(&dev->m5_as_lock);
   if (!inserted) {
      vk_common_DestroyAccelerationStructureKHR(device, *out, alloc);
      *out = VK_NULL_HANDLE;
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_DestroyAccelerationStructureKHR(VkDevice device, VkAccelerationStructureKHR handle,
                                   const VkAllocationCallbacks *alloc)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(vk_acceleration_structure, as, handle);
   if (as && dev->m5_native_as) {
      simple_mtx_lock(&dev->m5_as_lock);
      uint32_t id = as->driver_resource_id;
      if (id > 0 && id <= util_dynarray_num_elements(&dev->m5_ases,
                                                     struct vk_acceleration_structure *)) {
         struct vk_acceleration_structure **slot =
            util_dynarray_element(&dev->m5_ases,
                                  struct vk_acceleration_structure *, id - 1);
         assert(*slot == as);
         *slot = NULL;
         as->driver_resource_id = 0;
         util_dynarray_delete_unordered(&dev->m5_pending_as_ids, uint32_t, id);
         p_atomic_set(&dev->m5_pending_as_count,
            util_dynarray_num_elements(&dev->m5_pending_as_ids, uint32_t));
      }
      simple_mtx_unlock(&dev->m5_as_lock);
   }
   vk_common_DestroyAccelerationStructureKHR(device, handle, alloc);
}

/* Called after a successful buffer binding. A normally pre-bound AS never
 * enters this list; its creation and every subsequent queue submission keep
 * the existing path. Only addresses which were unresolved at AS creation are
 * visited, with no shader or command-buffer mutation. */
void
hk_m5_as_buffer_bound(struct hk_device *dev, struct vk_buffer *buffer)
{
   if (!dev->m5_native_as || !p_atomic_read(&dev->m5_pending_as_count))
      return;

   bool published = false;
   simple_mtx_lock(&dev->m5_as_lock);
   for (unsigned i = 0;
        i < util_dynarray_num_elements(&dev->m5_pending_as_ids, uint32_t);) {
      uint32_t *pending = util_dynarray_element(&dev->m5_pending_as_ids,
                                               uint32_t, i);
      const uint32_t id = *pending;
      struct vk_acceleration_structure *as =
         *util_dynarray_element(&dev->m5_ases,
                                 struct vk_acceleration_structure *, id - 1);
      assert(as);
      if (as->buffer != buffer) {
         ++i;
         continue;
      }
      uint64_t *entry = hk_m5_as_table_entry(dev, id);
      assert(entry); /* The AS was published only after its page was mapped. */
      *entry = ALIGN_POT(vk_acceleration_structure_get_va(as), UINT64_C(1024));
      *pending = util_dynarray_pop(&dev->m5_pending_as_ids, uint32_t);
      published = true;
   }
   if (published)
      util_post_flush_fence();
   p_atomic_set(&dev->m5_pending_as_count,
      util_dynarray_num_elements(&dev->m5_pending_as_ids, uint32_t));
   simple_mtx_unlock(&dev->m5_as_lock);
}

static uint64_t
hk_m5_upload_as_table_count(struct hk_cmd_buffer *cmd, unsigned *table_count)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   simple_mtx_lock(&dev->m5_as_lock);
   unsigned count = util_dynarray_num_elements(&dev->m5_ases,
                                              struct vk_acceleration_structure *);
   if (table_count)
      *table_count = count;
   struct agx_ptr table = hk_pool_alloc(cmd, (count + 1) * 16, 16);
   if (table.cpu) {
      memset(table.cpu, 0, (count + 1) * 16);
      uint64_t *words = table.cpu;
      unsigned i = 1;
      util_dynarray_foreach(&dev->m5_ases, struct vk_acceleration_structure *, p) {
         if (*p)
            words[2*i] = ALIGN_POT(vk_acceleration_structure_get_va(*p), UINT64_C(1024));
         ++i;
      }
   }
   simple_mtx_unlock(&dev->m5_as_lock);
   return table.cpu ? table.gpu : 0;
}

static_assert(sizeof(struct hk_bvh_triangle_node) == 48, "node format");
static_assert(sizeof(struct hk_bvh_aabb_node) == 32, "node format");
static_assert(sizeof(struct hk_bvh_instance_node) == 120, "node format");
static_assert(sizeof(struct hk_bvh_header) == 64, "header format");
static_assert(sizeof(struct hk_bvh_box_node) == 64, "node format");
static_assert(sizeof(struct hk_agx3_leaf_job) == 64, "native node job ABI");
/* The M5 node encoder uses counts to bound its last workgroup. */
static_assert(sizeof(struct hk_agx3_leaf_args) == 40, "native node push ABI");
static_assert(sizeof(struct hk_agx3_envelope_job) == 48, "native envelope job ABI");
static_assert(sizeof(struct hk_agx3_envelope_args) == 64, "native envelope push ABI");
static_assert(sizeof(struct hk_agx3_plan_node) == 16, "native planner node ABI");
static_assert(sizeof(struct hk_agx3_plan_forest) == sizeof(struct hk_agx3_leaf_job) &&
              offsetof(struct hk_agx3_plan_forest, parent) + 4 <=
                 offsetof(struct hk_agx3_leaf_job, root_slot),
              "plan_forest budgets/links must not overlap job words written in classify");
static_assert(sizeof(struct hk_agx3_plan_state) == 32, "native planner state ABI");
static_assert(sizeof(struct hk_agx3_plan_args) == 128, "native planner push ABI");
/* The M5 layout: the plan state, then the node encoding dispatch arguments
 * the plan writes for the indirect encode (bvh/agx3_m5_legacy_plan.comp),
 * 48-byte bounding-box records within the 64-byte child slots, 1 KiB images,
 * and four 8-lane node jobs per encoding workgroup
 * (bvh/agx3_m5_legacy_leaf.comp). */
static_assert(HK_AGX3_PLAN_ENCODE_DISPATCH == sizeof(struct hk_agx3_plan_state) &&
              HK_AGX3_M5_PLAN_TAIL_B >= HK_AGX3_PLAN_ENCODE_DISPATCH +
                                           sizeof(VkDispatchIndirectCommand),
              "M5 scratch: plan state, then the encode dispatch arguments");
struct hk_agx3_m5_aabb_record {
   uint32_t marker; /* leaf type 24 */
   float min[3];
   float max[3];
   uint32_t geometry_id; /* bit 31: opaque */
   uint32_t primitive_id;
   uint32_t primitive_flags; /* bit 30: optional primitive data present */
   uint64_t primitive_data; /* relative pointer */
};
static_assert(offsetof(struct hk_agx3_m5_aabb_record, min) == 4 &&
              offsetof(struct hk_agx3_m5_aabb_record, max) == 16 &&
              offsetof(struct hk_agx3_m5_aabb_record, geometry_id) == 28 &&
              offsetof(struct hk_agx3_m5_aabb_record, primitive_id) == 32 &&
              offsetof(struct hk_agx3_m5_aabb_record, primitive_data) == 40,
              "M5 bounding-box record layout (bvh/agx3_m5_legacy_leaf.comp)");
static_assert(sizeof(struct hk_agx3_m5_aabb_record) == HK_AGX3_M5_AABB_RECORD_B &&
              HK_AGX3_M5_AABB_RECORD_B < HK_AGX3_AS_SLOT_B,
              "M5 bounding-box records pack below the slot size");
static_assert(HK_AGX3_M5_IMAGE_ALIGN == 1024, "M5 image alignment");
static_assert(HK_AGX3_M5_NODE_GROUP_LANES == 8 * HK_AGX3_NODE_JOBS_PER_GROUP,
              "M5 encoder workgroup");
static_assert(sizeof(struct hk_bvh_box_node) == HK_BVH_NODE_PREFETCH_SIZE,
              "the traversal prefetches a whole box node before it knows the "
              "node type, so no node may be larger than one");

static bool
version_refit_read(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_call)
      return false;

   const char *name = nir_instr_as_call(instr)->callee->name;
   const char decode[] = "decode_refit_triangle(";
   const char bounds[] = "read_refit_child_bounds(";
   if (!name || (strncmp(name, decode, sizeof(decode) - 1) &&
                 strncmp(name, bounds, sizeof(bounds) - 1)))
      return false;

   /* These two helpers only read memory and write their return values.
    * Inlining and SSA conversion merge those values after the branch.
    */
   b->cursor = nir_before_instr(instr);
   nir_if *branch = nir_push_if(b, nir_load_physical_sparse_nonempty_agx(b));
   branch->control = nir_selection_control_dont_flatten;
   nir_builder_instr_insert(b, nir_instr_clone(b->shader, instr));
   nir_push_else(b, branch);
   nir_instr_move(b->cursor, instr);
   nir_pop_if(b, branch);
   return true;
}

static bool
version_refit_reads(nir_shader *nir)
{
   return nir_shader_instructions_pass(nir, version_refit_read,
                                       nir_metadata_none, NULL);
}

/* Without soft faults every refit read needs a residency check, so the shader
 * carries both read paths and picks one at execution time. With soft faults
 * only stores and atomics need checks. The deferred sparse twin covers those as
 * it does for the other builder shaders, and keeps the refit free of them until
 * the device has a sparse residency buffer. */
bool
hk_m5_direct_refit_versions_reads(const struct hk_device *dev)
{
   return dev->vk.enabled_features.sparseResidencyBuffer &&
          agx_chip_g17_m5(dev->dev.chip) &&
          !hk_sparse_buffer_unmapped(&dev->dev);
}

VkResult
hk_m5_direct_refit_stage_to_nir(struct vk_device *device,
                                const VkPipelineShaderStageCreateInfo *stage,
                                nir_shader **nir)
{
   struct vk_pipeline_robustness_state rs;
   vk_pipeline_robustness_state_fill(&device->robustness_state, &rs, NULL, NULL);
   struct spirv_to_nir_options spirv =
      hk_get_spirv_options(device->physical, MESA_SHADER_COMPUTE, &rs);
   spirv.nir_pre_inline = version_refit_reads;
   const struct nir_shader_compiler_options *options =
      device->shader_ops->get_nir_options(device->physical, MESA_SHADER_COMPUTE,
                                          &rs);
   VkResult result = vk_pipeline_shader_stage_to_nir(device, 0, stage, &spirv,
                                                      options, NULL, nir);
   /* Refit selects its sparse path at execution time. Avoid the
    * application shader's deferred sparse twin for this meta pipeline. */
   if (result == VK_SUCCESS)
      (*nir)->info.internal = true;
   return result;
}

static VkResult
get_pipeline_spv_impl(struct hk_device *dev, const char *name,
                      const uint32_t *spv, uint32_t spv_size,
                      unsigned push_constant_size, VkPipeline *pipeline,
                      VkPipelineLayout *layout, bool wait_prewarm)
{
   size_t key_size = strlen(name);

   const VkPushConstantRange pc_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = push_constant_size,
   };

   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, NULL, &pc_range, name, key_size, layout);
   if (result != VK_SUCCESS)
      return result;

   VkPipeline cached = vk_meta_lookup_pipeline(&dev->meta, name, key_size);
   if (cached != VK_NULL_HANDLE) {
      *pipeline = cached;
      return VK_SUCCESS;
   }

   if (wait_prewarm) {
      hk_bvh_prewarm_wait_name(dev, name);
      cached = vk_meta_lookup_pipeline(&dev->meta, name, key_size);
      if (cached != VK_NULL_HANDLE) {
         *pipeline = cached;
         return VK_SUCCESS;
      }
   }

   const VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = spv_size,
      .pCode = spv,
   };
   VkComputePipelineCreateInfo pipeline_info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage =
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = &module_info,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .pName = "main",
         },
      .layout = *layout,
   };

   VkPipelineShaderStageNirCreateInfoMESA builtin = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
   };
   const bool direct_refit = spv == agx3_direct_refit_spv ||
      spv == agx3_direct_refit_f32_spv || spv == agx3_direct_refit_f16_spv;
   if (direct_refit && hk_m5_direct_refit_versions_reads(dev)) {
      result = hk_m5_direct_refit_stage_to_nir(&dev->vk, &pipeline_info.stage,
                                               &builtin.nir);
      if (result != VK_SUCCESS)
         return result;
      pipeline_info.stage.pNext = &builtin;
   }

   result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &pipeline_info,
                                            name, key_size, pipeline);
   ralloc_free(builtin.nir);
   return result;
}

static VkResult
get_pipeline_spv(struct hk_device *dev, const char *name, const uint32_t *spv,
                 uint32_t spv_size, unsigned push_constant_size,
                 VkPipeline *pipeline, VkPipelineLayout *layout)
{
   return get_pipeline_spv_impl(dev, name, spv, spv_size, push_constant_size,
                                pipeline, layout, true);
}

VkResult
hk_m5_bvh_prewarm_compile_spv(struct hk_device *dev, const char *name,
                              const uint32_t *spv, uint32_t spv_size,
                              unsigned push_constant_size)
{
   VkPipeline pipeline = VK_NULL_HANDLE;
   VkPipelineLayout layout = VK_NULL_HANDLE;
   return get_pipeline_spv_impl(dev, name, spv, spv_size, push_constant_size,
                                &pipeline, &layout, false);
}

static_assert(sizeof(struct hk_m5_static_envelope_task) == 16 &&
              offsetof(struct hk_m5_static_envelope_task, status) == 8,
              "static envelope task ABI");
static_assert(HK_M5_STATIC_ENVELOPES * sizeof(struct hk_m5_static_envelope_task)
                 <= HK_MAX_PUSH_SIZE, "static envelope push ABI");

struct hk_m5_as_range {
   uint64_t start, end;
};

static int
compare_as_ranges(const void *a, const void *b)
{
   const struct hk_m5_as_range *x = a, *y = b;
   return (x->start > y->start) - (x->start < y->start);
}

static bool
hk_m5_static_ranges(const struct vk_acceleration_structure_build_state *state,
                    struct hk_m5_as_range *ranges)
{
   const VkAccelerationStructureBuildGeometryInfoKHR *info = state->build_info;
   const VkBuildAccelerationStructureFlagsKHR allowed =
      VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
      VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR |
      VK_BUILD_ACCELERATION_STRUCTURE_LOW_MEMORY_BIT_KHR;
   if (info->mode != VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR ||
       info->type != VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR ||
       info->pNext || (info->flags & ~allowed) || !info->geometryCount ||
       state->config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE ||
       state->config.updateable || state->indirect_addr || state->indirect_stride)
      return false;

   uint64_t leaves = 0;
   for (uint32_t g = 0; g < info->geometryCount; ++g) {
      const VkAccelerationStructureGeometryKHR *geom =
         info->pGeometries ? &info->pGeometries[g] : info->ppGeometries[g];
      const uint32_t count = state->build_range_infos[g].primitiveCount;
      if (!count || geom->geometryType != VK_GEOMETRY_TYPE_TRIANGLES_KHR ||
          geom->pNext || geom->geometry.triangles.pNext)
         return false;
      leaves += count;
   }

   const uint32_t expected_leaves =
      state->config.triangle_presplit ? state->orig_leaf_node_count
                                      : state->leaf_node_count;
   struct hk_agx3_as_layout layout;
   if (leaves != expected_leaves ||
       !hk_agx3_as_layout_init(state->leaf_node_count, &layout))
      return false;

   /* Recheck the common builder's 32-bit scratch offsets in 64 bits before
    * using its size as the end of the interval. */
   const struct vk_scratch_layout *s = &state->scratch;
   const uint64_t encode = (uint64_t)s->header_offset + sizeof(struct vk_ir_header);
   const uint64_t internal = s->ir_offset + (uint64_t)state->leaf_node_count *
      vk_ir_node_size(VK_GEOMETRY_TYPE_TRIANGLES_KHR, state->config.build_flags);
   if ((encode & 3) || encode + layout.encode_bytes > s->ir_offset ||
       internal != s->internal_node_offset ||
       internal + (uint64_t)state->internal_node_count *
                     sizeof(struct vk_ir_box_node) > s->size)
      return false;

   VK_FROM_HANDLE(vk_acceleration_structure, dst, info->dstAccelerationStructure);
   const uint64_t base = vk_acceleration_structure_get_va(dst);
   const uint64_t scratch = info->scratchData.deviceAddress;
   const uint64_t limit = UINT64_C(1) << 48;
   if (!base || base >= limit || dst->size > limit - base ||
       dst->size < layout.as_bytes || !scratch || (scratch & 127) ||
       scratch >= limit || s->size > limit - scratch)
      return false;

   ranges[0] = (struct hk_m5_as_range){base, base + dst->size};
   ranges[1] = (struct hk_m5_as_range){scratch, scratch + s->size};
   return true;
}

bool
hk_m5_can_batch_static_envelopes(
   const struct vk_acceleration_structure_build_state *states, uint32_t count)
{
   if (count < 2)
      return false;

   /* Vulkan requires independent builds. Check address intervals across the
    * whole call, including cross-chunk scratch/destination aliases, without
    * reordering any jobs. Allocation failure just selects single dispatches. */
   struct hk_m5_as_range local[64];
   struct hk_m5_as_range *ranges = count <= ARRAY_SIZE(local) / 2
      ? local : calloc(count, 2 * sizeof(*ranges));
   if (!ranges)
      return false;

   bool ok = false;
   for (size_t i = 0; i < count; ++i) {
      if (!hk_m5_static_ranges(&states[i], &ranges[2 * i]))
         goto done;
   }

   qsort(ranges, (size_t)count * 2, sizeof(*ranges), compare_as_ranges);
   for (size_t i = 1; i < (size_t)count * 2; ++i) {
      if (ranges[i].start < ranges[i - 1].end)
         goto done;
   }
   ok = true;

done:
   if (ranges != local)
      free(ranges);
   return ok;
}

struct hk_m5_build_item {
   struct hk_agx3_plan_args plan;
   VkDeviceAddress node_status;
   VkDeviceAddress envelope_status;
   const struct vk_acceleration_structure_build_state *save;
   uint64_t retained_offset;
   uint64_t retained_bytes;
   bool pairs;
   struct hk_m5_plan_schedule schedule;
};

static_assert(sizeof(struct hk_agx3_plan_forest) == sizeof(struct hk_agx3_leaf_job) &&
              offsetof(struct hk_agx3_plan_forest, height) <=
                 offsetof(struct hk_agx3_leaf_job, root_slot),
              "plan forests lie in the jobs, clear of the words phase 2 writes");
static_assert(VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR ==
                 HK_AGX3_PLAN_BUILD_ALLOW_UPDATE,
              "agx3c_legacy_plan.comp tests build_flags bit 0 for allow_update");
static_assert(VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR ==
                 HK_AGX3_PLAN_BUILD_PREFER_FAST_BUILD,
              "agx3c_legacy_plan.comp tests build_flags bit 3 for prefer_fast_build");
static_assert(HK_M5_PLAN_COLLAPSE == HK_AGX3_PLAN_COLLAPSE,
              "HK_M5_PLAN_COLLAPSE must match HK_AGX3_PLAN_COLLAPSE");

static uint32_t
hk_m5_plan_phase_threads(const struct hk_agx3_plan_args *args, unsigned phase)
{
   if (phase == HK_M5_PLAN_COLLAPSE &&
       !HK_AGX3_PLAN_BY_AREA(args->build_flags))
      return 0;
   if (phase == HK_M5_PLAN_LINK || phase == HK_M5_PLAN_COLLAPSE ||
       phase == HK_M5_PLAN_CLASSIFY)
      return args->node_bound > args->leaf_bound
                ? args->node_bound - args->leaf_bound : 1;
   if (phase == HK_M5_PLAN_FINISH)
      return 1;
   return args->node_bound;
}

static void
hk_m5_dispatch_batched_plan_phase(VkCommandBuffer command_buffer,
                                  struct vk_device *device,
                                  VkPipeline pipeline,
                                  VkPipelineLayout layout,
                                  uint64_t tasks_gpu,
                                  uint64_t group_ends_gpu,
                                  uint32_t task_count,
                                  uint32_t total_groups,
                                  uint32_t phase)
{
   struct hk_agx3_plan_batch_args push = {
      .tasks = tasks_gpu,
      .group_ends = group_ends_gpu,
      .count = task_count,
      .phase = phase,
   };
   vk_common_CmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                             pipeline);
   const uint32_t group_size = 64;
   const uint32_t limit =
      MIN2(device->physical->properties.maxComputeWorkGroupCount[0],
           UINT32_MAX / group_size);
   for (uint32_t first = 0; first < total_groups;) {
      const uint32_t groups = MIN2(total_groups - first, limit);
      push.base_group = first;
      vk_common_CmdPushConstants(command_buffer, layout,
                                 VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push),
                                 &push);
      hk_cmd_dispatch_unaligned(command_buffer, groups * group_size, 1, 1);
      first += groups;
   }
}

/* Plans and encodes a batch of non-update M5 structures phase by phase so
 * independent builds share each CDM barrier. Small builds
 * (node_bound <= HK_AGX3_PLAN_FUSED_MAX_NODES) finish in one group during
 * phase 0, and multi-phase builds sharing a plan program coalesce each phase
 * into a single batched dispatch. Because instance encoding derives table
 * offsets from the plan state and leaf_bound, node encoding, envelopes, and
 * retained plan saves write disjoint regions and execute together without a
 * trailing barrier between them. */
static VkResult
hk_cmd_build_agx3_batch_from_ir(VkCommandBuffer command_buffer,
                                struct hk_m5_build_item *items,
                                uint32_t count, bool static_batch)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, command_buffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!count)
      return VK_SUCCESS;

   enum {
      STAGE_PLAN,
      STAGE_PLAN_PAIRS,
      STAGE_PLAN_COLLAPSE,
      STAGE_PLAN_BATCHED,
      STAGE_PLAN_PAIRS_BATCHED,
      STAGE_PLAN_COLLAPSE_BATCHED,
      STAGE_PLAN_FUSED,
      STAGE_PLAN_FUSED_AREA,
      STAGE_PLAN_FUSED_PAIRS,
      STAGE_NODE,
      STAGE_NODE_PAIRS,
      STAGE_ENVELOPE,
      STAGE_STATIC_ENVELOPES,
      STAGE_COUNT,
   };
   static_assert(STAGE_PLAN == 0 && STAGE_PLAN_PAIRS == 1 &&
                    STAGE_PLAN_PAIRS_BATCHED ==
                       STAGE_PLAN_BATCHED + STAGE_PLAN_PAIRS,
                 "M5 batched plan stage index layout");
   static const struct {
      const char *name;
      const uint32_t *code;
      size_t size;
      unsigned push_size;
   } stages[STAGE_COUNT] = {
      [STAGE_PLAN] = {"hk-agx3-plan", agx3_plan_spv, sizeof(agx3_plan_spv),
                      sizeof(struct hk_agx3_plan_args)},
      [STAGE_PLAN_PAIRS] = {"hk-agx3-plan-pairs", agx3_plan_pairs_spv,
                            sizeof(agx3_plan_pairs_spv),
                            sizeof(struct hk_agx3_plan_args)},
      [STAGE_PLAN_COLLAPSE] = {"hk-agx3-plan-collapse", agx3_plan_collapse_spv,
                               sizeof(agx3_plan_collapse_spv),
                               sizeof(struct hk_agx3_plan_args)},
      [STAGE_PLAN_BATCHED] = {"hk-agx3-plan-batched", agx3_plan_batched_spv,
                              sizeof(agx3_plan_batched_spv),
                              sizeof(struct hk_agx3_plan_batch_args)},
      [STAGE_PLAN_PAIRS_BATCHED] = {"hk-agx3-plan-pairs-batched",
                                    agx3_plan_pairs_batched_spv,
                                    sizeof(agx3_plan_pairs_batched_spv),
                                    sizeof(struct hk_agx3_plan_batch_args)},
      [STAGE_PLAN_COLLAPSE_BATCHED] = {"hk-agx3-plan-collapse-batched",
                                       agx3_plan_collapse_batched_spv,
                                       sizeof(agx3_plan_collapse_batched_spv),
                                       sizeof(struct hk_agx3_plan_batch_args)},
      [STAGE_PLAN_FUSED] = {"hk-agx3-plan-fused", agx3_plan_fused_spv,
                            sizeof(agx3_plan_fused_spv),
                            sizeof(struct hk_agx3_plan_args)},
      [STAGE_PLAN_FUSED_AREA] = {"hk-agx3-plan-fused-area",
                                 agx3_plan_fused_area_spv,
                                 sizeof(agx3_plan_fused_area_spv),
                                 sizeof(struct hk_agx3_plan_args)},
      [STAGE_PLAN_FUSED_PAIRS] = {"hk-agx3-plan-fused-pairs",
                                  agx3_plan_fused_pairs_spv,
                                  sizeof(agx3_plan_fused_pairs_spv),
                                  sizeof(struct hk_agx3_plan_args)},
      [STAGE_NODE_PAIRS] = {"hk-agx3-node-encode-pairs", agx3_node_pairs_spv,
                            sizeof(agx3_node_pairs_spv),
                            sizeof(struct hk_agx3_leaf_args)},
      [STAGE_NODE] = {"hk-agx3-node-encode", agx3_node_spv,
                      sizeof(agx3_node_spv), sizeof(struct hk_agx3_leaf_args)},
      [STAGE_ENVELOPE] = {"hk-agx3-as-envelope", agx3_envelope_spv,
                          sizeof(agx3_envelope_spv),
                          sizeof(struct hk_m5_envelope_args)},
      [STAGE_STATIC_ENVELOPES] = {
         "hk-agx3c-static-envelopes", agx3_static_envelopes_spv,
         sizeof(agx3_static_envelopes_spv),
         HK_M5_STATIC_ENVELOPES * sizeof(struct hk_m5_static_envelope_task),
      },
   };

   uint32_t needed_mask = 0;
   uint32_t unfused_count[2] = {0, 0};
   uint64_t unfused_groups[2] = {0, 0};
   uint32_t collapse_mask = 0;
   const struct vk_acceleration_structure_build_state *stack_saves[32];
   const struct vk_acceleration_structure_build_state **save_states =
      count <= ARRAY_SIZE(stack_saves)
         ? stack_saves
         : malloc(count * sizeof(*save_states));
   if (!save_states)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   uint32_t save_count = 0;

   for (uint32_t i = 0; i < count; ++i) {
      assert(!static_batch || (!items[i].save && !items[i].retained_offset &&
                               !items[i].retained_bytes));
      const bool fused = hk_m5_plan_is_fused(items[i].plan.node_bound,
                                             HK_AGX3_PLAN_FUSED_MAX_NODES);
      const bool by_area = HK_AGX3_PLAN_BY_AREA(items[i].plan.build_flags);
      const unsigned node_stage = items[i].pairs ? STAGE_NODE_PAIRS : STAGE_NODE;
      assert(!items[i].save ||
             (items[i].plan.build_flags &
              VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR));
      assert(!items[i].pairs || (!items[i].save && by_area));
      items[i].schedule = hk_m5_schedule_plan(fused, by_area);
      if (fused) {
         needed_mask |= 1u << (items[i].pairs ? STAGE_PLAN_FUSED_PAIRS
                               : by_area      ? STAGE_PLAN_FUSED_AREA
                                              : STAGE_PLAN_FUSED);
      } else {
         const unsigned st = items[i].pairs ? STAGE_PLAN_PAIRS : STAGE_PLAN;
         unfused_count[st]++;
         unfused_groups[st] +=
            MAX2(DIV_ROUND_UP((uint64_t)items[i].plan.node_bound, 64u), 1u);
         if (by_area)
            collapse_mask |= 1u << st;
      }
      needed_mask |= 1u << node_stage;
      if (items[i].save)
         save_states[save_count++] = items[i].save;
   }

   const uint32_t max_wg_x =
      dev->vk.physical->properties.maxComputeWorkGroupCount[0];
   bool plan_batched[2] = {false, false};
   for (unsigned st = 0; st < 2; ++st) {
      plan_batched[st] =
         unfused_count[st] > 1 &&
         unfused_count[st] <= UINT32_MAX / sizeof(struct hk_agx3_plan_args) &&
         unfused_groups[st] <= max_wg_x;
      if (unfused_count[st]) {
         needed_mask |= 1u << (plan_batched[st] ? st + STAGE_PLAN_BATCHED : st);
      }
      if (collapse_mask & (1u << st)) {
         needed_mask |= 1u << (plan_batched[st] ? STAGE_PLAN_COLLAPSE_BATCHED
                                                : STAGE_PLAN_COLLAPSE);
      }
   }

   const unsigned envelope_stage =
      static_batch ? STAGE_STATIC_ENVELOPES : STAGE_ENVELOPE;
   needed_mask |= 1u << envelope_stage;
   VkPipeline pipeline[STAGE_COUNT] = {0};
   VkPipelineLayout layout[STAGE_COUNT] = {0};
   u_foreach_bit(st, needed_mask) {
      VkResult result = get_pipeline_spv(
         dev, stages[st].name, stages[st].code, stages[st].size,
         stages[st].push_size, &pipeline[st], &layout[st]);
      if (result != VK_SUCCESS) {
         if (save_states != stack_saves)
            free(save_states);
         return result;
      }
   }

   /* Upload multi-phase task tables once for batched plan stages. */
   uint64_t plan_tasks[2] = {0, 0};
   for (unsigned st = 0; st < 2; ++st) {
      if (!plan_batched[st])
         continue;
      struct agx_ptr upload = hk_pool_alloc(
         cmd, unfused_count[st] * sizeof(struct hk_agx3_plan_args), 8);
      if (!upload.cpu) {
         if (save_states != stack_saves)
            free(save_states);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
      struct hk_agx3_plan_args *tasks = upload.cpu;
      uint32_t t = 0;
      for (uint32_t i = 0; i < count; ++i) {
         if (items[i].schedule.count == 1)
            continue;
         const unsigned item_st =
            items[i].pairs ? STAGE_PLAN_PAIRS : STAGE_PLAN;
         if (item_st == st)
            tasks[t++] = items[i].plan;
      }
      assert(t == unfused_count[st]);
      plan_tasks[st] = upload.gpu;
   }

   /* Fused plans, initialization and retained IR saves run together. All
    * planning phases use fixed direct dispatches; only the final node-encoding
    * dispatch consumes indirect arguments. */
   const bool any_unfused = unfused_count[0] > 0 || unfused_count[1] > 0;
   static const uint8_t phase_order[] = {
      HK_M5_PLAN_INIT, HK_M5_PLAN_LINK, HK_M5_PLAN_COLLAPSE,
      HK_M5_PLAN_CLASSIFY, HK_M5_PLAN_EMIT, HK_M5_PLAN_FINISH,
   };
   const unsigned phase_count = any_unfused ? ARRAY_SIZE(phase_order) : 1;
   unsigned bound_stage = STAGE_COUNT;
   for (unsigned p = 0; p < phase_count; ++p) {
      const unsigned phase = phase_order[p];
      const bool collapse = phase == HK_M5_PLAN_COLLAPSE;
      if (collapse && !collapse_mask)
         continue;

      /* Run fused single-workgroup builds during phase 0. */
      if (p == 0) {
         for (uint32_t i = 0; i < count; ++i) {
            if (items[i].schedule.count != 1)
               continue;
            const struct hk_agx3_plan_args *args = &items[i].plan;
            const bool by_area = HK_AGX3_PLAN_BY_AREA(args->build_flags);
            const unsigned stage = items[i].pairs ? STAGE_PLAN_FUSED_PAIRS
                                   : by_area      ? STAGE_PLAN_FUSED_AREA
                                                  : STAGE_PLAN_FUSED;
            if (bound_stage != stage) {
               vk_common_CmdBindPipeline(command_buffer,
                                         VK_PIPELINE_BIND_POINT_COMPUTE,
                                         pipeline[stage]);
               bound_stage = stage;
            }
            struct hk_agx3_plan_args push = *args;
            push.phase = HK_M5_PLAN_INIT;
            vk_common_CmdPushConstants(command_buffer, layout[stage],
                                       VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                       sizeof(push), &push);
            hk_cmd_dispatch_unaligned(command_buffer,
                                      HK_AGX3_PLAN_FUSED_GROUP_SIZE, 1, 1);
         }
      }

      /* Run multi-phase builds, coalescing each program group into one batched
       * dispatch per phase when > 1 build shares it. */
      for (unsigned st = 0; st < 2; ++st) {
         if (!unfused_count[st] || (collapse && !(collapse_mask & (1u << st))))
            continue;
         if (plan_batched[st]) {
            struct agx_ptr ends =
               hk_pool_alloc(cmd, unfused_count[st] * sizeof(uint32_t), 4);
            if (!ends.cpu) {
               if (save_states != stack_saves)
                  free(save_states);
               return VK_ERROR_OUT_OF_HOST_MEMORY;
            }
            uint32_t *group_ends = ends.cpu;
            uint32_t t = 0, cursor = 0;
            for (uint32_t i = 0; i < count; ++i) {
               if (items[i].schedule.count == 1)
                  continue;
               const unsigned item_st =
                  items[i].pairs ? STAGE_PLAN_PAIRS : STAGE_PLAN;
               if (item_st != st)
                  continue;
               const uint32_t threads =
                  hk_m5_plan_phase_threads(&items[i].plan, phase);
               cursor += DIV_ROUND_UP(threads, 64u);
               group_ends[t++] = cursor;
            }
            assert(t == unfused_count[st]);
            if (cursor > 0) {
               const unsigned stage =
                  collapse ? STAGE_PLAN_COLLAPSE_BATCHED
                           : st + STAGE_PLAN_BATCHED;
               hk_m5_dispatch_batched_plan_phase(
                  command_buffer, &dev->vk, pipeline[stage], layout[stage],
                  plan_tasks[st], ends.gpu, unfused_count[st], cursor, phase);
               bound_stage = stage;
            }
            continue;
         }
         for (uint32_t i = 0; i < count; ++i) {
            if (items[i].schedule.count == 1)
               continue;
            const unsigned item_st =
               items[i].pairs ? STAGE_PLAN_PAIRS : STAGE_PLAN;
            if (item_st != st)
               continue;
            const uint32_t threads =
               hk_m5_plan_phase_threads(&items[i].plan, phase);
            if (!threads)
               continue;
            const unsigned stage = collapse ? STAGE_PLAN_COLLAPSE : st;
            if (bound_stage != stage) {
               vk_common_CmdBindPipeline(command_buffer,
                                         VK_PIPELINE_BIND_POINT_COMPUTE,
                                         pipeline[stage]);
               bound_stage = stage;
            }
            struct hk_agx3_plan_args push = items[i].plan;
            push.phase = phase;
            vk_common_CmdPushConstants(command_buffer, layout[stage],
                                       VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                       sizeof(push), &push);
            hk_cmd_dispatch_unaligned(command_buffer, threads, 1, 1);
         }
      }
      if (p == 0 && save_count) {
         hk_m5_refit_ptrs(command_buffer, save_states, save_count,
                          HK_M5_REFIT_SAVE_IR);
         bound_stage = STAGE_COUNT;
      }
      vk_bvh_build_barrier_compute_to_compute(command_buffer,
                                              p + 1 == phase_count);
   }

   /* Encode nodes, save retained plans, and emit envelopes for every build in
    * the batch with no barrier between them: TLAS instance encoding computes
    * transform/pointer table offsets from counts->next_slot and leaf_bound
    * directly, and SAVE_PLAN writes dst plan storage disjoint from encoded
    * nodes and envelopes. Dispatch indirect STAGE_NODE first so the deferred
    * pure-SSBO visibility flush lands once right after planning instead of
    * serializing STAGE_NODE behind SAVE_PLAN. */
   for (uint32_t i = 0; i < count; ++i) {
      const unsigned stage = items[i].pairs ? STAGE_NODE_PAIRS : STAGE_NODE;
      if (bound_stage != stage) {
         vk_common_CmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                   pipeline[stage]);
         bound_stage = stage;
      }
      const struct hk_agx3_plan_args *args = &items[i].plan;
      const struct hk_agx3_leaf_args encode = {
         .jobs = args->jobs,
         .status = items[i].node_status,
         .job_count = args->node_bound,
         .counts = args->state,
         .leaf_bound = args->leaf_bound,
         .flags = (agx_chip_is_agx3d(dev->dev.chip)
                      ? (HK_M5_LEAF_FLAG_G18_AABB |
                         HK_M5_LEAF_FLAG_FULL_INSTANCE_BOUNDS)
                      : 0u) |
                  (args->geometry_type == VK_GEOMETRY_TYPE_INSTANCES_KHR
                      ? HK_M5_LEAF_FLAG_TOP_LEVEL : 0u),
      };
      vk_common_CmdPushConstants(command_buffer, layout[stage],
                                 VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                 sizeof(encode), &encode);
      hk_cmd_dispatch_indirect_addr(
         command_buffer, args->state + HK_AGX3_PLAN_ENCODE_DISPATCH);
   }

   if (save_count) {
      hk_m5_refit_ptrs(command_buffer, save_states, save_count,
                       HK_M5_REFIT_SAVE_PLAN);
      bound_stage = STAGE_COUNT;
   }
   if (save_states != stack_saves)
      free(save_states);

   vk_common_CmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                             pipeline[envelope_stage]);
   if (static_batch) {
      /* The final plan barrier already published these independent jobs.
       * Each lane writes the same header, descriptor and status as a single
       * envelope dispatch. Never merge work across build calls. */
      for (uint32_t first = 0; first < count;) {
         struct hk_m5_static_envelope_task tasks[HK_M5_STATIC_ENVELOPES] = {0};
         const uint32_t n = MIN2(count - first, HK_M5_STATIC_ENVELOPES);
         for (uint32_t j = 0; j < n; ++j) {
            const struct hk_m5_build_item *item = &items[first + j];
            tasks[j].job = item->plan.envelope;
            tasks[j].status = item->envelope_status;
         }
         vk_common_CmdPushConstants(command_buffer, layout[envelope_stage],
                                    VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                    sizeof(tasks), tasks);
         hk_cmd_dispatch_unaligned(command_buffer, n, 1, 1);
         first += n;
      }
      return VK_SUCCESS;
   }

   for (uint32_t i = 0; i < count; ++i) {
      const struct hk_agx3_plan_args *args = &items[i].plan;
      const struct hk_m5_envelope_args finish = {
         .jobs = args->envelope,
         .status = items[i].envelope_status,
         .job_count = 1,
         .retained_offset = items[i].retained_offset,
         .retained_bytes = items[i].retained_bytes,
      };
      vk_common_CmdPushConstants(command_buffer, layout[STAGE_ENVELOPE],
                                 VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                 sizeof(finish), &finish);
      hk_cmd_dispatch_unaligned(command_buffer, 1, 1, 1);
   }
   return VK_SUCCESS;
}

/* External prebuilt-IR import callers keep the full topology planner. */
VkResult
hk_m5_backend_cmd_build_agx3_from_ir(VkCommandBuffer command_buffer,
                        const struct hk_agx3_plan_args *args,
                        VkDeviceAddress node_status,
                        VkDeviceAddress envelope_status)
{
   struct hk_m5_build_item item = {
      .plan = *args,
      .node_status = node_status,
      .envelope_status = envelope_status,
      .save = NULL,
   };
   return hk_cmd_build_agx3_batch_from_ir(command_buffer, &item, 1, false);
}

/* ---------------------------------------------------------------- */
/* Layout                                                            */

static void
hk_leaf_node_sizes(VkGeometryTypeKHR geometry_type, uint32_t *ir_size,
                   uint32_t *out_size)
{
   switch (geometry_type) {
   case VK_GEOMETRY_TYPE_TRIANGLES_KHR:
      *ir_size = sizeof(struct vk_ir_triangle_node);
      *out_size = sizeof(struct hk_bvh_triangle_node);
      return;
   case VK_GEOMETRY_TYPE_AABBS_KHR:
      *ir_size = sizeof(struct vk_ir_aabb_node);
      *out_size = sizeof(struct hk_bvh_aabb_node);
      return;
   default:
      *ir_size = sizeof(struct vk_ir_instance_node);
      *out_size = sizeof(struct hk_bvh_instance_node);
      return;
   }
}

/* Common-builder leaf record consumed by the native planner/encoder. */
static uint32_t
hk_agx3_ir_leaf_size(VkGeometryTypeKHR geometry_type)
{
   switch (geometry_type) {
   case VK_GEOMETRY_TYPE_INSTANCES_KHR:
      return sizeof(struct vk_ir_instance_node);
   case VK_GEOMETRY_TYPE_AABBS_KHR:
      return sizeof(struct vk_ir_aabb_node);
   default:
      return sizeof(struct vk_ir_triangle_node);
   }
}

static VkDeviceSize
hk_as_size(VkGeometryTypeKHR geometry_type, uint32_t leaf_node_count)
{
   /* The common builder always produces MAX2(leaves, 2) - 1 internal nodes,
    * so a one-primitive structure still has a root to point at. */
   uint32_t internal_node_count = MAX2(leaf_node_count, 2) - 1;

   uint32_t ir_size, out_size;
   hk_leaf_node_sizes(geometry_type, &ir_size, &out_size);

   uint32_t nodes_size = internal_node_count * sizeof(struct hk_bvh_box_node) +
                         leaf_node_count * out_size;

   /* Pad so the traversal's unconditional whole-node prefetch of the last
    * node cannot read past the allocation. */
   nodes_size = util_align_npot(nodes_size, HK_BVH_NODE_PREFETCH_SIZE);

   return sizeof(struct hk_bvh_header) + nodes_size;
}

static VkDeviceSize
hk_agx3_retained_offset(const struct vk_acceleration_structure_build_state *state)
{
   struct hk_agx3_as_layout layout;
   if (!hk_agx3_as_layout_init(state->leaf_node_count, &layout))
      return 0;
   return ALIGN_POT(layout.as_bytes +
      (vk_get_as_geometry_type(state->build_info) == VK_GEOMETRY_TYPE_INSTANCES_KHR
          ? (uint64_t)state->leaf_node_count * 80 : 0), 8);
}

/* Where an updatable structure keeps its build's plan: after its IR
 * topology (hk_m5_refit_args). */
static VkDeviceSize
hk_m5_plan_offset(const struct vk_acceleration_structure_build_state *state)
{
   return ALIGN_POT(hk_agx3_retained_offset(state) + sizeof(struct vk_ir_header) +
                    (uint64_t)state->internal_node_count *
                       sizeof(struct vk_ir_box_node), 8);
}

VkDeviceSize
hk_m5_get_as_size(VkDevice _device,
                  const struct vk_acceleration_structure_build_state *state)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   if (dev->m5_native_as) {
      struct hk_agx3_as_layout layout;
      if (!hk_agx3_as_layout_init(state->leaf_node_count, &layout))
         return 0;
      /* A valid layout bounds node_bound well below 2^26, so the plan's
       * 32-bit size cannot wrap. */
      if (state->build_info->flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR)
         return hk_m5_plan_offset(state) +
                HK_M5_PLAN_BYTES(layout.node_bound, state->leaf_node_count);
      return layout.as_bytes +
         (vk_get_as_geometry_type(state->build_info) == VK_GEOMETRY_TYPE_INSTANCES_KHR
             ? (uint64_t)state->leaf_node_count * 80 : 0);
   }
   return hk_as_size(vk_get_as_geometry_type(state->build_info),
                     state->leaf_node_count);
}

VkDeviceSize
hk_m5_encode_scratch_size(VkDevice _device,
                          const struct vk_acceleration_structure_build_state *state)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   struct hk_agx3_as_layout layout;
   return dev->m5_native_as &&
          hk_agx3_as_layout_init(state->leaf_node_count, &layout)
             ? layout.encode_bytes : 0;
}

static uint64_t
hk_as_native_va(struct vk_acceleration_structure *as)
{
   return ALIGN_POT(vk_acceleration_structure_get_va(as), UINT64_C(1024));
}

VKAPI_ATTR VkDeviceAddress VKAPI_CALL
hk_m5_backend_GetAccelerationStructureDeviceAddressKHR(
   VkDevice _device, const VkAccelerationStructureDeviceAddressInfoKHR *info)
{
   VK_FROM_HANDLE(vk_acceleration_structure, as, info->accelerationStructure);
   /* The address of the structure's storage, as for every other driver:
    * applications (vkd3d-proton for D3D12) place structures at 256-byte
    * aligned buffer addresses and use those addresses directly. Everything
    * that reads the native image from an address rounds it up to the image
    * alignment (hk_as_native_va()). */
   return vk_acceleration_structure_get_va(as);
}

/* ---------------------------------------------------------------- */
/* Encode                                                            */

static VkResult
hk_encode_prepare(VkCommandBuffer commandBuffer,
                  const struct vk_acceleration_structure_build_state *state)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (dev->m5_native_as)
      return VK_SUCCESS;

   VkPipeline pipeline;
   VkPipelineLayout layout;
   VkResult result =
      get_pipeline_spv(dev, "hk-bvh-encode", encode_spv, sizeof(encode_spv),
                       sizeof(struct hk_encode_args), &pipeline, &layout);
   if (result != VK_SUCCESS)
      return result;

   vk_common_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                             pipeline);
   return VK_SUCCESS;
}

static void
hk_encode_as(VkCommandBuffer commandBuffer,
             const struct vk_acceleration_structure_build_state *state)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, dst,
                  state->build_info->dstAccelerationStructure);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   VkGeometryTypeKHR geometry_type =
      vk_get_as_geometry_type(state->build_info);

   uint32_t ir_size, out_size;
   hk_leaf_node_sizes(geometry_type, &ir_size, &out_size);

   VkDeviceAddress scratch = state->build_info->scratchData.deviceAddress;
   uint32_t internal_bound = MAX2(state->leaf_node_count, 2) - 1;

   VkPipeline pipeline;
   VkPipelineLayout layout;
   if (get_pipeline_spv(dev, "hk-bvh-encode", encode_spv, sizeof(encode_spv),
                        sizeof(struct hk_encode_args), &pipeline,
                        &layout) != VK_SUCCESS)
      return;

   const struct hk_encode_args args = {
      .intermediate_bvh = scratch + state->scratch.ir_offset,
      .output_bvh = vk_acceleration_structure_get_va(dst),
      .header = scratch + state->scratch.header_offset,
      .root_offset = state->leaf_node_count * ir_size,
      .internal_node_bound = internal_bound,
      .leaf_node_bound = state->leaf_node_count,
      .geometry_type = geometry_type,
      .as_size = hk_as_size(geometry_type, state->leaf_node_count),
   };
   vk_common_CmdPushConstants(commandBuffer, layout,
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args),
                              &args);

   /* One invocation per output node.  The shader clamps against the counts
    * the builder wrote into the header, which can be smaller than this bound
    * when leaves turn out inactive. */
   hk_cmd_dispatch_unaligned(commandBuffer,
                             internal_bound + state->leaf_node_count, 1, 1);
}

/* The native planner emits paired triangles only for non-updateable builds.
 * Eligible for direct-to-native in-place triangle BLAS refit:
 * reads vertices straight from Vulkan geometry buffers, writes native M5 leaf
 * and inner nodes in place, and writes the BLAS envelope without IR scratch
 * round-trips or intermediate CDM barriers. Out-of-place, AABB, TLAS, quad,
 * and indirect updates stay on the retained-plan batched fallback. */
static bool
hk_m5_direct_triangle_update(const struct vk_acceleration_structure_build_state *state)
{
   const VkAccelerationStructureBuildGeometryInfoKHR *info = state->build_info;
   return info->srcAccelerationStructure == info->dstAccelerationStructure &&
          info->type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR &&
          vk_get_as_geometry_type(info) == VK_GEOMETRY_TYPE_TRIANGLES_KHR &&
          state->leaf_node_count > 0 && state->config.updateable &&
          !(state->config.build_flags & VK_BUILD_FLAG_HAS_QUADS) &&
          !state->indirect_addr;
}

static enum hk_m5_direct_refit_mode
hk_m5_direct_refit_mode(const struct vk_acceleration_structure_build_state *state)
{
   const VkAccelerationStructureBuildGeometryInfoKHR *info = state->build_info;
   enum hk_m5_direct_refit_mode mode = HK_M5_DIRECT_REFIT_GENERIC;
   for (uint32_t i = 0; i < info->geometryCount; ++i) {
      const VkAccelerationStructureBuildRangeInfoKHR *range = &state->build_range_infos[i];
      if (!range->primitiveCount)
         continue;
      const VkAccelerationStructureGeometryKHR *geom =
         info->pGeometries ? &info->pGeometries[i] : info->ppGeometries[i];
      const VkAccelerationStructureGeometryTrianglesDataKHR *tri =
         &geom->geometry.triangles;
      if (tri->transformData.deviceAddress)
         return HK_M5_DIRECT_REFIT_GENERIC;

      enum hk_m5_direct_refit_mode vertex_mode;
      uint32_t alignment;
      switch (tri->vertexFormat) {
      case VK_FORMAT_R32G32B32_SFLOAT:
      case VK_FORMAT_R32G32B32A32_SFLOAT:
         vertex_mode = HK_M5_DIRECT_REFIT_F32;
         alignment = 4;
         break;
      case VK_FORMAT_R16G16B16A16_SFLOAT:
         vertex_mode = HK_M5_DIRECT_REFIT_F16;
         alignment = 2;
         break;
      default:
         return HK_M5_DIRECT_REFIT_GENERIC;
      }

      uint64_t addr = tri->vertexData.deviceAddress;
      switch (tri->indexType) {
      case VK_INDEX_TYPE_NONE_KHR:
         addr += range->primitiveOffset;
         break;
      case VK_INDEX_TYPE_UINT16:
      case VK_INDEX_TYPE_UINT32:
         break;
      default:
         return HK_M5_DIRECT_REFIT_GENERIC;
      }
      /* Once the stride is aligned, firstVertex cannot change alignment. */
      if ((addr | tri->vertexStride) & (alignment - 1))
         return HK_M5_DIRECT_REFIT_GENERIC;
      if (mode != HK_M5_DIRECT_REFIT_GENERIC && mode != vertex_mode)
         return HK_M5_DIRECT_REFIT_GENERIC;
      mode = vertex_mode;
   }
   return mode;
}

uint32_t
hk_m5_partition_updates(
   const struct vk_acceleration_structure_build_state *states,
   uint32_t *order, uint32_t count,
   struct hk_m5_direct_refit_batch direct[HK_M5_DIRECT_REFIT_MODE_COUNT])
{
   uint32_t fallback_count = 0;
   for (uint32_t u = 0; u < count; ++u) {
      const uint32_t idx = order[u];
      if (hk_m5_direct_triangle_update(&states[idx])) {
         const enum hk_m5_direct_refit_mode mode = hk_m5_direct_refit_mode(&states[idx]);
         direct[mode].order[direct[mode].count++] = idx;
      } else {
         order[fallback_count++] = idx;
      }
   }
   return fallback_count;
}

/* The arguments of one refit phase of one structure (hk_m5_refit_args) and
 * its thread count. The layout is that of the destination; the shader finds
 * what an update's source keeps, whose bound can be another. */
static bool
hk_m5_refit_args_init(struct hk_cmd_buffer *cmd,
                      const struct vk_acceleration_structure_build_state *state,
                      unsigned phase, struct hk_m5_refit_args *out,
                      uint32_t *threads)
{
   struct hk_agx3_as_layout layout;
   if (!hk_agx3_as_layout_init(state->leaf_node_count, &layout)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }
   const VkAccelerationStructureBuildGeometryInfoKHR *info = state->build_info;
   VK_FROM_HANDLE(vk_acceleration_structure, dst, info->dstAccelerationStructure);
   VK_FROM_HANDLE(vk_acceleration_structure, src, info->srcAccelerationStructure);
   const bool update = info->mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
   const uint64_t base = vk_acceleration_structure_get_va(dst);
   const uint64_t retained_offset = hk_agx3_retained_offset(state);
   const uint64_t scratch = info->scratchData.deviceAddress;
   const uint64_t encode = scratch + state->scratch.header_offset +
                           sizeof(struct vk_ir_header);
   *out = (struct hk_m5_refit_args){
      .retained = base + retained_offset,
      .retained_offset = retained_offset,
      .intermediate_bvh = scratch + state->scratch.ir_offset,
      .header = scratch + state->scratch.header_offset,
      .parents = scratch + state->scratch.size,
      .root_offset = state->leaf_node_count *
         hk_agx3_ir_leaf_size(vk_get_as_geometry_type(info)),
      .leaf_bound = state->leaf_node_count,
      .node_bound = layout.node_bound, .phase = phase,
      .plan_nodes = encode + layout.nodes,
      .plan_jobs = encode + layout.jobs,
      .plan_state = encode + layout.state,
      .plan_envelope = encode + layout.envelope,
      .plan = base + hk_m5_plan_offset(state),
      .source = update ? vk_acceleration_structure_get_va(src) : 0,
      .output_bvh = hk_as_native_va(dst),
      .resource_id = phase == HK_M5_REFIT_REFIT ? dst->driver_resource_id : 0,
      .plan_flags = !update
         ? HK_M5_REFIT_INIT_PLAN |
              (vk_get_as_geometry_type(info) == VK_GEOMETRY_TYPE_TRIANGLES_KHR
                 ? HK_M5_REFIT_INDEX_LEAVES : 0)
         : 0,
   };
   switch (phase) {
   case HK_M5_REFIT_PREPARE:
      *threads = MAX2(layout.node_bound - state->leaf_node_count,
                      sizeof(struct vk_ir_header) / 4);
      break;
   case HK_M5_REFIT_SAVE_IR:
      *threads = MAX2(layout.node_bound, (sizeof(struct vk_ir_header) +
               state->internal_node_count * sizeof(struct vk_ir_box_node)) / 4);
      break;
   default:
      /* Saving, refitting and copying: a thread per IR node, which covers
       * every leaf and every job. */
      *threads = layout.node_bound;
      break;
   }
   return true;
}

/* One refit phase of one structure. */
static void
hk_m5_refit(VkCommandBuffer commandBuffer,
            const struct vk_acceleration_structure_build_state *state,
            unsigned phase)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_m5_refit_args args;
   uint32_t count;
   if (!hk_m5_refit_args_init(cmd, state, phase, &args, &count))
      return;
   VkPipeline pipeline;
   VkPipelineLayout pipeline_layout;
   VkResult result = get_pipeline_spv(dev, "hk-agx3-refit", agx3_refit_spv,
      sizeof(agx3_refit_spv), sizeof(struct hk_m5_refit_args), &pipeline, &pipeline_layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }
   vk_common_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   vk_common_CmdPushConstants(commandBuffer, pipeline_layout,
      VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args), &args);
   hk_cmd_dispatch_unaligned(commandBuffer, count, 1, 1);
}

void
hk_m5_native_build_config(VkDevice device,
                          struct vk_acceleration_structure_build_state *state)
{
   /* PLOC merges clusters in rounds that wait on device-wide counters every
    * round even for single-workgroup builds. H-PLOC constructs the same
    * quality tree in a single pass, matching the GEN1 backend. */
   if (state->config.internal_type == VK_INTERNAL_BUILD_TYPE_PLOC)
      state->config.internal_type = VK_INTERNAL_BUILD_TYPE_HPLOC;
   /* Updateable bottom-level structures keep their initial binary topology
    * across every subsequent refit frame. Unless PREFER_FAST_BUILD is set,
    * build that initial binary IR with H-PLOC instead of LBVH so refitted
    * trees retain SAH quality during ray traversal. */
   const VkBuildAccelerationStructureFlagsKHR flags = state->build_info->flags;
   if (state->build_info->type ==
          VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR &&
       state->leaf_node_count > 4 &&
       (flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) &&
       !(flags & VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR))
      state->config.internal_type = VK_INTERNAL_BUILD_TYPE_HPLOC;
   if (state->build_info->mode ==
       VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR)
      state->config.internal_type = VK_INTERNAL_BUILD_TYPE_UPDATE;
   /* Top-level builds too large for the fused leaf and Morton pass sort
    * instances by 64-bit Morton keys instead of 8 bits per axis: instances
    * placed across a world-sized box share cells at 8 bits per axis, and the
    * sort leaves those in arbitrary order. A build small enough for the fused
    * leaf and Morton pass (32-bit keys only) has few to share. Updates do not
    * sort. When the leaf count fits in 16-bit indices (<= 65534, reserving
    * 0xFFFF for VK_BVH_INVALID_NODE), pack the Morton code and leaf index
    * into 8 bytes. This keeps workgroup sort storage at 16 KiB. The runtime
    * can use an extra Morton bit per axis when the leaf index fits in 13 bits.
    * Larger TLAS builds use the 12-byte 21-bit/axis key64_id_pair path. */
   if (state->build_info->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR &&
       state->config.internal_type != VK_INTERNAL_BUILD_TYPE_UPDATE &&
       state->leaf_node_count > LEAF_MORTON_WORKGROUP_SIZE) {
      if (state->leaf_node_count <= VK_PACKED64_MAX_LEAVES)
         state->config.packed_u64_keys = true;
      else
         state->config.u64_keys = true;
      /* A world is much wider than it is tall. Cells squashed to its shape put
       * instances that are far apart on the ground next to each other in the
       * sort, out of reach of the few neighbours H-PLOC looks at. */
      state->config.uniform_morton =
         state->config.internal_type == VK_INTERNAL_BUILD_TYPE_HPLOC;
   }
   state->config.hploc_merge_credit =
      state->config.internal_type == VK_INTERNAL_BUILD_TYPE_HPLOC;
   /* Pre-split large, loose opaque triangles in static BLASes before sorting
    * so H-PLOC and the wide native BVH can place clipped sub-boxes tightly
    * along diagonal geometry. */
   state->config.triangle_presplit =
      vk_as_can_presplit_triangles(state->build_info,
                                   state->orig_leaf_node_count);
   state->config.updateable =
      (flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) != 0;
   /* agx3c_legacy_envelope.comp refuses infinite bounds. */
   state->config.finite_instance_bounds = true;
   /* The upstream runtime always builds the internal topology; the former
    * single-leaf shortcut needed a runtime hook this base does not have. */
}

VkDeviceSize
hk_m5_update_scratch_size(VkDevice device,
                          const struct vk_acceleration_structure_build_state *state)
{
   /* Leaf generation writes sort IDs, which alias native encode scratch.
    * Keep live refit parent/counter state beyond both workspaces. */
   struct hk_agx3_as_layout layout;
   if (!hk_agx3_as_layout_init(state->leaf_node_count, &layout))
      return 0;
   /* The refit's records start at the end of the update's own scratch
    * layout, which reserves LBVH node space. A size query may describe a
    * H-PLOC build instead (a top-level or updateable bottom-level structure),
    * whose layout can reserve less, so cover the LBVH node space as well. */
   const bool lbvh_layout =
      state->config.internal_type == VK_INTERNAL_BUILD_TYPE_LBVH ||
      state->config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE;
   const uint64_t lbvh_nodes = lbvh_layout ? 0 :
      (uint64_t)sizeof(struct lbvh_node_info) * state->internal_node_count;
   return (VkDeviceSize)state->scratch.size + lbvh_nodes +
          (uint64_t)(layout.node_bound - state->leaf_node_count) * sizeof(uint32_t);
}

static_assert(sizeof(struct hk_m5_refit_args) == 120, "M5 refit task ABI");
static_assert(offsetof(struct vk_ir_header, driver_internal) ==
                 HK_M5_RETAINED_LEAF_BOUND_WORD * sizeof(uint32_t),
              "M5 retained leaf bound");
static_assert(sizeof(struct hk_m5_envelope_args) == 48, "M5 envelope push ABI");
static_assert(sizeof(struct libagx_m5_as_metadata) == LIBAGX_M5_AS_METADATA_BYTES,
              "M5 trailer ABI");
static_assert(sizeof(struct hk_m5_leaf_task) == 24, "M5 node task ABI");
static_assert(sizeof(struct hk_agx3_envelope_job) == 48, "M5 envelope job ABI");
static_assert(sizeof(struct hk_m5_retained_job) == sizeof(struct hk_agx3_leaf_job),
              "M5 retained job ABI");
static_assert(offsetof(struct hk_m5_retained_job, leaf_job) == 4 &&
              offsetof(struct hk_m5_retained_job, parent_word) ==
                 offsetof(struct hk_agx3_leaf_job, output_bvh) &&
              offsetof(struct hk_m5_retained_job, triangle_offsets) ==
                 offsetof(struct hk_agx3_leaf_job, triangle_offsets),
              "M5 retained job fields");
static_assert(sizeof(struct hk_m5_direct_refit_task) == 104, "M5 direct refit task ABI");
static_assert(sizeof(struct hk_m5_direct_refit_range) == 8, "M5 direct refit range ABI");
static_assert(sizeof(struct hk_m5_direct_refit_args) == 24, "M5 direct refit push ABI");
static_assert(sizeof(struct hk_m5_direct_refit_grid_args) == 40, "M5 direct refit grid ABI");

static VkResult
hk_m5_refit_batched_pipeline(struct hk_device *dev, VkPipeline *pipeline,
                             VkPipelineLayout *layout)
{
   return get_pipeline_spv(dev, "hk-agx3-refit-batched", agx3_refit_batched_spv,
                           sizeof(agx3_refit_batched_spv),
                           sizeof(struct hk_m5_refit_batch_args), pipeline,
                           layout);
}

/* Runs one refit phase of several structures in one dispatch
 * (hk_m5_refit_batch_args). With envelopes, REFIT restores the envelope job
 * of the u-th update at envelopes[u]. Returns the uploaded arguments. */
static uint64_t
hk_m5_refit_batched_ptrs(
   VkCommandBuffer commandBuffer,
   const struct vk_acceleration_structure_build_state *const *state_ptrs,
   uint32_t count, unsigned phase, uint64_t envelopes)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_m5_refit_args *tasks = malloc(count * sizeof(*tasks));
   uint32_t *groups = malloc((count + 1) * sizeof(*groups));
   if (!tasks || !groups) {
      free(tasks);
      free(groups);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return 0;
   }
   uint64_t total = 0;
   groups[0] = 0;
   for (uint32_t u = 0; u < count; ++u) {
      uint32_t threads;
      if (!hk_m5_refit_args_init(cmd, state_ptrs[u], phase, &tasks[u],
                                 &threads)) {
         free(tasks);
         free(groups);
         return 0;
      }
      if (envelopes)
         tasks[u].plan_envelope =
            envelopes + (uint64_t)u * sizeof(struct hk_agx3_envelope_job);
      total += DIV_ROUND_UP(threads, 64);
      groups[u + 1] = MIN2(total, UINT32_MAX);
   }
   uint64_t task_addr = 0, group_addr = 0;
   if (total <= UINT32_MAX / 64) {
      task_addr = hk_pool_upload(cmd, tasks, count * sizeof(*tasks), 8);
      group_addr = hk_pool_upload(cmd, groups, (count + 1) * sizeof(*groups), 4);
   }
   free(tasks);
   free(groups);
   if (!task_addr || !group_addr) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return 0;
   }
   const struct hk_m5_refit_batch_args args = {
      .tasks = task_addr, .groups = group_addr, .count = count, .phase = phase,
   };
   VkPipeline pipeline;
   VkPipelineLayout layout;
   VkResult result = hk_m5_refit_batched_pipeline(dev, &pipeline, &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return 0;
   }
   vk_common_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                             pipeline);
   vk_common_CmdPushConstants(commandBuffer, layout,
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args),
                              &args);
   hk_cmd_dispatch_unaligned(commandBuffer, total * 64, 1, 1);
   return task_addr;
}

static uint64_t
hk_m5_refit_batched(VkCommandBuffer commandBuffer,
                    const struct vk_acceleration_structure_build_state *states,
                    const uint32_t *order, uint32_t count, unsigned phase,
                    uint64_t envelopes)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   const struct vk_acceleration_structure_build_state *stack_ptrs[32];
   const struct vk_acceleration_structure_build_state **ptrs =
      count <= ARRAY_SIZE(stack_ptrs)
         ? stack_ptrs
         : malloc(count * sizeof(*ptrs));
   if (!ptrs) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return 0;
   }
   for (uint32_t u = 0; u < count; ++u)
      ptrs[u] = &states[order[u]];
   const uint64_t task_addr =
      hk_m5_refit_batched_ptrs(commandBuffer, ptrs, count, phase, envelopes);
   if (ptrs != stack_ptrs)
      free(ptrs);
   return task_addr;
}

static void
hk_m5_refit_ptrs(
   VkCommandBuffer commandBuffer,
   const struct vk_acceleration_structure_build_state *const *state_ptrs,
   uint32_t count, unsigned phase)
{
   if (!count)
      return;
   if (count == 1) {
      hk_m5_refit(commandBuffer, state_ptrs[0], phase);
      return;
   }
   hk_m5_refit_batched_ptrs(commandBuffer, state_ptrs, count, phase, 0);
}

static bool
hk_init_update_scratch(VkCommandBuffer commandBuffer,
                       const struct vk_acceleration_structure_build_state *states,
                       uint32_t build_count)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   uint32_t stack_order[32], *order = stack_order;
   uint32_t count = 0;
   for (uint32_t i = 0; i < build_count; ++i) {
      if (states[i].config.internal_type != VK_INTERNAL_BUILD_TYPE_UPDATE ||
          hk_m5_direct_triangle_update(&states[i]))
         continue;
      if (count == ARRAY_SIZE(stack_order) && order == stack_order) {
         order = malloc(build_count * sizeof(*order));
         if (!order) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            return false;
         }
         memcpy(order, stack_order, sizeof(stack_order));
      }
      order[count++] = i;
   }

   const bool initialized = count &&
      hk_m5_refit_batched(commandBuffer, states, order, count,
                          HK_M5_REFIT_PREPARE, 0);
   if (order != stack_order)
      free(order);
   return initialized;
}

static void
hk_m5_envelopes(VkCommandBuffer commandBuffer, uint64_t jobs, uint64_t status,
                uint64_t refits, uint32_t count)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!count)
      return;
   const struct hk_m5_envelope_args args = {
      .jobs = jobs, .status = status, .job_count = count, .refits = refits,
   };
   VkPipeline pipeline;
   VkPipelineLayout layout;
   VkResult result = get_pipeline_spv(dev, "hk-agx3-as-envelope",
      agx3_envelope_spv, sizeof(agx3_envelope_spv), sizeof(args), &pipeline,
      &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }
   vk_common_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                             pipeline);
   vk_common_CmdPushConstants(commandBuffer, layout,
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args),
                              &args);
   hk_cmd_dispatch_unaligned(commandBuffer, count, 1, 1);
}

static void
hk_m5_barrier(VkCommandBuffer commandBuffer)
{
   hk_CmdPipelineBarrier2(commandBuffer, hk_m5_update_barrier_info());
}

/* The updates of one build call. An update keeps its build's IR topology
 * and plan: it regenerates the IR leaves, refits the IR internal nodes and
 * re-encodes the build's node jobs into the same slots, without planning.
 * Each step is one dispatch for all updates (PREPARE ran in
 * hk_init_update_scratch), so a call waits at a few barriers however many
 * structures it updates. */
/* Direct-to-native refit for all eligible in-place triangle BLAS updates
 * in the build call. The GPU sizes the dispatch from each retained plan.
 * Within each BLAS, groups of four leaf jobs stride over its worklist,
 * writing native nodes and the envelope with no intermediate barriers. */
struct hk_m5_direct_refit_prepared {
   struct hk_m5_direct_refit_grid_args grid;
   VkPipeline pipeline;
   VkPipelineLayout layout;
};

static bool
hk_m5_prepare_direct_triangles(VkCommandBuffer commandBuffer,
                               struct vk_device *device,
                               const struct vk_acceleration_structure_build_state *states,
                               const uint32_t *order, uint32_t count,
                               enum hk_m5_direct_refit_mode mode,
                               struct hk_m5_direct_refit_prepared *out)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_m5_direct_refit_task *tasks = malloc(count * sizeof(*tasks));
   if (!tasks) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return false;
   }

   uint64_t total_groups = 0;
   for (uint32_t u = 0; u < count; ++u) {
      const struct vk_acceleration_structure_build_state *state = &states[order[u]];
      const VkAccelerationStructureBuildGeometryInfoKHR *info = state->build_info;
      VK_FROM_HANDLE(vk_acceleration_structure, dst, info->dstAccelerationStructure);
      struct hk_agx3_as_layout layout;
      if (!hk_agx3_as_layout_init(state->leaf_node_count, &layout)) {
         free(tasks);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return false;
      }
      uint32_t nonempty_geoms = 0;
      for (uint32_t j = 0; j < info->geometryCount; ++j)
         nonempty_geoms += state->build_range_infos[j].primitiveCount != 0;
      const uint64_t geom_bytes =
         (uint64_t)nonempty_geoms * sizeof(struct vk_bvh_geometry_data);
      if (!nonempty_geoms || geom_bytes > UINT32_MAX) {
         free(tasks);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return false;
      }
      struct agx_ptr geom_table = hk_pool_alloc(cmd, geom_bytes, 8);
      if (!geom_table.cpu) {
         free(tasks);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return false;
      }
      struct vk_bvh_geometry_data *geoms = geom_table.cpu;
      uint32_t first = 0, g_out = 0;
      for (uint32_t j = 0; j < info->geometryCount; ++j) {
         const VkAccelerationStructureBuildRangeInfoKHR *range = &state->build_range_infos[j];
         if (!range->primitiveCount)
            continue;
         const VkAccelerationStructureGeometryKHR *geom = info->pGeometries
            ? &info->pGeometries[j] : info->ppGeometries[j];
         geoms[g_out++] = vk_fill_geometry_data(info->type, first, j, geom, range);
         first += range->primitiveCount;
      }
      const uint64_t scratch = info->scratchData.deviceAddress;
      const uint64_t encode = scratch + state->scratch.header_offset +
                              sizeof(struct vk_ir_header);
      /* Size the upper bound to cover every leaf job in one pass without
       * clamping H-PLOC trees that average fewer than four triangles per leaf;
       * agx3c_legacy_direct_refit_grid.comp launches the exact workgroup count. */
      const uint32_t groups = MAX2(1u, DIV_ROUND_UP(state->leaf_node_count,
                                                    HK_AGX3_NODE_JOBS_PER_GROUP));
      if (total_groups > UINT32_MAX - groups) {
         free(tasks);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return false;
      }
      /* The grid pass adds what the structure keeps. Nothing reads per-node
       * status after a direct refit, so pass zero to skip those stores. */
      tasks[u] = (struct hk_m5_direct_refit_task){
         .structure = vk_acceleration_structure_get_va(dst),
         .intermediate_bvh = scratch + state->scratch.ir_offset,
         .output_bvh = hk_as_native_va(dst),
         .node_status = 0,
         .envelope_status = encode + layout.envelope_status,
         .geometries = geom_table.gpu,
         .root_offset = state->leaf_node_count * sizeof(struct vk_ir_triangle_node),
         .resource_id = dst->driver_resource_id,
         .geometry_count = g_out,
         .max_groups = groups,
      };
      total_groups += groups;
   }

   uint64_t task_addr = 0;
   if (count <= UINT32_MAX / sizeof(*tasks))
      task_addr = hk_pool_upload(cmd, tasks, count * sizeof(*tasks), 8);
   free(tasks);
   if (!task_addr) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }

   const uint32_t threads_per_group = 8u * HK_AGX3_NODE_JOBS_PER_GROUP;
   const uint32_t limit = MIN2(device->physical->properties.maxComputeWorkGroupCount[0],
                               UINT32_MAX / threads_per_group);
   const uint32_t grid_stride = HK_M5_DIRECT_REFIT_GRID_STRIDE * sizeof(uint32_t);
   const uint32_t grid_count = DIV_ROUND_UP(total_groups, (uint64_t)limit);
   const uint64_t grid_bytes = (uint64_t)grid_count * grid_stride;
   const uint64_t range_bytes = ((uint64_t)count + 1) * sizeof(struct hk_m5_direct_refit_range);
   if (grid_bytes > UINT32_MAX || range_bytes > UINT32_MAX) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }
   struct agx_ptr ranges = hk_pool_alloc(cmd, range_bytes, 8);
   struct agx_ptr grids = hk_pool_alloc(cmd, grid_bytes, 16);
   if (!ranges.gpu || !grids.gpu) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }

   VkPipeline pipeline;
   VkPipelineLayout layout;
   static const struct {
      const char *name;
      const uint32_t *code;
      size_t size;
   } programs[HK_M5_DIRECT_REFIT_MODE_COUNT] = {
      [HK_M5_DIRECT_REFIT_GENERIC] = {"hk-agx3-direct-refit",
         agx3_direct_refit_spv, sizeof(agx3_direct_refit_spv)},
      [HK_M5_DIRECT_REFIT_F32] = {"hk-agx3-direct-refit-f32",
         agx3_direct_refit_f32_spv, sizeof(agx3_direct_refit_f32_spv)},
      [HK_M5_DIRECT_REFIT_F16] = {"hk-agx3-direct-refit-f16",
         agx3_direct_refit_f16_spv, sizeof(agx3_direct_refit_f16_spv)},
   };
   VkResult result = get_pipeline_spv(dev, programs[mode].name,
      programs[mode].code, programs[mode].size,
      sizeof(struct hk_m5_direct_refit_args), &pipeline, &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return false;
   }

   *out = (struct hk_m5_direct_refit_prepared){
      .grid = {
         .tasks = task_addr,
         .ranges = ranges.gpu,
         .grids = grids.gpu,
         .count = count,
         .max_groups = limit,
         .grid_count = grid_count,
      },
      .pipeline = pipeline,
      .layout = layout,
   };
   return true;
}

static void
hk_m5_dispatch_direct_triangles(VkCommandBuffer commandBuffer,
                                struct hk_device *dev,
                                struct hk_cmd_buffer *cmd,
                                const struct hk_m5_direct_refit_prepared *prepared,
                                unsigned active_mask)
{
   if (!active_mask)
      return;

   VkPipeline grid_pipeline;
   VkPipelineLayout grid_layout;
   VkResult result = get_pipeline_spv(dev, "hk-agx3-direct-refit-grid",
      agx3_direct_refit_grid_spv, sizeof(agx3_direct_refit_grid_spv),
      sizeof(struct hk_m5_direct_refit_grid_args),
      &grid_pipeline, &grid_layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   /* Run all active format modes' grid-sizing passes before a single shared
    * barrier so mixed-mode refit batches (e.g. generic + F32) avoid
    * serializing one mode's grid setup behind another mode's full refit. */
   vk_common_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                             grid_pipeline);
   u_foreach_bit(mode, active_mask) {
      vk_common_CmdPushConstants(commandBuffer, grid_layout,
                                 VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                 sizeof(prepared[mode].grid),
                                 &prepared[mode].grid);
      hk_cmd_dispatch_unaligned(commandBuffer, 64, 1, 1);
   }
   hk_m5_barrier(commandBuffer);

   u_foreach_bit(mode, active_mask) {
      const struct hk_m5_direct_refit_prepared *p = &prepared[mode];
      vk_common_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                p->pipeline);
      for (uint32_t i = 0; i < p->grid.grid_count; ++i) {
         const struct hk_m5_direct_refit_args push = {
            .tasks = p->grid.tasks,
            .ranges = p->grid.ranges,
            .count = p->grid.count,
            .first_group = i * p->grid.max_groups,
         };
         vk_common_CmdPushConstants(commandBuffer, p->layout,
                                    VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                    sizeof(push), &push);
         hk_cmd_dispatch_indirect_addr(
            commandBuffer, p->grid.grids +
               (uint64_t)i * HK_M5_DIRECT_REFIT_GRID_STRIDE * sizeof(uint32_t));
      }
   }
}

static void
hk_update_batched(VkCommandBuffer commandBuffer, struct vk_device *device,
                  struct vk_meta_device *meta,
                  const struct vk_acceleration_structure_build_args *build_args,
                  const struct vk_acceleration_structure_build_state *states,
                  uint32_t build_count)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   uint32_t *order = malloc(build_count * sizeof(*order));
   if (!order) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   uint32_t count = 0;
   for (uint32_t i = 0; i < build_count; ++i) {
      if (states[i].config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE)
         order[count++] = i;
   }
   if (!count) {
      free(order);
      return;
   }

   /* Each format class can refit its independent triangle BLASes with
    * one dispatch. */
   uint32_t *direct_order = malloc(count * sizeof(*direct_order) *
                                  HK_M5_DIRECT_REFIT_MODE_COUNT);
   if (!direct_order) {
      free(order);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   struct hk_m5_direct_refit_batch direct[HK_M5_DIRECT_REFIT_MODE_COUNT] = {0};
   for (unsigned mode = 0; mode < ARRAY_SIZE(direct); ++mode)
      direct[mode].order = direct_order + (size_t)count * mode;

   count = hk_m5_partition_updates(states, order, count, direct);
   struct hk_m5_direct_refit_prepared prepared[HK_M5_DIRECT_REFIT_MODE_COUNT] = {0};
   unsigned active_modes = 0;
   for (unsigned mode = 0; mode < ARRAY_SIZE(direct); ++mode) {
      if (direct[mode].count &&
          hk_m5_prepare_direct_triangles(commandBuffer, device, states,
                                         direct[mode].order, direct[mode].count,
                                         mode, &prepared[mode]))
         active_modes |= 1u << mode;
   }
   if (!vk_command_buffer_has_error(&cmd->vk))
      hk_m5_dispatch_direct_triangles(commandBuffer, dev, cmd, prepared,
                                      active_modes);
   free(direct_order);
   if (!count || vk_command_buffer_has_error(&cmd->vk)) {
      free(order);
      return;
   }

   /* The leaves: the ordinary leaf pass, on copies not typed as updates,
    * as vk_cmd_build_as_leaves() runs it for one. */
   struct vk_acceleration_structure_build_state *leaves =
      malloc(count * sizeof(*leaves));
   struct hk_m5_leaf_task *tasks = malloc(count * sizeof(*tasks));
   if (!leaves || !tasks) {
      free(order);
      free(leaves);
      free(tasks);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   for (uint32_t u = 0; u < count; ++u) {
      leaves[u] = states[order[u]];
      leaves[u].config.internal_type = VK_INTERNAL_BUILD_TYPE_LBVH;
      leaves[u].config.build_flags |= VK_BUILD_FLAG_NO_HEADER_BOUNDS;
      leaves[u].leaf_node_count = 0;
      leaves[u].processed = false;
   }
   VkResult result = VK_SUCCESS;
   for (uint32_t u = 0; u < count && result == VK_SUCCESS; ++u) {
      const uint32_t flags = leaves[u].config.build_flags & VK_LEAF_BUILD_FLAGS;
      bool done = false;
      for (uint32_t v = 0; v < u; ++v)
         done |= (leaves[v].config.build_flags & VK_LEAF_BUILD_FLAGS) == flags;
      if (!done)
         result = hk_build_leaves_batched(commandBuffer, device, meta,
                                          build_args, leaves, count, flags);
   }
   free(leaves);
   if (result != VK_SUCCESS) {
      free(order);
      free(tasks);
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }
   hk_m5_barrier(commandBuffer);

   /* Refit the IR and restore each plan and its envelope job. */
   struct agx_ptr envelopes = hk_pool_alloc(cmd,
      count * (sizeof(struct hk_agx3_envelope_job) + 4), 8);
   struct agx_ptr bases = hk_pool_alloc(cmd, (count + 1) * 4, 4);
   struct agx_ptr dispatch = hk_pool_alloc(cmd, 3 * 4, 16);
   uint64_t refit = envelopes.gpu && bases.gpu && dispatch.gpu
      ? hk_m5_refit_batched(commandBuffer, states, order, count,
                            HK_M5_REFIT_REFIT, envelopes.gpu)
      : 0;
   if (!refit) {
      free(order);
      free(tasks);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }
   const uint64_t envelope_status =
      envelopes.gpu + count * sizeof(struct hk_agx3_envelope_job);
   hk_m5_barrier(commandBuffer);

   /* Both prefix and envelope consume the restored plans. BLAS envelopes
    * read refitted IR bounds, never encoded nodes, and write only the header
    * and trailer. Publish them alongside TLAS table offsets before encoding.
    * A TLAS cannot reference a BLAS being updated in the same build call. */
   const struct hk_m5_refit_batch_args prefix = {
      .tasks = refit, .bases = bases.gpu, .dispatch = dispatch.gpu,
      .count = count, .phase = HK_M5_REFIT_PREFIX,
   };
   VkPipeline pipeline;
   VkPipelineLayout layout;
   result = hk_m5_refit_batched_pipeline(dev, &pipeline, &layout);
   if (result != VK_SUCCESS) {
      free(order);
      free(tasks);
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }
   vk_common_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                             pipeline);
   vk_common_CmdPushConstants(commandBuffer, layout,
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(prefix),
                              &prefix);
   hk_cmd_dispatch_unaligned(commandBuffer, 64, 1, 1);
   hk_m5_envelopes(commandBuffer, envelopes.gpu, envelope_status, refit, count);
   hk_m5_barrier(commandBuffer);

   /* Every update's node jobs, in one dispatch. Dispatch indirect node
    * encoding first so the deferred pure-SSBO visibility flush lands once
    * right after PREFIX/envelopes instead of serializing node encoding behind
    * out-of-place COPY dispatches (which write disjoint dst retained IR and
    * plan storage). */
   uint32_t stack_copy_order[32];
   uint32_t *copy_order = count <= ARRAY_SIZE(stack_copy_order)
      ? stack_copy_order : malloc(count * sizeof(*copy_order));
   if (!copy_order) {
      free(order);
      free(tasks);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   uint32_t copy_count = 0;
   for (uint32_t u = 0; u < count; ++u) {
      const struct vk_acceleration_structure_build_state *state = &states[order[u]];
      struct hk_agx3_as_layout as_layout = {0};
      hk_agx3_as_layout_init(state->leaf_node_count, &as_layout);
      const uint64_t encode = state->build_info->scratchData.deviceAddress +
                              state->scratch.header_offset +
                              sizeof(struct vk_ir_header);
      tasks[u] = (struct hk_m5_leaf_task){
         .jobs = encode + as_layout.jobs, .status = encode + as_layout.node_status,
         .flags = vk_get_as_geometry_type(state->build_info) ==
                        VK_GEOMETRY_TYPE_INSTANCES_KHR
                     ? HK_M5_LEAF_FLAG_TOP_LEVEL : 0u,
      };
      if (state->build_info->srcAccelerationStructure !=
          state->build_info->dstAccelerationStructure)
         copy_order[copy_count++] = order[u];
   }
   free(order);
   const struct hk_m5_leaf_batch_args nodes = {
      .tasks = hk_pool_upload(cmd, tasks, count * sizeof(*tasks), 8),
      .bases = bases.gpu, .count = count,
      .flags = agx_chip_is_agx3d(dev->dev.chip)
                  ? (HK_M5_LEAF_FLAG_G18_AABB |
                     HK_M5_LEAF_FLAG_FULL_INSTANCE_BOUNDS)
                  : 0u,
   };
   free(tasks);
   result = nodes.tasks ? get_pipeline_spv(dev, "hk-agx3-node-encode-batched",
      agx3_node_batched_spv, sizeof(agx3_node_batched_spv), sizeof(nodes),
      &pipeline, &layout) : VK_ERROR_OUT_OF_DEVICE_MEMORY;
   if (result != VK_SUCCESS) {
      if (copy_order != stack_copy_order)
         free(copy_order);
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }
   vk_common_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                             pipeline);
   vk_common_CmdPushConstants(commandBuffer, layout,
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(nodes),
                              &nodes);
   hk_cmd_dispatch_indirect_addr(commandBuffer, dispatch.gpu);

   if (copy_count == 1) {
      hk_m5_refit(commandBuffer, &states[copy_order[0]], HK_M5_REFIT_COPY);
   } else if (copy_count >= 2) {
      hk_m5_refit_batched(commandBuffer, states, copy_order, copy_count,
                          HK_M5_REFIT_COPY, 0);
   }
   if (copy_order != stack_copy_order)
      free(copy_order);
}

/* The upstream runtime hands encoding every state of a batch at once, after
 * the common builder finished the intermediate trees of the non-update
 * states. */
static void
hk_encode_dispatch(VkCommandBuffer commandBuffer, struct vk_device *device,
                   struct vk_meta_device *meta,
                   const struct vk_acceleration_structure_build_args *build_args,
                   struct vk_acceleration_structure_build_state *states,
                   uint32_t build_count, bool flushed_compute_after_init_update_scratch)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   /* Build dispatches after scratch initialization leave intermediate trees
    * to publish. Update-only batches are already ordered by the scratch
    * flush when they needed preparation. */
   if (flushed_compute_after_init_update_scratch)
      vk_bvh_build_barrier_compute_to_compute(commandBuffer, false);

   const uint8_t saved_anatomy_as_mode = cmd->state.anatomy_as_mode;
   if (unlikely(dev->frame_anatomy) &&
       (saved_anatomy_as_mode & HK_FA_AS_MODE_UPDATE))
      cmd->state.anatomy_as_mode = HK_FA_AS_MODE_UPDATE;
   hk_update_batched(commandBuffer, device, meta, build_args, states,
                     build_count);
   cmd->state.anatomy_as_mode = saved_anatomy_as_mode;

   if (dev->m5_native_as) {
      uint32_t non_update_count = 0;
      for (uint32_t i = 0; i < build_count; ++i)
         non_update_count +=
            states[i].config.internal_type != VK_INTERNAL_BUILD_TYPE_UPDATE;
      if (!non_update_count)
         return;

      struct hk_m5_build_item stack_items[32];
      struct hk_m5_build_item *items =
         non_update_count <= ARRAY_SIZE(stack_items)
            ? stack_items
            : malloc(non_update_count * sizeof(*items));
      if (!items) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
      bool static_batch = false;
      if (non_update_count == build_count) {
         static_batch = hk_m5_can_batch_static_envelopes(states, build_count);
      } else if (non_update_count >= 2) {
         struct vk_acceleration_structure_build_state stack_build_states[32];
         struct vk_acceleration_structure_build_state *build_states =
            non_update_count <= ARRAY_SIZE(stack_build_states)
               ? stack_build_states
               : malloc(non_update_count * sizeof(*build_states));
         if (build_states) {
            uint32_t n = 0;
            for (uint32_t i = 0; i < build_count; ++i) {
               if (states[i].config.internal_type != VK_INTERNAL_BUILD_TYPE_UPDATE)
                  build_states[n++] = states[i];
            }
            static_batch = hk_m5_can_batch_static_envelopes(build_states, n);
            if (build_states != stack_build_states)
               free(build_states);
         }
      }
      uint32_t item_count = 0;
      for (uint32_t i = 0; i < build_count; ++i) {
         const struct vk_acceleration_structure_build_state *state = &states[i];
         if (state->config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE)
            continue;
         VK_FROM_HANDLE(vk_acceleration_structure, dst,
                        state->build_info->dstAccelerationStructure);
         struct hk_agx3_as_layout layout;
         if (!hk_agx3_as_layout_init(state->leaf_node_count, &layout)) {
            if (items != stack_items)
               free(items);
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
            return;
         }
         const VkBuildAccelerationStructureFlagsKHR flags = state->build_info->flags;
         const VkGeometryTypeKHR geometry_type =
            vk_get_as_geometry_type(state->build_info);
         const bool updatable = flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
         const bool pairs = hk_m5_plan_use_pairs(geometry_type, flags);
         const uint64_t scratch = state->build_info->scratchData.deviceAddress;
         const uint64_t encode = scratch + state->scratch.header_offset +
                                 sizeof(struct vk_ir_header);
         /* The IR header is word-aligned. Borrow the unused word after the
          * indirect dispatch to align the jobs, keeping both status arrays
          * and the following IR at their original offsets. */
         static_assert(HK_AGX3_M5_PLAN_TAIL_B >= HK_AGX3_PLAN_ENCODE_DISPATCH +
                          sizeof(VkDispatchIndirectCommand) + 4,
                       "static job alignment must fit before node status");
         const uint64_t plan = static_batch ? ALIGN_POT(encode, UINT64_C(8)) : encode;
         items[item_count++] = (struct hk_m5_build_item){
            .plan = {
               .intermediate_bvh = scratch + state->scratch.ir_offset,
               .header = scratch + state->scratch.header_offset,
               .nodes = plan + layout.nodes,
               .jobs = plan + layout.jobs,
               .envelope = plan + layout.envelope,
               .state = plan + layout.state,
               .output_bvh = hk_as_native_va(dst),
               .root_offset = state->leaf_node_count *
                  hk_agx3_ir_leaf_size(geometry_type),
               .leaf_bound = state->leaf_node_count,
               .node_bound = layout.node_bound,
               .slot_bound = layout.slot_bound,
               .resource_id = dst->driver_resource_id,
               .geometry_type = geometry_type,
               .build_flags = flags,
               .homogeneous_opacity =
                  hk_m5_plan_homogeneous_opacity(state->build_info),
            },
            .node_status = encode + layout.node_status,
            .envelope_status = encode + layout.envelope_status,
            .save = updatable ? state : NULL,
            .pairs = pairs,
         };
         if (updatable) {
            struct hk_m5_build_item *item = &items[item_count - 1];
            item->retained_offset = hk_agx3_retained_offset(state);
            item->retained_bytes = hk_m5_plan_offset(state) -
               item->retained_offset +
               HK_M5_PLAN_BYTES(layout.node_bound, state->leaf_node_count);
         }
      }
      if (item_count) {
         if (unlikely(dev->frame_anatomy) &&
             (saved_anatomy_as_mode & HK_FA_AS_MODE_BUILD))
            cmd->state.anatomy_as_mode = HK_FA_AS_MODE_BUILD;
         VkResult result = hk_cmd_build_agx3_batch_from_ir(
            commandBuffer, items, item_count, static_batch);
         cmd->state.anatomy_as_mode = saved_anatomy_as_mode;
         if (result != VK_SUCCESS)
            vk_command_buffer_set_error(&cmd->vk, result);
      }
      if (items != stack_items)
         free(items);
      return;
   }

   bool prepared = false;
   for (uint32_t i = 0; i < build_count; i++) {
      if (states[i].config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE)
         continue;
      if (!prepared) {
         VkResult result = hk_encode_prepare(commandBuffer, &states[i]);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }
         prepared = true;
      }
      hk_encode_as(commandBuffer, &states[i]);
   }
}

struct hk_leaf_geom_task {
   struct leaf_args leaf;
   uint32_t count;
   uint32_t pad;
};

struct hk_leaf_range_batch_consts {
   uint64_t tasks;
   uint64_t group_ends;
   uint32_t task_count;
   uint32_t base_group;
};

static VkResult
hk_build_leaves_batched(VkCommandBuffer commandBuffer, struct vk_device *device,
                        struct vk_meta_device *meta,
                        const struct vk_acceleration_structure_build_args *args,
                        struct vk_acceleration_structure_build_state *states,
                        uint32_t build_count, uint32_t build_flags)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   static_assert(sizeof(struct hk_leaf_geom_task) == 96, "leaf geom task shader ABI");
   static_assert(offsetof(struct hk_leaf_geom_task, count) == 88, "leaf geom task count ABI");
   static_assert(sizeof(struct hk_leaf_range_batch_consts) == 24, "leaf range batch consts ABI");
   assert(args->subgroup_size == 32);

   uint64_t task_count = 0;
   uint64_t total_groups = 0;
   uint32_t single_prims = 0;
   for (unsigned i = 0; i < build_count; ++i) {
      if (states[i].config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE ||
          states[i].fused_leaf_morton ||
          (states[i].config.build_flags & VK_LEAF_BUILD_FLAGS) != build_flags)
         continue;
      for (unsigned j = 0; j < states[i].build_info->geometryCount; ++j) {
         uint32_t count = states[i].build_range_infos[j].primitiveCount;
         if (!count)
            continue;
         task_count++;
         single_prims = count;
         total_groups += DIV_ROUND_UP((uint64_t)count, 32);
      }
   }
   if (!task_count)
      return VK_SUCCESS;
   if (task_count > SIZE_MAX / sizeof(struct hk_leaf_geom_task))
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   if (task_count > UINT32_MAX / sizeof(struct hk_leaf_geom_task) ||
       total_groups > UINT32_MAX)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   VkPipeline pipeline;
   VkPipelineLayout layout;
   /* This callback replaces every leaf launch on this device, so the common
    * leaf key remains unique, including all original build-flag variants. */
   VkResult result = vk_get_bvh_build_pipeline_spv(
      device, meta, VK_META_OBJECT_KEY_LEAF,
      agx3_range_batch_build_leaf_spv, sizeof(agx3_range_batch_build_leaf_spv),
      sizeof(struct hk_leaf_range_batch_consts), args, build_flags,
      &pipeline, false);
   if (result != VK_SUCCESS)
      return result;
   result = vk_get_bvh_build_pipeline_layout(
      device, meta, sizeof(struct hk_leaf_range_batch_consts), &layout);
   if (result != VK_SUCCESS)
      return result;

   /* One descriptor per non-empty geometry instead of one per 32 primitives. */
   struct agx_ptr upload =
      hk_pool_alloc(cmd, (uint32_t)task_count * sizeof(struct hk_leaf_geom_task), 8);
   if (!upload.cpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   struct hk_leaf_geom_task *tasks = upload.cpu;

   uint32_t *group_ends = NULL;
   uint64_t group_ends_gpu = 0;
   if (task_count > 1) {
      struct agx_ptr ends =
         hk_pool_alloc(cmd, (uint32_t)task_count * sizeof(uint32_t), 4);
      if (!ends.cpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      group_ends = ends.cpu;
      group_ends_gpu = ends.gpu;
   }

   uint32_t next = 0;
   uint32_t running_groups = 0;
   for (unsigned i = 0; i < build_count; ++i) {
      if (states[i].config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE ||
          states[i].fused_leaf_morton ||
          (states[i].config.build_flags & VK_LEAF_BUILD_FLAGS) != build_flags)
         continue;
      uint32_t first_id = 0;
      const VkAccelerationStructureBuildGeometryInfoKHR *info = states[i].build_info;
      uint64_t scratch = info->scratchData.deviceAddress;
      struct leaf_args leaf = {
         .bvh = scratch + states[i].scratch.ir_offset,
         .header = scratch + states[i].scratch.header_offset,
         .ids = scratch + states[i].scratch.sort_buffer_offset[0],
         .leaf_count = vk_dense_indirect_leaf_count(&states[i]),
         .indirect_stride = states[i].indirect_stride,
      };
      for (unsigned j = 0; j < info->geometryCount; ++j) {
         const VkAccelerationStructureBuildRangeInfoKHR *range = &states[i].build_range_infos[j];
         if (!range->primitiveCount)
            continue;
         const VkAccelerationStructureGeometryKHR *geom = info->pGeometries
            ? &info->pGeometries[j] : info->ppGeometries[j];
         leaf.geom_data = vk_fill_geometry_data(info->type, first_id,
                                                j, geom, range);
         leaf.indirect = states[i].indirect_addr
            ? states[i].indirect_addr + (uint64_t)j * states[i].indirect_stride
            : 0;
         tasks[next] = (struct hk_leaf_geom_task){
            .leaf = leaf,
            .count = range->primitiveCount,
         };
         running_groups += (uint32_t)DIV_ROUND_UP((uint64_t)range->primitiveCount, 32);
         if (group_ends)
            group_ends[next] = running_groups;
         next++;
         first_id += range->primitiveCount;
      }
   }
   assert(next == task_count);
   assert(running_groups == total_groups);

   device->dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   const uint32_t limit = MIN2(device->physical->properties.maxComputeWorkGroupCount[0],
                               UINT32_MAX / 32);
   if (task_count == 1 && total_groups <= limit) {
      const struct hk_leaf_range_batch_consts push = {
         .tasks = upload.gpu,
         .group_ends = 0,
         .task_count = 1,
         .base_group = 0,
      };
      device->dispatch_table.CmdPushConstants(commandBuffer, layout,
         VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
      device->cmd_dispatch_unaligned(commandBuffer, single_prims, 1, 1);
      return VK_SUCCESS;
   }
   for (uint32_t base = 0; base < total_groups;) {
      const uint32_t count = MIN2((uint32_t)total_groups - base, limit);
      const struct hk_leaf_range_batch_consts push = {
         .tasks = upload.gpu,
         .group_ends = group_ends_gpu,
         .task_count = (uint32_t)task_count,
         .base_group = base,
      };
      device->dispatch_table.CmdPushConstants(commandBuffer, layout,
         VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
      device->cmd_dispatch_unaligned(commandBuffer, count * 32, 1, 1);
      base += count;
   }
   return VK_SUCCESS;
}

static const struct vk_acceleration_structure_build_ops hk_native_batched_leaf_build_ops = {
   .get_build_config = hk_m5_native_build_config,
   .get_as_size = hk_m5_get_as_size,
   .get_encode_scratch_size = hk_m5_encode_scratch_size,
   .get_update_scratch_size = hk_m5_update_scratch_size,
   .init_update_scratch = hk_init_update_scratch,
   .encode = hk_encode_dispatch,
   .build_leaves = hk_build_leaves_batched,
   .allow_fused_leaf_morton = true,
   .dense_indirect_leaves = true,
   .leaf_morton_spirv_override = agx3c_leaf_morton_spv,
   .leaf_morton_spirv_override_size = sizeof(agx3c_leaf_morton_spv),
   .prewarm_wait = hk_bvh_prewarm_wait_common,
};

static const struct vk_acceleration_structure_build_ops hk_as_build_ops = {
   .get_as_size = hk_m5_get_as_size,
   .get_encode_scratch_size = hk_m5_encode_scratch_size,
   .encode = hk_encode_dispatch,
   .prewarm_wait = hk_bvh_prewarm_wait_common,
};


/* ---------------------------------------------------------------- */
/* vk_device hooks the common builder calls                          */

struct hk_m5_bvh_write_args {
   uint64_t dst;
   uint32_t count;
   uint32_t data[28];
};

static void
hk_write_buffer_cp(VkCommandBuffer commandBuffer, VkDeviceAddress addr,
                   void *data, uint32_t size)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   struct hk_m5_bvh_write_args args = {
      .dst = addr,
      .count = DIV_ROUND_UP(size, 4),
   };

   /* IR headers and the 112-byte driver empty-AS header fit this payload.
    * Refuse larger writes rather than truncating initialized metadata. */
   assert(size <= sizeof(args.data));
   if (size > sizeof(args.data))
      return;
   memcpy(args.data, data, size);

   VkPipeline pipeline;
   VkPipelineLayout layout;
   VkResult result = get_pipeline_spv(dev, "hk-bvh-write", write_spv,
      sizeof(write_spv), sizeof(args), &pipeline, &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   vk_common_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                             pipeline);
   vk_common_CmdPushConstants(commandBuffer, layout,
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args),
                              &args);
   hk_cmd_dispatch_unaligned(commandBuffer, args.count, 1, 1);
}

static void
hk_flush_buffer_write_cp(VkCommandBuffer commandBuffer)
{
   /* The common builder's initialization barrier has TOP_OF_PIPE as its
    * source: that orders a CP write but cannot order our compute replacement.
    * Publish the initialized header before build_leaves reads and atomically
    * updates its bounds/counters. Keep the dispatches in the same CDM stream. */
   const VkMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
   };
   vk_common_CmdPipelineBarrier(commandBuffer,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      0, 1, &barrier, 0, NULL, 0, NULL);
}

static void
hk_cmd_fill_buffer_addr(VkCommandBuffer commandBuffer, VkDeviceAddress addr,
                        VkDeviceSize size, uint32_t data)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   vk_meta_fill_buffer_addr(&cmd->vk, &dev->meta, addr, size, data);
}

/* ---------------------------------------------------------------- */
/* Device state                                                      */

VkResult
hk_m5_backend_device_init_accel_struct_state(struct hk_device *dev)
{
   dev->m5_native_as =
      hk_agx3_as_format_for_chip(dev->dev.chip) == HK_AGX3_AS_FORMAT_M5;
   dev->accel_struct_args = (struct vk_acceleration_structure_build_args){
      .subgroup_size = 32,
      .bvh_bounds_offset = dev->m5_native_as ? 0x50 :
         offsetof(struct hk_bvh_header, bounds),
      /* Borealis's BVH node formats do not store propagated cull flags. */
      .root_flags_offset = 0,
      .morton_sort_workgroup_size = 512,
      .morton_sort_kvs_per_thread = 4,
      .propagate_cull_flags = false,
      /* The native builder refits updates (hk_update_batched). Without
       * this, the common code reports the build scratch size for updates,
       * and the refit's arrival counters land past the application's
       * update scratch. */
      .has_update = dev->m5_native_as,
      .hploc_shuffle_max_leaves = 4096,
      .hploc_short_search_tlas = true,
      /* Sort Morton keys one dispatch per pass, matching GEN1, so later
       * workgroups never spin on earlier ones without forward-progress
       * guarantees. */
      .morton_phase_dispatch = true,
   };

   dev->vk.as_build_ops = dev->m5_native_as ? &hk_native_batched_leaf_build_ops
                                            : &hk_as_build_ops;
   dev->vk.write_buffer_cp = hk_write_buffer_cp;
   dev->vk.flush_buffer_write_cp = hk_flush_buffer_write_cp;
   dev->vk.cmd_dispatch_unaligned = hk_cmd_dispatch_unaligned;
   dev->vk.cmd_fill_buffer_addr = hk_cmd_fill_buffer_addr;

   simple_mtx_init(&dev->m5_as_lock, mtx_plain);
   util_dynarray_init(&dev->m5_ases, NULL);
   util_dynarray_init(&dev->m5_as_table_pages, NULL);
   util_dynarray_init(&dev->m5_pending_as_ids, NULL);
   if (dev->m5_native_as) {
      dev->m5_as_table_va = agx_va_alloc(&dev->dev, HK_M5_AS_TABLE_SIZE,
                                       HK_M5_AS_TABLE_PAGE_SIZE, 0, 0);
      if (!dev->m5_as_table_va || !hk_m5_as_table_entry(dev, 0)) {
         hk_device_finish_accel_struct_state(dev);
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }
      if (hk_rt_features_enabled(&dev->vk.enabled_features)) {
         VkResult result = hk_m5_rt_init(dev);
         if (result != VK_SUCCESS) {
            hk_device_finish_accel_struct_state(dev);
            return result;
         }
      }
   }
   return VK_SUCCESS;
}

void
hk_device_finish_accel_struct_state(struct hk_device *dev)
{
   if (hk_agx3_as_format_for_chip(dev->dev.chip) != HK_AGX3_AS_FORMAT_M5) {
      hk_gen1_rq_finish(dev);
      return;
   }
   hk_host_as_device_finish(dev);
   hk_m5_rt_finish(dev);
   bool table_unmapped = true;
   unsigned page = 0;
   util_dynarray_foreach(&dev->m5_as_table_pages, struct agx_bo *, bo) {
      if (agx_bo_bind(&dev->dev, NULL, dev->m5_as_table_va->addr +
                      (uint64_t)page * HK_M5_AS_TABLE_PAGE_SIZE,
                      HK_M5_AS_TABLE_PAGE_SIZE, 0, DRM_ASAHI_BIND_UNBIND))
         table_unmapped = false;
      agx_bo_unreference(&dev->dev, *bo);
      ++page;
   }
   /* Never recycle the reservation if an alias failed to unbind. */
   if (table_unmapped)
      agx_va_free(&dev->dev, dev->m5_as_table_va, false);
   util_dynarray_fini(&dev->m5_pending_as_ids);
   util_dynarray_fini(&dev->m5_as_table_pages);
   util_dynarray_fini(&dev->m5_ases);
   simple_mtx_destroy(&dev->m5_as_lock);
}

/* ---------------------------------------------------------------- */
/* Entry points                                                      */

/* minAccelerationStructureScratchOffsetAlignment */
#define HK_M5_EMPTY_SCRATCH_B 128

VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_GetAccelerationStructureBuildSizesKHR(
   VkDevice _device, VkAccelerationStructureBuildTypeKHR buildType,
   const VkAccelerationStructureBuildGeometryInfoKHR *pBuildInfo,
   const uint32_t *pMaxPrimitiveCounts,
   VkAccelerationStructureBuildSizesInfoKHR *pSizeInfo)
{
   VK_FROM_HANDLE(hk_device, dev, _device);

   if (dev->m5_native_as) {
      uint64_t leaves = 0;
      for (uint32_t i = 0; i < pBuildInfo->geometryCount; ++i)
         leaves += pMaxPrimitiveCounts[i];
      if (!leaves) {
         struct hk_agx3_as_layout layout;
         hk_agx3_as_layout_init(0, &layout);
         pSizeInfo->accelerationStructureSize = layout.as_bytes;
         /* An empty build writes only the header and uses no scratch, but
          * applications size buffers from these, and a buffer cannot be
          * empty: report one scratch alignment unit. */
         pSizeInfo->buildScratchSize = HK_M5_EMPTY_SCRATCH_B;
         pSizeInfo->updateScratchSize = HK_M5_EMPTY_SCRATCH_B;
         return;
      }
   }

   vk_get_as_build_sizes(_device, buildType, pBuildInfo, pMaxPrimitiveCounts,
                         pSizeInfo, &dev->accel_struct_args);
}

static void
hk_m5_cmd_build_acceleration_structures(
   VkCommandBuffer commandBuffer, uint32_t infoCount,
   const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos,
   const VkDeviceAddress *pIndirectDeviceAddresses,
   const uint32_t *pIndirectStrides)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   uint32_t empty_count = 0;
   if (dev->m5_native_as) {
      for (uint32_t i = 0; i < infoCount; ++i) {
         const VkAccelerationStructureGeometryKHR *geometry =
            pInfos[i].geometryCount
               ? (pInfos[i].pGeometries ? pInfos[i].pGeometries :
                                        pInfos[i].ppGeometries[0]) : NULL;
         uint64_t primitives = 0;
         bool compatible = geometry != NULL ||
            (pInfos[i].type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR &&
             pInfos[i].geometryCount == 0);
         for (uint32_t g = 0; g < pInfos[i].geometryCount; ++g) {
            const VkAccelerationStructureGeometryKHR *next =
               pInfos[i].pGeometries ? &pInfos[i].pGeometries[g] :
                                      pInfos[i].ppGeometries[g];
            compatible &= next->geometryType == geometry->geometryType;
            primitives += ppBuildRangeInfos[i][g].primitiveCount;
         }
         struct hk_agx3_as_layout layout;
         /* Bottom-level structures hold triangles or procedural AABBs; the
          * native encoder emits the hardware record for either. */
         bool triangles =
            pInfos[i].type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR &&
            (!geometry || geometry->geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR ||
             geometry->geometryType == VK_GEOMETRY_TYPE_AABBS_KHR);
         bool instances = geometry && pInfos[i].geometryCount == 1 &&
            pInfos[i].type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR &&
            geometry->geometryType == VK_GEOMETRY_TYPE_INSTANCES_KHR;
         if ((pInfos[i].mode != VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR &&
              pInfos[i].mode != VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR) ||
             !compatible || (!triangles && !instances) || primitives > UINT32_MAX ||
             !hk_agx3_as_layout_init(primitives, &layout)) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         empty_count += primitives == 0;
      }
   }

   const uint32_t nonempty_count = infoCount - empty_count;
   VkAccelerationStructureBuildGeometryInfoKHR *nonempty_infos = NULL;
   const VkAccelerationStructureBuildRangeInfoKHR **nonempty_ranges = NULL;
   VkDeviceAddress *nonempty_indirect = NULL;
   uint32_t *nonempty_strides = NULL;
   if (empty_count && nonempty_count) {
      nonempty_infos = malloc(nonempty_count * sizeof(*nonempty_infos));
      nonempty_ranges = malloc(nonempty_count * sizeof(*nonempty_ranges));
      if (pIndirectDeviceAddresses) {
         nonempty_indirect = malloc(nonempty_count * sizeof(*nonempty_indirect));
         nonempty_strides = malloc(nonempty_count * sizeof(*nonempty_strides));
      }
      if (!nonempty_infos || !nonempty_ranges ||
          (pIndirectDeviceAddresses &&
           (!nonempty_indirect || !nonempty_strides))) {
         free(nonempty_infos);
         free(nonempty_ranges);
         free(nonempty_indirect);
         free(nonempty_strides);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
   }
   /* Flush pending deferred image clears before the split and before
    * cmd->sync.as_build masks graphics barriers, so later graphics passes
    * still wait on the clear while overlapping the acceleration-structure
    * build. */
   hk_flush_deferred_clears(cmd);
   hk_sync_end_cs_if_gfx_waits(cmd);
   const bool was_sync_as_build = cmd->sync.as_build;
   cmd->sync.as_build = true;
   const bool was_as_build = cmd->state.as_build_recording;
   cmd->state.as_build_recording = dev->m5_native_as;
   const uint8_t was_anatomy_as_mode = cmd->state.anatomy_as_mode;
   if (unlikely(dev->frame_anatomy)) {
      uint8_t mode = 0;
      for (uint32_t i = 0; i < infoCount; ++i) {
         if (pInfos[i].mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR)
            mode |= HK_FA_AS_MODE_UPDATE;
         else
            mode |= HK_FA_AS_MODE_BUILD;
      }
      cmd->state.anatomy_as_mode = mode;
   }
   /* Launches of separate build calls, or of a build and the application's
    * work before it, never overlap (hk_dispatch_m5_native()). */
   if (cmd->current_cs.cs) {
      cmd->current_cs.cs->app_dispatch_end = NULL;
      cmd->current_cs.cs->overlap_precomp_end = NULL;
   }

   /* A build binds its own compute pipelines and push constants, so the
    * application's compute state has to survive it. */
   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);

   if (empty_count) {
      uint32_t n = 0;
      for (uint32_t i = 0; i < infoCount; ++i) {
         uint64_t primitives = 0;
         for (uint32_t g = 0; g < pInfos[i].geometryCount; ++g)
            primitives += ppBuildRangeInfos[i][g].primitiveCount;
         if (!primitives) {
            VK_FROM_HANDLE(vk_acceleration_structure, dst,
                           pInfos[i].dstAccelerationStructure);
            uint32_t header[HK_M5_AS_EMPTY_HEADER_WORDS];
            hk_agx3_as_empty_header(header);
            const uint64_t address = hk_as_native_va(dst) + HK_AGX3_AS_SLOT_B;
            /* Split the header and trailer at the write.comp payload limit. */
            const uint32_t header_words = 28;
            hk_write_buffer_cp(commandBuffer, address, header,
                               header_words * sizeof(header[0]));
            hk_write_buffer_cp(commandBuffer,
                               address + header_words * sizeof(header[0]),
                               header + header_words,
                               sizeof(header) - header_words * sizeof(header[0]));
         } else if (nonempty_infos) {
            if (nonempty_indirect) {
               nonempty_indirect[n] = pIndirectDeviceAddresses[i];
               nonempty_strides[n] = pIndirectStrides[i];
            }
            nonempty_infos[n] = pInfos[i];
            nonempty_ranges[n++] = ppBuildRangeInfos[i];
         }
      }
   }
   /* Keep all remaining structures in one common build batch. */
   if (nonempty_count)
      vk_cmd_build_acceleration_structures_indirect(
         commandBuffer, &dev->vk, &dev->meta, nonempty_count,
         nonempty_infos ? nonempty_infos : pInfos,
         nonempty_ranges ? nonempty_ranges : ppBuildRangeInfos,
         nonempty_indirect ? nonempty_indirect : pIndirectDeviceAddresses,
         nonempty_strides ? nonempty_strides : pIndirectStrides,
         &dev->accel_struct_args);

   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
   cmd->state.anatomy_as_mode = was_anatomy_as_mode;
   cmd->state.as_build_recording = was_as_build;
   cmd->sync.as_build = was_sync_as_build;
   if (cmd->current_cs.cs) {
      cmd->current_cs.cs->app_dispatch_end = NULL;
      cmd->current_cs.cs->overlap_precomp_end = NULL;
   }
   hk_sync_note_as_build_end(cmd);
   free(nonempty_infos);
   free(nonempty_ranges);
   free(nonempty_indirect);
   free(nonempty_strides);
}

/* Maximum infos and geometries buffered across consecutive M5
 * vkCmdBuildAccelerationStructuresKHR calls before flushing. */
#define HK_M5_AS_BATCH_MAX_INFOS 512u
#define HK_M5_AS_BATCH_MAX_GEOMS 4096u

static void
hk_m5_as_build_add_read_interval(struct hk_as_build_va_interval *intervals_out,
                                 uint32_t *interval_count,
                                 uint32_t max_intervals, uint64_t base,
                                 uint64_t offset, uint64_t size,
                                 bool *unbounded)
{
   uint64_t start = 0;
   uint64_t end = 0;
   if (!base || !size || __builtin_add_overflow(base, offset, &start) ||
       __builtin_add_overflow(start, size, &end) ||
       *interval_count >= max_intervals) {
      *unbounded = true;
      return;
   }
   intervals_out[(*interval_count)++] = (struct hk_as_build_va_interval){
      .start = start,
      .end = end,
      .write = false,
   };
}

static void
hk_m5_as_build_collect_geom_intervals(
   const VkAccelerationStructureGeometryKHR *geom,
   const VkAccelerationStructureBuildRangeInfoKHR *range,
   struct hk_as_build_va_interval *intervals_out, uint32_t *interval_count,
   uint32_t max_intervals, bool *unbounded)
{
   if (!range->primitiveCount)
      return;

   switch (geom->geometryType) {
   case VK_GEOMETRY_TYPE_TRIANGLES_KHR: {
      const VkAccelerationStructureGeometryTrianglesDataKHR *tri =
         &geom->geometry.triangles;
      const enum pipe_format vtx_pf =
         vk_format_to_pipe_format(tri->vertexFormat);
      const uint64_t elem_size =
         vtx_pf != PIPE_FORMAT_NONE ? util_format_get_blocksize(vtx_pf) : 0;

      if (tri->indexType == VK_INDEX_TYPE_NONE_KHR) {
         const uint64_t last_vtx = 3ull * range->primitiveCount - 1ull;
         uint64_t first_off = 0, vtx_off = 0, span_off = 0, vtx_size = 0;
         if (!elem_size ||
             __builtin_mul_overflow((uint64_t)range->firstVertex,
                                    tri->vertexStride, &first_off) ||
             __builtin_add_overflow((uint64_t)range->primitiveOffset,
                                    first_off, &vtx_off) ||
             __builtin_mul_overflow(last_vtx, tri->vertexStride, &span_off) ||
             __builtin_add_overflow(span_off, elem_size, &vtx_size)) {
            *unbounded = true;
         } else {
            hk_m5_as_build_add_read_interval(intervals_out, interval_count,
                                             max_intervals,
                                             tri->vertexData.deviceAddress,
                                             vtx_off, vtx_size, unbounded);
         }
      } else {
         uint64_t idx_bytes = 0;
         switch (tri->indexType) {
         case VK_INDEX_TYPE_UINT8:
            idx_bytes = 1;
            break;
         case VK_INDEX_TYPE_UINT16:
            idx_bytes = 2;
            break;
         case VK_INDEX_TYPE_UINT32:
            idx_bytes = 4;
            break;
         default:
            *unbounded = true;
            break;
         }

         if (idx_bytes) {
            uint64_t first_off = 0, span_off = 0, vtx_size = 0;
            if (!elem_size ||
                __builtin_mul_overflow((uint64_t)range->firstVertex,
                                       tri->vertexStride, &first_off) ||
                __builtin_mul_overflow((uint64_t)tri->maxVertex,
                                       tri->vertexStride, &span_off) ||
                __builtin_add_overflow(span_off, elem_size, &vtx_size)) {
               *unbounded = true;
            } else {
               hk_m5_as_build_add_read_interval(intervals_out, interval_count,
                                                max_intervals,
                                                tri->vertexData.deviceAddress,
                                                first_off, vtx_size, unbounded);
            }

            const uint64_t idx_size =
               3ull * range->primitiveCount * idx_bytes;
            hk_m5_as_build_add_read_interval(intervals_out, interval_count,
                                             max_intervals,
                                             tri->indexData.deviceAddress,
                                             range->primitiveOffset, idx_size,
                                             unbounded);
         }
      }

      if (tri->transformData.deviceAddress) {
         hk_m5_as_build_add_read_interval(
            intervals_out, interval_count, max_intervals,
            tri->transformData.deviceAddress, range->transformOffset,
            sizeof(VkTransformMatrixKHR), unbounded);
      }
      break;
   }
   case VK_GEOMETRY_TYPE_AABBS_KHR: {
      const VkAccelerationStructureGeometryAabbsDataKHR *aabbs =
         &geom->geometry.aabbs;
      uint64_t span_off = 0, aabb_size = 0;
      if (__builtin_mul_overflow((uint64_t)(range->primitiveCount - 1u),
                                 aabbs->stride, &span_off) ||
          __builtin_add_overflow(span_off, sizeof(VkAabbPositionsKHR),
                                 &aabb_size)) {
         *unbounded = true;
      } else {
         hk_m5_as_build_add_read_interval(intervals_out, interval_count,
                                          max_intervals,
                                          aabbs->data.deviceAddress,
                                          range->primitiveOffset, aabb_size,
                                          unbounded);
      }
      break;
   }
   case VK_GEOMETRY_TYPE_INSTANCES_KHR: {
      const VkAccelerationStructureGeometryInstancesDataKHR *inst =
         &geom->geometry.instances;
      /* Instance builds read device-memory BLAS references (and for
       * arrayOfPointers, indirect instance addresses) that cannot be bounded on
       * the CPU. Still record the top-level instance/pointer buffer itself. */
      *unbounded = true;
      const uint64_t elem_bytes =
         inst->arrayOfPointers ? sizeof(VkDeviceAddress)
                               : sizeof(VkAccelerationStructureInstanceKHR);
      uint64_t inst_size = 0;
      if (!__builtin_mul_overflow((uint64_t)range->primitiveCount, elem_bytes,
                                  &inst_size)) {
         hk_m5_as_build_add_read_interval(intervals_out, interval_count,
                                          max_intervals,
                                          inst->data.deviceAddress,
                                          range->primitiveOffset, inst_size,
                                          unbounded);
      }
      break;
   }
   default:
      *unbounded = true;
      break;
   }
}

static bool
hk_m5_as_build_collect_call_intervals(
   struct hk_device *dev, uint32_t infoCount,
   const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos,
   VkAccelerationStructureTypeKHR *type_out, uint32_t *total_geoms_out,
   struct hk_as_build_va_interval *intervals_out,
   uint32_t *interval_count_out,
   struct hk_as_build_va_interval *input_intervals_out,
   uint32_t max_input_intervals, uint32_t *input_count_out,
   bool *has_unbounded_inputs_out)
{
   if (!infoCount || infoCount > HK_M5_AS_BATCH_MAX_INFOS || !dev->vk.as_build_ops)
      return false;

   uint32_t total_geoms = 0;
   uint32_t interval_count = 0;
   uint32_t input_count = 0;
   bool has_unbounded_inputs = false;
   VkAccelerationStructureTypeKHR call_type =
      VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;

   for (uint32_t i = 0; i < infoCount; ++i) {
      const VkAccelerationStructureBuildGeometryInfoKHR *info = &pInfos[i];
      if (info->pNext)
         return false;
      if (i == 0)
         call_type = info->type;
      else if (info->type != call_type)
         return false;
      if (call_type != VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR &&
          call_type != VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR)
         return false;
      if (info->mode != VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR &&
          info->mode != VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR)
         return false;

      VK_FROM_HANDLE(vk_acceleration_structure, dst,
                     info->dstAccelerationStructure);
      if (!dst)
         return false;
      const uint64_t dst_va = vk_acceleration_structure_get_va(dst);
      uint64_t dst_end = 0;
      if (!dst_va || !dst->size ||
          __builtin_add_overflow(dst_va, dst->size, &dst_end))
         return false;
      intervals_out[interval_count++] = (struct hk_as_build_va_interval){
         .start = dst_va,
         .end = dst_end,
         .write = true,
      };

      if (info->mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR) {
         VK_FROM_HANDLE(vk_acceleration_structure, src,
                        info->srcAccelerationStructure);
         if (!src)
            return false;
         const uint64_t src_va = vk_acceleration_structure_get_va(src);
         uint64_t src_end = 0;
         if (!src_va || !src->size ||
             __builtin_add_overflow(src_va, src->size, &src_end))
            return false;
         intervals_out[interval_count++] = (struct hk_as_build_va_interval){
            .start = src_va,
            .end = src_end,
            .write = false,
         };
      }

      if (info->geometryCount > HK_M5_AS_BATCH_MAX_GEOMS - total_geoms)
         return false;
      if (info->geometryCount &&
          ((!info->pGeometries && !info->ppGeometries) ||
           !ppBuildRangeInfos || !ppBuildRangeInfos[i]))
         return false;

      const VkAccelerationStructureGeometryKHR *first_geom =
         info->geometryCount
            ? (info->pGeometries ? &info->pGeometries[0]
                                 : info->ppGeometries[0])
            : NULL;
      if (info->geometryCount && !first_geom)
         return false;

      bool compatible =
         first_geom != NULL ||
         (info->type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR &&
          info->geometryCount == 0);

      uint32_t stack_prims[32];
      uint32_t *prims =
         info->geometryCount <= ARRAY_SIZE(stack_prims)
            ? stack_prims
            : malloc(info->geometryCount * sizeof(*prims));
      if (!prims)
         return false;

      uint64_t primitives = 0;
      for (uint32_t g = 0; g < info->geometryCount; ++g) {
         const VkAccelerationStructureGeometryKHR *geom =
            info->pGeometries ? &info->pGeometries[g] : info->ppGeometries[g];
         if (!geom || geom->pNext) {
            if (prims != stack_prims)
               free(prims);
            return false;
         }
         switch (geom->geometryType) {
         case VK_GEOMETRY_TYPE_TRIANGLES_KHR:
            if (geom->geometry.triangles.pNext) {
               if (prims != stack_prims)
                  free(prims);
               return false;
            }
            break;
         case VK_GEOMETRY_TYPE_AABBS_KHR:
            if (geom->geometry.aabbs.pNext) {
               if (prims != stack_prims)
                  free(prims);
               return false;
            }
            break;
         case VK_GEOMETRY_TYPE_INSTANCES_KHR:
            if (geom->geometry.instances.pNext) {
               if (prims != stack_prims)
                  free(prims);
               return false;
            }
            break;
         default:
            if (prims != stack_prims)
               free(prims);
            return false;
         }
         compatible &= geom->geometryType == first_geom->geometryType;
         prims[g] = ppBuildRangeInfos[i][g].primitiveCount;
         primitives += prims[g];
         hk_m5_as_build_collect_geom_intervals(
            geom, &ppBuildRangeInfos[i][g], input_intervals_out, &input_count,
            max_input_intervals, &has_unbounded_inputs);
      }

      struct hk_agx3_as_layout layout;
      const bool triangles =
         info->type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR &&
         (!first_geom ||
          first_geom->geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR ||
          first_geom->geometryType == VK_GEOMETRY_TYPE_AABBS_KHR);
      const bool instances =
         first_geom && info->geometryCount == 1 &&
         info->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR &&
         first_geom->geometryType == VK_GEOMETRY_TYPE_INSTANCES_KHR;
      const bool layout_ok = dev->g17p_native_as
         ? hk_gen1_as_layout_init_no_qtb(
              primitives, dev->gen1_records_first && !instances, &layout)
         : hk_agx3_as_layout_init(primitives, &layout);
      if (!compatible || (!triangles && !instances) ||
          primitives > UINT32_MAX || !layout_ok) {
         if (prims != stack_prims)
            free(prims);
         return false;
      }

      if (primitives > 0) {
         VkAccelerationStructureBuildSizesInfoKHR sizes = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
         };
         vk_get_as_build_sizes(hk_device_to_handle(dev),
                               VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                               info, prims, &sizes, &dev->accel_struct_args);
         const uint64_t scratch_bytes =
            info->mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
               ? MAX2(sizes.buildScratchSize, sizes.updateScratchSize)
               : sizes.buildScratchSize;
         const uint64_t scratch_va = info->scratchData.deviceAddress;
         uint64_t scratch_end = 0;
         if (!scratch_va || !scratch_bytes ||
             __builtin_add_overflow(scratch_va, scratch_bytes, &scratch_end)) {
            if (prims != stack_prims)
               free(prims);
            return false;
         }
         intervals_out[interval_count++] = (struct hk_as_build_va_interval){
            .start = scratch_va,
            .end = scratch_end,
            .write = true,
         };
      }

      if (prims != stack_prims)
         free(prims);
      total_geoms += info->geometryCount;
   }

   *type_out = call_type;
   *total_geoms_out = total_geoms;
   *interval_count_out = interval_count;
   *input_count_out = input_count;
   *has_unbounded_inputs_out = has_unbounded_inputs;
   return true;
}

static inline void
hk_m5_as_build_va_bounds(const struct hk_as_build_va_interval *iv,
                         uint32_t count, bool writes_only,
                         uint64_t *min_start_out, uint64_t *max_end_out)
{
   uint64_t min_start = UINT64_MAX;
   uint64_t max_end = 0;
   for (uint32_t i = 0; i < count; ++i) {
      if (writes_only && !iv[i].write)
         continue;
      if (iv[i].start < min_start)
         min_start = iv[i].start;
      if (iv[i].end > max_end)
         max_end = iv[i].end;
   }
   *min_start_out = min_start;
   *max_end_out = max_end;
}

/* Whether any of the memory can have a second address, at which
 * hk_as_build_va_intervals_conflict() would not find it. */
static bool
hk_as_build_intervals_may_alias(struct hk_device *dev,
                                const struct hk_as_build_va_interval *iv,
                                uint32_t count)
{
   /* A range is in the tree before the application can name an address in
    * it. */
   if (!count || !p_atomic_read(&dev->alias_ranges.count))
      return false;

   bool may_alias = false;
   u_rwlock_rdlock(&dev->alias_ranges.lock);
   for (uint32_t i = 0; i < count && !may_alias; ++i)
      may_alias = hk_alias_ranges_overlap_locked(dev, iv[i].start, iv[i].end);
   u_rwlock_rdunlock(&dev->alias_ranges.lock);
   return may_alias;
}

static bool
hk_m5_as_build_intervals_overlap_pending(
   const struct hk_as_build_pending *p,
   const struct hk_as_build_va_interval *incoming, uint32_t incoming_count)
{
   const uint32_t pending_count =
      util_dynarray_num_elements(&p->intervals, struct hk_as_build_va_interval);
   if (!pending_count || !incoming_count)
      return false;
   uint64_t in_min, in_max;
   hk_m5_as_build_va_bounds(incoming, incoming_count, false, &in_min, &in_max);
   if (in_max <= p->intervals_min_start || p->intervals_max_end <= in_min)
      return false;

   const struct hk_as_build_va_interval *pending = p->intervals.data;
   for (uint32_t i = 0; i < incoming_count; ++i) {
      if (incoming[i].end <= p->intervals_min_start ||
          p->intervals_max_end <= incoming[i].start)
         continue;
      for (uint32_t j = 0; j < pending_count; ++j) {
         if (hk_as_build_va_intervals_conflict(&incoming[i], &pending[j]))
            return true;
      }
   }
   return false;
}

/* Check incoming write intervals (build dst/scratch or qcopy dst) against
 * pending geometry input read intervals using whole-list and per-call VA bounds
 * to short-circuit disjoint ranges in O(1) / O(calls). */
static bool
hk_m5_as_build_writes_overlap_pending_inputs(
   const struct hk_as_build_pending *p,
   const struct hk_as_build_va_interval *incoming, uint32_t incoming_count)
{
   const uint32_t span_count =
      util_dynarray_num_elements(&p->input_spans, struct hk_as_build_va_span);
   if (!span_count || !incoming_count)
      return false;
   uint64_t w_min, w_max;
   hk_m5_as_build_va_bounds(incoming, incoming_count, true, &w_min, &w_max);
   if (w_max <= p->inputs_min_start || p->inputs_max_end <= w_min)
      return false;

   const struct hk_as_build_va_span *spans = p->input_spans.data;
   const struct hk_as_build_va_interval *pending_in = p->input_intervals.data;
   for (uint32_t s = 0; s < span_count; ++s) {
      if (w_max <= spans[s].min_start || spans[s].max_end <= w_min)
         continue;
      for (uint32_t i = 0; i < incoming_count; ++i) {
         if (!incoming[i].write)
            continue;
         if (incoming[i].end <= spans[s].min_start ||
             spans[s].max_end <= incoming[i].start)
            continue;
         const uint32_t end = spans[s].offset + spans[s].count;
         for (uint32_t j = spans[s].offset; j < end; ++j) {
            if (incoming[i].start < pending_in[j].end &&
                pending_in[j].start < incoming[i].end)
               return true;
         }
      }
   }
   return false;
}

/* Check incoming geometry input read intervals against pending write intervals
 * (dst, scratch, and qcopy destinations) without scanning input-vs-input. */
static bool
hk_m5_as_build_inputs_overlap_pending_writes(
   const struct hk_as_build_pending *p,
   const struct hk_as_build_va_interval *incoming_inputs, uint32_t input_count)
{
   const uint32_t pending_count =
      util_dynarray_num_elements(&p->intervals, struct hk_as_build_va_interval);
   if (!pending_count || !input_count)
      return false;
   uint64_t in_min, in_max;
   hk_m5_as_build_va_bounds(incoming_inputs, input_count, false, &in_min,
                            &in_max);
   if (in_max <= p->writes_min_start || p->writes_max_end <= in_min)
      return false;

   const struct hk_as_build_va_interval *pending = p->intervals.data;
   for (uint32_t j = 0; j < pending_count; ++j) {
      if (!pending[j].write)
         continue;
      if (in_max <= pending[j].start || pending[j].end <= in_min)
         continue;
      for (uint32_t i = 0; i < input_count; ++i) {
         if (incoming_inputs[i].start < pending[j].end &&
             pending[j].start < incoming_inputs[i].end)
            return true;
      }
   }
   return false;
}

void
hk_m5_as_build_pending_flush(struct hk_cmd_buffer *cmd)
{
   struct hk_as_build_pending *p = &cmd->as_build_pending;
   if (!p->infos.size)
      return;

   /* Move pending buffers out and clear cmd->as_build_pending first so
    * internal dispatches and barriers during execution never re-enter. */
   struct hk_as_build_pending local = *p;
   hk_as_build_pending_init(p);

   const uint32_t count = util_dynarray_num_elements(
      &local.infos, VkAccelerationStructureBuildGeometryInfoKHR);
   VkAccelerationStructureBuildGeometryInfoKHR *infos = local.infos.data;
   const VkAccelerationStructureGeometryKHR *geoms = local.geoms.data;
   const VkAccelerationStructureBuildRangeInfoKHR *ranges = local.ranges.data;
   const uint32_t *geom_offsets = local.geom_offsets.data;

   const VkAccelerationStructureBuildRangeInfoKHR *stack_range_ptrs[64];
   const VkAccelerationStructureBuildRangeInfoKHR **range_ptrs =
      count <= ARRAY_SIZE(stack_range_ptrs)
         ? stack_range_ptrs
         : malloc(count * sizeof(*range_ptrs));
   if (!range_ptrs) {
      hk_as_build_pending_fini(&local);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   static const VkAccelerationStructureBuildRangeInfoKHR empty_range = {0};
   for (uint32_t i = 0; i < count; ++i) {
      const uint32_t off = geom_offsets[i];
      if (infos[i].geometryCount) {
         infos[i].pGeometries = &geoms[off];
         infos[i].ppGeometries = NULL;
         range_ptrs[i] = &ranges[off];
      } else {
         infos[i].pGeometries = NULL;
         infos[i].ppGeometries = NULL;
         range_ptrs[i] = &empty_range;
      }
   }

   if (local.has_pre_barrier) {
      const VkMemoryBarrier2 mem_bar = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = local.pre_src_stages,
         .srcAccessMask = local.pre_src_access,
         .dstStageMask = local.pre_dst_stages,
         .dstAccessMask = local.pre_dst_access,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mem_bar,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep);
   }

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!vk_command_buffer_has_error(&cmd->vk)) {
      if (dev->m5_native_as) {
         hk_m5_cmd_build_acceleration_structures(
            hk_cmd_buffer_to_handle(cmd), count, infos, range_ptrs, NULL, NULL);
      } else {
         hk_cmd_build_acceleration_structures(
            hk_cmd_buffer_to_handle(cmd), count, infos, range_ptrs, NULL, NULL);
      }
   }

   if (range_ptrs != stack_range_ptrs)
      free(range_ptrs);

   if (!vk_command_buffer_has_error(&cmd->vk) && local.prop_writes.size) {
      const uint32_t prop_count = util_dynarray_num_elements(
         &local.prop_writes, struct hk_as_pending_prop_write);
      hk_cmd_write_as_properties_batch(cmd, local.prop_writes.data, prop_count);
   }

   if (!vk_command_buffer_has_error(&cmd->vk) && local.qcopies.size) {
      const uint32_t qcopy_count =
         util_dynarray_num_elements(&local.qcopies, struct hk_as_pending_qcopy);
      const struct hk_as_pending_qcopy *qcopies = local.qcopies.data;
      if (qcopy_count == 1) {
         hk_cmd_copy_query_pool_results_immediate(
            cmd, qcopies[0].pool, qcopies[0].first_query,
            qcopies[0].query_count, qcopies[0].dst_buffer,
            qcopies[0].dst_offset, qcopies[0].stride, qcopies[0].flags);
      } else {
         hk_cmd_copy_query_pool_results_batch(cmd, qcopies, qcopy_count);
      }
   }

   if (!vk_command_buffer_has_error(&cmd->vk) && local.had_kept_barrier) {
      const VkMemoryBarrier2 mem_bar = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = local.kept_src_stages,
         .srcAccessMask = local.kept_src_access,
         .dstStageMask = local.kept_dst_stages,
         .dstAccessMask = local.kept_dst_access,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mem_bar,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep);
   }

   /* Return backing storage for reuse on subsequent batches to avoid
    * steady-state malloc churn. */
   if (!p->infos.capacity && !p->geoms.capacity && !p->ranges.capacity &&
       !p->geom_offsets.capacity && !p->intervals.capacity &&
       !p->input_intervals.capacity && !p->input_spans.capacity &&
       !p->prop_writes.capacity && !p->qcopies.capacity) {
      hk_as_build_pending_clear(&local);
      *p = local;
   } else {
      hk_as_build_pending_fini(&local);
   }
}

static bool
hk_as_build_barrier_entry_keeps(bool has_qcopies,
                                VkPipelineStageFlags2 src_stage,
                                VkAccessFlags2 src_access,
                                VkPipelineStageFlags2 dst_stage,
                                VkAccessFlags2 dst_access)
{
   const VkPipelineStageFlags2 as_stages =
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR;
   const VkPipelineStageFlags2 copy_stages =
      VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
   const VkPipelineStageFlags2 allowed = as_stages | copy_stages;

   /* A D3D12 UAV barrier between two builds. vkd3d-proton records one on an
    * acceleration structure as AS_BUILD | RAY_TRACING with AS reads and writes
    * on both sides, and a global one on a compute queue adds COMPUTE and
    * shader reads and writes. The later build joins the batch only if none of
    * its memory conflicts with the pending builds, and only if addresses can
    * tell (hk_m5_as_build_pending_try_queue()), and the flush records the
    * dependency on both sides of the batch, so work before and after it stays
    * ordered. Graphics stages drain: recorded in front of the batch, they
    * would make its first builds wait for a render they do not depend on. */
   const VkPipelineStageFlags2 uav_stages =
      as_stages | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
      VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
   const VkAccessFlags2 uav_access =
      VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
      VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
   if ((dst_stage & as_stages) && !((src_stage | dst_stage) & ~uav_stages) &&
       !((src_access | dst_access) & ~uav_access))
      return true;

   /* Compute-queue UAV / buffer-transition barriers (which add TOP_OF_PIPE on
    * src, DRAW_INDIRECT + INDIRECT_COMMAND_READ on dst, or COPY/TRANSFER/CLEAR
    * with transfer accesses) and post-build query-begin barriers
    * (AS_BUILD[|COMPUTE|RT] -> AS_BUILD|COPY with AS_READ|TRANSFER_WRITE).
    * Both scopes must include AS stages and stay strictly off graphics, host,
    * and ALL_COMMANDS stages so repeating the dependency on both sides of the
    * batch preserves ordering without pulling graphics work ahead of builds. */
   const VkPipelineStageFlags2 copy_clear_stages =
      copy_stages | VK_PIPELINE_STAGE_2_CLEAR_BIT;
   const VkPipelineStageFlags2 q_src_stages =
      uav_stages | copy_clear_stages | VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
   const VkPipelineStageFlags2 q_dst_stages =
      uav_stages | copy_clear_stages | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
   const VkAccessFlags2 q_src_access =
      uav_access | VK_ACCESS_2_TRANSFER_READ_BIT |
      VK_ACCESS_2_TRANSFER_WRITE_BIT;
   const VkAccessFlags2 q_dst_access =
      q_src_access |
      ((dst_stage & VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT)
          ? VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT
          : 0);
   if ((src_stage & as_stages) && (dst_stage & as_stages) &&
       !(src_stage & ~q_src_stages) && !(dst_stage & ~q_dst_stages) &&
       !(src_access & ~q_src_access) && !(dst_access & ~q_dst_access))
      return true;

   if (!dst_stage)
      return false;

   /* Post-build barrier making AS build writes visible to AS reads
    * (e.g. CmdWriteAccelerationStructuresPropertiesKHR or a subsequent TLAS
    * build, which will drain on type/interval change). */
   if (!(src_stage & ~as_stages) && !(dst_stage & ~allowed) &&
       !(dst_access & ~VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR))
      return true;

   /* Execution-only post-query-copy barrier (e.g. COPY(TRANSFER_WRITE) ->
    * AS_BUILD or COMPUTE|RT with dstAccessMask == 0) once at least one AS
    * query copy is pending. Graphics stages still drain. */
   if (has_qcopies && dst_access == 0 && !(src_stage & ~allowed) &&
       !(dst_stage & ~(uav_stages | copy_stages)))
      return true;

   return false;
}

bool
hk_as_build_pending_barrier_keeps(const struct hk_cmd_buffer *cmd,
                                  const VkDependencyInfo *dep)
{
   if (!cmd->as_build_pending.infos.size || cmd->sync.in_pass ||
       cmd->copy_pending.batch.count || cmd->tiled_upload_pending.count ||
       dep->pNext || dep->imageMemoryBarrierCount ||
       (dep->memoryBarrierCount == 0 && dep->bufferMemoryBarrierCount == 0))
      return false;

   const bool has_qcopies = cmd->as_build_pending.qcopies.size != 0;
   for (uint32_t i = 0; i < dep->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &dep->pMemoryBarriers[i];
      if (b->pNext ||
          !hk_as_build_barrier_entry_keeps(has_qcopies, b->srcStageMask,
                                           b->srcAccessMask, b->dstStageMask,
                                           b->dstAccessMask))
         return false;
   }
   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &dep->pBufferMemoryBarriers[i];
      if (b->pNext || b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          !hk_as_build_barrier_entry_keeps(has_qcopies, b->srcStageMask,
                                           b->srcAccessMask, b->dstStageMask,
                                           b->dstAccessMask))
         return false;
   }
   return true;
}

void
hk_as_build_pending_note_kept_barrier(struct hk_cmd_buffer *cmd,
                                      const VkDependencyInfo *dep)
{
   struct hk_as_build_pending *p = &cmd->as_build_pending;
   p->had_kept_barrier = true;
   for (uint32_t i = 0; i < dep->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &dep->pMemoryBarriers[i];
      p->kept_src_stages |= b->srcStageMask;
      p->kept_src_access |= b->srcAccessMask;
      p->kept_dst_stages |= b->dstStageMask;
      p->kept_dst_access |= b->dstAccessMask;
   }
   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &dep->pBufferMemoryBarriers[i];
      p->kept_src_stages |= b->srcStageMask;
      p->kept_src_access |= b->srcAccessMask;
      p->kept_dst_stages |= b->dstStageMask;
      p->kept_dst_access |= b->dstAccessMask;
   }
}

static void
hk_as_build_pending_promote_kept_barrier(struct hk_as_build_pending *p)
{
   p->has_pre_barrier = true;
   p->pre_src_stages |= p->kept_src_stages;
   p->pre_src_access |= p->kept_src_access;
   p->pre_dst_stages |= p->kept_dst_stages;
   p->pre_dst_access |= p->kept_dst_access;
}

bool
hk_as_build_pending_try_queue_prop_writes(
   struct hk_cmd_buffer *cmd, uint32_t count,
   const VkAccelerationStructureKHR *pAccelerationStructures,
   VkQueryType queryType, struct hk_query_pool *pool, uint32_t firstQuery)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_as_build_pending *p = &cmd->as_build_pending;
   if ((!dev->m5_native_as && !dev->g17p_native_as) ||
       !p->infos.size || cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       cmd->in_meta || cmd->state.as_build_recording ||
       cmd->state.conditional.active || vk_command_buffer_has_error(&cmd->vk) ||
       !count || count > HK_M5_AS_BATCH_MAX_INFOS)
      return false;

   const uint32_t pending_props = util_dynarray_num_elements(
      &p->prop_writes, struct hk_as_pending_prop_write);
   if (pending_props + count > HK_M5_AS_BATCH_MAX_INFOS)
      return false;

   /* Do not overwrite or race with a query slot already queued in this batch. */
   const uint32_t end_query = firstQuery + count;
   const struct hk_as_pending_prop_write *existing_props = p->prop_writes.data;
   for (uint32_t i = 0; i < pending_props; ++i) {
      if (existing_props[i].pool == pool &&
          existing_props[i].query >= firstQuery &&
          existing_props[i].query < end_query)
         return false;
   }
   const uint32_t pending_qcopies =
      util_dynarray_num_elements(&p->qcopies, struct hk_as_pending_qcopy);
   const struct hk_as_pending_qcopy *existing_qcopies = p->qcopies.data;
   for (uint32_t i = 0; i < pending_qcopies; ++i) {
      if (existing_qcopies[i].pool == pool &&
          existing_qcopies[i].first_query < end_query &&
          firstQuery <
             existing_qcopies[i].first_query + existing_qcopies[i].query_count)
         return false;
   }

   /* Record read intervals for each queried AS so any later build that writes
    * to one of these ASes flushes first. */
   struct hk_as_build_va_interval stack_iv[64];
   struct hk_as_build_va_interval *iv =
      count <= ARRAY_SIZE(stack_iv) ? stack_iv : malloc(count * sizeof(*iv));
   if (!iv)
      return false;
   for (uint32_t i = 0; i < count; ++i) {
      VK_FROM_HANDLE(vk_acceleration_structure, as, pAccelerationStructures[i]);
      const uint64_t va = as ? vk_acceleration_structure_get_va(as) : 0;
      uint64_t end = 0;
      if (!as || !va || !as->size || __builtin_add_overflow(va, as->size, &end)) {
         if (iv != stack_iv)
            free(iv);
         return false;
      }
      iv[i] = (struct hk_as_build_va_interval){
         .start = va,
         .end = end,
         .write = false,
      };
   }

   const bool prop_may_alias = hk_as_build_intervals_may_alias(dev, iv, count);
   /* A queued property write runs ahead of any already-queued query copy in
    * this batch, so reject if the queried AS could overlap or alias a pending
    * query copy destination across a kept barrier. */
   if (pending_qcopies) {
      if (p->had_kept_barrier && (p->may_alias || prop_may_alias)) {
         if (iv != stack_iv)
            free(iv);
         return false;
      }
      for (uint32_t i = 0; i < count; ++i) {
         for (uint32_t j = 0; j < pending_qcopies; ++j) {
            if (iv[i].start < existing_qcopies[j].dst_end &&
                existing_qcopies[j].dst_start < iv[i].end) {
               if (iv != stack_iv)
                  free(iv);
               return false;
            }
         }
      }
   }

   const unsigned saved_props = p->prop_writes.size;
   const unsigned saved_intervals = p->intervals.size;
   struct hk_as_pending_prop_write *dst = util_dynarray_grow(
      &p->prop_writes, struct hk_as_pending_prop_write, count);
   struct hk_as_build_va_interval *dst_iv =
      util_dynarray_grow(&p->intervals, struct hk_as_build_va_interval, count);
   if (!dst || !dst_iv) {
      p->prop_writes.size = saved_props;
      p->intervals.size = saved_intervals;
      if (iv != stack_iv)
         free(iv);
      return false;
   }

   for (uint32_t i = 0; i < count; ++i) {
      dst[i] = (struct hk_as_pending_prop_write){
         .as = pAccelerationStructures[i],
         .query_type = queryType,
         .pool = pool,
         .query = firstQuery + i,
      };
   }
   memcpy(dst_iv, iv, count * sizeof(*iv));
   p->may_alias |= prop_may_alias;
   for (uint32_t i = 0; i < count; ++i) {
      if (iv[i].start < p->intervals_min_start)
         p->intervals_min_start = iv[i].start;
      if (iv[i].end > p->intervals_max_end)
         p->intervals_max_end = iv[i].end;
   }
   if (p->had_kept_barrier) {
      const uint32_t pending_infos = util_dynarray_num_elements(
         &p->infos, VkAccelerationStructureBuildGeometryInfoKHR);
      const VkAccelerationStructureBuildGeometryInfoKHR *infos = p->infos.data;
      bool external_as = false;
      for (uint32_t i = 0; i < count && !external_as; ++i) {
         bool in_batch = false;
         for (uint32_t j = 0; j < pending_infos; ++j) {
            if (infos[j].dstAccelerationStructure ==
                pAccelerationStructures[i]) {
               in_batch = true;
               break;
            }
         }
         if (!in_batch)
            external_as = true;
      }
      if (external_as)
         hk_as_build_pending_promote_kept_barrier(p);
   }
   if (iv != stack_iv)
      free(iv);
   return true;
}

bool
hk_as_build_pending_try_queue_qcopy(
   struct hk_cmd_buffer *cmd, struct hk_query_pool *pool, uint32_t firstQuery,
   uint32_t queryCount, struct hk_buffer *dst_buffer, VkDeviceSize dstOffset,
   VkDeviceSize stride, VkQueryResultFlags flags)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_as_build_pending *p = &cmd->as_build_pending;
   if ((!dev->m5_native_as && !dev->g17p_native_as) ||
       !p->infos.size || !p->prop_writes.size ||
       cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       cmd->in_meta || cmd->state.as_build_recording ||
       cmd->state.conditional.active || vk_command_buffer_has_error(&cmd->vk) ||
       !queryCount || !dst_buffer ||
       firstQuery > pool->vk.query_count ||
       queryCount > pool->vk.query_count - firstQuery)
      return false;

   /* Validate destination span without mutating command buffer error state. */
   const unsigned word_size = (flags & VK_QUERY_RESULT_64_BIT) ? 8 : 4;
   const uint64_t tuple_size =
      word_size * (1u + !!(flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT));
   if (dstOffset > dst_buffer->vk.size ||
       tuple_size > dst_buffer->vk.size - dstOffset ||
       (queryCount > 1 &&
        stride > (dst_buffer->vk.size - dstOffset - tuple_size) /
                    (queryCount - 1)))
      return false;

   const uint64_t dst_addr = hk_buffer_address_rw(dst_buffer, dstOffset);
   const uint64_t dst_span_size =
      (uint64_t)(queryCount - 1) * stride + tuple_size;
   uint64_t dst_end = 0;
   if (!dst_addr || !dst_span_size ||
       __builtin_add_overflow(dst_addr, dst_span_size, &dst_end))
      return false;

   /* Only defer copies whose entire query range is produced by pending
    * prop_writes in this batch. Fast-path the common trailing match. */
   const uint32_t pending_props = util_dynarray_num_elements(
      &p->prop_writes, struct hk_as_pending_prop_write);
   const struct hk_as_pending_prop_write *props = p->prop_writes.data;
   if (queryCount == 1 && props[pending_props - 1].pool == pool &&
       props[pending_props - 1].query == firstQuery) {
      /* Fast-path matched. */
   } else {
      for (uint32_t q = 0; q < queryCount; ++q) {
         bool found = false;
         for (uint32_t i = pending_props; i > 0; --i) {
            if (props[i - 1].pool == pool &&
                props[i - 1].query == firstQuery + q) {
               found = true;
               break;
            }
         }
         if (!found)
            return false;
      }
   }

   const struct hk_as_build_va_interval dst_iv = {
      .start = dst_addr,
      .end = dst_end,
      .write = true,
   };
   if (hk_m5_as_build_intervals_overlap_pending(p, &dst_iv, 1) ||
       hk_m5_as_build_writes_overlap_pending_inputs(p, &dst_iv, 1))
      return false;
   const bool may_alias = hk_as_build_intervals_may_alias(dev, &dst_iv, 1);

   /* Coalesce contiguous query copies targeting the same pool/buffer/stride. */
   const uint32_t pending_qcopies =
      util_dynarray_num_elements(&p->qcopies, struct hk_as_pending_qcopy);
   /* Subsequent query copies overlap with earlier ones in the batch, so drain
    * when a kept barrier separates them and a second address could hide a
    * write-after-write conflict. The first query copy always runs strictly
    * after the batch's builds and property writes with flushes in between. */
   if (p->had_kept_barrier && pending_qcopies && (p->may_alias || may_alias))
      return false;

   /* If a kept barrier targets copy/transfer stages or transfer writes (e.g.
    * begin_query_barrier or a compute/transfer UAV barrier), promote it ahead
    * of the batch so earlier readers/writers of dst_buffer finish before this
    * query copy writes it. */
   const bool promote_pre_barrier =
      p->had_kept_barrier &&
      ((p->kept_dst_stages & (VK_PIPELINE_STAGE_2_COPY_BIT |
                              VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                              VK_PIPELINE_STAGE_2_CLEAR_BIT)) ||
       (p->kept_dst_access & VK_ACCESS_2_TRANSFER_WRITE_BIT));

   if (pending_qcopies) {
      struct hk_as_pending_qcopy *prev =
         &((struct hk_as_pending_qcopy *)p->qcopies.data)[pending_qcopies - 1];
      uint64_t expected_offset = 0;
      if (prev->pool == pool && prev->dst_buffer == dst_buffer &&
          prev->stride == stride && prev->flags == flags &&
          prev->first_query + prev->query_count == firstQuery &&
          !__builtin_mul_overflow((uint64_t)prev->query_count, stride,
                                  &expected_offset) &&
          prev->dst_offset + expected_offset == dstOffset) {
         const uint32_t n_iv = util_dynarray_num_elements(
            &p->intervals, struct hk_as_build_va_interval);
         struct hk_as_build_va_interval *last_iv =
            n_iv ? &((struct hk_as_build_va_interval *)p->intervals.data)[n_iv - 1]
                 : NULL;
         if (last_iv && last_iv->write && last_iv->end == dst_addr) {
            last_iv->end = dst_end;
         } else {
            struct hk_as_build_va_interval *slot_iv = util_dynarray_grow(
               &p->intervals, struct hk_as_build_va_interval, 1);
            if (!slot_iv)
               return false;
            *slot_iv = dst_iv;
         }
         if (dst_addr < p->intervals_min_start)
            p->intervals_min_start = dst_addr;
         if (dst_end > p->intervals_max_end)
            p->intervals_max_end = dst_end;
         if (dst_addr < p->writes_min_start)
            p->writes_min_start = dst_addr;
         if (dst_end > p->writes_max_end)
            p->writes_max_end = dst_end;
         prev->query_count += queryCount;
         prev->dst_end = dst_end;
         p->may_alias |= may_alias;
         if (promote_pre_barrier)
            hk_as_build_pending_promote_kept_barrier(p);
         return true;
      }
   }

   if (pending_qcopies >= HK_M5_AS_BATCH_MAX_INFOS)
      return false;

   const unsigned saved_qcopies = p->qcopies.size;
   const unsigned saved_intervals = p->intervals.size;
   struct hk_as_pending_qcopy *slot =
      util_dynarray_grow(&p->qcopies, struct hk_as_pending_qcopy, 1);
   struct hk_as_build_va_interval *slot_iv =
      util_dynarray_grow(&p->intervals, struct hk_as_build_va_interval, 1);
   if (!slot || !slot_iv) {
      p->qcopies.size = saved_qcopies;
      p->intervals.size = saved_intervals;
      return false;
   }
   *slot = (struct hk_as_pending_qcopy){
      .pool = pool,
      .first_query = firstQuery,
      .query_count = queryCount,
      .dst_buffer = dst_buffer,
      .dst_offset = dstOffset,
      .stride = stride,
      .flags = flags,
      .dst_start = dst_addr,
      .dst_end = dst_end,
   };
   *slot_iv = dst_iv;
   p->may_alias |= may_alias;
   if (dst_addr < p->intervals_min_start)
      p->intervals_min_start = dst_addr;
   if (dst_end > p->intervals_max_end)
      p->intervals_max_end = dst_end;
   if (dst_addr < p->writes_min_start)
      p->writes_min_start = dst_addr;
   if (dst_end > p->writes_max_end)
      p->writes_max_end = dst_end;
   if (promote_pre_barrier)
      hk_as_build_pending_promote_kept_barrier(p);
   return true;
}

bool
hk_m5_as_build_pending_try_queue(
   struct hk_cmd_buffer *cmd, uint32_t infoCount,
   const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos,
   bool *flushed_prior_out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (flushed_prior_out)
      *flushed_prior_out = false;

   if ((!dev->m5_native_as && !dev->g17p_native_as) ||
       cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       cmd->in_meta || cmd->state.as_build_recording ||
       cmd->state.conditional.active || vk_command_buffer_has_error(&cmd->vk) ||
       !infoCount || infoCount > HK_M5_AS_BATCH_MAX_INFOS)
      return false;

   uint32_t total_geom_cap = 0;
   for (uint32_t i = 0; i < infoCount; ++i) {
      if (pInfos[i].geometryCount > HK_M5_AS_BATCH_MAX_GEOMS - total_geom_cap)
         return false;
      total_geom_cap += pInfos[i].geometryCount;
   }
   const uint32_t max_intervals = infoCount * 3u;
   const uint32_t max_input_intervals = total_geom_cap * 3u;
   struct hk_as_build_va_interval stack_intervals[32];
   struct hk_as_build_va_interval stack_inputs[64];
   struct hk_as_build_va_interval *intervals =
      max_intervals <= ARRAY_SIZE(stack_intervals)
         ? stack_intervals
         : malloc(max_intervals * sizeof(*intervals));
   struct hk_as_build_va_interval *input_intervals =
      max_input_intervals <= ARRAY_SIZE(stack_inputs)
         ? stack_inputs
         : malloc(max_input_intervals * sizeof(*input_intervals));
   if (!intervals || (max_input_intervals && !input_intervals)) {
      if (intervals != stack_intervals)
         free(intervals);
      if (input_intervals != stack_inputs)
         free(input_intervals);
      return false;
   }

   VkAccelerationStructureTypeKHR call_type =
      VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
   uint32_t total_geoms = 0;
   uint32_t interval_count = 0;
   uint32_t input_count = 0;
   bool incoming_unbounded = false;
   if (!hk_m5_as_build_collect_call_intervals(
          dev, infoCount, pInfos, ppBuildRangeInfos, &call_type, &total_geoms,
          intervals, &interval_count, input_intervals, max_input_intervals,
          &input_count, &incoming_unbounded)) {
      if (intervals != stack_intervals)
         free(intervals);
      if (input_intervals != stack_inputs)
         free(input_intervals);
      return false;
   }

   /* Two addresses of the same bytes look disjoint below. A barrier between
    * the builds may be there for exactly those, so nothing joins across one
    * then. Between builds without a barrier the application says that they do
    * not conflict. */
   const bool may_alias =
      hk_as_build_intervals_may_alias(dev, intervals, interval_count) ||
      hk_as_build_intervals_may_alias(dev, input_intervals, input_count);

   struct hk_as_build_pending *p = &cmd->as_build_pending;
   const uint32_t pending_infos = util_dynarray_num_elements(
      &p->infos, VkAccelerationStructureBuildGeometryInfoKHR);
   const uint32_t pending_geoms = util_dynarray_num_elements(
      &p->geoms, VkAccelerationStructureGeometryKHR);
   const bool check_inputs = p->had_kept_barrier || p->qcopies.size != 0;
   if (pending_infos &&
       (pending_infos + infoCount > HK_M5_AS_BATCH_MAX_INFOS ||
        pending_geoms + total_geoms > HK_M5_AS_BATCH_MAX_GEOMS ||
        (p->has_type && p->type != call_type) ||
        (p->had_kept_barrier &&
         (p->has_unbounded_inputs || incoming_unbounded || p->may_alias ||
          may_alias)) ||
        hk_m5_as_build_intervals_overlap_pending(p, intervals,
                                                 interval_count) ||
        (p->had_kept_barrier &&
         hk_m5_as_build_writes_overlap_pending_inputs(p, intervals,
                                                      interval_count)) ||
        (check_inputs &&
         hk_m5_as_build_inputs_overlap_pending_writes(p, input_intervals,
                                                      input_count)))) {
      if (flushed_prior_out)
         *flushed_prior_out = true;
      hk_m5_as_build_pending_flush(cmd);
      if (vk_command_buffer_has_error(&cmd->vk)) {
         if (intervals != stack_intervals)
            free(intervals);
         if (input_intervals != stack_inputs)
            free(input_intervals);
         return true;
      }
   }

   const unsigned saved_infos = p->infos.size;
   const unsigned saved_geoms = p->geoms.size;
   const unsigned saved_ranges = p->ranges.size;
   const unsigned saved_offsets = p->geom_offsets.size;
   const unsigned saved_intervals = p->intervals.size;
   const unsigned saved_inputs = p->input_intervals.size;
   const unsigned saved_spans = p->input_spans.size;
   const bool saved_has_type = p->has_type;
   const VkAccelerationStructureTypeKHR saved_type = p->type;

   VkAccelerationStructureBuildGeometryInfoKHR *dst_infos = util_dynarray_grow(
      &p->infos, VkAccelerationStructureBuildGeometryInfoKHR, infoCount);
   uint32_t *dst_offsets =
      util_dynarray_grow(&p->geom_offsets, uint32_t, infoCount);
   VkAccelerationStructureGeometryKHR *dst_geoms = total_geoms
      ? util_dynarray_grow(&p->geoms, VkAccelerationStructureGeometryKHR,
                           total_geoms)
      : NULL;
   VkAccelerationStructureBuildRangeInfoKHR *dst_ranges = total_geoms
      ? util_dynarray_grow(&p->ranges, VkAccelerationStructureBuildRangeInfoKHR,
                           total_geoms)
      : NULL;
   struct hk_as_build_va_interval *dst_intervals = interval_count
      ? util_dynarray_grow(&p->intervals, struct hk_as_build_va_interval,
                           interval_count)
      : NULL;
   struct hk_as_build_va_interval *dst_inputs = input_count
      ? util_dynarray_grow(&p->input_intervals, struct hk_as_build_va_interval,
                           input_count)
      : NULL;
   struct hk_as_build_va_span *dst_span = input_count
      ? util_dynarray_grow(&p->input_spans, struct hk_as_build_va_span, 1)
      : NULL;

   if (!dst_infos || !dst_offsets ||
       (total_geoms && (!dst_geoms || !dst_ranges)) ||
       (interval_count && !dst_intervals) ||
       (input_count && (!dst_inputs || !dst_span))) {
      p->infos.size = saved_infos;
      p->geoms.size = saved_geoms;
      p->ranges.size = saved_ranges;
      p->geom_offsets.size = saved_offsets;
      p->intervals.size = saved_intervals;
      p->input_intervals.size = saved_inputs;
      p->input_spans.size = saved_spans;
      p->has_type = saved_has_type;
      p->type = saved_type;
      if (intervals != stack_intervals)
         free(intervals);
      if (input_intervals != stack_inputs)
         free(input_intervals);
      return false;
   }

   uint32_t geom_base = saved_geoms / sizeof(VkAccelerationStructureGeometryKHR);
   uint32_t local_geom = 0;
   for (uint32_t i = 0; i < infoCount; ++i) {
      dst_infos[i] = pInfos[i];
      dst_infos[i].pGeometries = NULL;
      dst_infos[i].ppGeometries = NULL;
      dst_offsets[i] = geom_base + local_geom;
      for (uint32_t g = 0; g < pInfos[i].geometryCount; ++g) {
         const VkAccelerationStructureGeometryKHR *src_geom =
            pInfos[i].pGeometries ? &pInfos[i].pGeometries[g]
                                  : pInfos[i].ppGeometries[g];
         dst_geoms[local_geom] = *src_geom;
         dst_ranges[local_geom] = ppBuildRangeInfos[i][g];
         local_geom++;
      }
   }
   if (interval_count) {
      memcpy(dst_intervals, intervals, interval_count * sizeof(*intervals));
      for (uint32_t i = 0; i < interval_count; ++i) {
         if (intervals[i].start < p->intervals_min_start)
            p->intervals_min_start = intervals[i].start;
         if (intervals[i].end > p->intervals_max_end)
            p->intervals_max_end = intervals[i].end;
         if (intervals[i].write) {
            if (intervals[i].start < p->writes_min_start)
               p->writes_min_start = intervals[i].start;
            if (intervals[i].end > p->writes_max_end)
               p->writes_max_end = intervals[i].end;
         }
      }
   }
   if (input_count) {
      const uint32_t input_base =
         saved_inputs / sizeof(struct hk_as_build_va_interval);
      memcpy(dst_inputs, input_intervals,
             input_count * sizeof(*input_intervals));
      uint64_t in_min, in_max;
      hk_m5_as_build_va_bounds(input_intervals, input_count, false, &in_min,
                               &in_max);
      *dst_span = (struct hk_as_build_va_span){
         .min_start = in_min,
         .max_end = in_max,
         .offset = input_base,
         .count = input_count,
      };
      if (in_min < p->inputs_min_start)
         p->inputs_min_start = in_min;
      if (in_max > p->inputs_max_end)
         p->inputs_max_end = in_max;
   }

   if (saved_infos && p->had_kept_barrier)
      hk_as_build_pending_promote_kept_barrier(p);
   p->type = call_type;
   p->has_type = true;
   p->has_unbounded_inputs |= incoming_unbounded;
   p->may_alias |= may_alias;

   if (intervals != stack_intervals)
      free(intervals);
   if (input_intervals != stack_inputs)
      free(input_intervals);
   return true;
}

VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_CmdBuildAccelerationStructuresKHR(
   VkCommandBuffer commandBuffer, uint32_t infoCount,
   const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   if (!infoCount)
      return;

   if (hk_m5_as_build_pending_try_queue(cmd, infoCount, pInfos,
                                        ppBuildRangeInfos, NULL))
      return;

   hk_m5_as_build_pending_flush(cmd);
   hk_m5_cmd_build_acceleration_structures(commandBuffer, infoCount, pInfos,
                                           ppBuildRangeInfos, NULL, NULL);
}

VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_CmdBuildAccelerationStructuresIndirectKHR(
   VkCommandBuffer commandBuffer, uint32_t infoCount,
   const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
   const VkDeviceAddress *pIndirectDeviceAddresses,
   const uint32_t *pIndirectStrides,
   const uint32_t *const *ppMaxPrimitiveCounts)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   uint32_t geometry_count = 0;
   for (uint32_t i = 0; i < infoCount; ++i)
      geometry_count += pInfos[i].geometryCount;
   VkAccelerationStructureBuildRangeInfoKHR *ranges =
      calloc(MAX2(geometry_count, 1), sizeof(*ranges));
   const VkAccelerationStructureBuildRangeInfoKHR **range_ptrs =
      malloc(MAX2(infoCount, 1) * sizeof(*range_ptrs));
   if (!ranges || !range_ptrs) {
      free(ranges);
      free(range_ptrs);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   for (uint32_t i = 0, k = 0; i < infoCount; ++i) {
      range_ptrs[i] = &ranges[k];
      for (uint32_t g = 0; g < pInfos[i].geometryCount; ++g)
         ranges[k++].primitiveCount = ppMaxPrimitiveCounts[i][g];
   }
   hk_m5_cmd_build_acceleration_structures(commandBuffer, infoCount, pInfos,
                                           range_ptrs, pIndirectDeviceAddresses,
                                           pIndirectStrides);
   free(ranges);
   free(range_ptrs);
}

VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_GetDeviceAccelerationStructureCompatibilityKHR(
   VkDevice _device, const VkAccelerationStructureVersionInfoKHR *pVersionInfo,
   VkAccelerationStructureCompatibilityKHR *pCompatibility)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   struct hk_physical_device *pdev = hk_device_physical(dev);

   bool compat = memcmp(pVersionInfo->pVersionData,
                        pdev->vk.properties.driverUUID, VK_UUID_SIZE) == 0;
   *pCompatibility = compat
                        ? VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR
                        : VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR;
}

/* The native image is smaller than its Vulkan allocation: the latter also
 * reserves the prefix needed to align the root to 1KiB. Launch for the
 * allocation's upper bound and let the GPU bound each span from the
 * native header and the driver metadata that follows it.
 * This keeps build -> copy -> trace entirely on the GPU, including builds
 * recorded earlier in this same command buffer. */
/* Small allocations (<= 64 KiB, <= 4096 threads) launch directly without the
 * indirect setup kernel; larger allocations (such as suballocated heap tails)
 * size the copy grid on the GPU from the native header and metadata. */
#define HK_M5_AS_COPY_DIRECT_MAX_B 65536u

static bool
hk_as_copy_max_bytes(struct hk_cmd_buffer *cmd,
                     struct vk_acceleration_structure *as,
                     uint64_t *max_bytes_out)
{
   const uint64_t padding = hk_as_native_va(as) -
                            vk_acceleration_structure_get_va(as);
   if (padding > as->size ||
       as->size - padding <
          LIBAGX_M5_AS_EMPTY_IMAGE_BYTES + LIBAGX_M5_AS_METADATA_BYTES ||
       DIV_ROUND_UP(as->size - padding, 16) > UINT32_MAX) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }
   *max_bytes_out = as->size - padding;
   return true;
}

static enum agx_barrier
hk_agx3_as_indirect_setup_barrier(struct hk_cmd_buffer *cmd)
{
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);

   return agx_chip_cdm_indirect_arg_weak(dev->dev.chip) &&
                !hk_cmd_alias_scope(cmd) && !HK_PERF(dev, FULLCDMBARRIER)
             ? AGX_BARRIER_NONE
             : AGX_BARRIER_ALL;
}

static enum agx_barrier
hk_agx3_as_chain_barrier(struct hk_cmd_buffer *cmd)
{
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);

   return agx_chip_cdm_pure_ssbo_weak(dev->dev.chip) &&
                !hk_cmd_alias_scope(cmd) && !HK_PERF(dev, FULLCDMBARRIER)
             ? AGX_BARRIER_NONE
             : AGX_BARRIER_ALL;
}

VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_CmdCopyAccelerationStructureKHR(
   VkCommandBuffer commandBuffer, const VkCopyAccelerationStructureInfoKHR *info)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, src, info->src);
   VK_FROM_HANDLE(vk_acceleration_structure, dst, info->dst);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!dev->m5_native_as ||
       (info->mode != VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR &&
        info->mode != VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   uint64_t max_bytes = 0;
   if (!hk_as_copy_max_bytes(cmd, src, &max_bytes))
      return;
   const uint64_t src_native = hk_as_native_va(src);
   const bool was_xfer = cmd->state.xfer_global_store_recording;
   cmd->state.xfer_global_store_recording = true;
   struct agx_grid grid;
   if (max_bytes <= HK_M5_AS_COPY_DIRECT_MAX_B) {
      grid = agx_1d((uint32_t)DIV_ROUND_UP(max_bytes, 16));
   } else {
      struct agx_ptr groups =
         hk_pool_alloc(cmd, sizeof(VkDispatchIndirectCommand), 8);
      if (!groups.cpu) {
         cmd->state.xfer_global_store_recording = was_xfer;
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      libagx_agx3_as_copy_indirect_setup(
         cmd, agx_1d(1), hk_agx3_as_indirect_setup_barrier(cmd), groups.gpu,
         src_native, max_bytes);
      grid = agx_grid_indirect(groups.gpu);
   }
   const bool was_as_build = cmd->state.as_build_recording;
   cmd->state.as_build_recording = true;
   libagx_agx3_as_copy(cmd, grid, AGX_BARRIER_NONE,
                       hk_as_native_va(dst), src_native,
                       vk_acceleration_structure_get_va(dst),
                       vk_acceleration_structure_get_va(src),
                       dst->driver_resource_id);
   cmd->state.as_build_recording = was_as_build;
   cmd->state.xfer_global_store_recording = was_xfer;
}

VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_CmdCopyAccelerationStructureToMemoryKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyAccelerationStructureToMemoryInfoKHR *info)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, src, info->src);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!dev->m5_native_as ||
       info->mode != VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   uint64_t max_bytes = 0;
   if (!hk_as_copy_max_bytes(cmd, src, &max_bytes))
      return;
   const uint64_t src_native = hk_as_native_va(src);
   const bool was_xfer = cmd->state.xfer_global_store_recording;
   cmd->state.xfer_global_store_recording = true;
   struct agx_grid grid;
   if (max_bytes <= HK_M5_AS_COPY_DIRECT_MAX_B) {
      grid = agx_1d((uint32_t)DIV_ROUND_UP(max_bytes, 16));
   } else {
      struct agx_ptr groups =
         hk_pool_alloc(cmd, sizeof(VkDispatchIndirectCommand), 8);
      if (!groups.cpu) {
         cmd->state.xfer_global_store_recording = was_xfer;
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      libagx_agx3_as_serialize_indirect_setup(
         cmd, agx_1d(1), hk_agx3_as_indirect_setup_barrier(cmd), groups.gpu,
         src_native, max_bytes);
      grid = agx_grid_indirect(groups.gpu);
   }
   uint32_t uuid[4];
   memcpy(uuid, hk_device_physical(dev)->vk.properties.driverUUID, sizeof(uuid));
   libagx_agx3_as_serialize(cmd, grid, AGX_BARRIER_NONE,
                            info->dst.deviceAddress, src_native,
                            vk_acceleration_structure_get_va(src),
                            uuid[0], uuid[1], uuid[2], uuid[3]);
   cmd->state.xfer_global_store_recording = was_xfer;
}

VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_CmdCopyMemoryToAccelerationStructureKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyMemoryToAccelerationStructureInfoKHR *info)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, dst, info->dst);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!dev->m5_native_as ||
       info->mode != VK_COPY_ACCELERATION_STRUCTURE_MODE_DESERIALIZE_KHR) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   uint64_t max_bytes = 0;
   if (!hk_as_copy_max_bytes(cmd, dst, &max_bytes))
      return;
   unsigned count;
   uint64_t table = hk_m5_upload_as_table_count(cmd, &count);
   if (!table)
      return;
   const bool was_xfer = cmd->state.xfer_global_store_recording;
   cmd->state.xfer_global_store_recording = true;
   struct agx_grid copy_grid, relink_grid;
   if (max_bytes <= HK_M5_AS_COPY_DIRECT_MAX_B) {
      const uint32_t threads = (uint32_t)DIV_ROUND_UP(max_bytes, 16);
      copy_grid = agx_1d(threads);
      relink_grid = agx_1d(threads);
   } else {
      struct agx_ptr groups =
         hk_pool_alloc(cmd, 2 * sizeof(VkDispatchIndirectCommand), 8);
      if (!groups.cpu) {
         cmd->state.xfer_global_store_recording = was_xfer;
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      const uint64_t relink_gpu = groups.gpu + sizeof(VkDispatchIndirectCommand);
      libagx_agx3_as_deserialize_indirect_setup(
         cmd, agx_1d(1), hk_agx3_as_indirect_setup_barrier(cmd), groups.gpu,
         relink_gpu, info->src.deviceAddress, max_bytes);
      copy_grid = agx_grid_indirect(groups.gpu);
      relink_grid = agx_grid_indirect(relink_gpu);
   }
   const bool was_as_build = cmd->state.as_build_recording;
   cmd->state.as_build_recording = true;
   libagx_agx3_as_deserialize(cmd, copy_grid, hk_agx3_as_chain_barrier(cmd),
                              hk_as_native_va(dst), info->src.deviceAddress,
                              vk_acceleration_structure_get_va(dst),
                              dst->driver_resource_id);
   /* IDs are assigned at creation. Vulkan permits the replacement BLAS to be
    * unbuilt here, so resolve its address through the uploaded object table,
    * rather than reading a header which a later build will initialize. */
   libagx_agx3_as_relink(cmd, relink_grid, AGX_BARRIER_NONE,
                         hk_as_native_va(dst), info->src.deviceAddress,
                         table, count);
   cmd->state.as_build_recording = was_as_build;
   cmd->state.xfer_global_store_recording = was_xfer;
}

unsigned
hk_m5_bvh_prewarm_specs(struct hk_device *dev, struct hk_bvh_prewarm_spec *out,
                        unsigned cap)
{
   unsigned n = 0;
#define ADD(...)                                                               \
   do {                                                                        \
      if (n < cap)                                                             \
         out[n++] = (struct hk_bvh_prewarm_spec)__VA_ARGS__;                   \
   } while (0)
#define ADD_M5(pname, pspv, ppush)                                             \
   ADD({.kind = HK_BVH_PREWARM_M5_SPV, .name = (pname), .spv = (pspv),        \
        .spv_size = sizeof(pspv), .push_constant_size = (ppush)})
#define ADD_COMMON(ctype, cflags)                                              \
   ADD({.kind = HK_BVH_PREWARM_COMMON, .common_type = (ctype),                 \
        .build_flags = (cflags)})
#define ADD_COMMON_SPV(ctype, cflags, pspv, ppush, unaligned)                  \
   ADD({.kind = HK_BVH_PREWARM_COMMON_SPV, .common_type = (ctype),             \
        .build_flags = (cflags), .spv = (pspv), .spv_size = sizeof(pspv),      \
        .push_constant_size = (ppush), .unaligned_dispatch = (unaligned)})

   ADD_M5("hk-bvh-write", write_spv, sizeof(struct hk_m5_bvh_write_args));
   if (!dev->m5_native_as) {
      ADD_COMMON(VK_META_OBJECT_KEY_LEAF, 0);
      ADD_COMMON(VK_META_OBJECT_KEY_LEAF_MORTON, 0);
      ADD_COMMON(VK_META_OBJECT_KEY_MORTON, 0);
      ADD_COMMON(VK_META_OBJECT_KEY_HPLOC, 0);
      ADD_COMMON(VK_META_OBJECT_KEY_LBVH_MAIN, 0);
      ADD_COMMON(VK_META_OBJECT_KEY_LBVH_GENERATE_IR, 0);
      ADD_M5("hk-bvh-encode", encode_spv, sizeof(struct hk_encode_args));
      return n;
   }

   /* Tier 1: initial BLAS/TLAS builds (32-bit BLAS + packed64/64-bit TLAS). */
   ADD_COMMON_SPV(VK_META_OBJECT_KEY_LEAF, 0, agx3_range_batch_build_leaf_spv,
                  sizeof(struct hk_leaf_range_batch_consts), false);
   ADD_COMMON_SPV(VK_META_OBJECT_KEY_LEAF, VK_BUILD_FLAG_ALWAYS_ACTIVE,
                  agx3_range_batch_build_leaf_spv,
                  sizeof(struct hk_leaf_range_batch_consts), false);
   static const uint32_t key_flags[] = {
      0,
      VK_BUILD_FLAG_PACKED_64BIT_KEYS,
      VK_BUILD_FLAG_PACKED_64BIT_KEYS | VK_BUILD_FLAG_PACKED_64BIT_MORTON17,
      VK_BUILD_FLAG_64BIT_KEYS,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(key_flags); ++i) {
      ADD_COMMON(VK_META_OBJECT_KEY_MORTON, key_flags[i]);
      ADD_COMMON(VK_META_OBJECT_KEY_HPLOC, key_flags[i]);
      if (dev->accel_struct_args.hploc_shuffle_max_leaves)
         ADD_COMMON(VK_META_OBJECT_KEY_HPLOC_SHUFFLE, key_flags[i]);
      ADD_COMMON(VK_META_OBJECT_KEY_LBVH_MAIN, key_flags[i]);
   }
   ADD_COMMON(VK_META_OBJECT_KEY_LBVH_GENERATE_IR, 0);

   ADD_M5("hk-agx3-plan", agx3_plan_spv, sizeof(struct hk_agx3_plan_args));
   ADD_M5("hk-agx3-plan-fused", agx3_plan_fused_spv,
          sizeof(struct hk_agx3_plan_args));
   ADD_M5("hk-agx3-plan-pairs", agx3_plan_pairs_spv,
          sizeof(struct hk_agx3_plan_args));
   ADD_M5("hk-agx3-node-encode", agx3_node_spv, sizeof(struct hk_agx3_leaf_args));
   ADD_M5("hk-agx3-node-encode-pairs", agx3_node_pairs_spv,
          sizeof(struct hk_agx3_leaf_args));
   ADD_M5("hk-agx3-as-envelope", agx3_envelope_spv,
          sizeof(struct hk_m5_envelope_args));

   /* Tier 2: refit / update pipelines. */
   ADD_M5("hk-agx3-refit", agx3_refit_spv, sizeof(struct hk_m5_refit_args));
   ADD_M5("hk-agx3-refit-batched", agx3_refit_batched_spv,
          sizeof(struct hk_m5_refit_batch_args));
   ADD_M5("hk-agx3-node-encode-batched", agx3_node_batched_spv,
          sizeof(struct hk_m5_leaf_batch_args));
   ADD_M5("hk-agx3-direct-refit-grid", agx3_direct_refit_grid_spv,
          sizeof(struct hk_m5_direct_refit_grid_args));
   ADD_M5("hk-agx3-direct-refit", agx3_direct_refit_spv,
          sizeof(struct hk_m5_direct_refit_args));
   ADD_M5("hk-agx3-direct-refit-f32", agx3_direct_refit_f32_spv,
          sizeof(struct hk_m5_direct_refit_args));
   ADD_M5("hk-agx3-direct-refit-f16", agx3_direct_refit_f16_spv,
          sizeof(struct hk_m5_direct_refit_args));
   ADD_COMMON_SPV(VK_META_OBJECT_KEY_LEAF,
                  VK_BUILD_FLAG_ALWAYS_ACTIVE | VK_BUILD_FLAG_NO_HEADER_BOUNDS,
                  agx3_range_batch_build_leaf_spv,
                  sizeof(struct hk_leaf_range_batch_consts), false);

#undef ADD_COMMON_SPV
#undef ADD_COMMON
#undef ADD_M5
#undef ADD
   return n;
}
