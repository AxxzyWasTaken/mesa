/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * VK_EXT_device_generated_commands.
 *
 * Each sequence is recorded as one indirect draw or dispatch, up to the
 * maximum count the application gives. The draws and dispatches read their
 * arguments from the sequences, or from a copy that is zero at and past the
 * sequence count.
 *
 * Push constants, the sequence index and vertex buffers are all fetched from
 * the root descriptor table. Each sequence uploads one of its own, and
 * libagx_dgc_patch_roots() writes the tokens into them ahead of the first
 * sequence. Index buffers are bound in the command stream, so the indices that
 * a token names are copied to where the driver binds them
 * (libagx_dgc_widen_indices()).
 *
 * All of this lives in command buffer memory and runs when the commands
 * execute. The application provides no preprocess memory, and preprocessing
 * does nothing.
 */

#include "hk_generated_commands_core.h"

#include "agx_abi.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "libagx_dgc.h"
#include "libagx_shaders.h"

/* Every sequence adds the root table it uploads and one entry per emulation
 * that submission may still switch on, for each view and each launch of the
 * draw. This is more than any draw needs. */
#define HK_DGC_ROOTS_PER_VIEW 40

/* Tables patched by one launch. */
#define HK_DGC_ROOTS_PER_LAUNCH 4096

/* Distinct generated-command descriptors referenced by one batched launch. */
#define HK_DGC_BATCH_DESCS 512

/* GPU-built AGX3+ graphics DGC VDM batches queued on pre_gfx. */
#define HK_DGC_VDM_BATCH_DESCS    512u
#define HK_DGC_VDM_WGS_PER_LAUNCH 8192u

static_assert(HK_DGC_ROOTS_PER_LAUNCH * sizeof(struct libagx_dgc_root) <=
                 HK_CMD_BO_SIZE,
              "the entries of a launch fit in one upload buffer");
static_assert(HK_DGC_ROOTS_PER_LAUNCH * sizeof(uint16_t) <= HK_CMD_BO_SIZE,
              "the descriptor indices of a launch fit in one upload buffer");
static_assert(HK_DGC_BATCH_DESCS * sizeof(uint64_t) <= HK_CMD_BO_SIZE,
              "the descriptor addresses of a launch fit in one upload buffer");
static_assert(HK_DGC_BATCH_DESCS <= UINT16_MAX + 1,
              "descriptor indices fit in uint16_t");
static_assert(HK_DGC_VDM_BATCH_DESCS * sizeof(uint64_t) <= HK_CMD_BO_SIZE,
              "DGC VDM descriptor addresses fit in one upload buffer");
static_assert(HK_DGC_VDM_WGS_PER_LAUNCH * sizeof(struct libagx_dgc_vdm_wg) <=
                 HK_CMD_BO_SIZE,
              "DGC VDM workgroup table fits in one upload buffer");
static_assert(HK_MAX_PUSH_SIZE == LIBAGX_DGC_PUSH_DWORDS * 4,
              "every push constant can be a token");
static_assert(AGX_MAX_ATTRIBS <= LIBAGX_DGC_MAX_ATTRIBS,
              "every attribute can come from a token");
static_assert(LIBAGX_DGC_BASE_STRIDE_SHIFT == AGX_ABI_VBO_BASE_STRIDE_SHIFT,
              "vertex shader prologs and the kernel agree");

VK_DEFINE_NONDISP_HANDLE_CASTS(vk_indirect_command_layout, base,
                               VkIndirectCommandsLayoutEXT,
                               VK_OBJECT_TYPE_INDIRECT_COMMANDS_LAYOUT_EXT)

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateIndirectCommandsLayoutEXT(
   VkDevice _device, const VkIndirectCommandsLayoutCreateInfoEXT *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkIndirectCommandsLayoutEXT *pIndirectCommandsLayout)
{
   VK_FROM_HANDLE(hk_device, dev, _device);

   struct vk_indirect_command_layout *layout =
      vk_indirect_command_layout_create(&dev->vk, pCreateInfo, pAllocator,
                                        sizeof(*layout));
   if (!layout)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* What the properties do not offer must not be used. Do not record
    * something else than what was asked for. */
   struct hk_generated_action_info action;
   if (!hk_generated_action_info(layout, &action)) {
      vk_indirect_command_layout_destroy(&dev->vk, pAllocator, layout);
      return vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                       "unsupported indirect commands layout");
   }

   *pIndirectCommandsLayout = vk_indirect_command_layout_to_handle(layout);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroyIndirectCommandsLayoutEXT(
   VkDevice _device, VkIndirectCommandsLayoutEXT indirectCommandsLayout,
   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   VK_FROM_HANDLE(vk_indirect_command_layout, layout, indirectCommandsLayout);

   if (layout)
      vk_indirect_command_layout_destroy(&dev->vk, pAllocator, layout);
}

/* No stage supports execution set tokens
 * (supportedIndirectCommandsShaderStagesPipelineBinding and
 * supportedIndirectCommandsShaderStagesShaderBinding), so there is nothing to
 * use a set with. */
VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateIndirectExecutionSetEXT(
   VkDevice _device, const VkIndirectExecutionSetCreateInfoEXT *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkIndirectExecutionSetEXT *pIndirectExecutionSet)
{
   VK_FROM_HANDLE(hk_device, dev, _device);

   *pIndirectExecutionSet = VK_NULL_HANDLE;
   return vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                    "indirect execution sets are not supported");
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroyIndirectExecutionSetEXT(VkDevice _device,
                                  VkIndirectExecutionSetEXT indirectExecutionSet,
                                  const VkAllocationCallbacks *pAllocator)
{
}

VKAPI_ATTR void VKAPI_CALL
hk_UpdateIndirectExecutionSetPipelineEXT(
   VkDevice _device, VkIndirectExecutionSetEXT indirectExecutionSet,
   uint32_t executionSetWriteCount,
   const VkWriteIndirectExecutionSetPipelineEXT *pExecutionSetWrites)
{
}

VKAPI_ATTR void VKAPI_CALL
hk_UpdateIndirectExecutionSetShaderEXT(
   VkDevice _device, VkIndirectExecutionSetEXT indirectExecutionSet,
   uint32_t executionSetWriteCount,
   const VkWriteIndirectExecutionSetShaderEXT *pExecutionSetWrites)
{
}

VKAPI_ATTR void VKAPI_CALL
hk_GetGeneratedCommandsMemoryRequirementsEXT(
   VkDevice _device, const VkGeneratedCommandsMemoryRequirementsInfoEXT *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(hk_device, dev, _device);

   hk_generated_memory_requirements(
      BITFIELD_MASK(hk_device_physical(dev)->mem_type_count),
      &pMemoryRequirements->memoryRequirements);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdPreprocessGeneratedCommandsEXT(
   VkCommandBuffer commandBuffer,
   const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo,
   VkCommandBuffer stateCommandBuffer)
{
}

/* Whether overlapping DGC preparation kernels (libagx_dgc_select_actions /
 * libagx_dgc_patch_roots / libagx_dgc_patch_roots_batch) can elide per-launch
 * strong tails and defer a single visibility flush until the first
 * non-DGC-prep dispatch or stream close. */
static bool
hk_generated_can_overlap(const struct hk_device *dev)
{
   return (agx_chip_is_agx2(dev->dev.chip) ||
           agx_chip_elide_app_dispatch_barrier(dev->dev.chip)) &&
          hk_cdm_flush_recorded(dev) && !HK_PERF(dev, FULLCDMBARRIER);
}

void
hk_flush_dgc_patch_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   const uint32_t count = cs->dgc_patch_pending.count;
   const uint32_t desc_count = cs->dgc_patch_pending.desc_count;
   const uint32_t vdm_wg_count = cs->dgc_vdm_pending.wg_count;
   const uint32_t vdm_desc_count = cs->dgc_vdm_pending.desc_count;

   uint64_t roots_gpu = 0;
   uint64_t desc_indices_gpu = 0;
   uint64_t descs_gpu = 0;
   if (count) {
      roots_gpu = cs->dgc_patch_pending.roots.gpu;
      desc_indices_gpu = cs->dgc_patch_pending.desc_indices.gpu;
      descs_gpu = cs->dgc_patch_pending.descs.gpu;

      /* Advance slab pointers while preserving 16-byte alignment for roots and
       * 4-byte alignment for desc_indices. */
      const uint32_t advance =
         MIN2(cs->dgc_patch_pending.capacity, ALIGN_POT(count, 2));
      cs->dgc_patch_pending.roots.cpu =
         (struct libagx_dgc_root *)cs->dgc_patch_pending.roots.cpu + advance;
      cs->dgc_patch_pending.roots.gpu +=
         (uint64_t)advance * sizeof(struct libagx_dgc_root);
      cs->dgc_patch_pending.desc_indices.cpu =
         (uint16_t *)cs->dgc_patch_pending.desc_indices.cpu + advance;
      cs->dgc_patch_pending.desc_indices.gpu +=
         (uint64_t)advance * sizeof(uint16_t);
      cs->dgc_patch_pending.capacity -= advance;
      cs->dgc_patch_pending.count = 0;

      cs->dgc_patch_pending.descs.cpu =
         (uint64_t *)cs->dgc_patch_pending.descs.cpu + desc_count;
      cs->dgc_patch_pending.descs.gpu +=
         (uint64_t)desc_count * sizeof(uint64_t);
      cs->dgc_patch_pending.desc_capacity -= desc_count;
      cs->dgc_patch_pending.desc_count = 0;

      if (cmd->state.generated.active && cmd->state.generated.batch_cs == cs) {
         cmd->state.generated.batch_cs = NULL;
         cmd->state.generated.roots = NULL;
         cmd->state.generated.root_count = 0;
         cmd->state.generated.root_capacity = 0;
      }
   } else {
      cs->dgc_patch_pending.desc_count = 0;
   }

   uint64_t vdm_descs_gpu = 0;
   uint64_t vdm_wgs_gpu = 0;
   if (vdm_wg_count) {
      vdm_descs_gpu = cs->dgc_vdm_pending.descs.gpu;
      vdm_wgs_gpu = cs->dgc_vdm_pending.wgs.gpu;

      cs->dgc_vdm_pending.descs.cpu =
         (uint64_t *)cs->dgc_vdm_pending.descs.cpu + vdm_desc_count;
      cs->dgc_vdm_pending.descs.gpu +=
         (uint64_t)vdm_desc_count * sizeof(uint64_t);
      cs->dgc_vdm_pending.desc_capacity -= vdm_desc_count;
      cs->dgc_vdm_pending.desc_count = 0;

      cs->dgc_vdm_pending.wgs.cpu =
         (struct libagx_dgc_vdm_wg *)cs->dgc_vdm_pending.wgs.cpu + vdm_wg_count;
      cs->dgc_vdm_pending.wgs.gpu +=
         (uint64_t)vdm_wg_count * sizeof(struct libagx_dgc_vdm_wg);
      cs->dgc_vdm_pending.wg_capacity -= vdm_wg_count;
      cs->dgc_vdm_pending.wg_count = 0;
   } else {
      cs->dgc_vdm_pending.desc_count = 0;
   }

   if (!count && !vdm_wg_count)
      return;

   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   if (cmd->current_cs.pre_gfx != cs) {
      assert(!"DGC pre-graphics work pending outside the pre-graphics slot");
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return;
   }

   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool overlap = hk_generated_can_overlap(dev);
   const enum agx_barrier barrier =
      (overlap ? AGX_BARRIER_OVERLAP : AGX_BARRIER_ALL) | AGX_PREGFX;
   const bool prev_recording = cmd->state.dgc_patch_recording;
   const bool saved_dgc_prep = cmd->state.dgc_prep_recording;
   cmd->state.dgc_patch_recording = true;
   cmd->state.dgc_prep_recording = true;
   hk_zclear_internal_begin(cmd);
   if (count) {
      libagx_dgc_patch_roots_batch(cmd, agx_1d(count), barrier, descs_gpu,
                                   desc_indices_gpu, roots_gpu, count);
   }
   if (vdm_wg_count && !vk_command_buffer_has_error(&cmd->vk)) {
      libagx_build_dgc_vdm_batch(
         cmd, agx_1d(vdm_wg_count * LIBAGX_DGC_VDM_WG_SIZE), barrier,
         vdm_descs_gpu, vdm_wgs_gpu, vdm_wg_count);
   }
   hk_zclear_internal_end(cmd);
   cmd->state.dgc_prep_recording = saved_dgc_prep;
   cmd->state.dgc_patch_recording = prev_recording;
   if (overlap && !vk_command_buffer_has_error(&cmd->vk) &&
       cmd->current_cs.pre_gfx)
      cmd->current_cs.pre_gfx->pending_dgc_prep_flush = true;
}

bool
hk_queue_dgc_vdm(struct hk_cmd_buffer *cmd, uint64_t desc_gpu,
                 uint32_t max_count, bool recycled_ioto_block)
{
   assert(desc_gpu != 0 && max_count > 0);
   const uint32_t total_wgs =
      DIV_ROUND_UP(max_count, LIBAGX_DGC_VDM_SEQS_PER_WG);
   uint32_t wg_done = 0;

   while (wg_done < total_wgs) {
      struct hk_cs *pre = NULL;
      for (;;) {
         const bool prev_recording = cmd->state.dgc_patch_recording;
         cmd->state.dgc_patch_recording = true;
         hk_zclear_internal_begin(cmd);
         pre = hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.pre_gfx, true);
         hk_zclear_internal_end(cmd);
         cmd->state.dgc_patch_recording = prev_recording;
         if (!pre)
            return false;

         const bool descs_full =
            pre->dgc_vdm_pending.desc_count > 0 &&
            pre->dgc_vdm_pending.desc_count >=
               pre->dgc_vdm_pending.desc_capacity &&
            ((const uint64_t *)pre->dgc_vdm_pending.descs.cpu)
                  [pre->dgc_vdm_pending.desc_count - 1u] != desc_gpu;
         const bool wgs_full =
            pre->dgc_vdm_pending.wg_count > 0 &&
            pre->dgc_vdm_pending.wg_count >= pre->dgc_vdm_pending.wg_capacity;

         if (!descs_full && !wgs_full)
            break;

         hk_flush_dgc_patch_pending(cmd, pre);
         if (vk_command_buffer_has_error(&cmd->vk))
            return false;
      }

      if (!pre->dgc_vdm_pending.desc_capacity) {
         struct agx_ptr descs =
            hk_pool_alloc(cmd, HK_DGC_VDM_BATCH_DESCS * sizeof(uint64_t), 8);
         if (!descs.cpu)
            return false;
         pre->dgc_vdm_pending.descs = descs;
         pre->dgc_vdm_pending.desc_capacity = HK_DGC_VDM_BATCH_DESCS;
         pre->dgc_vdm_pending.desc_count = 0;
      }

      if (!pre->dgc_vdm_pending.wg_capacity) {
         struct agx_ptr wgs = hk_pool_alloc(
            cmd, HK_DGC_VDM_WGS_PER_LAUNCH * sizeof(struct libagx_dgc_vdm_wg),
            8);
         if (!wgs.cpu)
            return false;
         pre->dgc_vdm_pending.wgs = wgs;
         pre->dgc_vdm_pending.wg_capacity = HK_DGC_VDM_WGS_PER_LAUNCH;
         pre->dgc_vdm_pending.wg_count = 0;
      }

      if (recycled_ioto_block && !pre->uses_indirect_ioto_block) {
         hk_sync_pre_gfx_overwrites_programs(cmd, pre);
         pre->uses_indirect_ioto_block = true;
      }

      uint64_t *descs = pre->dgc_vdm_pending.descs.cpu;
      uint32_t dc = pre->dgc_vdm_pending.desc_count;
      uint32_t job_idx;
      if (dc > 0 && descs[dc - 1u] == desc_gpu) {
         job_idx = dc - 1u;
      } else {
         assert(dc < pre->dgc_vdm_pending.desc_capacity);
         descs[dc] = desc_gpu;
         job_idx = dc;
         pre->dgc_vdm_pending.desc_count = dc + 1u;
      }

      const uint32_t space =
         pre->dgc_vdm_pending.wg_capacity - pre->dgc_vdm_pending.wg_count;
      const uint32_t chunk = MIN2(total_wgs - wg_done, space);
      struct libagx_dgc_vdm_wg *wgs =
         (struct libagx_dgc_vdm_wg *)pre->dgc_vdm_pending.wgs.cpu +
         pre->dgc_vdm_pending.wg_count;
      for (uint32_t k = 0; k < chunk; ++k) {
         wgs[k] = (struct libagx_dgc_vdm_wg){
            .job_idx = job_idx,
            .seq_base = (wg_done + k) * LIBAGX_DGC_VDM_SEQS_PER_WG,
         };
      }
      pre->dgc_vdm_pending.wg_count += chunk;
      wg_done += chunk;

      if (wg_done < total_wgs) {
         hk_flush_dgc_patch_pending(cmd, pre);
         if (vk_command_buffer_has_error(&cmd->vk))
            return false;
      }
   }

   return true;
}

struct libagx_dgc_root *
hk_cmd_reserve_generated_root(struct hk_cmd_buffer *cmd)
{
   struct hk_generated_commands_state *gen = &cmd->state.generated;
   assert(gen->active);

   if (gen->bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      struct hk_cs *pre;
      for (;;) {
         const bool prev_recording = cmd->state.dgc_patch_recording;
         cmd->state.dgc_patch_recording = true;
         hk_zclear_internal_begin(cmd);
         pre = hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.pre_gfx, true);
         hk_zclear_internal_end(cmd);
         cmd->state.dgc_patch_recording = prev_recording;
         if (!pre)
            return NULL;

         const bool need_desc = gen->batch_cs != pre;
         const bool roots_full =
            pre->dgc_patch_pending.count > 0 &&
            pre->dgc_patch_pending.count >= pre->dgc_patch_pending.capacity;
         const bool descs_full =
            need_desc && pre->dgc_patch_pending.desc_count > 0 &&
            pre->dgc_patch_pending.desc_count >=
               pre->dgc_patch_pending.desc_capacity &&
            ((const uint64_t *)pre->dgc_patch_pending.descs.cpu)
                  [pre->dgc_patch_pending.desc_count - 1] != gen->desc;

         if (!roots_full && !descs_full)
            break;

         hk_flush_dgc_patch_pending(cmd, pre);
         if (vk_command_buffer_has_error(&cmd->vk))
            return NULL;
      }

      if (!pre->dgc_patch_pending.capacity) {
         struct agx_ptr roots = hk_pool_alloc(
            cmd, HK_DGC_ROOTS_PER_LAUNCH * sizeof(struct libagx_dgc_root),
            alignof(struct libagx_dgc_root));
         struct agx_ptr desc_indices = hk_pool_alloc(
            cmd, HK_DGC_ROOTS_PER_LAUNCH * sizeof(uint16_t), 4);
         if (!roots.cpu || !desc_indices.cpu)
            return NULL;
         pre->dgc_patch_pending.roots = roots;
         pre->dgc_patch_pending.desc_indices = desc_indices;
         pre->dgc_patch_pending.capacity = HK_DGC_ROOTS_PER_LAUNCH;
         pre->dgc_patch_pending.count = 0;
      }

      if (!pre->dgc_patch_pending.desc_capacity) {
         struct agx_ptr descs =
            hk_pool_alloc(cmd, HK_DGC_BATCH_DESCS * sizeof(uint64_t), 8);
         if (!descs.cpu)
            return NULL;
         pre->dgc_patch_pending.descs = descs;
         pre->dgc_patch_pending.desc_capacity = HK_DGC_BATCH_DESCS;
         pre->dgc_patch_pending.desc_count = 0;
      }

      if (gen->batch_cs != pre) {
         uint64_t *descs = pre->dgc_patch_pending.descs.cpu;
         uint32_t dc = pre->dgc_patch_pending.desc_count;
         uint16_t idx;
         if (dc > 0 && descs[dc - 1] == gen->desc) {
            idx = (uint16_t)(dc - 1);
         } else {
            assert(dc < pre->dgc_patch_pending.desc_capacity);
            descs[dc] = gen->desc;
            idx = (uint16_t)dc;
            pre->dgc_patch_pending.desc_count = dc + 1;
         }
         gen->batch_cs = pre;
         gen->batch_desc_idx = idx;
      }

      const uint32_t slot = pre->dgc_patch_pending.count++;
      struct libagx_dgc_root *roots = pre->dgc_patch_pending.roots.cpu;
      uint16_t *desc_indices = pre->dgc_patch_pending.desc_indices.cpu;
      struct libagx_dgc_root *root = &roots[slot];
      root->address = 0;
      root->size_B = 0;
      root->sequence = gen->sequence;
      desc_indices[slot] = gen->batch_desc_idx;

      gen->roots = roots;
      gen->root_count = pre->dgc_patch_pending.count;
      gen->root_capacity = pre->dgc_patch_pending.capacity;
      return root;
   }

   if (unlikely(gen->root_count >= gen->root_capacity)) {
      mesa_loge("generated commands: a sequence uploads too many root tables");
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return NULL;
   }

   struct libagx_dgc_root *root = &gen->roots[gen->root_count++];
   root->address = 0;
   root->size_B = 0;
   root->sequence = gen->sequence;
   return root;
}

bool
hk_cmd_note_generated_root(struct hk_cmd_buffer *cmd, uint64_t address,
                           uint32_t size_B)
{
   struct libagx_dgc_root *root = hk_cmd_reserve_generated_root(cmd);
   if (!root)
      return false;

   root->address = address;
   root->size_B = size_B;

   /* A fragment program keeps an earlier root as long as what it reads there
    * is the same in both. That says nothing of what the GPU writes. */
   const struct hk_generated_commands_state *gen = &cmd->state.generated;
   if (gen->bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS &&
       (gen->push_dwords || gen->vertex_bindings)) {
      struct hk_shader *fs = hk_bound_fs(cmd);
      const struct hk_graphics_state *gfx = &cmd->state.gfx;
      if (fs && !(gfx->linked_dirty & BITFIELD_BIT(MESA_SHADER_FRAGMENT)) &&
          gfx->linked[MESA_SHADER_FRAGMENT])
         fs = hk_linked_shader_source(fs, gfx->linked[MESA_SHADER_FRAGMENT]);
      if (!hk_fs_ignores_generated_tokens(cmd, fs))
         hk_gfx_invalidate_fs_root(&cmd->state.gfx);
   }

   return true;
}

/* Make room for the root tables of the next sequence. Graphics generated
 * commands batch root patches into pre_gfx->dgc_patch_pending on demand inside
 * hk_cmd_reserve_generated_root(), so only compute needs upfront reservation. */
static bool
hk_generated_reserve_roots(struct hk_cmd_buffer *cmd, uint32_t views,
                           uint32_t sequences_left)
{
   struct hk_generated_commands_state *gen = &cmd->state.generated;
   if (gen->bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS)
      return true;

   const uint32_t needed = HK_DGC_ROOTS_PER_VIEW * views;
   if (gen->root_capacity - gen->root_count >= needed)
      return true;

   static_assert(HK_DGC_ROOTS_PER_VIEW * 32 <= HK_DGC_ROOTS_PER_LAUNCH,
                 "a sequence of every view fits");
   const uint32_t capacity =
      MIN2((uint64_t)HK_DGC_ROOTS_PER_LAUNCH,
           needed + (uint64_t)(sequences_left - 1) * 2 * views);
   const uint32_t size_B = capacity * sizeof(struct libagx_dgc_root);

   struct agx_ptr roots =
      hk_pool_alloc(cmd, size_B, alignof(struct libagx_dgc_root));
   if (!roots.cpu)
      return false;
   memset(roots.cpu, 0, size_B);

   gen->roots = roots.cpu;
   gen->root_count = 0;
   gen->root_capacity = capacity;

   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool overlap = hk_generated_can_overlap(dev);
   const enum agx_barrier barrier =
      overlap ? AGX_BARRIER_OVERLAP : AGX_BARRIER_ALL;
   const bool saved_dgc_prep = cmd->state.dgc_prep_recording;
   cmd->state.dgc_prep_recording = true;
   libagx_dgc_patch_roots(cmd, agx_1d(capacity), barrier, gen->desc, roots.gpu);
   cmd->state.dgc_prep_recording = saved_dgc_prep;
   if (overlap && !vk_command_buffer_has_error(&cmd->vk) &&
       cmd->current_cs.cs)
      cmd->current_cs.cs->pending_dgc_prep_flush = true;
   return true;
}

void
hk_generated_begin_gfx_tokens(struct hk_cmd_buffer *cmd,
                              const struct vk_indirect_command_layout *layout,
                              uint64_t push_dwords,
                              struct hk_generated_saved_state *saved)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   saved->fs_root = gfx->fs_root;
   saved->full_dirty = layout->vertex_bindings != 0 ||
                       (layout->dgc_info & BITFIELD_BIT(MESA_VK_DGC_IB)) != 0;

   if (saved->full_dirty) {
      saved->index = gfx->index;
      saved->restart_index =
         cmd->vk.dynamic_graphics_state.ia.primitive_restart_index;

      if (layout->dgc_info & BITFIELD_BIT(MESA_VK_DGC_IB)) {
         /* The widened indices. Nothing reads the buffer bound here. */
         vk_cmd_set_index_buffer_type(&cmd->vk, VK_INDEX_TYPE_UINT32);
         gfx->index = (struct hk_index_buffer_state){
            .buffer = {.addr = AGX_ZERO_PAGE_ADDRESS, .range = sizeof(uint32_t)},
            .size = AGX_INDEX_SIZE_U32,
         };
      }

      u_foreach_bit(b, layout->vertex_bindings) {
         saved->vb[b] = gfx->vb[b];
         hk_cmd_bind_vertex_buffer(cmd, b, (struct hk_addr_range){0});
      }

      hk_gfx_invalidate_fs_root(gfx);
      hk_cmd_buffer_dirty_all(cmd);
      return;
   }

   /* Push-only generated commands leave vertex buffers, index buffers,
    * dynamic graphics state, linked VS, and HAL200 bind-tail memos intact. */
   hk_agx3_direct_draw_fast_drop(gfx);
   gfx->direct_draw_fast.unsupported_linked_vs = NULL;

   if (push_dwords) {
      /* On native AGX3 chips without graphics preambles (G16G), fragment
       * linking may have host-evaluated uniforms from CPU push constants
       * (linked_fs->host_unif.n_out > 0). Only invalidate linked FS when the
       * bound linked program actually uses host_unif. */
      if (gfx->linked[MESA_SHADER_FRAGMENT] &&
          gfx->linked[MESA_SHADER_FRAGMENT]->host_unif.n_out) {
         gfx->fast_link_fs.valid = false;
         gfx->linked_dirty |= BITFIELD_BIT(MESA_SHADER_FRAGMENT);
      }

      struct hk_shader *fs = hk_bound_fs(cmd);
      if (fs && !(gfx->linked_dirty & BITFIELD_BIT(MESA_SHADER_FRAGMENT)) &&
          gfx->linked[MESA_SHADER_FRAGMENT])
         fs = hk_linked_shader_source(fs, gfx->linked[MESA_SHADER_FRAGMENT]);
      if (!hk_fs_ignores_generated_push(cmd, fs, push_dwords)) {
         hk_gfx_invalidate_fs_root(gfx);
         gfx->g17p_bind_tail.valid = false;
         gfx->g17p_bind_tail.fs_record_in_tail_valid = false;
      }
   }
}

void
hk_generated_end_gfx_tokens(struct hk_cmd_buffer *cmd,
                            const struct vk_indirect_command_layout *layout,
                            const struct hk_generated_saved_state *saved,
                            bool keep_uploaded_root)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   if (saved->full_dirty) {
      u_foreach_bit(b, layout->vertex_bindings)
         hk_cmd_bind_vertex_buffer(cmd, b, saved->vb[b]);

      if (layout->dgc_info & BITFIELD_BIT(MESA_VK_DGC_IB)) {
         gfx->index = saved->index;
         cmd->vk.dynamic_graphics_state.ia.primitive_restart_index =
            saved->restart_index;
      }

      /* No later draw may take a table the GPU changed for the one uploaded, or
       * a program linked for unknown vertex buffers and push constants. */
      hk_descriptor_state_invalidate_uploaded_root(&gfx->descriptors);
      hk_gfx_invalidate_fs_root(gfx);
      hk_cmd_buffer_dirty_all(cmd);
      return;
   }

   /* On the CPU-expanded path, no later draw may take a GPU-patched root table
    * for the CPU state. GPU-built AGX3+ DGC leaves the base root immutable. */
   if (!keep_uploaded_root) {
      hk_descriptor_state_invalidate_uploaded_root(&gfx->descriptors);
      hk_root_mark_dirty(&gfx->descriptors);
   }
   hk_agx3_direct_draw_fast_drop(gfx);
   gfx->direct_draw_fast.unsupported_linked_vs = NULL;

   if (gfx->fs_root != saved->fs_root) {
      hk_gfx_invalidate_fs_root(gfx);
      gfx->g17p_bind_tail.valid = false;
      gfx->g17p_bind_tail.fs_record_in_tail_valid = false;
   }
   if (gfx->fast_link_fs.valid && gfx->fast_link_fs.key.generated_push) {
      gfx->fast_link_fs.valid = false;
      gfx->linked_dirty |= BITFIELD_BIT(MESA_SHADER_FRAGMENT);
   }
}

static void
hk_generated_action(struct hk_cmd_buffer *cmd, enum hk_generated_action action,
                    uint64_t args)
{
   switch (action) {
   case HK_GENERATED_DRAW:
      hk_cmd_draw_generated(cmd, args, false);
      break;
   case HK_GENERATED_DRAW_INDEXED:
      hk_cmd_draw_generated(cmd, args, true);
      break;
   case HK_GENERATED_DRAW_MESH:
      hk_cmd_draw_mesh_generated(cmd, args);
      break;
   case HK_GENERATED_DISPATCH:
      hk_cmd_dispatch_generated(cmd, args);
      break;
   }
}

static void
hk_generated_token_sequences(struct hk_cmd_buffer *cmd,
                             const struct vk_indirect_command_layout *layout,
                             const struct hk_generated_action_info *action,
                             const VkGeneratedCommandsInfoEXT *info,
                             uint32_t count, uint64_t args,
                             uint32_t args_stride_B,
                             struct hk_dgc_vdm_truncate *trunc)
{
   const bool graphics = action->action != HK_GENERATED_DISPATCH;
   const bool indices = layout->dgc_info & BITFIELD_BIT(MESA_VK_DGC_IB);
   const bool has_raw_buf_tokens =
      graphics && (layout->vertex_bindings != 0 || indices);
   const bool push_only_gfx = graphics && !layout->vertex_bindings && !indices;
   struct hk_generated_commands_state *gen = &cmd->state.generated;

   struct agx_ptr desc_ptr =
      hk_pool_alloc(cmd, sizeof(struct libagx_dgc_desc), 8);
   if (!desc_ptr.cpu) {
      if (trunc)
         hk_cmd_dgc_vdm_truncate_end(cmd, trunc, info->sequenceCountAddress,
                                     count, false);
      return;
   }

   struct libagx_dgc_desc desc = {
      .sequences = info->indirectAddress,
      .count = info->sequenceCountAddress,
      .zero_page = AGX_ZERO_PAGE_ADDRESS,
      .stride_B = layout->stride,
      .push_offset_B = hk_root_descriptor_offset(push),
      .attrib_base_offset_B = hk_root_descriptor_offset(draw.attrib_base),
      .attrib_clamp_offset_B = hk_root_descriptor_offset(draw.attrib_clamps),
      .attrib_stride_offset_B = hk_root_descriptor_offset(draw.attrib_strides),
   };
   const uint64_t push_dwords = hk_generated_push_tokens(layout, &desc);
   memcpy(desc_ptr.cpu, &desc, sizeof(desc));

   struct hk_generated_saved_state saved;
   if (graphics)
      hk_generated_begin_gfx_tokens(cmd, layout, push_dwords, &saved);

   *gen = (struct hk_generated_commands_state){
      .active = true,
      .bind_point = graphics ? VK_PIPELINE_BIND_POINT_GRAPHICS
                             : VK_PIPELINE_BIND_POINT_COMPUTE,
      .push_dwords = push_dwords,
      .vertex_bindings = layout->vertex_bindings,
      .index_token_is_dxgi = layout->index_mode_is_dx,
      .desc = desc_ptr.gpu,
   };

   struct hk_descriptor_state *descriptors =
      graphics ? &cmd->state.gfx.descriptors : &cmd->state.cs.descriptors;
   const uint32_t views =
      graphics ? MAX2(util_bitcount(cmd->state.gfx.render.view_mask), 1) : 1;

   bool recorded_all = true;
   for (uint32_t i = 0; i < count; ++i) {
      if (!hk_generated_reserve_roots(cmd, views, count - i)) {
         recorded_all = false;
         break;
      }

      gen->sequence = i;
      if (indices) {
         gen->index_token = info->indirectAddress +
                            (uint64_t)i * layout->stride +
                            layout->index_src_offset_B;
      }

      if (push_only_gfx && push_dwords)
         hk_root_mark_push_dirty_mask(descriptors, push_dwords);
      else
         hk_root_mark_dirty(descriptors);

      if (trunc && trunc->active) {
         if (!hk_cmd_dgc_vdm_truncate_record(
                cmd, trunc, i, args + (uint64_t)i * args_stride_B,
                action->action == HK_GENERATED_DRAW_INDEXED)) {
            recorded_all = false;
            break;
         }
      } else {
         hk_generated_action(cmd, action->action,
                             args + (uint64_t)i * args_stride_B);
         if (vk_command_buffer_has_error(&cmd->vk)) {
            recorded_all = false;
            break;
         }
      }
      if (unlikely(has_raw_buf_tokens)) {
         if (cmd->current_cs.gfx)
            hk_cs_note_bda_access(cmd, cmd->current_cs.gfx, false);
         if (cmd->current_cs.pre_gfx)
            hk_cs_note_bda_access(cmd, cmd->current_cs.pre_gfx, false);
      }
   }

   *gen = (struct hk_generated_commands_state){0};

   /* The root tables number attributes as the shader the draws ran reads
    * them. */
   if (layout->vertex_bindings && cmd->state.gfx.shaders[MESA_SHADER_VERTEX]) {
      const struct hk_shader *vs = hk_bound_sw_vs(&cmd->state.gfx);
      const struct vk_features *features =
         &hk_cmd_buffer_device(cmd)->vk.enabled_features;

      desc.stride_in_base = vs->info.vs.use_prolog;
      hk_generated_attrib_tokens(
         layout, cmd->vk.dynamic_graphics_state.vi, vs->info.vs.attribs_read,
         vs->info.vs.use_prolog && features->legacyVertexAttributes, &desc);
      memcpy(desc_ptr.cpu, &desc, sizeof(desc));
   }

   if (graphics) {
      hk_generated_end_gfx_tokens(cmd, layout, &saved, false);
      if (trunc && trunc->active)
         hk_cmd_dgc_vdm_truncate_end(cmd, trunc, info->sequenceCountAddress,
                                     count, recorded_all);
      if (unlikely(has_raw_buf_tokens)) {
         if (cmd->current_cs.gfx)
            hk_cs_note_bda_access(cmd, cmd->current_cs.gfx, false);
         if (cmd->current_cs.pre_gfx)
            hk_cs_note_bda_access(cmd, cmd->current_cs.pre_gfx, false);
      }
   } else {
      hk_descriptor_state_invalidate_uploaded_root(descriptors);
      hk_root_mark_dirty(descriptors);
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdExecuteGeneratedCommandsEXT(
   VkCommandBuffer commandBuffer, VkBool32 isPreprocessed,
   const VkGeneratedCommandsInfoEXT *info)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_indirect_command_layout, layout,
                  info->indirectCommandsLayout);

   const uint32_t count = info->maxSequenceCount;
   struct hk_generated_action_info action;
   if (!count || !hk_generated_action_info(layout, &action))
      return;

   struct hk_device *dgc_dev = hk_cmd_buffer_device(cmd);
   hk_device_memory_note_qcopy_gpu_bound_addr(dgc_dev, info->indirectAddress);
   if (info->sequenceCountAddress) {
      hk_device_memory_note_qcopy_gpu_bound_addr(dgc_dev,
                                                 info->sequenceCountAddress);
   }

   const bool graphics = action.action != HK_GENERATED_DISPATCH;
   uint64_t args = info->indirectAddress + action.offset_B;
   uint32_t args_stride_B = layout->stride;
   const uint64_t args_size_B =
      (uint64_t)(count - 1) * args_stride_B + action.words * 4;
   const uint64_t avail_size_B =
      info->indirectAddressSize >= action.offset_B
         ? info->indirectAddressSize - action.offset_B
         : 0;
   const uint64_t seq_size_B =
      layout->stride ? MIN2(info->indirectAddressSize,
                            MAX2((uint64_t)count * layout->stride,
                                 action.offset_B + args_size_B))
                     : info->indirectAddressSize;

   if (graphics) {
      hk_cmd_begin_generated_draws(cmd, info->indirectAddress, seq_size_B,
                                   info->sequenceCountAddress);
   } else {
      hk_copy_pending_drain(cmd);
      hk_cmd_split_query_access_cs(cmd);
   }

   if (action.only && (action.action == HK_GENERATED_DRAW ||
                       action.action == HK_GENERATED_DRAW_INDEXED) &&
       hk_cmd_multi_draw_generated(
          cmd, args, avail_size_B, args_stride_B, count,
          info->sequenceCountAddress,
          action.action == HK_GENERATED_DRAW_INDEXED))
      return;

   if (graphics && !action.only &&
       (action.action == HK_GENERATED_DRAW ||
        action.action == HK_GENERATED_DRAW_INDEXED) &&
       !(layout->dgc_info & BITFIELD_BIT(MESA_VK_DGC_IB)) &&
       hk_agx3_dgc_gpu_build(cmd, layout, &action, info, count))
      return;

   /* Counted graphics generated draws: when eligible, truncate the VDM stream
    * directly at *sequenceCount via a batched VDM_STREAM_LINK patch instead of
    * running libagx_dgc_select_actions() and letting VDM parse every zeroed
    * draw past *sequenceCount. */
   struct hk_dgc_vdm_truncate trunc = {0};
   if (graphics && info->sequenceCountAddress &&
       (action.action == HK_GENERATED_DRAW ||
        action.action == HK_GENERATED_DRAW_INDEXED) &&
       !(layout->dgc_info & BITFIELD_BIT(MESA_VK_DGC_IB)) &&
       avail_size_B > 0) {
      hk_cmd_dgc_vdm_truncate_begin(
         cmd, &trunc, args, args_size_B, avail_size_B, args_stride_B,
         action.words, count, action.action == HK_GENERATED_DRAW_INDEXED);
      if (vk_command_buffer_has_error(&cmd->vk))
         return;
   }

   if (info->sequenceCountAddress && !trunc.active) {
      uint64_t selected_size_B;
      if (__builtin_mul_overflow((uint64_t)action.words * 4u, count,
                                 &selected_size_B) ||
          selected_size_B > UINT32_MAX) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_POOL_MEMORY);
         return;
      }

      const uint64_t selected =
         hk_pool_alloc(cmd, (uint32_t)selected_size_B, 4).gpu;
      if (!selected)
         return;

      const struct hk_device *dev = hk_cmd_buffer_device(cmd);
      const bool overlap = hk_generated_can_overlap(dev);
      const enum agx_barrier barrier =
         (overlap ? AGX_BARRIER_OVERLAP : AGX_BARRIER_ALL) |
         (graphics ? AGX_PREGFX : 0);
      const bool saved_dgc_prep = cmd->state.dgc_prep_recording;
      cmd->state.dgc_prep_recording = true;
      libagx_dgc_select_actions(cmd, agx_1d(count), barrier, selected, args,
                                info->sequenceCountAddress, args_stride_B / 4,
                                action.words);
      cmd->state.dgc_prep_recording = saved_dgc_prep;
      if (overlap && !vk_command_buffer_has_error(&cmd->vk)) {
         struct hk_cs *cs =
            graphics ? cmd->current_cs.pre_gfx : cmd->current_cs.cs;
         if (cs)
            cs->pending_dgc_prep_flush = true;
      }

      args = selected;
      args_stride_B = action.words * 4;
   }

   if (!action.only) {
      hk_generated_token_sequences(cmd, layout, &action, info, count, args,
                                   args_stride_B,
                                   trunc.active ? &trunc : NULL);
      return;
   }

   bool recorded_all = true;
   for (uint32_t i = 0; i < count; ++i) {
      if (trunc.active) {
         if (!hk_cmd_dgc_vdm_truncate_record(
                cmd, &trunc, i, args + (uint64_t)i * args_stride_B,
                action.action == HK_GENERATED_DRAW_INDEXED)) {
            recorded_all = false;
            break;
         }
      } else {
         hk_generated_action(cmd, action.action,
                             args + (uint64_t)i * args_stride_B);
         if (vk_command_buffer_has_error(&cmd->vk)) {
            recorded_all = false;
            break;
         }
      }
   }
   if (trunc.active)
      hk_cmd_dgc_vdm_truncate_end(cmd, &trunc, info->sequenceCountAddress,
                                  count, recorded_all);
}
