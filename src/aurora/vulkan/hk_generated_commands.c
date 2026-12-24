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

static_assert(HK_DGC_ROOTS_PER_LAUNCH * sizeof(struct libagx_dgc_root) <=
                 HK_CMD_BO_SIZE,
              "the entries of a launch fit in one upload buffer");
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

struct libagx_dgc_root *
hk_cmd_reserve_generated_root(struct hk_cmd_buffer *cmd)
{
   struct hk_generated_commands_state *gen = &cmd->state.generated;
   assert(gen->active);

   if (unlikely(gen->root_count >= gen->root_capacity)) {
      mesa_loge("generated commands: a sequence uploads too many root tables");
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return NULL;
   }

   struct libagx_dgc_root *root = &gen->roots[gen->root_count++];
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
   if (gen->bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS && gen->push_dwords) {
      const struct hk_shader *fs = hk_bound_fs(cmd);
      if (!fs || ((fs->info.agx3_root_reads & HK_ROOT_READS_PUSH) &&
                  (!fs->info.agx3_push_read_dwords ||
                   (fs->info.agx3_push_read_dwords & gen->push_dwords))))
         hk_gfx_invalidate_fs_root(&cmd->state.gfx);
   }

   return true;
}

/* Whether overlapping DGC preparation kernels (libagx_dgc_select_actions /
 * libagx_dgc_patch_roots) can elide per-launch strong tails and defer a single
 * visibility flush until the first non-DGC-prep dispatch or stream close. */
static bool
hk_generated_can_overlap(const struct hk_device *dev)
{
   return agx_chip_elide_app_dispatch_barrier(dev->dev.chip) &&
          hk_cdm_flush_recorded(dev) && !HK_PERF(dev, FULLCDMBARRIER);
}

/* Make room for the root tables of the next sequence. The kernel that patches
 * them is launched here: whatever reads the tables is recorded after it, and
 * the entries are only complete once the command buffer is. */
static bool
hk_generated_reserve_roots(struct hk_cmd_buffer *cmd, uint32_t views,
                           uint32_t sequences_left)
{
   struct hk_generated_commands_state *gen = &cmd->state.generated;
   const uint32_t needed = HK_DGC_ROOTS_PER_VIEW * views;
   if (gen->root_capacity - gen->root_count >= needed)
      return true;

   static_assert(HK_DGC_ROOTS_PER_VIEW * 32 <= HK_DGC_ROOTS_PER_LAUNCH,
                 "a sequence of every view fits");
   const uint32_t capacity =
      MIN2((uint64_t)HK_DGC_ROOTS_PER_LAUNCH,
           needed + (uint64_t)(sequences_left - 1) * views);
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
   const bool graphics = gen->bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS;
   const bool overlap = hk_generated_can_overlap(dev);
   const enum agx_barrier barrier =
      (overlap ? AGX_BARRIER_OVERLAP : AGX_BARRIER_ALL) |
      (graphics ? AGX_PREGFX : 0);
   const bool saved_dgc_prep = cmd->state.dgc_prep_recording;
   cmd->state.dgc_prep_recording = true;
   libagx_dgc_patch_roots(cmd, agx_1d(capacity), barrier, gen->desc, roots.gpu);
   cmd->state.dgc_prep_recording = saved_dgc_prep;
   if (overlap && !vk_command_buffer_has_error(&cmd->vk)) {
      struct hk_cs *cs =
         graphics ? cmd->current_cs.pre_gfx : cmd->current_cs.cs;
      if (cs)
         cs->pending_dgc_prep_flush = true;
   }
   return true;
}

/* The state that tokens replace. */
struct hk_generated_saved_state {
   struct hk_index_buffer_state index;
   uint32_t restart_index;
   struct hk_addr_range vb[AGX_MAX_VBUFS];
};

static void
hk_generated_begin_gfx_tokens(struct hk_cmd_buffer *cmd,
                              const struct vk_indirect_command_layout *layout,
                              struct hk_generated_saved_state *saved)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;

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

   hk_cmd_buffer_dirty_all(cmd);
}

static void
hk_generated_end_gfx_tokens(struct hk_cmd_buffer *cmd,
                            const struct vk_indirect_command_layout *layout,
                            const struct hk_generated_saved_state *saved)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   u_foreach_bit(b, layout->vertex_bindings)
      hk_cmd_bind_vertex_buffer(cmd, b, saved->vb[b]);

   if (layout->dgc_info & BITFIELD_BIT(MESA_VK_DGC_IB)) {
      gfx->index = saved->index;
      cmd->vk.dynamic_graphics_state.ia.primitive_restart_index =
         saved->restart_index;
   }

   /* No later draw may take a table the GPU changed for the one uploaded, or
    * a program linked for unknown vertex buffers and push constants. */
   gfx->descriptors.uploaded_root = (struct agx_ptr){0};
   gfx->descriptors.uploaded_root_size = 0;
   hk_gfx_invalidate_fs_root(gfx);
   hk_cmd_buffer_dirty_all(cmd);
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
                             uint32_t args_stride_B)
{
   const bool graphics = action->action != HK_GENERATED_DISPATCH;
   const bool indices = layout->dgc_info & BITFIELD_BIT(MESA_VK_DGC_IB);
   struct hk_generated_commands_state *gen = &cmd->state.generated;

   struct agx_ptr desc_ptr =
      hk_pool_alloc(cmd, sizeof(struct libagx_dgc_desc), 8);
   if (!desc_ptr.cpu)
      return;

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

   struct hk_generated_saved_state saved;
   if (graphics)
      hk_generated_begin_gfx_tokens(cmd, layout, &saved);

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

   for (uint32_t i = 0; i < count; ++i) {
      if (!hk_generated_reserve_roots(cmd, views, count - i))
         break;

      gen->sequence = i;
      if (indices) {
         gen->index_token = info->indirectAddress +
                            (uint64_t)i * layout->stride +
                            layout->index_src_offset_B;
      }

      hk_root_mark_dirty(descriptors);
      hk_generated_action(cmd, action->action,
                          args + (uint64_t)i * args_stride_B);
      if (vk_command_buffer_has_error(&cmd->vk))
         break;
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
   }
   memcpy(desc_ptr.cpu, &desc, sizeof(desc));

   if (graphics) {
      hk_generated_end_gfx_tokens(cmd, layout, &saved);
   } else {
      descriptors->uploaded_root = (struct agx_ptr){0};
      descriptors->uploaded_root_size = 0;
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

   const bool graphics = action.action != HK_GENERATED_DISPATCH;
   uint64_t args = info->indirectAddress + action.offset_B;
   uint32_t args_stride_B = layout->stride;
   const uint64_t args_size_B =
      (uint64_t)(count - 1) * args_stride_B + action.words * 4;

   if (graphics) {
      hk_cmd_begin_generated_draws(cmd, info->indirectAddress,
                                   action.offset_B + args_size_B,
                                   info->sequenceCountAddress);
   } else {
      hk_copy_pending_drain(cmd);
      hk_cmd_split_query_access_cs(cmd);
   }

   if (action.only && (action.action == HK_GENERATED_DRAW ||
                       action.action == HK_GENERATED_DRAW_INDEXED) &&
       hk_cmd_multi_draw_generated(
          cmd, args, args_size_B, args_stride_B, count,
          info->sequenceCountAddress,
          action.action == HK_GENERATED_DRAW_INDEXED))
      return;

   if (info->sequenceCountAddress) {
      const uint64_t selected =
         hk_pool_alloc(cmd, count * action.words * 4, 4).gpu;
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
                                   args_stride_B);
      return;
   }

   for (uint32_t i = 0; i < count; ++i) {
      hk_generated_action(cmd, action.action,
                          args + (uint64_t)i * args_stride_B);
      if (vk_command_buffer_has_error(&cmd->vk))
         break;
   }
}
