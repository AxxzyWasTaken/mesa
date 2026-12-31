/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_barrier.h"

#define REASON(r) (1u << HK_BARRIER_SPLIT_##r)

bool
hk_barrier_attachment_may_write(VkImageLayout layout, VkImageAspectFlags aspect,
                                VkAttachmentLoadOp load_op,
                                VkResolveModeFlagBits resolve_mode)
{
   /* A clear changes contents even if subsequent draws are read-only. Keep
    * unknown/dont-care operations and resolves conservative as well. LOAD_OP_NONE
    * preserves contents without writing, matching LOAD for read-only D/S. */
   if ((load_op != VK_ATTACHMENT_LOAD_OP_LOAD &&
        load_op != VK_ATTACHMENT_LOAD_OP_NONE) ||
       resolve_mode != VK_RESOLVE_MODE_NONE)
      return true;

   const bool depth = aspect == VK_IMAGE_ASPECT_DEPTH_BIT;
   const bool stencil = aspect == VK_IMAGE_ASPECT_STENCIL_BIT;
   if (!depth && !stencil)
      return true;

   switch (layout) {
   case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
      return false;
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
      return !depth;
   case VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
      return !stencil;
   default:
      return true;
   }
}

bool
hk_barrier_image_may_alias(VkImageCreateFlags2KHR flags, VkImageTiling tiling,
                           VkExternalMemoryHandleTypeFlags external)
{
   /* External-memory images behave as if ALIAS were set. Linear images can
    * share a host-accessible representation without ALIAS, and modifiers
    * can be linear too. Only ordinary optimal images admit the proof. */
   return (flags &
           (VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_SPARSE_BINDING_BIT)) ||
          tiling != VK_IMAGE_TILING_OPTIMAL || external != 0;
}

static const VkPipelineStageFlags2 framebuffer_stages =
   VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
   VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
   VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
   VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR |
   VK_PIPELINE_STAGE_2_FRAGMENT_DENSITY_PROCESS_BIT_EXT;

static const VkPipelineStageFlags2 vertex_stages =
   VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
   VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT |
   VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
   VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
   VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
   VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
   VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
   VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
   VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
   VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT |
   VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
   VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT;

static const VkPipelineStageFlags2 xfer_stages =
   VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT |
   VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_RESOLVE_BIT |
   VK_PIPELINE_STAGE_2_CLEAR_BIT;

static const VkPipelineStageFlags2 external_stages =
   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | xfer_stages;

static const VkAccessFlags2 attachment_access =
   VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
   VK_ACCESS_2_COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT |
   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
   VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
   VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

static const VkAccessFlags2 attachment_writes =
   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
   VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

static const VkAccessFlags2 shader_writes =
   VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
   VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT |
   VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT;

static const VkAccessFlags2 image_access =
   VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT |
   VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
   VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
   VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT |
   VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
   VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT |
   VK_ACCESS_2_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR |
   VK_ACCESS_2_FRAGMENT_DENSITY_MAP_READ_BIT_EXT;

/* Deliberately a whitelist. New access types must not silently become no-ops. */
static const VkAccessFlags2 read_access =
   VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
   VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT |
   VK_ACCESS_2_INDEX_READ_BIT |
   VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT |
   VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT |
   VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
   VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
   VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT |
   VK_ACCESS_2_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR |
   VK_ACCESS_2_FRAGMENT_DENSITY_MAP_READ_BIT_EXT |
   VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
   VK_ACCESS_2_COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT |
   VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
   VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_HOST_READ_BIT |
   VK_ACCESS_2_MEMORY_READ_BIT |
   VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_READ_BIT_EXT;

static VkPipelineStageFlags2
expand_stages(VkPipelineStageFlags2 stages, bool source)
{
   const VkPipelineStageFlags2 all =
      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
      (source ? VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT
              : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
   if (stages & all)
      return vertex_stages | framebuffer_stages | external_stages;

   if (stages & VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT)
      stages |= vertex_stages | framebuffer_stages;

   return stages & ~(VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
                     VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
                     VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
}

static uint32_t
classify_scope(const struct hk_barrier_state *state, VkDependencyFlags flags,
               VkPipelineStageFlags2 src, VkAccessFlags2 src_access,
               VkPipelineStageFlags2 dst, VkAccessFlags2 dst_access,
               bool attachment, bool ds_attachment, bool buffer,
               bool *used_local_read)
{
   src = expand_stages(src, true);
   dst = expand_stages(dst, false);

   const VkPipelineStageFlags2 known =
      vertex_stages | framebuffer_stages | external_stages;

   /* Non-graphics work is not normally legal within a render pass. Keep a
    * conservative fallback for internal users and future extensions. */
   uint32_t reasons = 0;
   if ((src | dst) & external_stages)
      reasons |= REASON(COMPUTE_TRANSFER);
   if ((src | dst) & ~known)
      reasons |= REASON(UNKNOWN);

   /* Vulkan framebuffer regions constrain execution as well as memory.
    * A global fragment dependency cannot be implemented by tile ordering.
    * Fragment -> vertex also cannot run in one tiling/fragment job. */
   if ((src & framebuffer_stages) && dst &&
       (!(flags & VK_DEPENDENCY_BY_REGION_BIT) || (dst & ~framebuffer_stages)))
      reasons |= REASON(GLOBAL);

   /* There is no established vertex-to-vertex execution fence inside a
    * native render. Also, future software draws could otherwise append work
    * before this render's source scope. Do not rely on submission order.
    * Vertex -> fragment is already ordered by the tiling/fragment boundary.
    */
   if (src && (dst & vertex_stages))
      reasons |= REASON(VERTEX);

   /* A side stream alone is not a hazard. Only dependencies targeting
    * software vertex work can require ending it: appending that work to a
    * stream ahead of this render would put it before its source scope.
    * Framebuffer-local dependencies never order those software stages. */
   if (src && (dst & vertex_stages) &&
       (state->pre_graphics || state->post_graphics))
      reasons |= REASON(SIDE_STREAM);

   const VkAccessFlags2 known_access =
      read_access | attachment_writes | shader_writes |
      VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
      VK_ACCESS_2_HOST_WRITE_BIT;
   if ((src_access | dst_access) & ~known_access)
      reasons |= REASON(UNKNOWN);
   const VkAccessFlags2 external_access =
      VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
      VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT;
   if ((src_access | dst_access) & external_access)
      reasons |= REASON(COMPUTE_TRANSFER);

   /* Visibility also exposes writes made available by earlier dependencies.
    * A read-only/empty source access mask alone does not prove that a store
    * is unnecessary (e.g. local CW -> CR, then CR -> input read). Use only
    * positive knowledge of what this pass can write.
    * No buffer/image binding history is needed to prove an unrelated image
    * unwritten when all shaders are read-only and attachments cannot alias.
    */
   const bool publishes_shader =
      (src_access & (shader_writes | VK_ACCESS_2_MEMORY_WRITE_BIT)) != 0;
   bool writes_shader =
      state->shader_writes && (publishes_shader || dst_access);
   /* Internal side streams write private working memory. Their existence
    * alone does not make an attachment dependency a storage dependency. */
   writes_shader |=
      (state->pre_graphics || state->post_graphics) && publishes_shader;
   bool writes_attachment =
      attachment &&
      ((src_access & (attachment_writes | VK_ACCESS_2_MEMORY_WRITE_BIT)) ||
       (dst_access & image_access) || (state->attachments_alias && dst_access));

   if (writes_shader)
      reasons |= REASON(SHADER);

   if (writes_attachment) {
      /* Fixed-function attachment operations observe the preceding pixel's
       * attachment value within the tile pass. When color_input_local_read is
       * set, BY_REGION color input attachment reads also read on-chip tile
       * memory directly (with a draw-time fallback split if any draw falls back
       * to texture fetches). Depth/stencil writes and generic shader/sampled
       * reads still require a memory store. */
      const bool ds_src_write =
         (src_access & VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT) != 0 ||
         (state->depth_stencil_writes &&
          ((src_access & VK_ACCESS_2_MEMORY_WRITE_BIT) != 0 ||
           (src & (VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                   VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT)) != 0));
      const bool allow_color_input_local_read =
         state->color_input_local_read && !ds_attachment && !ds_src_write;
      const VkAccessFlags2 local_dst_access =
         attachment_access |
         (allow_color_input_local_read ? VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT
                                       : 0);
      const bool local_attachment =
         !buffer && !state->tilebuffer_spilled && !state->attachments_alias &&
         (flags & VK_DEPENDENCY_BY_REGION_BIT) &&
         !(src & ~framebuffer_stages) && !(dst & ~framebuffer_stages) &&
         dst_access && !(dst_access & ~local_dst_access);
      if (!local_attachment)
         reasons |= REASON(TEXTURE);
      else if (used_local_read && allow_color_input_local_read &&
               (dst_access & VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT))
         *used_local_read = true;
   }

   return reasons;
}

static bool
queue_family_transfers_ownership(uint32_t src_qf, uint32_t dst_qf)
{
   return src_qf != dst_qf || src_qf == VK_QUEUE_FAMILY_EXTERNAL ||
          src_qf == VK_QUEUE_FAMILY_FOREIGN_EXT;
}

uint32_t
hk_barrier_classify_ex(const VkDependencyInfo *info,
                       const struct hk_barrier_state *state,
                       bool *used_local_read)
{
   if (!info || !state) {
      if (used_local_read)
         *used_local_read = false;
      return REASON(UNKNOWN);
   }

   const VkDependencyFlags known_flags = VK_DEPENDENCY_BY_REGION_BIT |
                                         VK_DEPENDENCY_DEVICE_GROUP_BIT |
                                         VK_DEPENDENCY_VIEW_LOCAL_BIT |
                                         VK_DEPENDENCY_FEEDBACK_LOOP_BIT_EXT;
   uint32_t reasons = (info->pNext || (info->dependencyFlags & ~known_flags))
                         ? REASON(UNKNOWN)
                         : 0;
   bool any_local_read = false;

   if (info->memoryBarrierCount && !info->pMemoryBarriers) {
      reasons |= REASON(UNKNOWN);
   } else {
      for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
         const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
         reasons |= classify_scope(
            state, info->dependencyFlags, b->srcStageMask, b->srcAccessMask,
            b->dstStageMask, b->dstAccessMask,
            state->attachment_count || state->attachments_alias, false, false,
            &any_local_read);
         if (b->pNext)
            reasons |= REASON(UNKNOWN);
      }
   }

   if (info->bufferMemoryBarrierCount && !info->pBufferMemoryBarriers) {
      reasons |= REASON(UNKNOWN);
   } else {
      for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
         const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
         reasons |= classify_scope(
            state, info->dependencyFlags, b->srcStageMask, b->srcAccessMask,
            b->dstStageMask, b->dstAccessMask, state->attachments_alias, false,
            true, &any_local_read);
         if (queue_family_transfers_ownership(b->srcQueueFamilyIndex,
                                              b->dstQueueFamilyIndex))
            reasons |= REASON(OWNERSHIP);
         if (b->pNext)
            reasons |= REASON(UNKNOWN);
      }
   }

   if (info->imageMemoryBarrierCount && !info->pImageMemoryBarriers) {
      reasons |= REASON(UNKNOWN);
   } else {
      for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
         const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
         bool attachment = state->attachments_alias;
         bool ds_attachment =
            (b->subresourceRange.aspectMask &
             (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0;
         if (b->image == VK_NULL_HANDLE) {
            reasons |= REASON(UNKNOWN);
            attachment = true;
            ds_attachment = true;
         } else if (state->attachment_count && !state->attachments) {
            reasons |= REASON(UNKNOWN);
            attachment = true;
            ds_attachment = true;
         } else {
            for (uint32_t a = 0; a < state->attachment_count; ++a) {
               if (b->image == state->attachments[a]) {
                  attachment = true;
                  if (a >= state->color_attachment_count)
                     ds_attachment = true;
               }
            }
         }
         reasons |= classify_scope(state, info->dependencyFlags, b->srcStageMask,
                                   b->srcAccessMask, b->dstStageMask,
                                   b->dstAccessMask, attachment, ds_attachment,
                                   false, &any_local_read);
         /* Equal layouts, including UNDEFINED, are not transitions (sync2).
          * Keep all real transitions conservative; layout-specific data movement
          * is handled by the existing render continuation path. */
         if (b->oldLayout != b->newLayout)
            reasons |= REASON(LAYOUT);
         if (queue_family_transfers_ownership(b->srcQueueFamilyIndex,
                                              b->dstQueueFamilyIndex))
            reasons |= REASON(OWNERSHIP);
         if (b->pNext)
            reasons |= REASON(UNKNOWN);
      }
   }

   if (used_local_read)
      *used_local_read = (reasons == 0) && any_local_read;
   return reasons;
}

const char *
hk_barrier_split_reason_name(enum hk_barrier_split_reason reason)
{
   static const char *const names[HK_BARRIER_SPLIT_COUNT] = {
      "framebuffer_global",
      "attachment_memory",
      "shader_memory",
      "side_stream",
      "vertex_order",
      "compute_transfer",
      "layout",
      "ownership",
      "unknown",
   };
   if ((unsigned)reason >= HK_BARRIER_SPLIT_COUNT)
      return "unknown";
   return names[reason];
}

static bool
scope_reads_preprocess(VkPipelineStageFlags2 stages, VkAccessFlags2 access,
                       bool is_src)
{
   const VkPipelineStageFlags2 stage =
      VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT;
   const VkAccessFlags2 read = VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT;

   if (!((stages & stage) || (access & read)))
      return false;

   if (access & VK_ACCESS_2_COMMAND_PREPROCESS_WRITE_BIT_EXT)
      return false;

   if (access & VK_ACCESS_2_MEMORY_WRITE_BIT) {
      /* In a batched source scope that names other stages alongside
       * COMMAND_PREPROCESS, lowering COMMAND_PREPROCESS -> DRAW_INDIRECT and
       * COMMAND_PREPROCESS_READ -> INDIRECT_COMMAND_READ leaves MEMORY_WRITE
       * and all other source stages intact because preprocess executes no GPU
       * writes here. Keep standalone preprocess+MEMORY_WRITE and all
       * destination scopes with MEMORY_WRITE unlowered. */
      if (!is_src || (stages & ~stage) == 0)
         return false;
   }

   return true;
}

static void
lower_preprocess_scope(VkPipelineStageFlags2 *stages, VkAccessFlags2 *access,
                       bool is_src)
{
   const VkPipelineStageFlags2 stage =
      VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT;
   const VkAccessFlags2 read = VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT;

   if (!scope_reads_preprocess(*stages, *access, is_src))
      return;

   if (*stages & stage)
      *stages = (*stages & ~stage) | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
   if (*access & read)
      *access = (*access & ~read) | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
}

#define READS_PREPROCESS(b)                                                    \
   (scope_reads_preprocess((b)->srcStageMask, (b)->srcAccessMask, true) ||     \
    scope_reads_preprocess((b)->dstStageMask, (b)->dstAccessMask, false))

#define LOWER_PREPROCESS(b)                                                    \
   do {                                                                        \
      lower_preprocess_scope(&(b)->srcStageMask, &(b)->srcAccessMask, true);   \
      lower_preprocess_scope(&(b)->dstStageMask, &(b)->dstAccessMask, false);  \
   } while (0)

bool
hk_dependency_reads_preprocess(const VkDependencyInfo *dep)
{
   for (uint32_t i = 0; i < dep->memoryBarrierCount; ++i) {
      if (READS_PREPROCESS(&dep->pMemoryBarriers[i]))
         return true;
   }
   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; ++i) {
      if (READS_PREPROCESS(&dep->pBufferMemoryBarriers[i]))
         return true;
   }
   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; ++i) {
      if (READS_PREPROCESS(&dep->pImageMemoryBarriers[i]))
         return true;
   }
   return false;
}

void
hk_dependency_lower_preprocess(const VkDependencyInfo *in,
                               VkDependencyInfo *out, VkMemoryBarrier2 *memory,
                               VkBufferMemoryBarrier2 *buffers,
                               VkImageMemoryBarrier2 *images)
{
   for (uint32_t i = 0; i < in->memoryBarrierCount; ++i) {
      memory[i] = in->pMemoryBarriers[i];
      LOWER_PREPROCESS(&memory[i]);
   }
   for (uint32_t i = 0; i < in->bufferMemoryBarrierCount; ++i) {
      buffers[i] = in->pBufferMemoryBarriers[i];
      LOWER_PREPROCESS(&buffers[i]);
   }
   for (uint32_t i = 0; i < in->imageMemoryBarrierCount; ++i) {
      images[i] = in->pImageMemoryBarriers[i];
      LOWER_PREPROCESS(&images[i]);
   }

   *out = *in;
   out->pMemoryBarriers = memory;
   out->pBufferMemoryBarriers = buffers;
   out->pImageMemoryBarriers = images;
}

#undef READS_PREPROCESS
#undef LOWER_PREPROCESS

bool
hk_dependency_is_pure_compute_ssbo(const VkDependencyInfo *dep)
{
   if (!dep || dep->pNext != NULL ||
       (dep->dependencyFlags & ~VK_DEPENDENCY_BY_REGION_BIT) != 0 ||
       dep->imageMemoryBarrierCount != 0)
      return false;

   if (dep->memoryBarrierCount == 0 && dep->bufferMemoryBarrierCount == 0)
      return false;

   if ((dep->memoryBarrierCount && !dep->pMemoryBarriers) ||
       (dep->bufferMemoryBarrierCount && !dep->pBufferMemoryBarriers))
      return false;

   const VkPipelineStageFlags2 required_stage =
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkAccessFlags2 allowed_access =
      VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;

   for (uint32_t i = 0; i < dep->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &dep->pMemoryBarriers[i];
      if (b->pNext != NULL ||
          b->srcStageMask != required_stage ||
          b->dstStageMask != required_stage ||
          (b->srcAccessMask & ~allowed_access) != 0 ||
          (b->dstAccessMask & ~allowed_access) != 0)
         return false;
   }

   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &dep->pBufferMemoryBarriers[i];
      if (b->pNext != NULL ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT ||
          b->srcStageMask != required_stage ||
          b->dstStageMask != required_stage ||
          (b->srcAccessMask & ~allowed_access) != 0 ||
          (b->dstAccessMask & ~allowed_access) != 0)
         return false;
   }

   return true;
}

bool
hk_dependency_is_compute_stream_ssbo_ex(const VkDependencyInfo *dep,
                                        uint32_t flags)
{
   const bool allow_noop_image_barriers =
      (flags & HK_CDM_SSBO_BARRIER_ALLOW_NOOP_IMAGES) != 0;
   const bool allow_all_commands =
      (flags & HK_CDM_SSBO_BARRIER_ALLOW_ALL_COMMANDS) != 0;
   const bool allow_draw_indirect_dst =
      (flags & HK_CDM_SSBO_BARRIER_ALLOW_DRAW_INDIRECT_DST) != 0;
   const bool allow_att_write_images =
      (flags & HK_CDM_SSBO_BARRIER_ALLOW_ATT_WRITE_IMAGES) != 0;
   const bool allow_memory_read =
      (flags & HK_CDM_SSBO_BARRIER_ALLOW_MEMORY_READ) != 0;
   const bool allow_xfer_write =
      (flags & HK_CDM_SSBO_BARRIER_ALLOW_XFER_WRITE) != 0;
   const bool allow_image_layout =
      (flags & HK_CDM_SSBO_BARRIER_ALLOW_IMAGE_LAYOUT) != 0;
   const bool allow_non_compute_image_layout =
      (flags & HK_CDM_SSBO_BARRIER_ALLOW_NON_COMPUTE_IMAGE_LAYOUT) != 0;
   const bool allow_xfer_dst =
      (flags & HK_CDM_SSBO_BARRIER_ALLOW_XFER_DST) != 0;
   const bool allow_clean_vis_image_layout =
      (flags & HK_CDM_SSBO_BARRIER_ALLOW_CLEAN_VIS_IMAGE_LAYOUT) != 0;
   const bool allow_clean_undef_images =
      (flags & HK_CDM_SSBO_BARRIER_ALLOW_CLEAN_UNDEF_IMAGES) != 0;

   if (!dep || dep->pNext != NULL ||
       (dep->dependencyFlags & ~VK_DEPENDENCY_BY_REGION_BIT) != 0)
      return false;

   if (!allow_noop_image_barriers && !allow_image_layout &&
       !allow_non_compute_image_layout && !allow_clean_vis_image_layout &&
       !allow_clean_undef_images && dep->imageMemoryBarrierCount != 0)
      return false;

   if (dep->memoryBarrierCount == 0 && dep->bufferMemoryBarrierCount == 0 &&
       dep->imageMemoryBarrierCount == 0)
      return false;

   if ((dep->memoryBarrierCount && !dep->pMemoryBarriers) ||
       (dep->bufferMemoryBarrierCount && !dep->pBufferMemoryBarriers) ||
       (dep->imageMemoryBarrierCount && !dep->pImageMemoryBarriers))
      return false;

   const VkPipelineStageFlags2 compute_src_stage =
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
      VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR |
      (allow_all_commands ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : 0);
   const VkPipelineStageFlags2 xfer_dst_stages =
      VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT |
      VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
   const VkPipelineStageFlags2 compute_dst_stage =
      compute_src_stage |
      (allow_draw_indirect_dst
          ? (VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
             VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT)
          : 0) |
      (allow_xfer_dst ? xfer_dst_stages : 0);
   /* Buffer-only dependencies (memoryBarrierCount == 0) may also target
    * ALL_GRAPHICS (which carries HK_SYNC_GFX_INDIRECT and therefore skips
    * deferred_gfx_vis in hk_CmdPipelineBarrier2): indirect/descriptor/image
    * consumers and stream close materialize the deferred strong flush. */
   const VkPipelineStageFlags2 buf_dst_stage =
      compute_dst_stage |
      (dep->memoryBarrierCount == 0 && allow_draw_indirect_dst
          ? VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT
          : 0);
   /* Admitted alongside COMPUTE_SHADER_BIT / RAY_TRACING_SHADER_BIT /
    * ACCELERATION_STRUCTURE_BUILD_BIT when no graphics stream or transfer is
    * open (!gfx_open && !cdm_stream_has_images && !xfer_blocks_weak &&
    * !copy_pending && !imm_writes). Ray-tracing pipelines and AS build/update
    * dispatches run as compute shaders in the CDM stream. A raygen kernel that
    * writes images sets cdm_stream_has_images; any subsequent
    * image/sampler/texel-buffer, indirect or transfer/meta dispatch, and ray
    * traversal after an AS build (cdm_stream_has_as_build), triggers the
    * deferred pending_ssbo_image_flush via hk_agx3_prepare_cdm_dispatch_ex(),
    * and stream end flushes via hk_cdm_end_stream_flush() before any consumer
    * outside the stream runs. ALL_COMMANDS_BIT excludes HOST_BIT (Vulkan 1.4
    * Table 4). TOP_OF_PIPE (src) and BOTTOM_OF_PIPE (dst) are empty endpoint
    * stages; their opposites (BOTTOM_OF_PIPE in src, TOP_OF_PIPE in dst) stay
    * rejected. */
   const VkPipelineStageFlags2 allowed_stages =
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
      (allow_all_commands ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : 0) |
      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
      VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT |
      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
      VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
      VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
      VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR |
      VK_PIPELINE_STAGE_2_FRAGMENT_DENSITY_PROCESS_BIT_EXT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
      VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
      VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
      VK_PIPELINE_STAGE_2_COPY_BIT |
      VK_PIPELINE_STAGE_2_BLIT_BIT |
      VK_PIPELINE_STAGE_2_RESOLVE_BIT |
      VK_PIPELINE_STAGE_2_CLEAR_BIT |
      VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR;
   const VkPipelineStageFlags2 allowed_src_stages =
      allowed_stages | VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
   const VkPipelineStageFlags2 allowed_dst_stages =
      allowed_stages | VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
   /* On agx_chip_cdm_pure_ssbo_weak() chips (single-die AGX3B and AGX3C):
    * same-VA compute
    * SSBO writes/atomics are coherent with subsequent SSBO reads/atomics and
    * UBO reads (both main-program and native CProg preamble loads via
    * agx_dev_native_compute_preamble()) under the weak 0x60000160 CDM ordering
    * record when no VA alias is live. Broad SHADER_READ/WRITE,
    * SHADER_SAMPLED_READ,
    * INDIRECT_COMMAND_READ, TRANSFER_READ/WRITE, graphics attachment/vertex/
    * index, and AS_READ/WRITE accesses emitted by D3D12->Vulkan layers stay
    * deferred until an actual image/sampler/texel-buffer, indirect, transfer,
    * ray-traversal, or stream-end consumer runs.
    * When HK_CDM_SSBO_BARRIER_ALLOW_MEMORY_READ is set, MEMORY_READ_BIT is
    * also deferred and the caller tracks pending_memory_read_flush so
    * descriptor-buffer and ray-tracing SBT launches materialize the flush.
    * Explicit DESCRIPTOR_BUFFER_READ_BIT_EXT, COMMAND_PREPROCESS_READ_BIT_EXT,
    * SHADER_BINDING_TABLE_READ_BIT_KHR, and HOST accesses remain rejected
    * unconditionally. */
   const VkAccessFlags2 allowed_access =
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_SHADER_READ_BIT |
      VK_ACCESS_2_SHADER_WRITE_BIT |
      (allow_all_commands ? VK_ACCESS_2_MEMORY_WRITE_BIT : 0) |
      (allow_memory_read ? VK_ACCESS_2_MEMORY_READ_BIT : 0) |
      VK_ACCESS_2_UNIFORM_READ_BIT |
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
      VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT |
      VK_ACCESS_2_INDEX_READ_BIT |
      VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR |
      VK_ACCESS_2_FRAGMENT_DENSITY_MAP_READ_BIT_EXT |
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_TRANSFER_READ_BIT |
      VK_ACCESS_2_TRANSFER_WRITE_BIT |
      VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;

   const VkPipelineStageFlags2 att_only_src_stages =
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   const VkPipelineStageFlags2 non_cdm_mem_write_stages =
      (allow_xfer_write ? xfer_stages : 0) |
      (allow_att_write_images ? att_only_src_stages : 0);
   const VkPipelineStageFlags2 non_cdm_mem_write_allowed =
      non_cdm_mem_write_stages | VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
      VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT;

   bool has_compute_src = false;
   bool has_compute_dst = false;

   for (uint32_t i = 0; i < dep->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &dep->pMemoryBarriers[i];
      if (b->pNext != NULL ||
          (b->srcStageMask & ~allowed_src_stages) != 0 ||
          (b->dstStageMask & ~allowed_dst_stages) != 0 ||
          (b->srcAccessMask & ~allowed_access) != 0 ||
          (b->dstAccessMask & ~allowed_access) != 0)
         return false;
      const bool entry_src = (b->srcStageMask & compute_src_stage) != 0;
      const bool entry_dst = (b->dstStageMask & compute_dst_stage) != 0;
      if (!allow_all_commands && (!entry_src || !entry_dst))
         return false;
      const bool non_cdm_mem_write =
         non_cdm_mem_write_stages != 0 &&
         (b->srcStageMask & non_cdm_mem_write_stages) != 0 &&
         (b->srcStageMask & ~non_cdm_mem_write_allowed) == 0;
      if (!entry_src &&
          ((!allow_xfer_write &&
            (b->srcAccessMask & VK_ACCESS_2_TRANSFER_WRITE_BIT)) ||
           ((b->srcAccessMask & VK_ACCESS_2_MEMORY_WRITE_BIT) &&
            !non_cdm_mem_write)))
         return false;
      has_compute_src |= entry_src;
      has_compute_dst |= entry_dst;
   }

   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &dep->pBufferMemoryBarriers[i];
      if (b->pNext != NULL ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT ||
          (b->srcStageMask & ~allowed_src_stages) != 0 ||
          (b->dstStageMask & ~allowed_dst_stages) != 0 ||
          (b->srcAccessMask & ~allowed_access) != 0 ||
          (b->dstAccessMask & ~allowed_access) != 0)
         return false;
      const bool entry_src = (b->srcStageMask & compute_src_stage) != 0;
      const bool entry_dst = (b->dstStageMask & buf_dst_stage) != 0;
      if (!allow_all_commands && (!entry_src || !entry_dst))
         return false;
      const bool non_cdm_mem_write =
         non_cdm_mem_write_stages != 0 &&
         (b->srcStageMask & non_cdm_mem_write_stages) != 0 &&
         (b->srcStageMask & ~non_cdm_mem_write_allowed) == 0;
      if (!entry_src &&
          ((!allow_xfer_write &&
            (b->srcAccessMask & VK_ACCESS_2_TRANSFER_WRITE_BIT)) ||
           ((b->srcAccessMask & VK_ACCESS_2_MEMORY_WRITE_BIT) &&
            !non_cdm_mem_write)))
         return false;
      has_compute_src |= entry_src;
      has_compute_dst |= entry_dst;
   }

   /* Same-layout image barriers (e.g. VK_IMAGE_LAYOUT_GENERAL -> GENERAL under
    * VK_KHR_unified_image_layouts) and non-discard layout transitions (when
    * allow_image_layout, allow_non_compute_image_layout,
    * allow_clean_vis_image_layout, or allow_clean_undef_images is set) batched
    * with compute buffer barriers can stay deferred when no metadata-init or
    * AX03 acquire runs and no active-stream graphics/transfer write is being
    * made visible. */
   const VkAccessFlags2 image_att_write_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
   const VkAccessFlags2 image_non_compute_write_access =
      (allow_xfer_write ? 0 : VK_ACCESS_2_TRANSFER_WRITE_BIT) |
      (allow_att_write_images ? 0 : image_att_write_access);
   const VkAccessFlags2 image_compute_write_access =
      VK_ACCESS_2_SHADER_WRITE_BIT |
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
      VK_ACCESS_2_MEMORY_WRITE_BIT;

   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &dep->pImageMemoryBarriers[i];
      const bool layout_changed = b->oldLayout != b->newLayout;
      const bool undef_old = b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED;
      if (b->pNext != NULL ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT ||
          (undef_old && !allow_clean_undef_images) ||
          (!undef_old && layout_changed && !allow_image_layout &&
           !allow_non_compute_image_layout &&
           !allow_clean_vis_image_layout) ||
          b->oldLayout == VK_IMAGE_LAYOUT_PREINITIALIZED ||
          b->oldLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT ||
          b->newLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
          (b->srcStageMask & ~allowed_src_stages) != 0 ||
          (b->dstStageMask & ~allowed_dst_stages) != 0 ||
          (b->srcAccessMask & ~allowed_access) != 0 ||
          (b->dstAccessMask & ~allowed_access) != 0)
         return false;
      if (b->srcAccessMask & image_non_compute_write_access)
         return false;
      const bool img_non_cdm_mem_write =
         non_cdm_mem_write_stages != 0 &&
         (b->srcStageMask & non_cdm_mem_write_stages) != 0 &&
         (b->srcStageMask & ~non_cdm_mem_write_allowed) == 0;
      const VkAccessFlags2 img_compute_write_check =
         img_non_cdm_mem_write
            ? (image_compute_write_access & ~VK_ACCESS_2_MEMORY_WRITE_BIT)
            : image_compute_write_access;
      if (layout_changed && !allow_image_layout) {
         if (b->srcAccessMask & img_compute_write_check)
            return false;
         if (!undef_old) {
            const bool vis_only =
               b->srcAccessMask == 0 && b->dstAccessMask != 0;
            if (vis_only && !allow_clean_vis_image_layout)
               return false;
            if (!vis_only && !allow_non_compute_image_layout)
               return false;
         }
      }
      if ((b->srcAccessMask & img_compute_write_check) &&
          !(b->srcStageMask & compute_src_stage))
         return false;
      has_compute_src |= (b->srcStageMask & compute_src_stage) != 0;
      has_compute_dst |= (b->dstStageMask & compute_dst_stage) != 0;
   }

   return has_compute_src && has_compute_dst;
}

bool
hk_dependency_is_compute_stream_ssbo(const VkDependencyInfo *dep)
{
   return hk_dependency_is_compute_stream_ssbo_ex(dep, 0);
}

bool
hk_dependency_is_non_cdm_src_only(const VkDependencyInfo *dep,
                                  bool allow_undef_images,
                                  bool allow_vis_image_layout,
                                  bool allow_non_undef_layout)
{
   if (!dep || dep->pNext != NULL ||
       (dep->dependencyFlags & ~VK_DEPENDENCY_BY_REGION_BIT) != 0)
      return false;

   if (dep->memoryBarrierCount == 0 && dep->bufferMemoryBarrierCount == 0 &&
       dep->imageMemoryBarrierCount == 0)
      return false;

   if ((dep->memoryBarrierCount && !dep->pMemoryBarriers) ||
       (dep->bufferMemoryBarrierCount && !dep->pBufferMemoryBarriers) ||
       (dep->imageMemoryBarrierCount && !dep->pImageMemoryBarriers))
      return false;

   /* Strictly non-CDM producer stages that never execute inside an open
    * !gfx_open && !fs2cs_stream && !xfer_active_in_cs compute CDM stream.
    * COMPUTE, RAY_TRACING, AS_BUILD/COPY, MICROMAP, ALL_COMMANDS,
    * BOTTOM_OF_PIPE, HOST, COMMAND_PREPROCESS, DRAW_INDIRECT, and
    * CONDITIONAL_RENDERING are excluded so any CDM-capable or catch-all
    * producer fails closed. */
   const VkPipelineStageFlags2 non_cdm_src_stages =
      xfer_stages |
      VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
      VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
      VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
      VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
      VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
      VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
      VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR |
      VK_PIPELINE_STAGE_2_FRAGMENT_DENSITY_PROCESS_BIT_EXT |
      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
   const VkPipelineStageFlags2 allowed_src_stages =
      non_cdm_src_stages | VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
   const VkPipelineStageFlags2 disallowed_dst_stages =
      VK_PIPELINE_STAGE_2_HOST_BIT |
      VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT;
   const VkAccessFlags2 disallowed_access =
      VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT |
      VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT |
      VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT |
      VK_ACCESS_2_COMMAND_PREPROCESS_WRITE_BIT_EXT |
      VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR;

   bool has_non_cdm_src = false;

   for (uint32_t i = 0; i < dep->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &dep->pMemoryBarriers[i];
      if (b->pNext != NULL ||
          (b->srcStageMask & ~allowed_src_stages) != 0 ||
          (b->dstStageMask & disallowed_dst_stages) != 0 ||
          (b->srcAccessMask & disallowed_access) != 0 ||
          (b->dstAccessMask & disallowed_access) != 0 ||
          (b->srcAccessMask == 0 && b->dstAccessMask != 0))
         return false;
      if (b->srcStageMask & non_cdm_src_stages)
         has_non_cdm_src = true;
   }

   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &dep->pBufferMemoryBarriers[i];
      if (b->pNext != NULL ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT ||
          (b->srcStageMask & ~allowed_src_stages) != 0 ||
          (b->dstStageMask & disallowed_dst_stages) != 0 ||
          (b->srcAccessMask & disallowed_access) != 0 ||
          (b->dstAccessMask & disallowed_access) != 0 ||
          (b->srcAccessMask == 0 && b->dstAccessMask != 0))
         return false;
      if (b->srcStageMask & non_cdm_src_stages)
         has_non_cdm_src = true;
   }

   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &dep->pImageMemoryBarriers[i];
      const bool undef_old = b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED;
      const bool vis_only = b->srcAccessMask == 0 && b->dstAccessMask != 0;
      if (b->pNext != NULL ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT ||
          b->oldLayout == VK_IMAGE_LAYOUT_PREINITIALIZED ||
          b->oldLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT ||
          b->newLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
          (b->srcStageMask & ~allowed_src_stages) != 0 ||
          (b->dstStageMask & disallowed_dst_stages) != 0 ||
          (b->srcAccessMask & disallowed_access) != 0 ||
          (b->dstAccessMask & disallowed_access) != 0)
         return false;
      if (undef_old) {
         if (!allow_undef_images)
            return false;
      } else {
         if (vis_only && !allow_vis_image_layout)
            return false;
         if (b->oldLayout != b->newLayout && !vis_only &&
             !allow_non_undef_layout)
            return false;
      }
      if (b->srcStageMask & non_cdm_src_stages)
         has_non_cdm_src = true;
   }

   return has_non_cdm_src;
}

static bool
barrier_entry_is_deferrable_xfer_visibility(VkPipelineStageFlags2 src_stage,
                                            VkAccessFlags2 src_access,
                                            VkPipelineStageFlags2 dst_stage,
                                            VkAccessFlags2 dst_access,
                                            bool *has_xfer_vis)
{
   const VkPipelineStageFlags2 empty_src_stages =
      VK_PIPELINE_STAGE_2_NONE | VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
   const VkPipelineStageFlags2 allowed_src_stages =
      xfer_stages | empty_src_stages;
   const VkAccessFlags2 allowed_src_access =
      VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;

   /* Explicit whitelist of non-transfer, non-host GPU consumer stages.
    * TRANSFER/COPY/CLEAR/BLIT/RESOLVE, ALL_COMMANDS, TOP/BOTTOM_OF_PIPE,
    * HOST, and COMMAND_PREPROCESS are excluded so transfer-to-transfer or
    * catch-all dependencies always flush immediately. */
   const VkPipelineStageFlags2 allowed_dst_stages =
      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
      VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
      VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
      VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
      VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
      VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR |
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR |
      VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT;

   /* Explicit whitelist of non-transfer, non-host, non-generic-memory accesses. */
   const VkAccessFlags2 allowed_dst_access =
      VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
      VK_ACCESS_2_INDEX_READ_BIT |
      VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
      VK_ACCESS_2_UNIFORM_READ_BIT |
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_SHADER_READ_BIT |
      VK_ACCESS_2_SHADER_WRITE_BIT |
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
      VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR |
      VK_ACCESS_2_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR |
      VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT;

   /* Batched empty-source layout/init transition (e.g. UNDEFINED -> TRANSFER_DST
    * with srcStage NONE/TOP_OF_PIPE, srcAccess 0, and write-only dstAccess). */
   const VkAccessFlags2 write_only_dst_access =
      VK_ACCESS_2_TRANSFER_WRITE_BIT |
      VK_ACCESS_2_SHADER_WRITE_BIT |
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
   if ((src_stage & ~empty_src_stages) == 0 && src_access == 0 &&
       !(dst_stage & VK_PIPELINE_STAGE_2_HOST_BIT) &&
       (dst_access & ~write_only_dst_access) == 0)
      return true;

   if (!(src_stage & xfer_stages) || (src_stage & ~allowed_src_stages) != 0)
      return false;
   if ((src_access & ~allowed_src_access) != 0 ||
       !(src_access & (VK_ACCESS_2_TRANSFER_WRITE_BIT |
                       VK_ACCESS_2_MEMORY_WRITE_BIT)))
      return false;
   if (!dst_stage || (dst_stage & ~allowed_dst_stages) != 0)
      return false;
   if ((dst_access & ~allowed_dst_access) != 0)
      return false;

   *has_xfer_vis = true;
   return true;
}

bool
hk_dependency_is_deferrable_xfer_visibility(const VkDependencyInfo *dep)
{
   const VkDependencyFlags ignored_flags =
      VK_DEPENDENCY_BY_REGION_BIT | VK_DEPENDENCY_DEVICE_GROUP_BIT;
   if (!dep || dep->pNext != NULL || (dep->dependencyFlags & ~ignored_flags) != 0)
      return false;

   if (dep->memoryBarrierCount == 0 && dep->bufferMemoryBarrierCount == 0 &&
       dep->imageMemoryBarrierCount == 0)
      return false;

   if ((dep->memoryBarrierCount && !dep->pMemoryBarriers) ||
       (dep->bufferMemoryBarrierCount && !dep->pBufferMemoryBarriers) ||
       (dep->imageMemoryBarrierCount && !dep->pImageMemoryBarriers))
      return false;

   bool has_xfer_vis = false;

   for (uint32_t i = 0; i < dep->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &dep->pMemoryBarriers[i];
      if (b->pNext != NULL ||
          !barrier_entry_is_deferrable_xfer_visibility(
             b->srcStageMask, b->srcAccessMask, b->dstStageMask,
             b->dstAccessMask, &has_xfer_vis))
         return false;
   }

   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &dep->pBufferMemoryBarriers[i];
      if (b->pNext != NULL ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT ||
          !barrier_entry_is_deferrable_xfer_visibility(
             b->srcStageMask, b->srcAccessMask, b->dstStageMask,
             b->dstAccessMask, &has_xfer_vis))
         return false;
   }

   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &dep->pImageMemoryBarriers[i];
      if (b->pNext != NULL ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT ||
          b->oldLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT ||
          !barrier_entry_is_deferrable_xfer_visibility(
             b->srcStageMask, b->srcAccessMask, b->dstStageMask,
             b->dstAccessMask, &has_xfer_vis))
         return false;
   }

   return has_xfer_vis;
}

static bool
barrier_entry_is_coherent_xfer(VkPipelineStageFlags2 src_stage,
                               VkAccessFlags2 src_access,
                               VkPipelineStageFlags2 dst_stage,
                               VkAccessFlags2 dst_access,
                               uint32_t flags,
                               bool *has_xfer_src)
{
   const bool allow_att_write =
      (flags & HK_COHERENT_XFER_ALLOW_ATT_WRITE) != 0;
   const bool allow_xfer_stage_src =
      (flags & HK_COHERENT_XFER_ALLOW_XFER_STAGE_SRC) != 0;
   const bool allow_memory_read =
      (flags & HK_COHERENT_XFER_ALLOW_MEMORY_READ) != 0;
   const bool allow_vis_only =
      (flags & HK_COHERENT_XFER_ALLOW_VIS_ONLY) != 0;
   const VkPipelineStageFlags2 disallowed_stages =
      VK_PIPELINE_STAGE_2_HOST_BIT |
      VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT;
   const VkAccessFlags2 allowed_src_access =
      /* Coherent global-store writes in a non-image CDM stream (same set as
       * pure-SSBO compute + transfers, plus MEMORY_WRITE_BIT): */
      VK_ACCESS_2_TRANSFER_WRITE_BIT |
      VK_ACCESS_2_SHADER_WRITE_BIT |
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
      VK_ACCESS_2_MEMORY_WRITE_BIT |
      /* Batched VDM attachment writes when no graphics/FS2CS pass exists in
       * the open CDM stream (prior VDM passes are ordered via hk_sync): */
      (allow_att_write ? (VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                          VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
                       : 0) |
      /* Read-only accesses (no cache availability work; WAR ordering only): */
      VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
      VK_ACCESS_2_INDEX_READ_BIT |
      VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
      VK_ACCESS_2_UNIFORM_READ_BIT |
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_SHADER_READ_BIT |
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_TRANSFER_READ_BIT |
      VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
      VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR |
      VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT |
      VK_ACCESS_2_MEMORY_READ_BIT;
   const VkAccessFlags2 disallowed_dst_access =
      VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT |
      VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT |
      VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT |
      VK_ACCESS_2_COMMAND_PREPROCESS_WRITE_BIT_EXT |
      VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR;
   const VkPipelineStageFlags2 xfer_src_stages =
      xfer_stages | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   const VkPipelineStageFlags2 vis_only_src_stages =
      xfer_src_stages | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
      VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR;
   const VkAccessFlags2 xfer_src_access =
      VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

   if ((src_stage & disallowed_stages) || (dst_stage & disallowed_stages))
      return false;
   if ((src_access & ~allowed_src_access) != 0 ||
       (dst_access & disallowed_dst_access))
      return false;

   /* MEMORY_READ includes descriptor, SBT, and indirect reads when their
    * stages are in scope. Without allow_memory_read, only a transfer-only
    * destination limits it to reads covered by the coherent global-store path;
    * with allow_memory_read, the caller arms pending_memory_read_flush so
    * descriptor-buffer and ray-tracing SBT launches (and pending_xfer_visibility_flush
    * for indirect, image, and stream-end consumers) materialize the flush. */
   if (!allow_memory_read &&
       (dst_access & VK_ACCESS_2_MEMORY_READ_BIT) &&
       (dst_stage & ~xfer_stages))
      return false;

   if (((src_stage & xfer_src_stages) &&
        ((src_access & xfer_src_access) ||
         (allow_xfer_stage_src && src_access != 0))) ||
       (allow_vis_only && src_access == 0 && dst_access != 0 &&
        (src_stage & vis_only_src_stages)))
      *has_xfer_src = true;
   return true;
}

bool
hk_dependency_is_coherent_xfer_barrier_ex(const VkDependencyInfo *dep,
                                          uint32_t flags)
{
   if (!dep || dep->pNext != NULL ||
       (dep->dependencyFlags & ~VK_DEPENDENCY_BY_REGION_BIT) != 0)
      return false;

   if (dep->memoryBarrierCount == 0 && dep->bufferMemoryBarrierCount == 0 &&
       dep->imageMemoryBarrierCount == 0)
      return false;

   if ((dep->memoryBarrierCount && !dep->pMemoryBarriers) ||
       (dep->bufferMemoryBarrierCount && !dep->pBufferMemoryBarriers) ||
       (dep->imageMemoryBarrierCount && !dep->pImageMemoryBarriers))
      return false;

   bool has_xfer_src = false;

   for (uint32_t i = 0; i < dep->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &dep->pMemoryBarriers[i];
      if (b->pNext != NULL ||
          !barrier_entry_is_coherent_xfer(b->srcStageMask, b->srcAccessMask,
                                          b->dstStageMask, b->dstAccessMask,
                                          flags, &has_xfer_src))
         return false;
   }

   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &dep->pBufferMemoryBarriers[i];
      if (b->pNext != NULL ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT ||
          !barrier_entry_is_coherent_xfer(b->srcStageMask, b->srcAccessMask,
                                          b->dstStageMask, b->dstAccessMask,
                                          flags, &has_xfer_src))
         return false;
   }

   const bool allow_clean_images =
      (flags & HK_COHERENT_XFER_ALLOW_CLEAN_IMAGES) != 0;
   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &dep->pImageMemoryBarriers[i];
      if (b->pNext != NULL ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
          b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT ||
          b->oldLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT ||
          (b->newLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
           !allow_clean_images) ||
          !barrier_entry_is_coherent_xfer(b->srcStageMask, b->srcAccessMask,
                                          b->dstStageMask, b->dstAccessMask,
                                          flags, &has_xfer_src))
         return false;
      if ((flags & HK_COHERENT_XFER_OPTIMAL_IMG_STREAM) &&
          ((b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED && !allow_clean_images) ||
           b->oldLayout == VK_IMAGE_LAYOUT_PREINITIALIZED ||
           b->newLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
           b->oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL ||
           ((b->srcStageMask & xfer_stages) != 0 &&
            (b->srcAccessMask & (VK_ACCESS_2_TRANSFER_WRITE_BIT |
                                 VK_ACCESS_2_MEMORY_WRITE_BIT)) != 0)))
         return false;
      if (allow_clean_images &&
          (b->oldLayout == VK_IMAGE_LAYOUT_PREINITIALIZED ||
           b->newLayout == VK_IMAGE_LAYOUT_UNDEFINED))
         return false;
      const bool allow_att_old_layout =
         (flags & HK_COHERENT_XFER_ALLOW_ATT_WRITE) != 0 &&
         (b->oldLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ||
          b->oldLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL ||
          b->oldLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL ||
          b->oldLayout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL ||
          b->oldLayout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL ||
          b->oldLayout == VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL ||
          b->oldLayout == VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL ||
          b->oldLayout ==
             VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL ||
          b->oldLayout ==
             VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL ||
          b->oldLayout == VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL);
      if (b->oldLayout != b->newLayout &&
          !allow_att_old_layout &&
          !(allow_clean_images &&
            b->oldLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) &&
          b->oldLayout != VK_IMAGE_LAYOUT_UNDEFINED &&
          b->oldLayout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
          b->oldLayout != VK_IMAGE_LAYOUT_GENERAL &&
          b->oldLayout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
          b->oldLayout != VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL)
         return false;
      if ((b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED &&
           b->newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) ||
          (allow_clean_images && (b->srcStageMask & xfer_stages) != 0 &&
           b->oldLayout != b->newLayout &&
           (b->newLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ||
            b->newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)))
         has_xfer_src = true;
   }

   return has_xfer_src;
}

bool
hk_dependency_is_coherent_xfer_barrier(const VkDependencyInfo *dep)
{
   return hk_dependency_is_coherent_xfer_barrier_ex(dep, 0);
}

bool
hk_dependency_is_xfer_only(const VkDependencyInfo *dep)
{
   if (dep->pNext)
      return false;

   for (uint32_t i = 0; i < dep->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &dep->pMemoryBarriers[i];
      if (b->pNext || ((b->srcStageMask | b->dstStageMask) & ~xfer_stages))
         return false;
   }
   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &dep->pBufferMemoryBarriers[i];
      if (b->pNext || ((b->srcStageMask | b->dstStageMask) & ~xfer_stages) ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex)
         return false;
   }
   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &dep->pImageMemoryBarriers[i];
      if (b->pNext || ((b->srcStageMask | b->dstStageMask) & ~xfer_stages) ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          b->oldLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT ||
          b->newLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
         return false;
   }
   return true;
}

static bool
makes_render_stores_available(VkPipelineStageFlags2 src,
                              VkAccessFlags2 src_access)
{
   const VkPipelineStageFlags2 stages =
      VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
      VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
      VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
      VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT |
      VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
      VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

   return (src & stages) &&
          (src_access & (shader_writes | VK_ACCESS_2_MEMORY_WRITE_BIT));
}

static bool
names_device_access(VkPipelineStageFlags2 dst, VkAccessFlags2 dst_access)
{
   const VkPipelineStageFlags2 no_access =
      VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
   const VkAccessFlags2 host =
      VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT;

   return (dst & ~no_access) && (dst_access & ~host);
}

bool
hk_dependency_exposes_render_stores(const VkDependencyInfo *dep,
                                    uint8_t *stores)
{
   const bool before = *stores & HK_RENDER_STORES_AVAILABLE;
   bool available = false, exposed = false;

   if (!*stores)
      return false;

#define BARRIER(b, transition)                                                 \
   do {                                                                        \
      const bool here =                                                        \
         makes_render_stores_available((b)->srcStageMask, (b)->srcAccessMask); \
      available |= here;                                                       \
      exposed |= (before || here) &&                                           \
                 ((transition) ||                                              \
                  names_device_access((b)->dstStageMask, (b)->dstAccessMask)); \
   } while (0)

   for (uint32_t i = 0; i < dep->memoryBarrierCount; ++i)
      BARRIER(&dep->pMemoryBarriers[i], false);
   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; ++i)
      BARRIER(&dep->pBufferMemoryBarriers[i], false);
   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &dep->pImageMemoryBarriers[i];
      BARRIER(b, b->oldLayout != b->newLayout);
   }
#undef BARRIER

   if (available)
      *stores |= HK_RENDER_STORES_AVAILABLE;
   return exposed;
}
