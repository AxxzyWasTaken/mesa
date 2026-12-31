/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "vulkan/vulkan_core.h"

/* Reasons are independent bits: one split may have several causes. */
enum hk_barrier_split_reason {
   HK_BARRIER_SPLIT_GLOBAL,
   HK_BARRIER_SPLIT_TEXTURE,
   HK_BARRIER_SPLIT_SHADER,
   HK_BARRIER_SPLIT_SIDE_STREAM,
   HK_BARRIER_SPLIT_VERTEX,
   HK_BARRIER_SPLIT_COMPUTE_TRANSFER,
   HK_BARRIER_SPLIT_LAYOUT,
   HK_BARRIER_SPLIT_OWNERSHIP,
   HK_BARRIER_SPLIT_UNKNOWN,
   HK_BARRIER_SPLIT_COUNT,
};

struct hk_barrier_state {
   /* Cumulative across physical streams of the API render pass instance. */
   bool shader_writes;
   bool pre_graphics, post_graphics;
   bool attachments_alias;
   bool tilebuffer_spilled;
   /* Color input attachments can read on-chip tile memory in this pass. */
   bool color_input_local_read;
   /* At least one depth or stencil attachment may have pending writes. */
   bool depth_stencil_writes;
   /* Attachment images which may have pending writes, not read-only loads.
    * The first color_attachment_count entries are color attachments; any
    * remaining entries are depth or stencil attachments. */
   uint32_t color_attachment_count;
   uint32_t attachment_count;
   const VkImage *attachments;
};

/* CPU-only classification. Zero means the existing tile/stream ordering
 * satisfies the dependency; nonzero requires ending the physical render.
 * When color_input_local_read is set, BY_REGION color input attachment reads
 * stay in tile memory; depth/stencil and non-tile reads still split.
 * When used_local_read is non-NULL, it is set to true iff the barrier stayed
 * in the render pass (return value 0) and relied on color_input_local_read to
 * admit an INPUT_ATTACHMENT_READ on a written color attachment.
 */
uint32_t hk_barrier_classify_ex(const VkDependencyInfo *info,
                                const struct hk_barrier_state *state,
                                bool *used_local_read);

static inline uint32_t
hk_barrier_classify(const VkDependencyInfo *info,
                    const struct hk_barrier_state *state)
{
   return hk_barrier_classify_ex(info, state, NULL);
}

/* Whether the physical render pass must be split before a draw whose fragment
 * shader reads input attachments via the DRAM texture path rather than on-chip
 * tile memory: if a kept local-read barrier made a draw's writes visible to it,
 * or if it reads what is older in memory than what the pass loads
 * (hk_cs::stale_atts). */
static inline bool
hk_barrier_local_read_draw_needs_split(bool kept_local_read_barrier,
                                       bool reads_stale_atts,
                                       bool in_meta,
                                       bool fs_has_input_attachments,
                                       bool uses_local_read_tile)
{
   return (kept_local_read_barrier || reads_stale_atts) && !in_meta &&
          fs_has_input_attachments && !uses_local_read_tile;
}

/* Whether a fragment shader may read an attachment that the input-attachment
 * map routes to an input attachment at all (mapped), and to which one (index).
 * read_mask: the input attachment indices the shader reads, when its
 * tile-memory local read was prepared (hk_nir_scan_input_attachments() admits
 * only indexed reads below the mask's width); 0 when not known, in which case
 * the shader may read any input attachment. */
static inline bool
hk_input_attachment_may_read(bool mapped, unsigned index, uint8_t read_mask)
{
   if (!mapped)
      return false;
   if (!read_mask)
      return true;
   return index < 8 * sizeof(read_mask) && (read_mask & (1u << index));
}

/* The input-attachment map has one index per attachment (mapped: all of them).
 * If a render pass lists an attachment twice, that is the last one. So if the
 * shader reads an index that the map doesn't have, it may read any attachment
 * that is in the map: return 0, "not known", instead of read_mask then. */
static inline uint8_t
hk_input_attachment_known_reads(uint8_t read_mask, uint8_t mapped)
{
   return read_mask & ~mapped ? 0 : read_mask;
}

/* Whether a draw's fragment shader may read the pass's depth or stencil
 * attachment (one aspect) as an input attachment: a depth/stencil feedback
 * loop that the input-attachment map declares (dynamic rendering local read,
 * or a subpass that also reads its depth/stencil attachment as an input)
 * rather than VK_EXT_attachment_feedback_loop_layout.
 *
 * active: the pass has this aspect and its layout lets draws write it (a
 * read-only aspect cannot be in the loop).
 * mapped: whether the aspect is mapped as an input attachment at all (stays
 * true if any mapped index is >= 8 or unindexed).
 * zs_ia_mask: bit i set for every input-attachment index i < 8 that aliases
 * this depth/stencil aspect.
 * read_mask: as in hk_input_attachment_may_read() (0 when unknown). */
static inline bool
hk_local_read_zs_aspect_read_mask(bool active, bool mapped, uint8_t zs_ia_mask,
                                  uint8_t read_mask)
{
   if (!active || !mapped)
      return false;
   if (!read_mask)
      return true;
   return (read_mask & zs_ia_mask) != 0;
}

static inline bool
hk_local_read_zs_aspect_read(bool active, bool mapped, unsigned index,
                             uint8_t read_mask)
{
   const uint8_t zs_ia_mask = index < 8 * sizeof(read_mask) ? (1u << index) : 0;
   return hk_local_read_zs_aspect_read_mask(active, mapped, zs_ia_mask,
                                            read_mask);
}


/* Preprocessing of generated commands does nothing here. Their tokens are read
 * when the commands execute, like other indirect arguments. So for a barrier
 * the preprocess stage and its read access are DRAW_INDIRECT and
 * INDIRECT_COMMAND_READ. vkd3d-proton names both in every transition to or from
 * indirect arguments as soon as the extension is there.
 *
 * Explicit COMMAND_PREPROCESS_WRITE always stays as it is. In a destination
 * scope, MEMORY_WRITE also keeps the scope unlowered. In a batched source
 * scope that names another stage alongside COMMAND_PREPROCESS, lowering
 * COMMAND_PREPROCESS -> DRAW_INDIRECT and COMMAND_PREPROCESS_READ ->
 * INDIRECT_COMMAND_READ preserves MEMORY_WRITE and all other source stages
 * intact because preprocess never executes GPU writes here. */
bool hk_dependency_reads_preprocess(const VkDependencyInfo *dep);

/* The same dependency without the scopes that
 * hk_dependency_reads_preprocess() looks for. The arrays have room for the
 * barriers of in, and *out points to them. */
void hk_dependency_lower_preprocess(const VkDependencyInfo *in,
                                    VkDependencyInfo *out,
                                    VkMemoryBarrier2 *memory,
                                    VkBufferMemoryBarrier2 *buffers,
                                    VkImageMemoryBarrier2 *images);

/* Whether a sync2 dependency makes memory visible to indirect command reads
 * (DRAW_INDIRECT / COMMAND_PREPROCESS_EXT / ALL_GRAPHICS / ALL_COMMANDS with
 * INDIRECT_COMMAND_READ / COMMAND_PREPROCESS_READ_EXT / MEMORY_READ, or
 * explicit INDIRECT_COMMAND_READ / COMMAND_PREPROCESS_READ_EXT access). */
static inline bool
hk_dependency_covers_indirect_read(const VkDependencyInfo *dep)
{
   if (!dep)
      return false;

   const VkPipelineStageFlags2 indirect_dst_stages =
      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
      VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT |
      VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT |
      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   const VkAccessFlags2 explicit_indirect_access =
      VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
      VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT |
      VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT;
   const VkAccessFlags2 indirect_dst_access =
      explicit_indirect_access | VK_ACCESS_2_MEMORY_READ_BIT;

   for (uint32_t i = 0; i < dep->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &dep->pMemoryBarriers[i];
      if ((b->dstAccessMask & explicit_indirect_access) ||
          ((b->dstStageMask & indirect_dst_stages) &&
           (b->dstAccessMask & indirect_dst_access)))
         return true;
   }
   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &dep->pBufferMemoryBarriers[i];
      if ((b->dstAccessMask & explicit_indirect_access) ||
          ((b->dstStageMask & indirect_dst_stages) &&
           (b->dstAccessMask & indirect_dst_access)))
         return true;
   }
   return false;
}

/* Whether a sync2 dependency declares only local compute-to-compute storage
 * buffer ordering (no image barriers, no queue-family ownership transfer, no
 * non-compute stages, no non-storage accesses, no unknown pNext extensions).
 * Because Vulkan storage access bits also cover storage images, callers must
 * pair this with stream-level image tracking before narrowing the CDM barrier. */
bool hk_dependency_is_pure_compute_ssbo(const VkDependencyInfo *dep);

/* Broader stage variant for open AGX3 single-die compute streams: admits
 * barriers whose stages include COMPUTE_SHADER (and optionally graphics shader
 * stages, which run on VDM and remain ordered via hk_sync) and whose access
 * masks contain only SHADER_STORAGE_READ / SHADER_STORAGE_WRITE bits, while
 * rejecting broad SHADER_READ / SHADER_WRITE, uniform/sampled/transfer/indirect/
 * host accesses, non-NULL pNext, non-zero dependencyFlags, image barriers, and
 * queue-family ownership transfers. */
enum hk_cdm_ssbo_barrier_flags {
   /* Admit batched same-layout, non-metadata-init VkImageMemoryBarrier2
    * entries (e.g. GENERAL -> GENERAL under VK_KHR_unified_image_layouts)
    * when no prior dispatch in the open stream wrote images. */
   HK_CDM_SSBO_BARRIER_ALLOW_NOOP_IMAGES = 1u << 0,
   /* Admit ALL_COMMANDS_BIT, MEMORY_WRITE_BIT, and multi-entry batched
    * graphics+compute memory/buffer barriers (still requiring at least one
    * compute-capable producer and consumer, and still rejecting
    * DESCRIPTOR_BUFFER_READ, COMMAND_PREPROCESS_READ, HOST, QFOTs, and
    * non-compute transfer writes). */
   HK_CDM_SSBO_BARRIER_ALLOW_ALL_COMMANDS = 1u << 1,
   /* Admit standalone COMPUTE -> DRAW_INDIRECT barriers on chips where
    * indirect dispatch argument fetch is coherent under weak CDM ordering
    * (agx_chip_cdm_indirect_arg_weak()). Never admits DRAW_INDIRECT as a
    * producer stage. */
   HK_CDM_SSBO_BARRIER_ALLOW_DRAW_INDIRECT_DST = 1u << 2,
   /* Admit batched VkImageMemoryBarrier2 entries whose srcAccessMask carries
    * COLOR_ATTACHMENT_WRITE_BIT or DEPTH_STENCIL_ATTACHMENT_WRITE_BIT when
    * the open CDM stream holds no graphics/FS2CS work (!fs2cs_stream &&
    * !gfx_open); any prior VDM attachment writes are ordered by
    * hk_sync_pipeline_barrier_info(). Layout transitions additionally require
    * ALLOW_IMAGE_LAYOUT or ALLOW_NON_COMPUTE_IMAGE_LAYOUT. */
   HK_CDM_SSBO_BARRIER_ALLOW_ATT_WRITE_IMAGES = 1u << 3,
   /* Admit VK_ACCESS_2_MEMORY_READ_BIT in source and destination access scopes
    * when the caller defers non-SSBO consumers (descriptor buffers,
    * ray-tracing SBT, indirect arguments, images/texel buffers, transfers, and
    * stream close) via pending flush flags. Explicit DESCRIPTOR_BUFFER_READ,
    * COMMAND_PREPROCESS_READ, SHADER_BINDING_TABLE_READ, and HOST accesses
    * remain unconditionally rejected. */
   HK_CDM_SSBO_BARRIER_ALLOW_MEMORY_READ = 1u << 4,
   /* Admit batched TRANSFER_WRITE_BIT (and transfer-stage MEMORY_WRITE_BIT)
    * in srcAccessMask when the open CDM stream holds no unflushed transfer
    * writes, no pending transfer visibility flush, no queued copies/uploads/
    * immediate writes, and no pending transfer-to-graphics flush; any prior
    * closed-stream transfer writes are ordered by
    * hk_sync_pipeline_barrier_info(). */
   HK_CDM_SSBO_BARRIER_ALLOW_XFER_WRITE = 1u << 5,
   /* Admit non-discard VkImageMemoryBarrier2 layout transitions (e.g.
    * GENERAL -> SHADER_READ_ONLY_OPTIMAL, plus batched closed-VDM attachment
    * and closed-transfer transitions when their allow flags are set) when
    * deferring optimal-only PBE image writes across subsequent pure-SSBO
    * dispatches. Still rejects UNDEFINED, PREINITIALIZED,
    * ZERO_INITIALIZED_EXT, newLayout == UNDEFINED, QFOTs, pNext, and
    * disallowed non-compute image writes. */
   HK_CDM_SSBO_BARRIER_ALLOW_IMAGE_LAYOUT = 1u << 6,
   /* Admit non-discard VkImageMemoryBarrier2 layout transitions on image
    * barriers carrying no compute write access and not acting as a
    * visibility-only dependency half (read-only transitions, or closed-VDM
    * attachment / closed-transfer transitions when their allow flags are set)
    * when no linear image aliases a buffer (either !cdm_stream_has_images or a
    * buffer-only barrier with non-CDM image transitions). Image barriers
    * carrying compute write accesses or srcAccess == 0 && dstAccess != 0 with
    * oldLayout != newLayout still require
    * HK_CDM_SSBO_BARRIER_ALLOW_IMAGE_LAYOUT (or flush). */
   HK_CDM_SSBO_BARRIER_ALLOW_NON_COMPUTE_IMAGE_LAYOUT = 1u << 7,
   /* Admit COPY_BIT / CLEAR_BIT / ALL_TRANSFER_BIT as qualifying destination
    * stages on pure-SSBO streams (or buffer-only barriers on image-writing
    * streams with no linear image alias) when !init && !gfx_open so
    * compute-to-buffer-transfer barriers keep weak ordering while
    * pending_ssbo_image_flush materializes before any image transfer,
    * non-pure-global meta op, or stream close. */
   HK_CDM_SSBO_BARRIER_ALLOW_XFER_DST = 1u << 8,
   /* Admit non-discard VkImageMemoryBarrier2 layout transitions carrying
    * srcAccessMask == 0 && dstAccessMask != 0 (visibility-only half of a
    * split dependency, e.g. SHADER_READ_ONLY_OPTIMAL ->
    * DEPTH_STENCIL_ATTACHMENT_OPTIMAL) when the caller has proven every such
    * target image is safe and has no unflushed writes in the open CDM stream
    * (and !init && !gfx_open && !fs2cs_stream && !unflushed_avail &&
    * !xfer_image_active_in_cs && no_linear_image_alias). */
   HK_CDM_SSBO_BARRIER_ALLOW_CLEAN_VIS_IMAGE_LAYOUT = 1u << 9,
   /* Admit oldLayout == VK_IMAGE_LAYOUT_UNDEFINED (non-UNDEFINED newLayout)
    * VkImageMemoryBarrier2 entries carrying no compute/disallowed write access
    * when the caller has proven every UNDEFINED target image is non-aliasing
    * optimal, clean against cdm_dirty_img_bloom, and no metadata-init/
    * graphics/FS2CS/image-xfer/unflushed_avail/linear-alias hazard is active. */
   HK_CDM_SSBO_BARRIER_ALLOW_CLEAN_UNDEF_IMAGES = 1u << 10,
};

bool hk_dependency_is_compute_stream_ssbo_ex(const VkDependencyInfo *dep,
                                             uint32_t flags);
bool hk_dependency_is_compute_stream_ssbo(const VkDependencyInfo *dep);

/* Whether every barrier entry in @dep originates strictly from non-CDM stages
 * (transfer or VDM-only graphics stages, never compute/RT/AS/ALL_COMMANDS/
 * BOTTOM_OF_PIPE/HOST/COMMAND_PREPROCESS/indirect/conditional), carries no
 * host/descriptor-buffer/SBT/command-preprocess accesses or QFOTs/pNext, and
 * has no visibility-only memory/buffer barrier second half. Callers invoke
 * this only when no graphics, FS2CS, or transfer work is active in the open
 * CDM stream, and gate image layout transitions with per-image cleanliness
 * checks against cdm_dirty_img_bloom. */
bool hk_dependency_is_non_cdm_src_only(const VkDependencyInfo *dep,
                                       bool allow_undef_images,
                                       bool allow_vis_image_layout,
                                       bool allow_non_undef_layout);

/* Whether a sync2 dependency only publishes transfer writes to non-transfer,
 * non-host GPU consumers (optionally batched with empty-source layout-init
 * transitions), so its CDM cache flush can be deferred across consecutive
 * independent CopyBufferToImage uploads in the same AGX3 CDM stream. */
bool hk_dependency_is_deferrable_xfer_visibility(const VkDependencyInfo *dep);

enum hk_coherent_xfer_barrier_flags {
   /* Admit batched COLOR_ATTACHMENT_WRITE_BIT and
    * DEPTH_STENCIL_ATTACHMENT_WRITE_BIT in srcAccessMask when the open CDM
    * stream holds no graphics/FS2CS work (!fs2cs_stream && !gfx_open). Prior
    * VDM attachment writes are ordered by hk_sync_pipeline_barrier_info(). */
   HK_COHERENT_XFER_ALLOW_ATT_WRITE = 1u << 0,
   /* Treat any barrier entry whose srcStageMask includes a transfer stage (or
    * ALL_COMMANDS) with non-zero allowed srcAccessMask (e.g. batched
    * SHADER_WRITE / SHADER_READ / attachment writes without TRANSFER_WRITE)
    * as qualifying for coherent global-store deferral in a non-image transfer
    * stream where all unflushed writes are already coherent global stores. */
   HK_COHERENT_XFER_ALLOW_XFER_STAGE_SRC = 1u << 1,
   /* Admit VK_ACCESS_2_MEMORY_READ_BIT in non-transfer destination scopes; the
    * caller must track pending_memory_read_flush for descriptor-buffer and
    * ray-tracing SBT consumers. */
   HK_COHERENT_XFER_ALLOW_MEMORY_READ = 1u << 2,
   /* Enforce stricter image-barrier rules when deferring coherent pure-buffer
    * transfers inside an open optimal-image compute stream
    * (cdm_stream_has_images && cdm_stream_optimal_images_only): reject discard
    * layout transitions (UNDEFINED / PREINITIALIZED / newLayout == UNDEFINED)
    * and image transfer-write barriers (oldLayout == TRANSFER_DST_OPTIMAL or
    * transfer-stage write accesses on image barriers). */
   HK_COHERENT_XFER_OPTIMAL_IMG_STREAM = 1u << 3,
   /* Admit clean image transitions (including TRANSFER_SRC_OPTIMAL and
    * non-discard UNDEFINED transitions even under OPTIMAL_IMG_STREAM) when
    * the open CDM stream contains only pure-buffer global-store transfers
    * (zero image transfers, zero tiled uploads, no unflushed_avail, no linear
    * image/buffer alias) and the caller proved every target image clean
    * against cdm_dirty_img_bloom. Still rejects PREINITIALIZED,
    * ZERO_INITIALIZED_EXT, newLayout == UNDEFINED, and image transfer writes
    * under OPTIMAL_IMG_STREAM. */
   HK_COHERENT_XFER_ALLOW_CLEAN_IMAGES = 1u << 4,
   /* Admit visibility-only barriers (srcAccessMask == 0 && dstAccessMask != 0)
    * whose srcStageMask covers transfer, compute/RT/AS, or ALL_COMMANDS when
    * the open CDM stream holds only pure-buffer global-store transfers,
    * !unflushed_avail, no active graphics-chain hazard, and any batched image
    * barriers are proven clean against cdm_dirty_img_bloom. */
   HK_COHERENT_XFER_ALLOW_VIS_ONLY = 1u << 5,
};

/* Whether a sync2 dependency contains only non-host, non-descriptor-buffer GPU
 * barriers without image decompress/TRANSFER_SRC transitions, so an open
 * global-store-only transfer CDM stream on agx_chip_cdm_pure_ssbo_weak() chips
 * can keep the weak 0x60000160 ordering barrier across consecutive coherent
 * global-store transfers while deferring the strong cache flush until a
 * non-global-store consumer or stream close. */
bool hk_dependency_is_coherent_xfer_barrier_ex(const VkDependencyInfo *dep,
                                               uint32_t flags);
bool hk_dependency_is_coherent_xfer_barrier(const VkDependencyInfo *dep);

/* Whether a dependency orders only transfers among themselves: every stage it
 * names is a transfer stage, and it transfers no ownership. Queued transfers
 * may stay open across one that is recorded in place: that orders the work
 * before the queue, and a transfer that depends on a queued one touches the
 * same bytes, which starts a new batch. An image barrier must not need work
 * for its transition; the caller checks what depends on the image. */
bool hk_dependency_is_xfer_only(const VkDependencyInfo *dep);

/* What a command buffer knows of the stores its renders' shaders made since
 * the last flush that reached them (hk_cmd_buffer::state.render_stores). */
enum hk_render_stores {
   /* There are some. */
   HK_RENDER_STORES_PENDING = 1u << 0,
   /* A dependency made them available: its first scope holds the writes of a
    * graphics shader stage. */
   HK_RENDER_STORES_AVAILABLE = 1u << 1,
   /* At least one pending store may write buffer/XFB/BDA memory (relevant to
    * ro_shadow_writable_live). */
   HK_RENDER_STORES_BUF = 1u << 2,
   /* At least one pending store may write VkImage storage memory (relevant to
    * opt_img_alias_live). */
   HK_RENDER_STORES_IMG = 1u << 3,
};

/* Record a dependency after such stores. True if later GPU work may now use
 * their memory: this dependency, or an earlier one, made the stores available,
 * and this one names a device access or performs a layout transition after
 * them. An aliasing barrier may name no access at all and leave that to the
 * next barrier. Barriers of one dependency do not chain with each other. */
bool hk_dependency_exposes_render_stores(const VkDependencyInfo *dep,
                                         uint8_t *stores);

const char *hk_barrier_split_reason_name(enum hk_barrier_split_reason reason);

bool hk_barrier_image_may_alias(VkImageCreateFlags2KHR flags,
                                VkImageTiling tiling,
                                VkExternalMemoryHandleTypeFlags external);

bool hk_barrier_attachment_may_write(VkImageLayout layout,
                                     VkImageAspectFlags aspect,
                                     VkAttachmentLoadOp load_op,
                                     VkResolveModeFlagBits resolve_mode);
