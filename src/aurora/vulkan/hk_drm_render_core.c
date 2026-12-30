/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_drm_render_core.h"

#include <assert.h>
#include <string.h>

#define HK_DRM_GPU_VA_LIMIT (UINT64_C(1) << 48)

static bool
hk_drm_ranges_overlap(const void *a, size_t a_size,
                      const void *b, size_t b_size)
{
   if (!a || !b || !a_size || !b_size)
      return false;

   const uintptr_t a_start = (uintptr_t)a;
   const uintptr_t b_start = (uintptr_t)b;
   if (a_start == b_start)
      return true;
   if (a_start < b_start)
      return b_start - a_start < a_size;
   return a_start - b_start < b_size;
}

static bool
hk_drm_attachment_span_valid(uint64_t pointer, uint64_t size)
{
   return pointer && size && pointer < HK_DRM_GPU_VA_LIMIT &&
          size <= HK_DRM_GPU_VA_LIMIT - pointer;
}

static uint32_t
low32(uint64_t value)
{
   return (uint32_t)value;
}

static uint32_t
high32(uint64_t value)
{
   return (uint32_t)(value >> 32);
}

static bool
hk_drm_g17p_has_zls_storage(uint64_t depth_base, uint64_t depth_meta,
                            uint64_t stencil_base, uint64_t stencil_meta)
{
   return (depth_base | depth_meta | stencil_base | stencil_meta) != 0;
}

uint32_t
hk_drm_g17p_zls_pixels(uint32_t width, uint32_t height,
                       uint64_t depth_base, uint64_t depth_meta,
                       uint64_t stencil_base, uint64_t stencil_meta)
{
   /* Native G17P keeps ISP_ZLS_PIXELS zero when there is no depth/stencil
    * storage.  Zero is a special inactive encoding, not minus-one 1x1. */
   if (!hk_drm_g17p_has_zls_storage(depth_base, depth_meta, stencil_base,
                                    stencil_meta))
      return 0;

   if (width == 0 || width > 0x8000u || height == 0 || height > 0x8000u)
      return 0;

   return (width - 1u) | ((height - 1u) << 15);
}

uint32_t
hk_drm_m5_zls_pixels(uint32_t width, uint32_t height,
                     uint64_t depth_base, uint64_t depth_meta,
                     uint64_t stencil_base, uint64_t stencil_meta)
{
   if (!hk_drm_g17p_has_zls_storage(depth_base, depth_meta, stencil_base,
                                    stencil_meta))
      return 0;

   if (width == 0 || width > 0x10000u || height == 0 || height > 0x10000u)
      return 0;

   return (width - 1u) | ((height - 1u) << 16);
}

uint32_t
hk_drm_g17p_depth_clear(uint32_t depth_clear,
                        uint64_t depth_base, uint64_t depth_meta,
                        uint64_t stencil_base, uint64_t stencil_meta)
{
   return hk_drm_g17p_has_zls_storage(depth_base, depth_meta, stencil_base,
                                      stencil_meta)
             ? depth_clear
             : UINT32_C(0x3f800000);
}

void
hk_drm_render_resource_specs_pack(
   const struct hk_drm_render_resource_specs *specs,
   struct drm_asahi_cmd_render *cmd)
{
   if (!specs || !cmd)
      return;

   const struct hk_drm_render_resource_specs in = *specs;

   cmd->bg.rsrc_spec = low32(in.bg);
   cmd->eot.rsrc_spec = low32(in.eot);
   cmd->partial_bg.rsrc_spec = low32(in.partial_bg);
   cmd->partial_eot.rsrc_spec = low32(in.partial_eot);

   cmd->bg_eot_rsrc_spec_hi = high32(in.eot);
   cmd->bg_eot_partial_rsrc_spec_hi = high32(in.partial_eot);
   cmd->bg_rsrc_spec_hi = high32(in.bg);
   cmd->bg_partial_rsrc_spec_hi = high32(in.partial_bg);

   const uint32_t high = cmd->bg_eot_rsrc_spec_hi |
                         cmd->bg_eot_partial_rsrc_spec_hi |
                         cmd->bg_rsrc_spec_hi | cmd->bg_partial_rsrc_spec_hi;
   if (high)
      cmd->flags |= DRM_ASAHI_RENDER_RSRC_SPEC_HI;
   else
      cmd->flags &= ~DRM_ASAHI_RENDER_RSRC_SPEC_HI;
}

unsigned
hk_drm_submit_command_limit(bool batch_enabled, uint32_t kernel_limit)
{
   const unsigned userspace_limit = batch_enabled ? 64 : 1;

   if (kernel_limit == 0)
      return 1;

   return userspace_limit < kernel_limit ? userspace_limit : kernel_limit;
}

uint16_t
hk_drm_render_command_size(bool native, bool exact_prior)
{
   if (exact_prior)
      return sizeof(struct drm_asahi_cmd_render_with_prior);

   /* Legacy kernels consume only the fields they know, without skipping an
    * appended tail. Even zero resource-specifier high words would then be
    * parsed as another command. Keep their original packet boundary. The
    * native path's USC window sits at 2^40, so it always needs the high
    * words. */
   return native ? sizeof(struct drm_asahi_cmd_render)
                 : offsetof(struct drm_asahi_cmd_render, bg_eot_rsrc_spec_hi);
}

bool
hk_drm_compute_command_g18_pack_priors(
   uint64_t kernel_features, const struct drm_asahi_cmd_compute *base,
   uint64_t prior_vdm, uint64_t prior_cdm,
   const struct drm_asahi_g18_compute_resources *resources,
   struct drm_asahi_cmd_compute_g18 *out, uint16_t *size_out)
{
   if (!(kernel_features & DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES) || !base ||
       !out || !size_out ||
       hk_drm_ranges_overlap(out, sizeof(*out), size_out, sizeof(*size_out)))
      return false;

   struct drm_asahi_cmd_compute_g18 staged;
   memset(&staged, 0, sizeof(staged));
   staged.base.legacy = *base;
   staged.base.legacy.flags |= DRM_ASAHI_COMPUTE_G18_RESOURCES;
   if (kernel_features & DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS) {
      staged.base.prior_vdm = prior_vdm;
      staged.base.prior_cdm = prior_cdm;
   }
   if (resources)
      staged.resources = *resources;
   if (!staged.resources.version)
      staged.resources.version = 1;

   *out = staged;
   *size_out = sizeof(*out);
   return true;
}

bool
hk_drm_compute_command_g18_pack(
   uint64_t kernel_features, const struct drm_asahi_cmd_compute *base,
   const struct drm_asahi_g18_compute_resources *resources,
   struct drm_asahi_cmd_compute_g18 *out, uint16_t *size_out)
{
   return hk_drm_compute_command_g18_pack_priors(kernel_features, base, 0, 0,
                                                 resources, out, size_out);
}

static bool
hk_drm_g18_render_stage_valid(uint32_t registers_16, uint32_t scratch_bytes,
                              uint32_t staging_16)
{
   return registers_16 >= 1u && registers_16 <= 256u &&
          (scratch_bytes & 15u) == 0u &&
          scratch_bytes <= (uint32_t)UINT16_MAX * 4u &&
          staging_16 <= UINT16_MAX;
}

bool
hk_drm_render_command_g18_pack_priors(
   uint64_t kernel_features, const struct drm_asahi_cmd_render *base,
   uint64_t prior_vdm, uint64_t prior_cdm,
   const struct drm_asahi_g18_render_resources *resources,
   struct drm_asahi_cmd_render_g18 *out, uint16_t *size_out)
{
   if (!(kernel_features & DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH) || !base ||
       !resources || !out || !size_out ||
       hk_drm_ranges_overlap(out, sizeof(*out), size_out, sizeof(*size_out)))
      return false;

   const bool wide =
      (kernel_features & DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH_WIDE) != 0;
   if (wide) {
      const bool samples_ok =
         base->samples == 1u || base->samples == 2u || base->samples == 4u;
      const bool utile_ok =
         (base->utile_width_px == 16u && base->utile_height_px == 16u) ||
         (base->utile_width_px == 32u && base->utile_height_px == 16u) ||
         (base->utile_width_px == 32u && base->utile_height_px == 32u);
      const uint32_t eff_sample_size_B =
         base->sample_size_B ? base->sample_size_B : 8u;
      const uint64_t tile_bytes = (uint64_t)base->utile_width_px *
                                  base->utile_height_px * base->samples *
                                  eff_sample_size_B;
      const uint64_t max_tile_bytes = base->samples > 1u ? 98304u : 131072u;
      if (!samples_ok || base->layers == 0u || !utile_ok ||
          tile_bytes > max_tile_bytes)
         return false;
   } else {
      if (base->samples != 1u || base->layers != 1u ||
          base->utile_width_px != 32u || base->utile_height_px != 32u ||
          (base->sample_size_B != 0u && base->sample_size_B != 8u))
         return false;
   }

   struct drm_asahi_g18_render_resources res = *resources;
   if (!res.version)
      res.version = 1u;
   if (res.version != 1u || res.flags != 3u)
      return false;
   if (!hk_drm_g18_render_stage_valid(res.vertex_registers_16,
                                      res.vertex_scratch_bytes,
                                      res.vertex_staging_16) ||
       !hk_drm_g18_render_stage_valid(res.fragment_registers_16,
                                      res.fragment_scratch_bytes,
                                      res.fragment_staging_16) ||
       (res.vertex_scratch_bytes == 0u && res.fragment_scratch_bytes == 0u))
      return false;
   for (unsigned i = 0; i < 4u; ++i) {
      if (res.tile_registers_16[i] == 0u) {
         if (res.tile_staging_16[i] != 0u)
            return false;
      } else if (!hk_drm_g18_render_stage_valid(res.tile_registers_16[i], 0u,
                                                res.tile_staging_16[i])) {
         return false;
      }
      if (res.reserved[i] != 0u)
         return false;
   }

   struct drm_asahi_cmd_render_g18 staged;
   memset(&staged, 0, sizeof(staged));
   staged.legacy.legacy.legacy = *base;
   /* Colour-free renders (attachmentless, transform-feedback, depth-only)
    * publish Apple's 8-byte SPECLM spelling; promote sample_size_B to 8 so
    * the kernel's one-page tile-storage plan matches. */
   if (staged.legacy.legacy.legacy.sample_size_B == 0u)
      staged.legacy.legacy.legacy.sample_size_B = 8u;
   staged.legacy.legacy.legacy.flags |= DRM_ASAHI_RENDER_G18_RESOURCES;
   if (kernel_features & DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS) {
      staged.legacy.legacy.prior_vdm = prior_vdm;
      staged.legacy.legacy.prior_cdm = prior_cdm;
   }
   staged.resources = res;

   *out = staged;
   *size_out = sizeof(*out);
   return true;
}

bool
hk_drm_render_command_g18_pack_staged(
   uint64_t kernel_features, const struct drm_asahi_cmd_render *base,
   uint64_t prior_vdm, uint64_t prior_cdm,
   const struct drm_asahi_g18_render_resources *resources,
   const struct drm_asahi_render_stage_prefixes *stage_prefixes,
   struct agx_drm_cmd_render_g18_staged *out, uint16_t *size_out)
{
   if (!stage_prefixes || !out || !size_out ||
       hk_drm_ranges_overlap(out, sizeof(*out), size_out, sizeof(*size_out)))
      return false;

   if (!(kernel_features & DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS) ||
       !(kernel_features & (DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES |
                            DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2)))
      return false;

   if (stage_prefixes->reserved0 || stage_prefixes->reserved1 ||
       stage_prefixes->reserved2 || stage_prefixes->reserved3)
      return false;

   struct agx_drm_cmd_render_g18_staged staged;
   memset(&staged, 0, sizeof(staged));
   uint16_t base_size = 0;
   if (!hk_drm_render_command_g18_pack_priors(kernel_features, base, prior_vdm,
                                              prior_cdm, resources, &staged.g18,
                                              &base_size))
      return false;

   staged.g18.legacy.legacy.legacy.flags |= DRM_ASAHI_RENDER_STAGE_PREFIXES;
   staged.stage_prefixes = *stage_prefixes;
   *out = staged;
   *size_out = sizeof(*out);
   return true;
}

bool
hk_drm_render_command_g18_pack(
   uint64_t kernel_features, const struct drm_asahi_cmd_render *base,
   const struct drm_asahi_g18_render_resources *resources,
   struct drm_asahi_cmd_render_g18 *out, uint16_t *size_out)
{
   return hk_drm_render_command_g18_pack_priors(kernel_features, base, 0, 0,
                                                resources, out, size_out);
}

void
hk_drm_attachment_set_init(struct hk_drm_attachment_set *set)
{
   if (!set)
      return;

   set->count = 0;
   set->complete = true;
   set->overflowed = false;
}

bool
hk_drm_attachment_set_add(struct hk_drm_attachment_set *set,
                          uint64_t pointer, uint64_t size)
{
   if (!set)
      return false;

   if (set->count > HK_DRM_MAX_FRAGMENT_ATTACHMENTS) {
      set->count = HK_DRM_MAX_FRAGMENT_ATTACHMENTS;
      set->complete = false;
      set->overflowed = true;
      return false;
   }

   if (!hk_drm_attachment_span_valid(pointer, size)) {
      set->complete = false;
      set->overflowed = true;
      return false;
   }

   uint64_t start = pointer;
   uint64_t end = pointer + size;
   const uint32_t count = set->count;

   /* Validate every existing span before mutating set->list so a corrupted
    * later entry fails atomically, and locate the first overlapping or
    * adjacent range in the same read-only pass. */
   uint32_t first_hit = count;
   for (uint32_t i = 0; i < count; ++i) {
      const uint64_t current_start = set->list[i].pointer;
      const uint64_t current_size = set->list[i].size;
      if (!hk_drm_attachment_span_valid(current_start, current_size)) {
         set->complete = false;
         set->overflowed = true;
         return false;
      }

      if (first_hit == count) {
         const uint64_t current_end = current_start + current_size;
         if (!(end < current_start || current_end < start))
            first_hit = i;
      }
   }

   /* Fast path: disjoint span appends directly in-place without staging. */
   if (first_hit == count) {
      if (count >= HK_DRM_MAX_FRAGMENT_ATTACHMENTS) {
         set->complete = false;
         set->overflowed = true;
         return false;
      }

      set->list[count] = (struct drm_asahi_attachment){
         .pointer = start,
         .size = size,
      };
      set->count = count + 1;
      return true;
   }

   /* Coalesce duplicate, overlapping, and adjacent spans in-place. All
    * existing entries were validated above, so updating set->list cannot
    * fail mid-merge. */
   {
      const uint64_t hit_start = set->list[first_hit].pointer;
      const uint64_t hit_end = hit_start + set->list[first_hit].size;
      start = start < hit_start ? start : hit_start;
      end = end > hit_end ? end : hit_end;
   }

   uint32_t new_count = count;
   for (uint32_t i = first_hit + 1; i < new_count;) {
      const uint64_t current_start = set->list[i].pointer;
      const uint64_t current_end = current_start + set->list[i].size;
      if (end < current_start || current_end < start) {
         i++;
         continue;
      }

      start = start < current_start ? start : current_start;
      end = end > current_end ? end : current_end;
      set->list[i] = set->list[--new_count];
   }

   set->list[first_hit] = (struct drm_asahi_attachment){
      .pointer = start,
      .size = end - start,
   };
   set->count = new_count;
   return true;
}

/* A set built by hk_drm_attachment_set_add has disjoint, non-adjacent
 * ranges, in no particular order. Bridge the smallest gaps first. Each
 * merge removes just one gap, so this covers the fewest extra bytes for
 * the given slot count. Never modify a recorded command on submission.
 */
void
hk_drm_attachment_cover(const struct hk_drm_attachment_set *set,
                        uint32_t limit, void *dst)
{
   struct drm_asahi_attachment spans[HK_DRM_MAX_FRAGMENT_ATTACHMENTS];
   assert(limit && limit < set->count &&
          set->count <= HK_DRM_MAX_FRAGMENT_ATTACHMENTS);

   for (uint32_t i = 0; i < set->count; ++i) {
      uint32_t j = i;
      while (j && spans[j - 1].pointer > set->list[i].pointer) {
         spans[j] = spans[j - 1];
         --j;
      }
      spans[j] = set->list[i];
   }

   for (uint32_t n = set->count; n > limit; --n) {
      uint32_t best = 1;
      uint64_t smallest = UINT64_MAX;
      for (uint32_t i = 1; i < n; ++i) {
         const uint64_t gap =
            spans[i].pointer - (spans[i - 1].pointer + spans[i - 1].size);
         if (gap < smallest) {
            best = i;
            smallest = gap;
         }
      }

      spans[best - 1].size =
         spans[best].pointer + spans[best].size - spans[best - 1].pointer;
      memmove(&spans[best], &spans[best + 1], (n - best - 1) * sizeof(spans[0]));
   }

   memcpy(dst, spans, limit * sizeof(spans[0]));
}

bool
hk_drm_attachment_set_can_add(const struct hk_drm_attachment_set *set,
                              const struct drm_asahi_attachment *attachments,
                              uint32_t count, uint32_t limit)
{
   if (!set || set->count > HK_DRM_MAX_FRAGMENT_ATTACHMENTS ||
       (count && !attachments))
      return false;

   if (!count) {
      for (uint32_t i = 0; i < set->count; ++i) {
         if (!hk_drm_attachment_span_valid(set->list[i].pointer,
                                           set->list[i].size))
            return false;
      }
      return set->count <= limit;
   }

   struct hk_drm_attachment_set trial;
   trial.count = set->count;
   trial.complete = set->complete;
   trial.overflowed = set->overflowed;
   if (trial.count)
      memcpy(trial.list, set->list, (size_t)trial.count * sizeof(trial.list[0]));
   for (uint32_t i = 0; i < trial.count; ++i) {
      if (!hk_drm_attachment_span_valid(trial.list[i].pointer,
                                        trial.list[i].size))
         return false;
   }
   for (uint32_t i = 0; i < count; ++i) {
      if (!attachments[i].pointer || !attachments[i].size)
         continue;
      if (!hk_drm_attachment_set_add(&trial, attachments[i].pointer,
                                     attachments[i].size))
         return false;
   }
   return trial.count <= limit;
}

static bool
hk_drm_command_is_attachment(uint16_t type)
{
   return type == DRM_ASAHI_SET_VERTEX_ATTACHMENTS ||
          type == DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS ||
          type == DRM_ASAHI_SET_COMPUTE_ATTACHMENTS;
}

bool
hk_drm_next_command_span(const void *cmdbuf, size_t cmdbuf_size,
                         size_t start_offset, unsigned hardware_limit,
                         struct hk_drm_command_span *span)
{
   if (!cmdbuf || !span || !hardware_limit || start_offset > cmdbuf_size)
      return false;

   const struct hk_drm_command_span empty = {
      .end_offset = start_offset,
      .first_hardware_offset = SIZE_MAX,
   };
   struct hk_drm_command_span result = empty;
   const uint8_t *bytes = cmdbuf;
   size_t offset = start_offset;
   while (result.hardware_count < hardware_limit) {
      if (cmdbuf_size - offset < sizeof(struct drm_asahi_cmd_header)) {
         *span = empty;
         return false;
      }

      struct drm_asahi_cmd_header header;
      memcpy(&header, bytes + offset, sizeof(header));
      const size_t remaining = cmdbuf_size - offset - sizeof(header);
      if (header.size > remaining) {
         *span = empty;
         return false;
      }
      const size_t command_size = sizeof(header) + (size_t)header.size;

      const bool render = header.cmd_type == DRM_ASAHI_CMD_RENDER;
      const bool compute = header.cmd_type == DRM_ASAHI_CMD_COMPUTE;
      if (render || compute) {
         if (result.first_hardware_offset == SIZE_MAX)
            result.first_hardware_offset = offset;
         result.hardware_count++;
         result.render_count += render;
         result.compute_count += compute;
      } else if (hk_drm_command_is_attachment(header.cmd_type)) {
         if (header.vdm_barrier != DRM_ASAHI_BARRIER_NONE ||
             header.cdm_barrier != DRM_ASAHI_BARRIER_NONE ||
             header.size % sizeof(struct drm_asahi_attachment) != 0) {
            *span = empty;
            return false;
         }
      } else if (header.cmd_type == DRM_ASAHI_SET_RENDER_RESOURCES) {
         if (header.vdm_barrier != DRM_ASAHI_BARRIER_NONE ||
             header.cdm_barrier != DRM_ASAHI_BARRIER_NONE ||
             header.size % sizeof(struct drm_asahi_render_program) != 0) {
            *span = empty;
            return false;
         }
      } else if (header.cmd_type == DRM_ASAHI_SET_RENDER_RESOURCES_V2) {
         if (header.vdm_barrier != DRM_ASAHI_BARRIER_NONE ||
             header.cdm_barrier != DRM_ASAHI_BARRIER_NONE ||
             header.size % sizeof(struct drm_asahi_render_program_v2) != 0) {
            *span = empty;
            return false;
         }
      } else if (header.cmd_type == DRM_ASAHI_SET_COMPUTE_RESOURCES) {
         if (header.vdm_barrier != DRM_ASAHI_BARRIER_NONE ||
             header.cdm_barrier != DRM_ASAHI_BARRIER_NONE ||
             header.size % sizeof(struct drm_asahi_compute_program) != 0) {
            *span = empty;
            return false;
         }
      } else {
         *span = empty;
         return false;
      }

      offset += command_size;
   }

   result.end_offset = offset;
   *span = result;
   return true;
}
