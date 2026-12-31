/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "aurora/lib/agx3b_compression.h"
#include "aurora/lib/agx_native_descriptor.h"
#include "drm-uapi/drm_fourcc.h"

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/* Gallium-specific descriptor constants, sampler bank layout, and thin
 * adapters over src/aurora/lib/agx_native_descriptor.h.
 */
#define AGX_GALLIUM_DESCRIPTOR_AGX2_SIZE AGX_NATIVE_DESCRIPTOR_AGX2_SIZE
#define AGX_GALLIUM_DESCRIPTOR_AGX3_SIZE AGX_NATIVE_DESCRIPTOR_AGX3_SIZE
#define AGX_GALLIUM_DESCRIPTOR_MAX_SIZE  AGX_NATIVE_DESCRIPTOR_MAX_SIZE
#define AGX_GALLIUM_SAMPLER_AGX3_SIZE    AGX_NATIVE_SAMPLER_AGX3_SIZE
#define AGX_GALLIUM_G17P_API_SAMPLERS    32u

/* Custom borders are implemented like Honeykrisp: the ordinary API sampler
 * bank clamps to one and a second bank clamps to zero. The shader combines
 * those samples with the exact API border colour. */
#define AGX_GALLIUM_G17P_CUSTOM_BORDER_BASE \
   (1u + AGX_GALLIUM_G17P_API_SAMPLERS)

/* LOD queries cannot carry the software bias used by ordinary samples.
 * Their private sampler bank keeps the API bias in the native descriptor. */
#define AGX_GALLIUM_G17P_QUERY_LOD_BASE \
   (AGX_GALLIUM_G17P_CUSTOM_BORDER_BASE + AGX_GALLIUM_G17P_API_SAMPLERS)

/* Shadow gathers need an unfiltered border mask, independent of the depth
 * comparison. The zero companion is already non-comparing; this is its
 * clamp-to-one partner. Keep the ordinary comparison sampler unchanged. */
#define AGX_GALLIUM_G17P_BORDER_NONCOMPARE_BASE \
   (AGX_GALLIUM_G17P_QUERY_LOD_BASE + AGX_GALLIUM_G17P_API_SAMPLERS)

/* HAL200's immediate sampler operand names native slots 0..15. Gallium keeps
 * slot zero for texel fetch, leaving API samplers 0..14 directly encodable.
 * Later API samplers use an indirect native-table index instead. */
#define AGX_GALLIUM_G17P_IMMEDIATE_API_SAMPLERS 15u

#define agx_gallium_texture_descriptor agx_native_texture_descriptor
#define agx_gallium_pbe_descriptor     agx_native_pbe_descriptor
#define agx_gallium_sampler_descriptor agx_native_sampler_descriptor
#define agx_gallium_native_sampler     agx_native_sampler_state

struct agx_gallium_storage_descriptor_layout {
   uint8_t texture;
   uint8_t pbe;
   uint8_t stride;
};

static inline bool
agx_gallium_descriptor_generation_is_agx2(
   enum agx_descriptor_generation generation)
{
   return agx_descriptor_generation_is_agx2(generation);
}

static inline bool
agx_gallium_descriptor_generation_is_agx3(
   enum agx_descriptor_generation generation)
{
   return agx_descriptor_generation_is_agx3(generation);
}

static inline unsigned
agx_gallium_texture_descriptor_size(enum agx_descriptor_generation generation)
{
   return agx_texture_descriptor_size(generation);
}

static inline unsigned
agx_gallium_pbe_descriptor_size(enum agx_descriptor_generation generation)
{
   return agx_pbe_descriptor_size(generation);
}

static inline struct agx_gallium_storage_descriptor_layout
agx_gallium_storage_descriptor_layout(
   enum agx_descriptor_generation generation)
{
   const struct agx_storage_descriptor_layout base =
      agx_storage_descriptor_layout(generation);

   return (struct agx_gallium_storage_descriptor_layout){
      .texture = base.texture,
      .pbe = base.pbe,
      .stride = base.stride,
   };
}

static inline bool
agx_gallium_native_texture_supported(enum agx_descriptor_generation generation,
                                     bool multisampled,
                                     unsigned buffer_tail_offset)
{
   return agx_native_texture_supported(generation, multisampled,
                                       buffer_tail_offset);
}

static inline bool
agx_gallium_native_texture_sample_count_representable(
   enum agx_descriptor_generation generation, unsigned samples)
{
   return agx_native_texture_sample_count_representable(generation, samples);
}

/* Whether the generation has any recovered PBE descriptor encoding at all.
 *
 * This is a generation predicate, not a per-image one.  AGX3's recovered PBE
 * geometry is a bounded subset -- non-sparse 2D (on Gen9 also arrays, 3D,
 * mips and multisample, and the GPU-tiled compressed single-layer 2D and
 * 2x/4x multisample 2D packets) with no software addressing sideband -- and
 * that subset is enforced per descriptor by agx_gallium_pack_native_pbe(),
 * which fails closed for anything outside it.  Gallium still feeds AGX2
 * sideband state (image atomics, EMRT, spilled render targets) through the
 * same packet, so those images are refused rather than silently encoded with
 * the bits dropped.
 */
static inline bool
agx_gallium_native_pbe_supported(enum agx_descriptor_generation generation)
{
   return agx_native_pbe_hardware_supported(generation);
}

/* Whether Gallium supports the unrestricted AGX2 shared compression path
 * (including Interchange tiling, depth/stencil, and the AGX2 24+24-byte
 * libagx_decompress ABI).
 *
 * Gen9 (AGX3B: G15/G16/G17P) and M5 (AGX3C) support in-place decompression via
 * libagx_agx3_decompress for single-sample 2D AIL_TILING_GPU colour images
 * (admitted through agx_g17p_shared_compression_allowed() and marked
 * renderable in agx_gallium_dmabuf_modifier_external_only()), while private
 * images still reallocate uncompressed via agx_decompress() when spilled or
 * bound as shader images, and G18G keeps imported GPU_TILED_COMPRESSED images
 * sample-only (external).
 */
static inline bool
agx_gallium_shared_compression_supported(
   enum agx_descriptor_generation generation)
{
   return agx_descriptor_generation_is_agx2(generation);
}

/* Classify the three border colours represented directly by every native AGX
 * sampler generation. Returns false for colours that require shader-backed
 * custom-border emulation. */
bool agx_gallium_classify_standard_border(const uint32_t color[4], bool integer,
                                          enum agx_border_colour *out);

static inline bool
agx_gallium_pack_native_texture(enum agx_descriptor_generation generation,
                                struct agx_gallium_texture_descriptor *out,
                                const struct AGX_TEXTURE *semantic)
{
   return agx_pack_native_texture(generation, out, semantic);
}

/* Pack a native AGX3 per-stage sampler table entry (32-byte element). */
static inline bool
agx_gallium_pack_native_sampler(enum agx_chip chip,
                                struct agx_gallium_sampler_descriptor *out,
                                const struct agx_gallium_native_sampler *state)
{
   if (!out)
      return false;

   if (!agx_chip_native_agx3(chip) ||
       agx_chip_sampler_heap_element_size(chip) != sizeof(*out)) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   return agx_pack_native_sampler(chip, out, state);
}

/* Exact sampler zero used by native AGX3 texture.read()/texel-fetch paths. */
static inline bool
agx_gallium_pack_g17p_txf_sampler(enum agx_chip chip,
                                  struct agx_gallium_sampler_descriptor *out)
{
   if (!out)
      return false;

   if (agx_chip_sampler_heap_element_size(chip) != sizeof(*out)) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   return agx_pack_native_txf_sampler(chip, out);
}
/* Whether Gallium can render to a compressed 2D RGB Interchange image.
 *
 * Compositors render straight into an Interchange scanout buffer when the
 * display and the driver both list the modifier, so every chip listed here
 * needs a PBE for it. agx_pack_native_pbe() packs single-sample 2D compressed
 * Interchange targets for Gen9 and Gen10, matching Borealis's shared
 * agx_interchange_modifier_supported() rule.
 */
static inline bool
agx_gallium_interchange_supported(enum agx_chip chip, enum pipe_format format)
{
   return agx_interchange_modifier_supported(chip, format);
}

/* agx_dmabuf_modifier_supported(), limited to what Gallium can render to. */
static inline bool
agx_gallium_dmabuf_modifier_supported(enum agx_chip chip, bool nocompress,
                                      uint64_t modifier,
                                      enum pipe_format format)
{
   if (modifier == DRM_FORMAT_MOD_APPLE_INTERCHANGE &&
       !agx_gallium_interchange_supported(chip, format))
      return false;

   return agx_dmabuf_modifier_supported(chip, nocompress, modifier, format);
}

/* Whether Gallium decompresses the shared GPU-tiled compressed colour images of
 * an AGX3 chip in place, with libagx_agx3_decompress. Without that they can only
 * be sampled: a feedback loop, a spilled render target or a writable image needs
 * them uncompressed, and a shared BO cannot be replaced.
 *
 * G18G has the image layout of M5, but its kernel has to be told that a compute
 * command samples a texture, and the launch of a precompiled kernel does not say
 * so there (agx_cdm_dispatch::texture_state).
 */
static inline bool
agx_gallium_shared_color_decompress_supported(enum agx_chip chip)
{
   return agx_chip_gen9_color_compression(chip) || agx_chip_g17_m5(chip);
}

/* Whether an imported dma-buf with `modifier` and `format` is restricted to
 * GL_TEXTURE_EXTERNAL_OES (sample-only) on this chip.
 *
 * AGX2 supports in-place decompression for all compressed formats.
 * Gen9 (AGX3B: G15/G16/G17P) and M5 (AGX3C) support in-place decompression via
 * libagx_agx3_decompress for single-sample 2D GPU_TILED_COMPRESSED colour
 * formats (agx_g17p_compression_color_format()), so those formats are
 * renderable (external_only = false); formats outside that set stay
 * external-only. G18G (AGX3D) has no wired Gallium in-place decompression and
 * keeps GPU_TILED_COMPRESSED external-only.
 *
 * DRM_FORMAT_MOD_APPLE_INTERCHANGE intentionally stays renderable
 * (external_only = false): Wayland compositors (wlroots, Aquamarine/Hyprland,
 * KWin, Smithay) exclude external-only modifiers from their scanout
 * render-target lists and render their desktop into GBM scanout BOs imported
 * as EGLImage FBOs. A single-sample 4-byte interchange target cannot spill
 * on AGX3, and Gallium refuses to reallocate shared compressed Interchange
 * resources in agx_decompress(), failing closed on feedback loops,
 * incompatible views, and writable shader images instead of swapping the
 * shared BO.
 */
static inline bool
agx_gallium_dmabuf_modifier_external_only(enum agx_chip chip, uint64_t modifier,
                                          enum pipe_format format)
{
   if (modifier != DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED)
      return false;

   if (agx_gallium_shared_compression_supported(
          agx_chip_descriptor_generation(chip)))
      return false;

   return !agx_gallium_shared_color_decompress_supported(chip) ||
          !agx_g17p_compression_color_format(format);
}


/* Convert a Gallium API sampler slot to the index in the per-stage HAL200
 * table. This is deliberately not the legacy global-heap 28+index handle. */
bool agx_gallium_g17p_sampler_handle(enum agx_chip chip, unsigned api_sampler,
                                     uint16_t *native_handle);

bool agx_gallium_g17p_custom_border_handle(enum agx_chip chip,
                                           unsigned api_sampler,
                                           uint16_t *native_handle);

static inline bool
agx_gallium_set_null_native_texture(enum agx_descriptor_generation generation,
                                    struct agx_gallium_texture_descriptor *out)
{
   return agx_set_null_native_texture(generation, out);
}

static inline bool
agx_gallium_pack_native_pbe(enum agx_descriptor_generation generation,
                            struct agx_gallium_pbe_descriptor *out,
                            const struct AGX_PBE *semantic)
{
   return agx_pack_native_pbe(generation, out, semantic);
}

static inline bool
agx_gallium_set_null_native_pbe(enum agx_descriptor_generation generation,
                                struct agx_gallium_pbe_descriptor *out)
{
   return agx_set_null_native_pbe(generation, out);
}
