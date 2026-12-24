/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "compiler/libcl/libcl.h"

/*
 * VK_EXT_device_generated_commands records one ordinary indirect draw or
 * dispatch per sequence. The state its tokens set lives in the root descriptor
 * table every one of them uploads, so a kernel that runs ahead of the first
 * sequence copies the tokens from the indirect buffer into those tables.
 *
 * Everything here is shared by the driver, the kernels and the unit tests.
 */

#define LIBAGX_DGC_PUSH_DWORDS 64
#define LIBAGX_DGC_MAX_ATTRIBS 32

/* Push constant dwords that hold the sequence index rather than a token. */
#define LIBAGX_DGC_SEQUENCE_INDEX 0xffffu

/* AGX_ABI_VBO_BASE_STRIDE_SHIFT */
#define LIBAGX_DGC_BASE_STRIDE_SHIFT 48

/* Values of the index type token (VkIndexType and DXGI_FORMAT). */
#define LIBAGX_DGC_VK_INDEX_UINT16 0u
#define LIBAGX_DGC_VK_INDEX_UINT32 1u
#define LIBAGX_DGC_VK_INDEX_UINT8  1000265000u
#define LIBAGX_DGC_DXGI_R32_UINT   42u
#define LIBAGX_DGC_DXGI_R16_UINT   57u
#define LIBAGX_DGC_DXGI_R8_UINT    62u

/* A root descriptor table to patch for one sequence. Unused entries are zero. */
struct libagx_dgc_root {
   uint64_t address;
   uint32_t size_B;
   uint32_t sequence;
};
static_assert(sizeof(struct libagx_dgc_root) == 16,
              "generated command root host/device ABI");

struct libagx_dgc_push {
   uint16_t dst_dw;
   /* Dword within the sequence, or LIBAGX_DGC_SEQUENCE_INDEX. */
   uint16_t src_dw;
};

struct libagx_dgc_attrib {
   /* Dword of the vertex buffer token within the sequence. */
   uint16_t src_dw;
   uint8_t slot;
   uint8_t interchange_shift;
   uint16_t elsize_B;
   uint16_t _pad;
   uint32_t offset_B;
};
static_assert(sizeof(struct libagx_dgc_attrib) == 12,
              "generated command attribute host/device ABI");

struct libagx_dgc_desc {
   /* The indirect buffer. */
   uint64_t sequences;
   /* Address of the sequence count, or 0. */
   uint64_t count;
   uint64_t zero_page;
   uint32_t stride_B;

   /* Byte offsets within the root descriptor table. */
   uint32_t push_offset_B;
   uint32_t attrib_base_offset_B;
   uint32_t attrib_clamp_offset_B;
   uint32_t attrib_stride_offset_B;

   uint32_t push_count;
   uint32_t attrib_count;

   /* The vertex shader has a prolog, which takes strides from the bases
    * (agx_velem_key::stride_in_base). */
   uint32_t stride_in_base;
   uint32_t _pad[2];

   struct libagx_dgc_push push[LIBAGX_DGC_PUSH_DWORDS];
   struct libagx_dgc_attrib attribs[LIBAGX_DGC_MAX_ATTRIBS];
};
static_assert(sizeof(struct libagx_dgc_desc) == 64 + 256 + 384,
              "generated command descriptor host/device ABI");

/* The indirect buffer only guarantees dword alignment. */
static inline uint64_t
libagx_dgc_load_u64(CONST uint32_t *p)
{
   return (uint64_t)p[0] | ((uint64_t)p[1] << 32);
}

/*
 * The vertex input state of one attribute, as agx_calculate_vbo_clamp()
 * defines it: a binding too small for even one element reads the zero page.
 */
static inline uint32_t
libagx_vbo_clamp(uint64_t vbuf, uint32_t elsize_B, uint32_t size_B,
                 uint32_t stride_B, uint32_t offset_B, uint64_t zero_page,
                 uint64_t *base)
{
   const uint64_t subtracted_B = (uint64_t)offset_B + elsize_B;

   if (!vbuf || size_B < subtracted_B) {
      *base = zero_page;
      return 0;
   }

   *base = vbuf + offset_B;
   return stride_B ? (uint32_t)((size_B - subtracted_B) / stride_B)
                   : 0xffffffffu;
}

static inline bool
libagx_dgc_field_fits(uint32_t offset_B, uint32_t size_B, uint32_t root_size_B)
{
   return offset_B <= root_size_B && size_B <= root_size_B - offset_B;
}

static inline void
libagx_dgc_patch_table(CONST struct libagx_dgc_desc *desc,
                       CONST uint32_t *sequence, uint32_t index,
                       uint64_t table, uint32_t root_size_B)
{
   for (uint32_t i = 0; i < desc->push_count; ++i) {
      const uint32_t src_dw = desc->push[i].src_dw;
      const uint32_t dst_B = desc->push_offset_B + desc->push[i].dst_dw * 4u;
      if (!libagx_dgc_field_fits(dst_B, 4, root_size_B))
         continue;

      GLOBAL uint32_t *dst = (GLOBAL uint32_t *)(uintptr_t)(table + dst_B);
      *dst = src_dw == LIBAGX_DGC_SEQUENCE_INDEX ? index : sequence[src_dw];
   }

   for (uint32_t i = 0; i < desc->attrib_count; ++i) {
      const uint32_t slot = desc->attribs[i].slot;
      CONST uint32_t *token = sequence + desc->attribs[i].src_dw;

      /* VkBindVertexBufferIndirectCommandEXT */
      const uint32_t stride_B = token[3];
      uint64_t base;
      const uint32_t clamp = libagx_vbo_clamp(
         libagx_dgc_load_u64(token), desc->attribs[i].elsize_B, token[2],
         stride_B, desc->attribs[i].offset_B, desc->zero_page, &base);
      const uint32_t stride = stride_B >> desc->attribs[i].interchange_shift;

      if (desc->stride_in_base)
         base |= (uint64_t)stride << LIBAGX_DGC_BASE_STRIDE_SHIFT;

      const uint32_t base_B = desc->attrib_base_offset_B + slot * 8u;
      const uint32_t clamp_B = desc->attrib_clamp_offset_B + slot * 4u;
      const uint32_t stride_dst_B = desc->attrib_stride_offset_B + slot * 4u;

      if (libagx_dgc_field_fits(base_B, 8, root_size_B)) {
         GLOBAL uint32_t *dst = (GLOBAL uint32_t *)(uintptr_t)(table + base_B);
         dst[0] = (uint32_t)base;
         dst[1] = (uint32_t)(base >> 32);
      }
      if (libagx_dgc_field_fits(clamp_B, 4, root_size_B))
         *(GLOBAL uint32_t *)(uintptr_t)(table + clamp_B) = clamp;
      if (libagx_dgc_field_fits(stride_dst_B, 4, root_size_B))
         *(GLOBAL uint32_t *)(uintptr_t)(table + stride_dst_B) = stride;
   }
}

/* The number of sequences to execute, given the API maximum. */
static inline uint32_t
libagx_dgc_sequence_count(uint64_t count, uint32_t max_count)
{
   if (!count)
      return max_count;

   const uint32_t n = *(CONST uint32_t *)(uintptr_t)count;
   return n < max_count ? n : max_count;
}

static inline void
libagx_dgc_patch_root(CONST struct libagx_dgc_desc *desc,
                      CONST struct libagx_dgc_root *root)
{
   if (!root->address)
      return;

   /* A sequence past the count draws nothing, and its tokens may be garbage. */
   if (root->sequence >= libagx_dgc_sequence_count(desc->count, 0xffffffffu))
      return;

   CONST uint32_t *sequence =
      (CONST uint32_t *)(uintptr_t)(desc->sequences +
                                    (uint64_t)root->sequence * desc->stride_B);

   libagx_dgc_patch_table(desc, sequence, root->sequence, root->address,
                          root->size_B);
}

/*
 * Patch one entry of a batched libagx_dgc_patch_roots_batch() launch, where
 * each root table selects its owning struct libagx_dgc_desc from `descs` via
 * `desc_indices[idx]`.
 */
static inline void
libagx_dgc_patch_root_batch_one(CONST uint64_t *descs,
                                CONST uint16_t *desc_indices,
                                CONST struct libagx_dgc_root *roots,
                                uint32_t idx, uint32_t count)
{
   if (idx >= count)
      return;

   const uint64_t desc_addr = descs[desc_indices[idx]];
   if (!desc_addr)
      return;

   libagx_dgc_patch_root((CONST struct libagx_dgc_desc *)(uintptr_t)desc_addr,
                         &roots[idx]);
}

/* Bytes per index for the type an index buffer token names, or 0. */
static inline uint32_t
libagx_dgc_index_size(uint32_t type, bool dxgi)
{
   if (dxgi) {
      return type == LIBAGX_DGC_DXGI_R32_UINT   ? 4
             : type == LIBAGX_DGC_DXGI_R16_UINT ? 2
             : type == LIBAGX_DGC_DXGI_R8_UINT  ? 1
                                                : 0;
   }

   return type == LIBAGX_DGC_VK_INDEX_UINT32   ? 4
          : type == LIBAGX_DGC_VK_INDEX_UINT16 ? 2
          : type == LIBAGX_DGC_VK_INDEX_UINT8  ? 1
                                               : 0;
}

/*
 * One index of the 32-bit list a token's indices are widened to. An index past
 * the end of the buffer reads zero, and so does every index of a null buffer.
 * A widened restart index has to stay one.
 */
static inline uint32_t
libagx_dgc_widen_index(uint64_t address, uint32_t size_el, uint32_t index_B,
                       uint64_t i, bool restart)
{
   if (!address || i >= size_el)
      return 0;

   if (index_B == 4)
      return ((CONST uint32_t *)(uintptr_t)address)[i];

   const uint32_t value =
      index_B == 2 ? ((CONST uint16_t *)(uintptr_t)address)[i]
                   : ((CONST uint8_t *)(uintptr_t)address)[i];
   const uint32_t cut = index_B == 2 ? 0xffffu : 0xffu;
   return restart && value == cut ? 0xffffffffu : value;
}
