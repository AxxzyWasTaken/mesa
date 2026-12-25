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

/*
 * GPU-built AGX3+ graphics generated commands: one batched pre-graphics
 * compute launch expands per-sequence root tables (when direct-push is not
 * eligible), per-sequence VS and FS Ioto programs, per-sequence FS PPP records
 * and the VDM sub-stream records ONLY for `0 <= seq < *sequenceCount`, ending
 * the sub-stream with a returning VDM Stream Link at `seq == count`.
 */
#define LIBAGX_DGC_IOTO_MAX_RELOCS 16u
#define LIBAGX_DGC_VDM_WG_SIZE     64u
#define LIBAGX_DGC_VDM_SEQS_PER_WG 256u

#define LIBAGX_DGC_IOTO_RELOC_DRAW_PARAMS 0u
#define LIBAGX_DGC_IOTO_RELOC_SEQ_ROOT    1u
#define LIBAGX_DGC_IOTO_RELOC_DIRECT_PUSH 2u

#define LIBAGX_DGC_IOTO_RELOC_RAW32 4u

struct libagx_dgc_ioto_reloc {
   uint64_t dest_lo;
   uint64_t dest_hi;
   /* Byte offset added to the relocation kind's per-sequence base address:
    * - DRAW_PARAMS: (in_buffer + global_seq * in_stride_B + action_offset_B +
    *                 param_offset_B) + delta
    * - SEQ_ROOT:    seq_root + delta (delta includes field offset in root)
    * - DIRECT_PUSH: (in_buffer + global_seq * in_stride_B) + delta
    */
   uint32_t delta;
   uint16_t offset;
   uint8_t kind;
   uint8_t short_mask;
};
static_assert(sizeof(struct libagx_dgc_ioto_reloc) == 24,
              "DGC Ioto relocation host/device ABI");

struct libagx_dgc_fs_desc {
   /* Per-sequence FS Ioto output buffer and template. */
   uint64_t ioto_out;
   uint64_t ioto_template;
   /* Optional FS-private per-sequence root copies (used when a submit-time
    * lazy twin needs a larger/constant-bearing root than desc->base_root, or
    * when VS used direct-push and the twin FS needs a per-sequence root). */
   uint64_t own_base_root;
   uint64_t own_roots_out;
   uint32_t own_root_size_B;
   uint32_t own_root_stride_B;
   uint32_t ioto_copy_dwords;
   uint32_t ioto_stride_B;
   uint32_t reloc_count;
   uint32_t ppp_dwords;
   uint32_t ppp_pipe_raw_tmpl;
   uint32_t _pad;
   /* Template FS PPP program record (7 dwords on HAL200, 6 dwords on HAL300).
    * Words 4..5 receive the 48-bit FS Ioto program address pair. */
   uint32_t ppp_words[7];
   uint32_t _pad2;
   struct libagx_dgc_ioto_reloc relocs[LIBAGX_DGC_IOTO_MAX_RELOCS];
};
static_assert(sizeof(struct libagx_dgc_fs_desc) ==
                 96 + 24 * LIBAGX_DGC_IOTO_MAX_RELOCS,
              "DGC FS descriptor host/device ABI");

struct libagx_dgc_vdm_desc {
   uint64_t sub_vdm;
   uint64_t vdm_template;
   /* Sequence 0 base VA (not pre-offset by seq_offset). */
   uint64_t in_buffer;
   uint64_t count_buffer;
   uint64_t return_link_compact;
   uint64_t dgc_desc;
   /* Shared per-sequence GPU-local root tables (0 in direct-push mode). */
   uint64_t base_root;
   uint64_t roots_out;
   /* Per-sequence VS Ioto programs (0 when VS has no dynamic ranges). */
   uint64_t vs_ioto_out;
   uint64_t vs_ioto_template;
   /* Per-sequence FS PPP output buffer in VDM_GPU slab (0 when FS is static)
    * and its 40-bit compact VDM address base. */
   uint64_t fs_ppp_out;
   uint64_t fs_ppp_compact;
   /* Pointer to struct libagx_dgc_fs_desc (0 when FS is static). 8-byte
    * aligned so submit-time FS lazy-twin patching replaces it atomically. */
   uint64_t fs_desc;
   uint64_t predicate_buffer;

   uint32_t max_count;
   uint32_t seq_offset;
   uint32_t in_stride_B;
   uint32_t action_offset_B;
   uint32_t param_offset_B;
   uint32_t predicate_inverted;

   uint32_t base_root_size_B;
   uint32_t root_stride_B;

   uint32_t vs_ioto_copy_dwords;
   uint32_t vs_ioto_stride_B;
   uint32_t vs_reloc_count;

   uint32_t vdm_record_dwords;
   uint32_t vdm_vs_pipe_word_off;
   uint32_t vdm_vs_pipe_raw_tmpl;
   uint32_t vdm_fs_ppp_word_off;
   uint32_t vdm_indirect_word_off;
   uint32_t fs_ppp_stride_B;
   uint32_t _pad;

   struct libagx_dgc_ioto_reloc vs_relocs[LIBAGX_DGC_IOTO_MAX_RELOCS];
};
static_assert((offsetof(struct libagx_dgc_vdm_desc, fs_desc) & 7u) == 0,
              "fs_desc must be 8-byte aligned for atomic lazy-twin patch");
static_assert(sizeof(struct libagx_dgc_vdm_desc) ==
                 184 + 24 * LIBAGX_DGC_IOTO_MAX_RELOCS,
              "DGC VDM descriptor host/device ABI");

struct libagx_dgc_vdm_wg {
   uint32_t job_idx;
   uint32_t seq_base;
};
static_assert(sizeof(struct libagx_dgc_vdm_wg) == 8,
              "DGC VDM workgroup entry host/device ABI");

static inline uint64_t
libagx_dgc_ioto_ldimm_long_immediate(uint32_t immediate)
{
   return ((uint64_t)(immediate & 0x7fu) << 8) |
          ((uint64_t)((immediate >> 25) & 0x7fu) << 25) |
          ((uint64_t)((((immediate >> 7) & 0xfu) << 1) |
                      (((immediate >> 11) & 3u) << 10))
           << 32) |
          ((uint64_t)(((immediate >> 13) & 0xfu) |
                      (((immediate >> 17) & 0xffu) << 4))
           << 48);
}

static inline uint32_t
libagx_dgc_ioto_patch_dword(uint32_t w, uint32_t byte_off, uint32_t patch_off,
                            bool is_short, uint64_t word, uint32_t immediate)
{
   if (is_short) {
      if (patch_off == byte_off)
         return (w & 0xffff00ffu) | ((immediate & 0xffu) << 8);
      if (patch_off == byte_off + 2u)
         return (w & 0x00ffffffu) | ((immediate & 0xffu) << 24);
      return w;
   }

   if (byte_off + 4u <= patch_off || byte_off >= patch_off + 8u)
      return w;

   if (patch_off == byte_off)
      return (uint32_t)word;
   if (patch_off + 4u == byte_off)
      return (uint32_t)(word >> 32);
   if (patch_off == byte_off + 2u)
      return (w & 0x0000ffffu) | (((uint32_t)word & 0xffffu) << 16);
   if (patch_off + 2u == byte_off)
      return (uint32_t)(word >> 16);
   return (w & 0xffff0000u) | (uint32_t)(word >> 48);
}

static inline uint32_t
libagx_dgc_ioto_patch_raw32_dword(uint32_t w, uint32_t byte_off,
                                  uint32_t patch_off, uint32_t imm)
{
   if (byte_off + 4u <= patch_off || byte_off >= patch_off + 4u)
      return w;
   if (patch_off == byte_off)
      return imm;
   if (patch_off > byte_off) {
      const uint32_t shift = (patch_off - byte_off) * 8u;
      const uint32_t keep_mask = (1u << shift) - 1u;
      return (w & keep_mask) | (imm << shift);
   }
   const uint32_t shift = (byte_off - patch_off) * 8u;
   const uint32_t keep_mask = ~((1u << (32u - shift)) - 1u);
   return (w & keep_mask) | (imm >> shift);
}

static inline void
libagx_dgc_load_u32x4(CONST uint32_t *src, uint32_t w[4])
{
#ifdef __OPENCL_VERSION__
   uint4 v = *(CONST uint4 *)src;
   w[0] = v.x;
   w[1] = v.y;
   w[2] = v.z;
   w[3] = v.w;
#else
   w[0] = src[0];
   w[1] = src[1];
   w[2] = src[2];
   w[3] = src[3];
#endif
}

static inline void
libagx_dgc_store_u32x4(GLOBAL uint32_t *dst, const uint32_t w[4])
{
#ifdef __OPENCL_VERSION__
   *(GLOBAL uint4 *)dst = (uint4)(w[0], w[1], w[2], w[3]);
#else
   dst[0] = w[0];
   dst[1] = w[1];
   dst[2] = w[2];
   dst[3] = w[3];
#endif
}

static inline void
libagx_dgc_copy_root_and_patch(CONST struct libagx_dgc_desc *dgc_desc,
                               CONST uint32_t *seq_ptr, uint32_t global_seq,
                               uint64_t base_root, uint64_t dst_root,
                               uint32_t size_B)
{
   CONST uint32_t *src = (CONST uint32_t *)(uintptr_t)base_root;
   GLOBAL uint32_t *dst = (GLOBAL uint32_t *)(uintptr_t)dst_root;
   const uint32_t dwords = size_B >> 2;
   uint32_t i = 0u;

   /* Both base_root and dst_root are >= 8-byte aligned. */
   for (; i + 1u < dwords; i += 2u) {
#ifdef __OPENCL_VERSION__
      *(GLOBAL uint2 *)(dst + i) = *(CONST uint2 *)(src + i);
#else
      dst[i] = src[i];
      dst[i + 1u] = src[i + 1u];
#endif
   }
   if (i < dwords)
      dst[i] = src[i];

   /* offsetof(struct hk_root_descriptor_table, root_desc_addr) == 0 */
   if (dwords >= 2u) {
      dst[0] = (uint32_t)dst_root;
      dst[1] = (uint32_t)(dst_root >> 32);
   }

   libagx_dgc_patch_table(dgc_desc, seq_ptr, global_seq, dst_root, size_B);
}

static inline uint64_t
libagx_dgc_reloc_base(uint8_t kind, uint64_t params_va, uint64_t seq_root,
                      uint64_t seq_va)
{
   if (kind == LIBAGX_DGC_IOTO_RELOC_DRAW_PARAMS)
      return params_va;
   if (kind == LIBAGX_DGC_IOTO_RELOC_SEQ_ROOT)
      return seq_root;
   return seq_va;
}

static inline void
libagx_dgc_copy_and_reloc_ioto(uint64_t dst_va, uint64_t tmpl_va,
                               uint32_t copy_dwords,
                               CONST struct libagx_dgc_ioto_reloc *relocs,
                               uint32_t reloc_count, uint64_t params_va,
                               uint64_t seq_root, uint64_t seq_va)
{
   GLOBAL uint32_t *dst = (GLOBAL uint32_t *)(uintptr_t)dst_va;
   CONST uint32_t *src = (CONST uint32_t *)(uintptr_t)tmpl_va;
   const uint32_t quads = copy_dwords >> 2;

   for (uint32_t q = 0u; q < quads; ++q) {
      uint32_t w[4];
      libagx_dgc_load_u32x4(src + q * 4u, w);
      const uint32_t quad_off = q * 16u;

      for (uint32_t r = 0u; r < reloc_count; ++r) {
         const struct libagx_dgc_ioto_reloc rel = relocs[r];
         const uint32_t lo_off = rel.offset;
         if (rel.short_mask & LIBAGX_DGC_IOTO_RELOC_RAW32) {
            if (quad_off + 16u > lo_off && quad_off < lo_off + 4u) {
               const uint64_t base =
                  libagx_dgc_reloc_base(rel.kind, params_va, seq_root, seq_va) +
                  rel.delta;
               const uint32_t lo_imm = (uint32_t)base;
               for (uint32_t lane = 0u; lane < 4u; ++lane) {
                  w[lane] = libagx_dgc_ioto_patch_raw32_dword(
                     w[lane], quad_off + lane * 4u, lo_off, lo_imm);
               }
            }
            continue;
         }

         const bool low_short = (rel.short_mask & 1u) != 0u;
         const bool hi_short = (rel.short_mask & 2u) != 0u;
         const uint32_t hi_off = lo_off + (low_short ? 2u : 8u);
         const uint32_t hi_end = hi_off + (hi_short ? 2u : 8u);

         if (quad_off + 16u > lo_off && quad_off < hi_end) {
            const uint64_t base =
               libagx_dgc_reloc_base(rel.kind, params_va, seq_root, seq_va) +
               rel.delta;
            const uint32_t lo_imm = (uint32_t)base;
            const uint32_t hi_imm = (uint32_t)(base >> 32);
            const uint64_t lo_word =
               low_short
                  ? 0u
                  : (rel.dest_lo | libagx_dgc_ioto_ldimm_long_immediate(lo_imm));
            const uint64_t hi_word =
               hi_short
                  ? 0u
                  : (rel.dest_hi | libagx_dgc_ioto_ldimm_long_immediate(hi_imm));

            for (uint32_t lane = 0u; lane < 4u; ++lane) {
               const uint32_t byte_off = quad_off + lane * 4u;
               w[lane] = libagx_dgc_ioto_patch_dword(w[lane], byte_off, lo_off,
                                                     low_short, lo_word, lo_imm);
               w[lane] = libagx_dgc_ioto_patch_dword(w[lane], byte_off, hi_off,
                                                     hi_short, hi_word, hi_imm);
            }
         }
      }

      libagx_dgc_store_u32x4(dst + q * 4u, w);
   }

   for (uint32_t k = quads << 2; k < copy_dwords; ++k) {
      uint32_t w = src[k];
      const uint32_t byte_off = k * 4u;

      for (uint32_t r = 0u; r < reloc_count; ++r) {
         const struct libagx_dgc_ioto_reloc rel = relocs[r];
         const uint32_t lo_off = rel.offset;
         if (rel.short_mask & LIBAGX_DGC_IOTO_RELOC_RAW32) {
            if (byte_off + 4u > lo_off && byte_off < lo_off + 4u) {
               const uint64_t base =
                  libagx_dgc_reloc_base(rel.kind, params_va, seq_root, seq_va) +
                  rel.delta;
               w = libagx_dgc_ioto_patch_raw32_dword(w, byte_off, lo_off,
                                                     (uint32_t)base);
            }
            continue;
         }

         const bool low_short = (rel.short_mask & 1u) != 0u;
         const bool hi_short = (rel.short_mask & 2u) != 0u;
         const uint32_t hi_off = lo_off + (low_short ? 2u : 8u);
         const uint32_t hi_end = hi_off + (hi_short ? 2u : 8u);

         if (byte_off + 4u > lo_off && byte_off < hi_end) {
            const uint64_t base =
               libagx_dgc_reloc_base(rel.kind, params_va, seq_root, seq_va) +
               rel.delta;
            const uint32_t lo_imm = (uint32_t)base;
            const uint32_t hi_imm = (uint32_t)(base >> 32);
            const uint64_t lo_word =
               low_short
                  ? 0u
                  : (rel.dest_lo | libagx_dgc_ioto_ldimm_long_immediate(lo_imm));
            const uint64_t hi_word =
               hi_short
                  ? 0u
                  : (rel.dest_hi | libagx_dgc_ioto_ldimm_long_immediate(hi_imm));
            w = libagx_dgc_ioto_patch_dword(w, byte_off, lo_off, low_short,
                                            lo_word, lo_imm);
            w = libagx_dgc_ioto_patch_dword(w, byte_off, hi_off, hi_short,
                                            hi_word, hi_imm);
         }
      }

      dst[k] = w;
   }
}

static inline uint32_t
libagx_dgc_vdm_effective_count(CONST struct libagx_dgc_vdm_desc *desc)
{
   if (desc->predicate_buffer) {
      const uint32_t pred =
         *(CONST uint32_t *)(uintptr_t)desc->predicate_buffer;
      if ((pred != 0u) == (desc->predicate_inverted != 0u))
         return 0u;
   }

   uint32_t count = desc->max_count;
   if (desc->count_buffer) {
      const uint32_t raw_count =
         *(CONST uint32_t *)(uintptr_t)desc->count_buffer;
      const uint32_t left =
         raw_count > desc->seq_offset ? raw_count - desc->seq_offset : 0u;
      if (left < count)
         count = left;
   }
   return count;
}

static inline void
libagx_build_dgc_vdm_lane(CONST uint64_t *descs,
                          CONST struct libagx_dgc_vdm_wg *wgs,
                          uint32_t wg_count, uint32_t wg_id, uint32_t lid)
{
   if (wg_id >= wg_count)
      return;

   const struct libagx_dgc_vdm_wg wg = wgs[wg_id];
   CONST struct libagx_dgc_vdm_desc *desc =
      (CONST struct libagx_dgc_vdm_desc *)(uintptr_t)descs[wg.job_idx];
   const uint32_t count = libagx_dgc_vdm_effective_count(desc);

   if (wg.seq_base > count)
      return;

   CONST struct libagx_dgc_desc *dgc_desc =
      desc->dgc_desc
         ? (CONST struct libagx_dgc_desc *)(uintptr_t)desc->dgc_desc
         : (CONST struct libagx_dgc_desc *)0;
   CONST struct libagx_dgc_fs_desc *fs =
      desc->fs_desc
         ? (CONST struct libagx_dgc_fs_desc *)(uintptr_t)desc->fs_desc
         : (CONST struct libagx_dgc_fs_desc *)0;
   CONST uint32_t *vdm_src = (CONST uint32_t *)(uintptr_t)desc->vdm_template;

   for (uint32_t off = lid; off < LIBAGX_DGC_VDM_SEQS_PER_WG;
        off += LIBAGX_DGC_VDM_WG_SIZE) {
      const uint32_t seq = wg.seq_base + off;
      if (seq > count)
         break;

      GLOBAL uint32_t *vdm_out = (GLOBAL uint32_t *)(uintptr_t)(
         desc->sub_vdm + (uint64_t)seq * desc->vdm_record_dwords * 4u);

      if (seq == count) {
         const uint64_t target = desc->return_link_compact;
         vdm_out[0] = 0x80000000u | (uint32_t)(target >> 32);
         vdm_out[1] = (uint32_t)target;
         break;
      }

      const uint32_t global_seq = desc->seq_offset + seq;
      const uint64_t seq_va =
         desc->in_buffer + (uint64_t)global_seq * desc->in_stride_B;
      CONST uint32_t *seq_ptr = (CONST uint32_t *)(uintptr_t)seq_va;
      const uint64_t draw_va = seq_va + desc->action_offset_B;
      const uint64_t params_va = draw_va + desc->param_offset_B;

      uint64_t seq_root = 0u;
      if (desc->roots_out) {
         seq_root = desc->roots_out + (uint64_t)seq * desc->root_stride_B;
         libagx_dgc_copy_root_and_patch(dgc_desc, seq_ptr, global_seq,
                                        desc->base_root, seq_root,
                                        desc->base_root_size_B);
      }

      uint64_t vs_prog_va = 0u;
      if (desc->vs_ioto_out) {
         vs_prog_va =
            desc->vs_ioto_out + (uint64_t)seq * desc->vs_ioto_stride_B;
         libagx_dgc_copy_and_reloc_ioto(
            vs_prog_va, desc->vs_ioto_template, desc->vs_ioto_copy_dwords,
            desc->vs_relocs, desc->vs_reloc_count, params_va, seq_root, seq_va);
      }

      uint64_t fs_ppp_compact = 0u;
      uint32_t fs_ppp_dwords = 0u;
      if (fs) {
         uint64_t fs_root = seq_root;
         if (fs->own_roots_out) {
            fs_root =
               fs->own_roots_out + (uint64_t)seq * fs->own_root_stride_B;
            libagx_dgc_copy_root_and_patch(dgc_desc, seq_ptr, global_seq,
                                           fs->own_base_root, fs_root,
                                           fs->own_root_size_B);
         }

         const uint64_t fs_prog_va =
            fs->ioto_out + (uint64_t)seq * fs->ioto_stride_B;
         libagx_dgc_copy_and_reloc_ioto(fs_prog_va, fs->ioto_template,
                                        fs->ioto_copy_dwords, fs->relocs,
                                        fs->reloc_count, params_va, fs_root,
                                        seq_va);

         const uint64_t ppp_off_B = (uint64_t)seq * desc->fs_ppp_stride_B;
         GLOBAL uint32_t *ppp_out =
            (GLOBAL uint32_t *)(uintptr_t)(desc->fs_ppp_out + ppp_off_B);
         fs_ppp_compact = desc->fs_ppp_compact + ppp_off_B;
         fs_ppp_dwords = fs->ppp_dwords;
         const uint32_t fs_pair_w0 =
            fs->ppp_pipe_raw_tmpl |
            (uint32_t)(((fs_prog_va >> 38) & 0x3ffu) << 22);
         const uint32_t fs_pair_w1 = (uint32_t)(fs_prog_va >> 6);
         for (uint32_t k = 0u; k < fs_ppp_dwords; ++k) {
            uint32_t w = fs->ppp_words[k];
            if (k == 4u)
               w = fs_pair_w0;
            else if (k == 5u)
               w = fs_pair_w1;
            ppp_out[k] = w;
         }
      }

      const uint32_t vs_off = desc->vdm_vs_pipe_word_off;
      const uint32_t vs_w0 =
         desc->vdm_vs_pipe_raw_tmpl |
         (uint32_t)(((vs_prog_va >> 38) & 0x3ffu) << 22);
      const uint32_t vs_w1 = (uint32_t)(vs_prog_va >> 6);
      const uint32_t ppp_off = desc->vdm_fs_ppp_word_off;
      const uint32_t ppp_w0 =
         (fs_ppp_dwords << 8) | (uint32_t)((fs_ppp_compact >> 32) & 0xffu);
      const uint32_t ppp_w1 = (uint32_t)fs_ppp_compact;
      const uint32_t ind_off = desc->vdm_indirect_word_off;
      const uint32_t ind_w0 = (uint32_t)((draw_va >> 32) & 0xffffu);
      const uint32_t ind_w1 = (uint32_t)draw_va & 0xfffffffcu;

      for (uint32_t k = 0u; k < desc->vdm_record_dwords; ++k) {
         uint32_t w = vdm_src[k];
         if (vs_off != 0xffffffffu) {
            if (k == vs_off)
               w = vs_w0;
            else if (k == vs_off + 1u)
               w = vs_w1;
         }
         if (ppp_off != 0xffffffffu) {
            if (k == ppp_off)
               w = ppp_w0;
            else if (k == ppp_off + 1u)
               w = ppp_w1;
         }
         if (k == ind_off)
            w = ind_w0;
         else if (k == ind_off + 1u)
            w = ind_w1;
         vdm_out[k] = w;
      }
   }
}
