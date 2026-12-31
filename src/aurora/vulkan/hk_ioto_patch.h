/*
 * Copyright 2026 Asahi Linux contributors
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "aurora/compiler/agx3_ioto_uniform_program.h"
#include "aurora/lib/agx_ioto_load_core.h"
#include "util/macros.h"
#include "util/u_math.h"

/*
 * A G17P loader program is composed for one set of uniform range addresses.
 * Each range is loaded through a base materialized by an LDIMM pair (a
 * relocation); a range within INT16_MAX bytes of a lower one may instead
 * reuse that range's base with an offset. The program stays valid for other
 * addresses as long as every range sharing a base moves with it and each
 * base's LDIMMs keep their size: then only the base immediates change.
 *
 * Ranges are grouped into clusters of addresses less than INT16_MAX apart
 * (with a margin for load chunking); any two ranges that may share a base are
 * in one cluster. A plan fits new addresses when every range moves by the
 * same amount as its cluster and no 2-byte LDIMM needs a value of 128 or
 * more. A program composed with independent ranges (each range its own base,
 * every LDIMM 8 bytes) fits any addresses.
 */

/* HK_AGX3_G17P_GRAPHICS_MAX_RANGES: a graphics stage with all its launch
 * copies (hk_g17p_graphics_uniform_ranges()). */
#define HK_IOTO_PATCH_MAX_RANGES  64
#define HK_IOTO_PATCH_MAX_RELOCS  128
#define HK_IOTO_PATCH_CLUSTER_GAP ((uint64_t)INT16_MAX + 64)

/* Relocation encoding flags in hk_ioto_patch_reloc::short_mask.
 * When HK_IOTO_RELOC_AGX3D is clear (AGX3B/C), bits 0 and 1 indicate 2-byte
 * short LDIMMs for the low and high halves (< 128).
 * When HK_IOTO_RELOC_AGX3D is set (AGX3D/G18G), immediates are verbatim
 * little-endian bytes: offset holds the low immediate byte offset, dest[0]
 * holds the high immediate byte offset, and the LO/HI width flags constrain
 * each half (defaulting to full 32-bit verbatim when clear). */
#define HK_IOTO_RELOC_AGX3D         (1u << 2)
#define HK_IOTO_RELOC_AGX3D_LO_16   (1u << 3)
#define HK_IOTO_RELOC_AGX3D_LO_ZERO (1u << 4)
#define HK_IOTO_RELOC_AGX3D_HI_16   (1u << 5)
#define HK_IOTO_RELOC_AGX3D_HI_ZERO (1u << 6)
#define HK_IOTO_RELOC_AGX3D_CONSTRAINED \
   (HK_IOTO_RELOC_AGX3D_LO_16 | HK_IOTO_RELOC_AGX3D_LO_ZERO | \
    HK_IOTO_RELOC_AGX3D_HI_16 | HK_IOTO_RELOC_AGX3D_HI_ZERO)

struct hk_ioto_patch_reloc {
   /* AGX3B/C: agx_ioto_load_ldimm_long_dest() of the low and high halves.
    * AGX3D:   dest[0] is the byte offset of the high half's verbatim imm. */
   uint32_t dest[2];
   uint32_t delta;
   uint16_t offset;
   uint8_t range;
   uint8_t short_mask;
};
static_assert(sizeof(struct hk_ioto_patch_reloc) == 16,
              "hk_ioto_patch_reloc should stay 16 bytes for cache density");

/* Compact non-self-leader cluster constraint: ranges[child].address -
 * ranges[leader].address must equal delta (template_addr[child] -
 * template_addr[leader], guaranteed < 2^22 by HK_IOTO_PATCH_CLUSTER_GAP). */
struct hk_ioto_patch_shared_pair {
   uint32_t delta;
   uint8_t child;
   uint8_t leader;
   uint16_t _pad;
};
static_assert(sizeof(struct hk_ioto_patch_shared_pair) == 8,
              "hk_ioto_patch_shared_pair should stay 8 bytes for cache density");

struct hk_ioto_patch_plan {
   uint64_t address[HK_IOTO_PATCH_MAX_RANGES];
   uint8_t leader[HK_IOTO_PATCH_MAX_RANGES];
   uint8_t range_count;
   uint8_t reloc_count;
   /* Whether any range shares a cluster with another, and the relocations
    * with a 2-byte LDIMM: what hk_ioto_patch_plan_fits() has to check. */
   bool shared;
   uint8_t short_count;
   uint8_t short_relocs[HK_IOTO_PATCH_MAX_RELOCS];
   struct hk_ioto_patch_reloc relocs[HK_IOTO_PATCH_MAX_RELOCS];
};

static inline bool
hk_ioto_patch_plan_init_groups(struct hk_ioto_patch_plan *plan,
                               const struct agx3_ioto_uniform_range *ranges,
                               unsigned range_count,
                               const struct agx_ioto_load_relocation *relocs,
                               unsigned reloc_count, size_t length,
                               uint64_t independent_mask,
                               const uint8_t *base_groups)
{
   if (range_count > HK_IOTO_PATCH_MAX_RANGES ||
       reloc_count > HK_IOTO_PATCH_MAX_RELOCS)
      return false;

   plan->range_count = range_count;
   plan->reloc_count = reloc_count;

   unsigned order[HK_IOTO_PATCH_MAX_RANGES];
   unsigned static_count = 0;
   for (unsigned i = 0; i < range_count; ++i) {
      plan->address[i] = ranges[i].address;
      if (independent_mask & (UINT64_C(1) << i)) {
         plan->leader[i] = i;
         continue;
      }
      const uint8_t grp_i = base_groups ? base_groups[i] : 0;
      unsigned j = static_count++;
      while (j) {
         const unsigned prev = order[j - 1];
         const uint8_t grp_p = base_groups ? base_groups[prev] : 0;
         if (grp_p < grp_i ||
             (grp_p == grp_i && ranges[prev].address <= ranges[i].address))
            break;
         order[j] = prev;
         --j;
      }
      order[j] = i;
   }

   uint64_t end = 0;
   unsigned leader = 0;
   uint8_t cur_group = 0;
   bool have_cluster = false;
   plan->shared = false;
   for (unsigned k = 0; k < static_count; ++k) {
      const unsigned i = order[k];
      const uint8_t grp = base_groups ? base_groups[i] : 0;
      const uint64_t start = ranges[i].address;
      if (!have_cluster || grp != cur_group ||
          start > end + HK_IOTO_PATCH_CLUSTER_GAP) {
         leader = i;
         cur_group = grp;
         end = 0;
         have_cluster = true;
      }
      plan->leader[i] = leader;
      plan->shared |= leader != i;
      end = MAX2(end, start + (uint64_t)ranges[i].size_halfs * 2);
   }

   plan->short_count = 0;
   for (unsigned r = 0; r < reloc_count; ++r) {
      const struct agx_ioto_load_relocation *rel = &relocs[r];
      unsigned i = range_count;
      if (rel->range_index < range_count &&
          rel->address >= ranges[rel->range_index].address &&
          rel->address - ranges[rel->range_index].address <
             (uint64_t)ranges[rel->range_index].size_halfs * 2) {
         i = rel->range_index;
      } else {
         for (unsigned k = 0; k < range_count; ++k) {
            if (rel->address >= ranges[k].address &&
                rel->address - ranges[k].address <
                   (uint64_t)ranges[k].size_halfs * 2) {
               i = k;
               break;
            }
         }
      }
      if (i == range_count ||
          (rel->low_length != 2 && rel->low_length != 8) ||
          (rel->high_length != 0 && rel->high_length != 2 &&
           rel->high_length != 8) ||
          rel->offset + rel->low_length + rel->high_length > length)
         return false;

      plan->relocs[r] = (struct hk_ioto_patch_reloc){
         .dest = {agx_ioto_load_ldimm_long_dest(rel->dest_half),
                  rel->high_length
                     ? agx_ioto_load_ldimm_long_dest(rel->dest_half + 2)
                     : 0u},
         .delta = rel->address - ranges[i].address,
         .offset = rel->offset,
         .range = i,
         .short_mask = (rel->low_length == 2 ? 1 : 0) |
                       (rel->high_length == 2 ? 2 : 0),
      };
      if (plan->relocs[r].short_mask)
         plan->short_relocs[plan->short_count++] = r;
   }
   return true;
}

static inline bool
hk_ioto_patch_plan_init_mask(struct hk_ioto_patch_plan *plan,
                             const struct agx3_ioto_uniform_range *ranges,
                             unsigned range_count,
                             const struct agx_ioto_load_relocation *relocs,
                             unsigned reloc_count, size_t length,
                             uint64_t independent_mask)
{
   return hk_ioto_patch_plan_init_groups(plan, ranges, range_count, relocs,
                                         reloc_count, length, independent_mask,
                                         NULL);
}

static inline bool
hk_ioto_patch_plan_init(struct hk_ioto_patch_plan *plan,
                        const struct agx3_ioto_uniform_range *ranges,
                        unsigned range_count,
                        const struct agx_ioto_load_relocation *relocs,
                        unsigned reloc_count, size_t length, bool independent)
{
   return hk_ioto_patch_plan_init_mask(plan, ranges, range_count, relocs,
                                       reloc_count, length,
                                       independent ? ~UINT64_C(0) : 0);
}

static ALWAYS_INLINE bool
hk_ioto_patch_reloc_fits(uint8_t short_mask, uint64_t base)
{
   if (short_mask & HK_IOTO_RELOC_AGX3D) {
      if (likely(short_mask ==
                 (HK_IOTO_RELOC_AGX3D | HK_IOTO_RELOC_AGX3D_HI_16)))
         return (base >> 48) == 0;
      if (likely(short_mask == HK_IOTO_RELOC_AGX3D))
         return true;
      const uint32_t lo = (uint32_t)base;
      const uint32_t hi = (uint32_t)(base >> 32);
      if ((short_mask & HK_IOTO_RELOC_AGX3D_LO_ZERO) && lo != 0)
         return false;
      if ((short_mask & HK_IOTO_RELOC_AGX3D_LO_16) && lo > 0xffffu)
         return false;
      if ((short_mask & HK_IOTO_RELOC_AGX3D_HI_ZERO) && hi != 0)
         return false;
      if ((short_mask & HK_IOTO_RELOC_AGX3D_HI_16) && hi > 0xffffu)
         return false;
      return true;
   }
   return !(((short_mask & 1) && (uint32_t)base >= 128) ||
            ((short_mask & 2) && (base >> 32) >= 128));
}

static inline bool
hk_ioto_patch_shared_clusters_fit(uint8_t range_count,
                                  const uint64_t *addresses,
                                  const uint8_t *leaders,
                                  const struct agx3_ioto_uniform_range *ranges)
{
   for (unsigned i = 0; i < range_count; ++i) {
      const unsigned l = leaders[i];
      if (l == i)
         continue;
      if (ranges[i].address - addresses[i] != ranges[l].address - addresses[l])
         return false;
   }
   return true;
}

static ALWAYS_INLINE bool
hk_ioto_patch_shared_pairs_fit(uint8_t pair_count,
                               const struct hk_ioto_patch_shared_pair *pairs,
                               const struct agx3_ioto_uniform_range *ranges)
{
   uint64_t diff = 0;
   for (unsigned k = 0; k < pair_count; ++k) {
      const struct hk_ioto_patch_shared_pair *p = &pairs[k];
      diff |= (ranges[p->child].address - ranges[p->leader].address) ^
              (uint64_t)p->delta;
   }
   return diff == 0;
}

static inline bool
hk_ioto_patch_compact_fits(bool shared, uint8_t range_count,
                           const uint64_t *addresses, const uint8_t *leaders,
                           uint8_t short_count, const uint8_t *short_relocs,
                           const struct hk_ioto_patch_reloc *relocs,
                           const struct agx3_ioto_uniform_range *ranges)
{
   if (likely(!shared && !short_count))
      return true;
   if (shared &&
       !hk_ioto_patch_shared_clusters_fit(range_count, addresses, leaders,
                                          ranges))
      return false;

   for (unsigned k = 0; k < short_count; ++k) {
      const struct hk_ioto_patch_reloc *rel = &relocs[short_relocs[k]];
      const uint64_t base = ranges[rel->range].address + rel->delta;
      if (!hk_ioto_patch_reloc_fits(rel->short_mask, base))
         return false;
   }
   return true;
}

/* Fast fit check when every short relocation in a non-AGX3D loader encodes
 * only a 7-bit high half (short_mask == 2, i.e. (base >> 32) < 128).
 * Testing ((OR_k base_k) >> 39) == 0 is bit-for-bit equivalent without
 * per-relocation branches. */
static inline bool
hk_ioto_patch_compact_fits_short_hi(bool shared, uint8_t range_count,
                                    const uint64_t *addresses,
                                    const uint8_t *leaders, uint8_t short_count,
                                    const uint8_t *short_relocs,
                                    const struct hk_ioto_patch_reloc *relocs,
                                    const struct agx3_ioto_uniform_range *ranges)
{
   if (shared &&
       !hk_ioto_patch_shared_clusters_fit(range_count, addresses, leaders,
                                          ranges))
      return false;

   uint64_t hi_or = 0;
   for (unsigned k = 0; k < short_count; ++k) {
      const struct hk_ioto_patch_reloc *rel = &relocs[short_relocs[k]];
      hi_or |= ranges[rel->range].address + rel->delta;
   }
   return (hi_or >> 39) == 0;
}

/* Specialized fit check when every relocation in relocs[0..reloc_count-1] has
 * short_mask == 2: avoids reading short_relocs[] (and cold metadata entirely
 * when !shared). */
static inline bool
hk_ioto_patch_compact_fits_all_short_hi(
   bool shared, uint8_t range_count, const uint64_t *addresses,
   const uint8_t *leaders, uint8_t reloc_count,
   const struct hk_ioto_patch_reloc *relocs,
   const struct agx3_ioto_uniform_range *ranges)
{
   if (shared &&
       !hk_ioto_patch_shared_clusters_fit(range_count, addresses, leaders,
                                          ranges))
      return false;

   uint64_t hi_or = 0;
   for (unsigned r = 0; r < reloc_count; ++r) {
      const struct hk_ioto_patch_reloc *rel = &relocs[r];
      hi_or |= ranges[rel->range].address + rel->delta;
   }
   return (hi_or >> 39) == 0;
}

static inline bool
hk_ioto_patch_plan_fits(const struct hk_ioto_patch_plan *plan,
                        const struct agx3_ioto_uniform_range *ranges)
{
   return hk_ioto_patch_compact_fits(plan->shared, plan->range_count,
                                     plan->address, plan->leader,
                                     plan->short_count, plan->short_relocs,
                                     plan->relocs, ranges);
}

static inline void
hk_ioto_patch_ldimm_long(uint8_t *restrict out, uint32_t dest,
                         uint32_t immediate)
{
   const uint64_t word =
      util_cpu_to_le64((uint64_t)dest |
                       agx_ioto_load_ldimm_long_immediate(immediate));
   memcpy(out, &word, sizeof(word));
}

static inline void
hk_ioto_patch_ldimm(uint8_t *restrict out, bool is_short, uint32_t dest,
                    uint32_t immediate)
{
   if (is_short) {
      out[1] = (uint8_t)immediate;
   } else {
      hk_ioto_patch_ldimm_long(out, dest, immediate);
   }
}

static ALWAYS_INLINE void
hk_ioto_patch_inline_u32(uint8_t *restrict dst, bool is_agx3d, uint16_t offset,
                         uint32_t dest, uint32_t immediate)
{
   if (is_agx3d) {
      const uint32_t le = util_cpu_to_le32(immediate);
      memcpy(dst + offset, &le, sizeof(le));
   } else {
      hk_ioto_patch_ldimm(dst + offset, false, dest, immediate);
   }
}

static ALWAYS_INLINE void
hk_ioto_patch_reloc_apply(uint8_t *restrict bytes, uint16_t offset,
                          uint8_t short_mask, uint32_t dest0, uint32_t dest1,
                          uint64_t base)
{
   const uint32_t lo = (uint32_t)base;
   const uint32_t hi = (uint32_t)(base >> 32);

   if (short_mask & HK_IOTO_RELOC_AGX3D) {
      if (likely(short_mask ==
                 (HK_IOTO_RELOC_AGX3D | HK_IOTO_RELOC_AGX3D_HI_16))) {
         const uint32_t lo32 = util_cpu_to_le32(lo);
         const uint16_t hi16 = util_cpu_to_le16((uint16_t)hi);
         memcpy(bytes + offset, &lo32, sizeof(lo32));
         memcpy(bytes + (uint16_t)dest0, &hi16, sizeof(hi16));
         return;
      }
      if (!(short_mask & HK_IOTO_RELOC_AGX3D_LO_ZERO)) {
         if (unlikely(short_mask & HK_IOTO_RELOC_AGX3D_LO_16)) {
            const uint16_t lo16 = util_cpu_to_le16((uint16_t)lo);
            memcpy(bytes + offset, &lo16, sizeof(lo16));
         } else {
            const uint32_t lo32 = util_cpu_to_le32(lo);
            memcpy(bytes + offset, &lo32, sizeof(lo32));
         }
      }
      if (!(short_mask & HK_IOTO_RELOC_AGX3D_HI_ZERO)) {
         const uint16_t hi_off = (uint16_t)dest0;
         if (likely(short_mask & HK_IOTO_RELOC_AGX3D_HI_16)) {
            const uint16_t hi16 = util_cpu_to_le16((uint16_t)hi);
            memcpy(bytes + hi_off, &hi16, sizeof(hi16));
         } else {
            const uint32_t hi32 = util_cpu_to_le32(hi);
            memcpy(bytes + hi_off, &hi32, sizeof(hi32));
         }
      }
      return;
   }

   uint8_t *out = bytes + offset;
   if (likely(!(short_mask & 1))) {
      hk_ioto_patch_ldimm_long(out, dest0, lo);
      out += 8;
   } else {
      out[1] = (uint8_t)lo;
      out += 2;
   }

   if (likely(short_mask & 2)) {
      out[1] = (uint8_t)hi;
   } else {
      hk_ioto_patch_ldimm_long(out, dest1, hi);
   }
}

static inline void
hk_ioto_patch_relocs_apply_short_hi(
   const struct hk_ioto_patch_reloc *restrict rels, unsigned reloc_count,
   const struct agx3_ioto_uniform_range *restrict ranges,
   uint8_t *restrict bytes)
{
   for (unsigned r = 0; r < reloc_count; ++r) {
      const struct hk_ioto_patch_reloc *rel = &rels[r];
      const uint64_t base = ranges[rel->range].address + rel->delta;
      uint8_t *out = bytes + rel->offset;
      hk_ioto_patch_ldimm_long(out, rel->dest[0], (uint32_t)base);
      out[9] = (uint8_t)(base >> 32);
   }
}

static inline void
hk_ioto_patch_relocs_apply_long(
   const struct hk_ioto_patch_reloc *restrict rels, unsigned reloc_count,
   const struct agx3_ioto_uniform_range *restrict ranges,
   uint8_t *restrict bytes)
{
   for (unsigned r = 0; r < reloc_count; ++r) {
      const struct hk_ioto_patch_reloc *rel = &rels[r];
      const uint64_t base = ranges[rel->range].address + rel->delta;
      uint8_t *out = bytes + rel->offset;
      hk_ioto_patch_ldimm_long(out, rel->dest[0], (uint32_t)base);
      hk_ioto_patch_ldimm_long(out + 8, rel->dest[1], (uint32_t)(base >> 32));
   }
}

static inline void
hk_ioto_patch_relocs_apply(const struct hk_ioto_patch_reloc *restrict rels,
                           unsigned reloc_count,
                           const struct agx3_ioto_uniform_range *restrict ranges,
                           uint8_t *restrict bytes)
{
   for (unsigned r = 0; r < reloc_count; ++r) {
      const struct hk_ioto_patch_reloc *rel = &rels[r];
      const uint64_t base = ranges[rel->range].address + rel->delta;
      hk_ioto_patch_reloc_apply(bytes, rel->offset, rel->short_mask,
                                rel->dest[0], rel->dest[1], base);
   }
}

static inline void
hk_ioto_patch_plan_apply(const struct hk_ioto_patch_plan *restrict plan,
                         const struct agx3_ioto_uniform_range *restrict ranges,
                         uint8_t *restrict bytes)
{
   hk_ioto_patch_relocs_apply(plan->relocs, plan->reloc_count, ranges, bytes);
}

/* The LDIMMs plan patches, a low then a high half for each relocation: their
 * offsets in the program it was made from, and the immediates they take for
 * ranges (either may be NULL). Returns their count. */
static inline unsigned
hk_ioto_patch_plan_ldimms(const struct hk_ioto_patch_plan *plan,
                          const struct agx3_ioto_uniform_range *ranges,
                          unsigned *offsets, uint32_t *immediates)
{
   for (unsigned r = 0; r < plan->reloc_count; ++r) {
      const struct hk_ioto_patch_reloc *rel = &plan->relocs[r];
      if (offsets) {
         offsets[2 * r] = rel->offset;
         offsets[2 * r + 1] = rel->offset + ((rel->short_mask & 1) ? 2 : 8);
      }
      if (immediates) {
         const uint64_t base = ranges[rel->range].address + rel->delta;
         immediates[2 * r] = (uint32_t)base;
         immediates[2 * r + 1] = (uint32_t)(base >> 32);
      }
   }
   return 2 * plan->reloc_count;
}
