/*
 * Copyright 2021 Alyssa Rosenzweig
 * Copyright 2019 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "util/macros.h"
#include "layout.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

/* Z-order with rectangular (NxN or 2NxN) tiles, at most 128x128:
 *
 * 	[y6][x6][y5][x5][y4][x4]y3][x3][y2][x2][y1][x1][y0][x0]
 *
 * Efficient tiling algorithm described in
 * https://fgiesen.wordpress.com/2011/01/17/texture-tiling-and-swizzling/ but
 * for posterity, we split into X and Y parts, and are faced with the problem
 * of incrementing:
 *
 * 	0 [x6] 0 [x5] 0 [x4] 0 [x3] 0 [x2] 0 [x1] 0 [x0]
 *
 * To do so, we fill in the "holes" with 1's by adding the bitwise inverse of
 * the mask of bits we care about
 *
 * 	0 [x6] 0 [x5] 0 [x4] 0 [x3] 0 [x2] 0 [x1] 0 [x0]
 *    + 1  0   1  0   1  0   1  0   1  0   1  0   1  0
 *    ------------------------------------------------
 * 	1 [x6] 1 [x5] 1 [x4] 1 [x3] 1 [x2] 1 [x1] 1 [x0]
 *
 * Then when we add one, the holes are passed over by forcing carry bits high.
 * Finally, we need to zero out the holes, by ANDing with the mask of bits we
 * care about. In total, we get the expression (X + ~mask + 1) & mask, and
 * applying the two's complement identity, we are left with (X - mask) & mask
 */

/*
 * Given a power-of-two block width/height, construct the mask of "X" bits. This
 * is found by restricting the full mask of alternating 0s and 1s to only cover
 * the bottom 2 * log2(dim) bits. That's the same as modding by dim^2.
 */
static uint32_t
ail_space_mask(unsigned x)
{
   assert(util_is_power_of_two_nonzero(x));

   return MOD_POT(0x55555555, x * x);
}

/* memcpy_small on a box in elements (blocks), not pixels */
template <unsigned B, bool is_store>
static void
memcpy_small_el(void *_tiled, void *_linear,
                const struct ail_layout *tiled_layout, unsigned level,
                size_t linear_pitch_B, unsigned sx_el, unsigned sy_el,
                unsigned swidth_el, unsigned sheight_el)
{
   unsigned stride_el = tiled_layout->stride_el[level];
   unsigned sx_end_el = sx_el + swidth_el;
   unsigned sy_end_el = sy_el + sheight_el;

   struct ail_tile tile_size = tiled_layout->tilesize_el[level];
   unsigned tile_area_el = tile_size.width_el * tile_size.height_el;
   unsigned tiles_per_row = DIV_ROUND_UP(stride_el, tile_size.width_el);
   unsigned y_offs_el = ail_space_bits(MOD_POT(sy_el, tile_size.height_el))
                        << 1;
   unsigned x_offs_start_el =
      ail_space_bits(MOD_POT(sx_el, tile_size.width_el));
   unsigned space_mask_x = ail_space_mask(tile_size.width_el);
   unsigned space_mask_y = ail_space_mask(tile_size.height_el) << 1;
   unsigned log2_tile_width_el = util_logbase2(tile_size.width_el);
   unsigned log2_tile_height_el = util_logbase2(tile_size.height_el);

   uint8_t *linear = (uint8_t *)_linear;
   uint8_t *tiled = (uint8_t *)_tiled;

   for (unsigned y_el = sy_el; y_el < sy_end_el; ++y_el) {
      unsigned y_rowtile = y_el >> log2_tile_height_el;
      unsigned y_tile = y_rowtile * tiles_per_row;
      unsigned x_offs_el = x_offs_start_el;

      uint8_t *linear_row = linear;

      for (unsigned x_el = sx_el; x_el < sx_end_el; ++x_el) {
         size_t tile_idx = (y_tile + (x_el >> log2_tile_width_el));
         size_t tile_offset_el = tile_idx * tile_area_el;

         uint8_t *ptiled = tiled + (tile_offset_el + y_offs_el + x_offs_el) * B;
         uint8_t *plinear = linear_row;
         linear_row += B;

         if (is_store)
            memcpy(ptiled, plinear, B);
         else
            memcpy(plinear, ptiled, B);

         x_offs_el = (x_offs_el - space_mask_x) & space_mask_x;
      }

      y_offs_el = (y_offs_el - space_mask_y) & space_mask_y;
      linear += linear_pitch_B;
   }
}

/* Gather the bits of v at the even positions (Morton decode) */
static inline unsigned
ail_compact_bits(unsigned v)
{
   v &= 0x55555555;
   v = (v | (v >> 1)) & 0x33333333;
   v = (v | (v >> 2)) & 0x0f0f0f0f;
   v = (v | (v >> 4)) & 0x00ff00ff;
   v = (v | (v >> 8)) & 0x0000ffff;
   return v;
}

#if defined(__aarch64__)
/*
 * The permutation of a 64-byte line that is an 8-element-wide block (8 rows of
 * 8 bytes, 8-bit, or 4 rows of 16 bytes, 16-bit) into Z-order (storing) or back
 * (loading). In such a line the Z-order puts x in bits 0, 2 and 4 of the
 * element index and y in bits 1, 3 (and 5), so it is the same in every tile.
 */
template <unsigned B, bool is_store> struct ail_line_perm {
   uint8_t p[64];

   constexpr ail_line_perm() : p()
   {
      for (unsigned k = 0; k < 64; ++k) {
         unsigned e = k / B;
         unsigned dx = (e & 1) | ((e >> 1) & 2) | ((e >> 2) & 4);
         unsigned dy = ((e >> 1) & 1) | ((e >> 2) & 2) | ((e >> 3) & 4);
         unsigned q = dy * 8 * B + dx * B + k % B;

         if (is_store)
            p[k] = q;
         else
            p[q] = k;
      }
   }
};

template <unsigned B, bool is_store>
static constexpr ail_line_perm<B, is_store> ail_line_perms{};
#endif

/* Apple GPU tiles are at most 16 KiB = 256 64-byte cache lines. */
#define AIL_MAX_TILE_LINES 256u

/* What every 64-byte line of a box needs, built lazily on first use. */
struct ail_line_tables {
   /* Whether a 64-byte line holds the canonical Z-order block for its element
    * size (always true for Apple's NxN and 2NxN tiles):
    *   - B=1:  8x8 (8 rows x  8 B), NEON vqtbl4q
    *   - B=2:  8x4 (4 rows x 16 B), NEON vqtbl4q
    *   - B=4:  4x4 (4 rows x 16 B), NEON zip1/zip2 u64 (no table)
    *   - B=8:  4x2 (2 rows x 32 B), 4x16 B row-half shuffle (no ALU)
    *   - B=16: 2x2 (2 rows x 32 B), 2x32 B contiguous rows (no shuffle)
    */
   bool fast;
   bool have_tile_offs;
   /* Fallback when !fast (or for B<=2 on non-arm64): linear byte offset of each
    * element inside a 64-byte line. */
   size_t offs[64];
   /* Linear byte offset of each 64-byte line inside a whole tile, computed once
    * per box so multi-tile copies skip per-line Morton decoding. */
   size_t tile_offs[AIL_MAX_TILE_LINES];
};

/* The tables of a box's lines, for its pitch and the tile's Z-order */
template <unsigned B>
static void
ail_line_tables_init(struct ail_line_tables *tab, size_t linear_pitch_B,
                     unsigned space_mask_x, unsigned space_mask_y)
{
   constexpr unsigned n = 64 / B;
   constexpr unsigned std_mask_x = 0x55555555u & (n - 1);
   constexpr unsigned std_mask_y = 0xaaaaaaaau & (n - 1);

   tab->fast = ((n - 1) & space_mask_x) == std_mask_x &&
               ((n - 1) & space_mask_y) == std_mask_y;
   tab->have_tile_offs = false;

   if (tab->fast) {
#if defined(__aarch64__)
      return;
#else
      if constexpr (B >= 4)
         return;
#endif
   }

   for (unsigned e = 0; e < n; ++e)
      tab->offs[e] = ail_compact_bits(e & space_mask_x) * B +
                     ail_compact_bits((e & space_mask_y) >> 1) * linear_pitch_B;
}

template <unsigned B>
static void
ail_line_tables_init_tile_offs(struct ail_line_tables *tab,
                               size_t linear_pitch_B, unsigned area,
                               unsigned space_mask_x, unsigned space_mask_y)
{
   constexpr unsigned n = 64 / B;
   unsigned nlines = area / n;

   if (tab->have_tile_offs || nlines > AIL_MAX_TILE_LINES)
      return;

   for (unsigned k = 0; k < nlines; ++k) {
      unsigned i = k * n;
      unsigned bx = ail_compact_bits(i & space_mask_x);
      unsigned by = ail_compact_bits((i & space_mask_y) >> 1);
      tab->tile_offs[k] = by * linear_pitch_B + bx * B;
   }
   tab->have_tile_offs = true;
}

/*
 * Move one 64-byte line of the tile at t from or to its block of linear rows
 * at l. Every path reads or writes the tiled side (usually write-combined
 * memory) as one sequential 64-byte line.
 */
template <unsigned B, bool is_store>
static inline void
ail_line(uint8_t *t, uint8_t *l, size_t linear_pitch_B, const size_t *offs,
         bool fast
#if defined(__aarch64__)
         ,
         UNUSED uint8x16x4_t perm
#endif
)
{
   if (fast) {
      if constexpr (B == 16) {
         /* 2x2 elements = two 32-byte rows in exact linear order. */
         uint8_t *r1 = l + linear_pitch_B;
#if defined(__aarch64__)
         if constexpr (is_store) {
            uint8x16x4_t v = {{
               vld1q_u8(l),
               vld1q_u8(l + 16),
               vld1q_u8(r1),
               vld1q_u8(r1 + 16),
            }};
            vst1q_u8_x4(t, v);
         } else {
            uint8x16x4_t q = vld1q_u8_x4(t);
            vst1q_u8(l, q.val[0]);
            vst1q_u8(l + 16, q.val[1]);
            vst1q_u8(r1, q.val[2]);
            vst1q_u8(r1 + 16, q.val[3]);
         }
#else
         uint8_t blk[64];
         if constexpr (is_store) {
            memcpy(blk, l, 32);
            memcpy(blk + 32, r1, 32);
            memcpy(t, blk, sizeof(blk));
         } else {
            memcpy(blk, t, sizeof(blk));
            memcpy(l, blk, 32);
            memcpy(r1, blk + 32, 32);
         }
#endif
         return;
      } else if constexpr (B == 8) {
         /* 4x2 elements: row0={0,1,4,5}, row1={2,3,6,7} -> 16-byte halves. */
         uint8_t *r1 = l + linear_pitch_B;
#if defined(__aarch64__)
         if constexpr (is_store) {
            uint8x16x4_t v = {{
               vld1q_u8(l),
               vld1q_u8(r1),
               vld1q_u8(l + 16),
               vld1q_u8(r1 + 16),
            }};
            vst1q_u8_x4(t, v);
         } else {
            uint8x16x4_t q = vld1q_u8_x4(t);
            vst1q_u8(l, q.val[0]);
            vst1q_u8(r1, q.val[1]);
            vst1q_u8(l + 16, q.val[2]);
            vst1q_u8(r1 + 16, q.val[3]);
         }
#else
         uint8_t blk[64];
         if constexpr (is_store) {
            memcpy(blk + 0, l, 16);
            memcpy(blk + 16, r1, 16);
            memcpy(blk + 32, l + 16, 16);
            memcpy(blk + 48, r1 + 16, 16);
            memcpy(t, blk, sizeof(blk));
         } else {
            memcpy(blk, t, sizeof(blk));
            memcpy(l, blk + 0, 16);
            memcpy(r1, blk + 16, 16);
            memcpy(l + 16, blk + 32, 16);
            memcpy(r1 + 16, blk + 48, 16);
         }
#endif
         return;
      } else if constexpr (B == 4) {
         /* 4x4 elements: 4 rows of 16 bytes, transposed by 64-bit pair zips. */
#if defined(__aarch64__)
         if constexpr (is_store) {
            uint64x2_t r0 = vreinterpretq_u64_u8(vld1q_u8(l));
            uint64x2_t r1 = vreinterpretq_u64_u8(vld1q_u8(l + linear_pitch_B));
            uint64x2_t r2 =
               vreinterpretq_u64_u8(vld1q_u8(l + 2 * linear_pitch_B));
            uint64x2_t r3 =
               vreinterpretq_u64_u8(vld1q_u8(l + 3 * linear_pitch_B));
            uint8x16x4_t v = {{
               vreinterpretq_u8_u64(vzip1q_u64(r0, r1)),
               vreinterpretq_u8_u64(vzip2q_u64(r0, r1)),
               vreinterpretq_u8_u64(vzip1q_u64(r2, r3)),
               vreinterpretq_u8_u64(vzip2q_u64(r2, r3)),
            }};
            vst1q_u8_x4(t, v);
         } else {
            uint8x16x4_t q = vld1q_u8_x4(t);
            uint64x2_t t0 = vreinterpretq_u64_u8(q.val[0]);
            uint64x2_t t1 = vreinterpretq_u64_u8(q.val[1]);
            uint64x2_t t2 = vreinterpretq_u64_u8(q.val[2]);
            uint64x2_t t3 = vreinterpretq_u64_u8(q.val[3]);
            vst1q_u8(l, vreinterpretq_u8_u64(vzip1q_u64(t0, t1)));
            vst1q_u8(l + linear_pitch_B,
                     vreinterpretq_u8_u64(vzip2q_u64(t0, t1)));
            vst1q_u8(l + 2 * linear_pitch_B,
                     vreinterpretq_u8_u64(vzip1q_u64(t2, t3)));
            vst1q_u8(l + 3 * linear_pitch_B,
                     vreinterpretq_u8_u64(vzip2q_u64(t2, t3)));
         }
#else
         uint64_t blk[8];
         if constexpr (is_store) {
            uint8_t *r1 = l + linear_pitch_B;
            uint8_t *r2 = l + 2 * linear_pitch_B;
            uint8_t *r3 = l + 3 * linear_pitch_B;
            memcpy(&blk[0], l, 8);
            memcpy(&blk[2], l + 8, 8);
            memcpy(&blk[1], r1, 8);
            memcpy(&blk[3], r1 + 8, 8);
            memcpy(&blk[4], r2, 8);
            memcpy(&blk[6], r2 + 8, 8);
            memcpy(&blk[5], r3, 8);
            memcpy(&blk[7], r3 + 8, 8);
            memcpy(t, blk, sizeof(blk));
         } else {
            uint8_t *r1 = l + linear_pitch_B;
            uint8_t *r2 = l + 2 * linear_pitch_B;
            uint8_t *r3 = l + 3 * linear_pitch_B;
            memcpy(blk, t, sizeof(blk));
            memcpy(l, &blk[0], 8);
            memcpy(l + 8, &blk[2], 8);
            memcpy(r1, &blk[1], 8);
            memcpy(r1 + 8, &blk[3], 8);
            memcpy(r2, &blk[4], 8);
            memcpy(r2 + 8, &blk[6], 8);
            memcpy(r3, &blk[5], 8);
            memcpy(r3 + 8, &blk[7], 8);
         }
#endif
         return;
      } else {
         /* B == 1 (8x8) or B == 2 (8x4): NEON 64-byte table lookup on arm64. */
#if defined(__aarch64__)
         constexpr unsigned rows = 64 / (8 * B);
         uint8x16x4_t q;

         if constexpr (is_store) {
            for (unsigned r = 0; r < 4; ++r) {
               if constexpr (rows == 8)
                  q.val[r] =
                     vcombine_u8(vld1_u8(l + 2 * r * linear_pitch_B),
                                 vld1_u8(l + (2 * r + 1) * linear_pitch_B));
               else
                  q.val[r] = vld1q_u8(l + r * linear_pitch_B);
            }
            uint8x16x4_t v = {{vqtbl4q_u8(q, perm.val[0]),
                               vqtbl4q_u8(q, perm.val[1]),
                               vqtbl4q_u8(q, perm.val[2]),
                               vqtbl4q_u8(q, perm.val[3])}};
            vst1q_u8_x4(t, v);
         } else {
            q = vld1q_u8_x4(t);
            for (unsigned r = 0; r < 4; ++r) {
               uint8x16_t v = vqtbl4q_u8(q, perm.val[r]);

               if constexpr (rows == 8) {
                  vst1_u8(l + 2 * r * linear_pitch_B, vget_low_u8(v));
                  vst1_u8(l + (2 * r + 1) * linear_pitch_B, vget_high_u8(v));
               } else {
                  vst1q_u8(l + r * linear_pitch_B, v);
               }
            }
         }
         return;
#endif
      }
   }

   constexpr unsigned n = 64 / B;
   uint8_t blk[64];

   if constexpr (is_store) {
      for (unsigned e = 0; e < n; ++e)
         memcpy(blk + e * B, l + offs[e], B);
      memcpy(t, blk, sizeof(blk));
   } else {
      memcpy(blk, t, sizeof(blk));
      for (unsigned e = 0; e < n; ++e)
         memcpy(l + offs[e], blk + e * B, B);
   }
}

/*
 * The lines of a whole tile, in order: the tiled side is one sequential run.
 * linear points at the tile's first element. Not inlined, like
 * ail_lines_interior: in a function that calls nothing, the permutation stays
 * in registers. The fast flag is copied out of the tables first, as a store
 * through the tile may alias them.
 */
template <unsigned B, bool is_store>
static ATTRIBUTE_NOINLINE void
ail_lines_tile(uint8_t *tile, uint8_t *linear, size_t linear_pitch_B,
               unsigned area, unsigned space_mask_x, unsigned space_mask_y,
               const struct ail_line_tables *tab)
{
   constexpr unsigned n = 64 / B;
   const size_t *offs = tab->offs;
   bool fast = tab->fast;
#if defined(__aarch64__)
   uint8x16x4_t perm{};
   if constexpr (B <= 2)
      perm = vld1q_u8_x4((ail_line_perms<B, is_store>.p));
#endif

   if (likely(tab->have_tile_offs)) {
      const size_t *tile_offs = tab->tile_offs;
      const unsigned nlines = area / n;

      for (unsigned k = 0; k < nlines; ++k) {
         ail_line<B, is_store>(tile + (size_t)k * 64, linear + tile_offs[k],
                               linear_pitch_B, offs, fast
#if defined(__aarch64__)
                               ,
                               perm
#endif
         );
      }
      return;
   }

   for (unsigned i = 0; i < area; i += n) {
      unsigned bx = ail_compact_bits(i & space_mask_x);
      unsigned by = ail_compact_bits((i & space_mask_y) >> 1);

      ail_line<B, is_store>(tile + (size_t)i * B,
                            linear + by * linear_pitch_B + bx * B,
                            linear_pitch_B, offs, fast
#if defined(__aarch64__)
                            ,
                            perm
#endif
      );
   }
}

/*
 * The whole lines of a partially covered tile: the blocks from dx0,dy0 to
 * dx1,dy1 of the tile (exclusive, on line boundaries), linear pointing at
 * dx0,dy0. The Z-order offsets step a line at a time within their masks, as
 * in memcpy_small_el.
 */
template <unsigned B, bool is_store>
static ATTRIBUTE_NOINLINE void
ail_lines_interior(uint8_t *tile, uint8_t *linear, size_t linear_pitch_B,
                   unsigned dx0, unsigned dy0, unsigned dx1, unsigned dy1,
                   unsigned line_w, unsigned line_h, unsigned space_mask_x,
                   unsigned space_mask_y, const struct ail_line_tables *tab)
{
   const size_t *offs = tab->offs;
   bool fast = tab->fast;
   unsigned step_x = ail_space_bits(line_w);
   unsigned step_y = ail_space_bits(line_h) << 1;
   unsigned x_start = ail_space_bits(dx0), y_offs = ail_space_bits(dy0) << 1;
#if defined(__aarch64__)
   uint8x16x4_t perm{};
   if constexpr (B <= 2)
      perm = vld1q_u8_x4((ail_line_perms<B, is_store>.p));
#endif

   for (unsigned dy = dy0; dy < dy1; dy += line_h) {
      uint8_t *l = linear + (dy - dy0) * linear_pitch_B;
      unsigned x_offs = x_start;

      for (unsigned dx = dx0; dx < dx1; dx += line_w) {
         ail_line<B, is_store>(tile + (size_t)(y_offs + x_offs) * B,
                               l + (dx - dx0) * B, linear_pitch_B, offs, fast
#if defined(__aarch64__)
                               ,
                               perm
#endif
         );
         x_offs = ((x_offs | ~space_mask_x) + step_x) & space_mask_x;
      }
      y_offs = ((y_offs | ~space_mask_y) + step_y) & space_mask_y;
   }
}

/*
 * Move a box in element (block) coordinates using 64-byte sequential tiled
 * lines for every element size (1, 2, 4, 8, and 16 bytes — both uncompressed
 * pixels and block-compressed BC/ETC/ASTC blocks). Write-combined memory needs
 * sequential whole-line reads and writes: scalar element access made 4K uploads
 * take ~15-40 ms. In a tile the box only partially covers (such as the bottom
 * tiles of 1080p/1440p/2160p surfaces or sub-rect updates), the whole 64-byte
 * lines inside the box take the same fast path and at most four edge strips
 * fall back to memcpy_small_el.
 */
template <unsigned B, bool is_store>
static void
ail_lines(void *_tiled, void *_linear, const struct ail_layout *tiled_layout,
          unsigned level, size_t linear_pitch_B, unsigned sx_el, unsigned sy_el,
          unsigned swidth_el, unsigned sheight_el)
{
   constexpr unsigned n = 64 / B;
   struct ail_tile tile_size = tiled_layout->tilesize_el[level];
   unsigned tw = tile_size.width_el, th = tile_size.height_el;
   unsigned area = tw * th;
   unsigned tiles_per_row = DIV_ROUND_UP(tiled_layout->stride_el[level], tw);
   unsigned space_mask_x = ail_space_mask(tw);
   unsigned space_mask_y = ail_space_mask(th) << 1;
   unsigned ex_el = sx_el + swidth_el, ey_el = sy_el + sheight_el;
   uint8_t *tiled = (uint8_t *)_tiled;
   uint8_t *linear = (uint8_t *)_linear;
   struct ail_line_tables tab;
   bool have_tab = false;
   /* Built for the box's first line: a box of no whole line needs none */
   auto tables = [&]() {
      if (!have_tab)
         ail_line_tables_init<B>(&tab, linear_pitch_B, space_mask_x,
                                 space_mask_y);
      have_tab = true;
      return &tab;
   };
   /* The block a line holds: line_w x line_h elements */
   unsigned line_w = ail_compact_bits((n - 1) & space_mask_x) + 1;
   unsigned line_h = ail_compact_bits(((n - 1) & space_mask_y) >> 1) + 1;

   assert(util_is_power_of_two_nonzero(line_w) &&
          util_is_power_of_two_nonzero(line_h));
   assert(line_w * line_h == n);

   for (unsigned ty = sy_el / th; ty <= (ey_el - 1) / th; ++ty) {
      unsigned y0 = ty * th;

      for (unsigned tx = sx_el / tw; tx <= (ex_el - 1) / tw; ++tx) {
         unsigned x0 = tx * tw;
         uint8_t *tile = tiled + (size_t)(ty * tiles_per_row + tx) * area * B;

         if (x0 >= sx_el && x0 + tw <= ex_el && y0 >= sy_el &&
             y0 + th <= ey_el) {
            uint8_t *l =
               linear + (y0 - sy_el) * linear_pitch_B + (x0 - sx_el) * B;
            struct ail_line_tables *t = tables();
            ail_line_tables_init_tile_offs<B>(t, linear_pitch_B, area,
                                              space_mask_x, space_mask_y);
            ail_lines_tile<B, is_store>(tile, l, linear_pitch_B, area,
                                        space_mask_x, space_mask_y, t);
            continue;
         }

         /* The box in this tile (p to q), and the whole lines in it (i to j) */
         unsigned px = MAX2(x0, sx_el), py = MAX2(y0, sy_el);
         unsigned qx = MIN2(x0 + tw, ex_el), qy = MIN2(y0 + th, ey_el);
         unsigned ix = x0 + ((px - x0 + line_w - 1) & ~(line_w - 1));
         unsigned iy = y0 + ((py - y0 + line_h - 1) & ~(line_h - 1));
         unsigned jx = x0 + ((qx - x0) & ~(line_w - 1));
         unsigned jy = y0 + ((qy - y0) & ~(line_h - 1));
         unsigned rect[5][4] = {
            {px, py, qx, qy}, /* no whole line: the box in the tile */
            {px, py, qx, iy}, /* or the strips above, */
            {px, jy, qx, qy}, /* below, */
            {px, iy, ix, jy}, /* left of */
            {jx, iy, qx, jy}, /* and right of the whole lines */
         };
         bool lines = ix < jx && iy < jy;

         for (unsigned r = lines ? 1 : 0; r < (lines ? 5 : 1); ++r) {
            unsigned *b = rect[r];

            if (b[0] < b[2] && b[1] < b[3]) {
               uint8_t *l = linear + (b[1] - sy_el) * linear_pitch_B +
                            (b[0] - sx_el) * B;

               memcpy_small_el<B, is_store>(_tiled, l, tiled_layout, level,
                                            linear_pitch_B, b[0], b[1],
                                            b[2] - b[0], b[3] - b[1]);
            }
         }

         if (lines) {
            uint8_t *l =
               linear + (iy - sy_el) * linear_pitch_B + (ix - sx_el) * B;

            ail_lines_interior<B, is_store>(
               tile, l, linear_pitch_B, ix - x0, iy - y0, jx - x0, jy - y0,
               line_w, line_h, space_mask_x, space_mask_y, tables());
         }
      }
   }
}

/* Whether ail_lines handles the box: a tile of contiguous 64-byte lines */
static bool
ail_lines_ok(const struct ail_layout *tiled_layout, unsigned level,
             unsigned blocksize_B, unsigned swidth_el, unsigned sheight_el)
{
   if (!swidth_el || !sheight_el)
      return false;

   struct ail_tile tile_size = tiled_layout->tilesize_el[level];
   unsigned n = 64 / blocksize_B;
   if (tile_size.width_el * tile_size.height_el < n)
      return false;

   unsigned space_mask_x = ail_space_mask(tile_size.width_el);
   unsigned space_mask_y = ail_space_mask(tile_size.height_el) << 1;
   return ((n - 1) & (space_mask_x | space_mask_y)) == (n - 1);
}

template <unsigned B, bool is_store>
static void
ail_access_el(void *_tiled, void *_linear,
              const struct ail_layout *tiled_layout, unsigned level,
              size_t linear_pitch_B, unsigned sx_el, unsigned sy_el,
              unsigned swidth_el, unsigned sheight_el)
{
   if (ail_lines_ok(tiled_layout, level, B, swidth_el, sheight_el))
      ail_lines<B, is_store>(_tiled, _linear, tiled_layout, level,
                             linear_pitch_B, sx_el, sy_el, swidth_el,
                             sheight_el);
   else
      memcpy_small_el<B, is_store>(_tiled, _linear, tiled_layout, level,
                                   linear_pitch_B, sx_el, sy_el, swidth_el,
                                   sheight_el);
}

template <bool is_store>
static void
ail_access(void *_tiled, void *_linear, const struct ail_layout *tiled_layout,
           unsigned level, size_t linear_pitch_B, unsigned sx_px,
           unsigned sy_px, unsigned swidth_px, unsigned sheight_px)
{
   enum pipe_format format = tiled_layout->format;
   ASSERTED unsigned width_px = u_minify(tiled_layout->width_px, level);
   ASSERTED unsigned height_px = u_minify(tiled_layout->height_px, level);
   unsigned blocksize_B = ail_get_blocksize_B(tiled_layout);

   assert(level < tiled_layout->levels && "Mip level out of bounds");
   assert(ail_is_level_twiddled_uncompressed(tiled_layout, level) &&
          "Invalid usage");
   assert((sx_px + swidth_px) <= width_px && "Invalid usage");
   assert((sy_px + sheight_px) <= height_px && "Invalid usage");

   unsigned sx_el = util_format_get_nblocksx(format, sx_px);
   unsigned sy_el = util_format_get_nblocksy(format, sy_px);
   unsigned swidth_el = util_format_get_nblocksx(format, swidth_px);
   unsigned sheight_el = util_format_get_nblocksy(format, sheight_px);
   if (!swidth_el || !sheight_el)
      return;

   switch (blocksize_B) {
   case 1:
      ail_access_el<1, is_store>(_tiled, _linear, tiled_layout, level,
                                 linear_pitch_B, sx_el, sy_el, swidth_el,
                                 sheight_el);
      break;
   case 2:
      ail_access_el<2, is_store>(_tiled, _linear, tiled_layout, level,
                                 linear_pitch_B, sx_el, sy_el, swidth_el,
                                 sheight_el);
      break;
   case 4:
      ail_access_el<4, is_store>(_tiled, _linear, tiled_layout, level,
                                 linear_pitch_B, sx_el, sy_el, swidth_el,
                                 sheight_el);
      break;
   case 8:
      ail_access_el<8, is_store>(_tiled, _linear, tiled_layout, level,
                                 linear_pitch_B, sx_el, sy_el, swidth_el,
                                 sheight_el);
      break;
   case 16:
      ail_access_el<16, is_store>(_tiled, _linear, tiled_layout, level,
                                  linear_pitch_B, sx_el, sy_el, swidth_el,
                                  sheight_el);
      break;
   default:
      UNREACHABLE("Invalid block size");
   }
}

void
ail_detile(void *_tiled, void *_linear, const struct ail_layout *tiled_layout,
           unsigned level, size_t linear_pitch_B, unsigned sx_px,
           unsigned sy_px, unsigned swidth_px, unsigned sheight_px)
{
   ail_access<false>(_tiled, _linear, tiled_layout, level, linear_pitch_B,
                     sx_px, sy_px, swidth_px, sheight_px);
}

void
ail_tile(void *_tiled, void *_linear, const struct ail_layout *tiled_layout,
         unsigned level, size_t linear_pitch_B, unsigned sx_px,
         unsigned sy_px, unsigned swidth_px, unsigned sheight_px)
{
   ail_access<true>(_tiled, _linear, tiled_layout, level, linear_pitch_B, sx_px,
                    sy_px, swidth_px, sheight_px);
}
