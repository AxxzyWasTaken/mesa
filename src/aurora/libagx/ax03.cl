/*
 * Copyright 2026 Asahi Linux contributors
 * SPDX-License-Identifier: MIT
 */
#include "compiler/libcl/libcl.h"

/*
 * AX03 (DRM_FORMAT_MOD_APPLE_INTERCHANGE, 10-bit 4:2:0) to linear P010 decode.
 *
 * One work-item decodes one 8x4 sub-block.
 *   Y:  32 sub-blocks per 32x32 tile (1280 B slot, 32 B meta)
 *   UV:  8 sub-blocks per 16x16 tile ( 640 B slot,  8 B meta)
 * Payload of sub-block k starts at the sum of the sizes of sub-blocks 0..k-1
 * of the same tile.
 *
 * Caller geometry contract (matches libva interchange_layout() / hk_ax03):
 *   out_w/out_h: luma WxH, or chroma DIV_ROUND_UP(W, 2) x DIV_ROUND_UP(H, 2)
 *   cols = DIV_ROUND_UP(out_w, tile_px), rows = DIV_ROUND_UP(out_h, tile_px)
 *   meta_cols = next_pow2(cols), meta_rows = next_pow2(rows)
 *   data_size_B = align128(cols * rows * slot_B)
 *   meta_size_B = align128(meta_cols * meta_rows * (uv ? 8 : 32))
 *
 * Bounds: metadata is read only inside meta_words; payload is read only inside
 * the sub-block's declared length, the tile slot, and data_words (bytes past
 * end_B read as zero); writes go only to pixels inside out_w x out_h.
 * Sub-blocks with metadata byte m == 0 explicitly write zero so reused shadow
 * BOs never retain stale pixels.
 *
 * Output samples are code << 6 (P010). The Y plane is R16, the UV plane R16G16
 * (Cb low, Cr high), both linear with dst_stride_B bytes per row.
 */

struct ax_reader {
   global const uint *data;
   uint w, end_w, end_mask, rb, w0, w1;
};

static inline uint
ax_word_fast(global const uint *data, uint i, uint end_w, uint end_mask)
{
   if (i < end_w)
      return data[i];
   if (i == end_w)
      return end_mask ? (data[i] & end_mask) : 0u;
   return 0u;
}

static inline void
ax_rinit(struct ax_reader *r, global const uint *data, uint byte_addr,
         uint end_B)
{
   uint tail = end_B & 3u;
   r->data = data;
   r->end_w = end_B >> 2;
   r->end_mask = tail ? ((1u << (tail * 8u)) - 1u) : 0u;
   r->w = byte_addr >> 2;
   r->rb = (byte_addr & 3u) * 8u;
   r->w0 = ax_word_fast(data, r->w, r->end_w, r->end_mask);
   r->w1 = ax_word_fast(data, r->w + 1u, r->end_w, r->end_mask);
}

/* LSB-first, n <= 16. */
static inline uint
ax_rget(struct ax_reader *r, uint n)
{
   uint v = ((r->w0 >> r->rb) | ((r->w1 << 1) << (31u - r->rb))) &
            ((1u << n) - 1u);
   r->rb += n;
   if (r->rb >= 32u) {
      r->rb -= 32u;
      r->w += 1u;
      r->w0 = r->w1;
      r->w1 = ax_word_fast(r->data, r->w + 1u, r->end_w, r->end_mask);
   }
   return v;
}

static inline int
ax_sget(struct ax_reader *r, uint n)
{
   uint raw = ax_rget(r, n);
   uint sg = (1u << n) >> 1;
   return (int)(raw ^ sg) - (int)sg;
}

/* Per-8-sample residual group width and bias (W >= 1). */
static inline void
ax_group_params(uint g, uint M, uint W, int B, bool zero, uint *w_out,
                int *b_out)
{
   uint red = (M >> (2u * g)) & 3u;
   uint w = zero ? 0u : (W > red ? W - red : 0u);
   *w_out = w;
   *b_out = w == W ? B : 0;
}

/* Element index inside the 8x4 Morton pair for pixel (x, r). */
static inline uint
ax_elem(uint x, uint r)
{
   return (x & 1u) | ((r & 1u) << 1) | ((x & 2u) << 1) | ((r & 2u) << 2) |
          ((x & 4u) << 2);
}

/* Residuals are stored at s[j + 1]. Mode 1 rebuilds the predictor tree in an
 * order that resolves parents first.
 */
static void
ax_tree(short *s, short anchor)
{
   s[0] = s[7];
   s[7] = anchor;
   s[4] += s[7];
   s[5] += s[7];
   s[6] += s[7];
   s[1] += s[4];
   s[3] += s[6];
   s[2] += s[3];
   s[0] += s[1];
   s[12] += s[7];
   s[13] += s[7];
   s[9] += s[12];
   s[8] += s[9];
   s[11] += s[12];
   s[10] += s[11];
   s[14] += s[12];
   s[15] += s[13];
   s[16] += s[7];
   s[17] += s[16];
   s[18] += s[7];
   s[19] += s[18];
   s[20] += s[17];
   s[21] += s[20];
   s[22] += s[19];
   s[23] += s[22];
   s[24] += s[7];
   s[25] += s[24];
   s[26] += s[24];
   s[27] += s[24];
   s[28] += s[25];
   s[29] += s[28];
   s[30] += s[27];
   s[31] += s[30];
}

static inline void
ax_mode0(short *s, short anchor)
{
   s[0] = 0;
   for (uint e = 0; e < 32; e++)
      s[e] += anchor;
}

static inline uint
ax03_px(short v)
{
   return ((uint)(ushort)v & 1023u) << 6;
}

/* Compact Morton index in the power-of-two metadata grid: x then y bits.
 * 11 bits covers up to 2048 tiles per axis (32768 px UV / 65536 px Y).
 */
static inline uint
ax_meta_index(uint tx, uint ty, uint meta_cols, uint meta_rows)
{
   uint mi = 0, sh = 0;
   for (uint b = 0; b < 11u; b++) {
      if ((1u << b) < meta_cols) {
         mi |= ((tx >> b) & 1u) << sh;
         sh++;
      }
      if ((1u << b) < meta_rows) {
         mi |= ((ty >> b) & 1u) << sh;
         sh++;
      }
   }
   return mi;
}

static inline uint
ax_meta_byte(global const uint *meta, uint first_word, uint j)
{
   return (meta[first_word + (j >> 2)] >> ((j & 3u) * 8u)) & 0xffu;
}

/*
 * Subgroup-convergent front end. Must be called by all 32 lanes in the
 * workgroup before any divergent return.
 *
 * Uses O(1) sub_group_scan_exclusive_add across the 32 lanes of a Y tile (or
 * segmented across the four 8-lane UV tiles in a 32-lane subgroup) to compute
 * each sub-block's payload byte range [start_B, end_B) with zero loops and
 * zero shared memory.
 */
static inline bool
ax_setup_range(uint *meta_out, uint *x0_out, uint *y0_out, uint *start_B_out,
               uint *end_B_out, uint gid, bool uv, uint slot_B, uint mask,
               uint data_words, global const uint *meta, uint meta_words,
               uint cols, uint rows, uint meta_cols, uint meta_rows,
               uint out_w, uint out_h)
{
   const uint count = uv ? 8u : 32u;
   const uint tile_px = uv ? 16u : 32u;
   const uint per_row = tile_px / 8u;
   const uint lid = get_sub_group_local_id();

   uint tile = uv ? (gid >> 3) : get_group_id(0);
   uint k = uv ? (lid & 7u) : lid;
   bool valid_tile = cols != 0 && tile < cols * rows;

   uint tx = valid_tile ? (tile % cols) : 0u;
   uint ty = valid_tile ? (tile / cols) : 0u;
   uint x0 = tx * tile_px + (k % per_row) * 8u;
   uint y0 = ty * tile_px + (k / per_row) * 4u;

   uint mi = valid_tile ? ax_meta_index(tx, ty, meta_cols, meta_rows) : 0u;
   uint words_per_tile = count >> 2;
   uint first_word = mi * words_per_tile;
   bool valid_meta = valid_tile && mi < (meta_words / words_per_tile) &&
                     first_word + words_per_tile <= meta_words;

   uint m = valid_meta ? ax_meta_byte(meta, first_word, k) : 0u;
   uint len_B = m == 0u ? 0u : (m & mask) + 1u;

   /* Convergent subgroup scan across all 32 lanes. Clipped edge sub-blocks
    * inside a valid tile still contribute len_B to later sub-blocks in the
    * same tile before returning false below.
    */
   uint offset_B = sub_group_scan_exclusive_add(len_B);
   /* Inactive tail lanes in a partial UV workgroup still run with len_B = 0. */
   if (uv) {
      uint b1 = sub_group_broadcast(offset_B, 8u);
      uint b2 = sub_group_broadcast(offset_B, 16u);
      uint b3 = sub_group_broadcast(offset_B, 24u);
      uint seg = lid >> 3;
      uint base = (seg == 0u) ? 0u : (seg == 1u) ? b1 : (seg == 2u) ? b2 : b3;
      offset_B -= base;
   }

   if (!valid_meta || x0 >= out_w || y0 >= out_h)
      return false;

   uint slot_word = tile * (slot_B >> 2);
   uint start_B = (slot_word << 2) + min(offset_B, slot_B);
   uint end_B = min(min(slot_word + (slot_B >> 2), data_words) << 2,
                    start_B + len_B);

   *meta_out = m;
   *x0_out = x0;
   *y0_out = y0;
   *start_B_out = start_B;
   *end_B_out = end_B;
   return true;
}

/* Vectorized row store helpers.
 * Shadow BOs are page-aligned and ail_initialize_linear() aligns linear row
 * strides to at least 16 bytes; x0 is always a multiple of 8 elements, so
 * interior stores are naturally aligned for 8B/16B/32B vector writes.
 */

static inline void
ax_store_16B(global uchar *row, uint x0, uint out_w, uint4 v)
{
   if (x0 + 8u <= out_w) {
      *(global uint4 *)(row + x0 * 2u) = v;
   } else {
      uint p[4] = {v.x, v.y, v.z, v.w};
      global ushort *h = (global ushort *)row;
      for (uint i = 0; i < 8u; i++) {
         if (x0 + i < out_w)
            h[x0 + i] = (ushort)((p[i >> 1] >> ((i & 1u) * 16u)) & 0xffffu);
      }
   }
}

static inline void
ax_store_32B(global uchar *row, uint x0, uint out_w, uint4 lo, uint4 hi)
{
   if (x0 + 8u <= out_w) {
      global uint4 *w = (global uint4 *)(row + x0 * 4u);
      w[0] = lo;
      w[1] = hi;
   } else {
      uint p[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
      global ushort *h = (global ushort *)row;
      for (uint i = 0; i < 8u; i++) {
         if (x0 + i < out_w) {
            h[2u * (x0 + i) + 0u] = (ushort)(p[i] & 0xffffu);
            h[2u * (x0 + i) + 1u] = (ushort)(p[i] >> 16);
         }
      }
   }
}

static inline void
ax_fill_16B(global uchar *dst, uint dst_stride_B, uint x0, uint y0, uint out_w,
            uint out_h, uint4 v)
{
   for (uint r = 0; r < 4u && y0 + r < out_h; r++)
      ax_store_16B(dst + (size_t)(y0 + r) * dst_stride_B, x0, out_w, v);
}

static inline void
ax_fill_32B(global uchar *dst, uint dst_stride_B, uint x0, uint y0, uint out_w,
            uint out_h, uint4 v)
{
   for (uint r = 0; r < 4u && y0 + r < out_h; r++)
      ax_store_32B(dst + (size_t)(y0 + r) * dst_stride_B, x0, out_w, v, v);
}

static void
ax03_decode_y(uint gid, global const uint *data, uint data_words,
              global const uint *meta, uint meta_words, global uchar *dst,
              uint dst_stride_B, uint cols, uint rows, uint meta_cols,
              uint meta_rows, uint out_w, uint out_h)
{
   uint m, x0, y0, start_B, end_B;
   if (!ax_setup_range(&m, &x0, &y0, &start_B, &end_B, gid, false, 1280u, 0x3fu,
                       data_words, meta, meta_words, cols, rows, meta_cols,
                       meta_rows, out_w, out_h))
      return;


   /* Fast path: zero (m == 0) or constant (m == 1) block without s[32]. */
   if (m <= 1u) {
      uint fill = 0u;
      if (m == 1u) {
         struct ax_reader rd;
         ax_rinit(&rd, data, start_B, end_B);
         uint v = ax03_px((short)ax_rget(&rd, 10u));
         fill = v | (v << 16);
      }
      ax_fill_16B(dst, dst_stride_B, x0, y0, out_w, out_h, (uint4)(fill));
      return;
   }

   struct ax_reader rd;
   ax_rinit(&rd, data, start_B, end_B);

   short s[32];
   if (m == 39u) {
      for (uint e = 0; e < 32u; e++)
         s[e] = (short)ax_rget(&rd, 10u);
   } else {
      uint mapped = ax_rget(&rd, 1u);
      uint biased = ax_rget(&rd, 1u);
      uint W = ax_rget(&rd, 4u) + 1u;
      short anchor = (short)ax_rget(&rd, 10u);
      uint M = mapped ? ax_rget(&rd, 8u) : 0u;
      int B = biased ? ax_sget(&rd, W) : 0;
      uint wg[4];
      int bg[4];
      for (uint g = 0; g < 4u; g++)
         ax_group_params(g, M, W, B, false, &wg[g], &bg[g]);
      s[0] = 0;
      for (uint j = 0; j < 31u; j++) {
         uint g = (j + 1u) >> 3;
         s[j + 1u] = (short)(ax_sget(&rd, wg[g]) - bg[g]);
      }
      if (m & 64u)
         ax_tree(s, anchor);
      else
         ax_mode0(s, anchor);
   }

   for (uint r = 0; r < 4u && y0 + r < out_h; r++) {
      uint4 v4 = (uint4)(
         ax03_px(s[ax_elem(0u, r)]) | (ax03_px(s[ax_elem(1u, r)]) << 16),
         ax03_px(s[ax_elem(2u, r)]) | (ax03_px(s[ax_elem(3u, r)]) << 16),
         ax03_px(s[ax_elem(4u, r)]) | (ax03_px(s[ax_elem(5u, r)]) << 16),
         ax03_px(s[ax_elem(6u, r)]) | (ax03_px(s[ax_elem(7u, r)]) << 16));
      ax_store_16B(dst + (size_t)(y0 + r) * dst_stride_B, x0, out_w, v4);
   }
}

static void
ax03_decode_uv(uint gid, global const uint *data, uint data_words,
               global const uint *meta, uint meta_words, global uchar *dst,
               uint dst_stride_B, uint cols, uint rows, uint meta_cols,
               uint meta_rows, uint out_w, uint out_h)
{
   uint m, x0, y0, start_B, end_B;
   if (!ax_setup_range(&m, &x0, &y0, &start_B, &end_B, gid, true, 640u, 0x7fu,
                       data_words, meta, meta_words, cols, rows, meta_cols,
                       meta_rows, out_w, out_h))
      return;


   /* Fast path: zero (m == 0) or constant (m == 2) block without cb/cr[32]. */
   if (m == 0u || m == 2u) {
      uint fill = 0u;
      if (m == 2u) {
         struct ax_reader rd;
         ax_rinit(&rd, data, start_B, end_B);
         short a = (short)ax_rget(&rd, 10u);
         short c = (short)ax_rget(&rd, 10u);
         fill = ax03_px(a) | (ax03_px(c) << 16);
      }
      ax_fill_32B(dst, dst_stride_B, x0, y0, out_w, out_h, (uint4)(fill));
      return;
   }

   struct ax_reader rd;
   ax_rinit(&rd, data, start_B, end_B);

   short cb[32], cr[32];
   if (m == 79u) {
      for (uint e = 0; e < 32u; e++) {
         cb[e] = (short)ax_rget(&rd, 10u);
         cr[e] = (short)ax_rget(&rd, 10u);
      }
   } else {
      uint fb = ax_rget(&rd, 5u), fr = ax_rget(&rd, 5u);
      uint Wb = ax_rget(&rd, 4u) + 1u, Wr = ax_rget(&rd, 4u) + 1u;
      short ab = (short)ax_rget(&rd, 10u), ar = (short)ax_rget(&rd, 10u);
      uint Mb = (fb & 4u) ? ax_rget(&rd, 8u) : 0u;
      uint Mr = (fr & 4u) ? ax_rget(&rd, 8u) : 0u;
      int Bb = (fb & 8u) ? ax_sget(&rd, Wb) : 0;
      int Br = (fr & 8u) ? ax_sget(&rd, Wr) : 0;
      uint wb[4], wr[4];
      int bb[4], br[4];
      for (uint g = 0; g < 4u; g++) {
         ax_group_params(g, Mb, Wb, Bb, (fb & 2u) != 0u, &wb[g], &bb[g]);
         ax_group_params(g, Mr, Wr, Br, (fr & 2u) != 0u, &wr[g], &br[g]);
      }
      cb[0] = 0;
      cr[0] = 0;
      for (uint j = 0; j < 31u; j++) {
         uint g = (j + 1u) >> 3;
         cb[j + 1u] = (short)(ax_sget(&rd, wb[g]) - bb[g]);
         cr[j + 1u] = (short)(ax_sget(&rd, wr[g]) - br[g]);
      }
      if (fb & 1u)
         ax_tree(cb, ab);
      else
         ax_mode0(cb, ab);
      if (fr & 1u)
         ax_tree(cr, ar);
      else
         ax_mode0(cr, ar);
   }

   for (uint r = 0; r < 4u && y0 + r < out_h; r++) {
      uint4 lo = (uint4)(
         ax03_px(cb[ax_elem(0u, r)]) | (ax03_px(cr[ax_elem(0u, r)]) << 16),
         ax03_px(cb[ax_elem(1u, r)]) | (ax03_px(cr[ax_elem(1u, r)]) << 16),
         ax03_px(cb[ax_elem(2u, r)]) | (ax03_px(cr[ax_elem(2u, r)]) << 16),
         ax03_px(cb[ax_elem(3u, r)]) | (ax03_px(cr[ax_elem(3u, r)]) << 16));
      uint4 hi = (uint4)(
         ax03_px(cb[ax_elem(4u, r)]) | (ax03_px(cr[ax_elem(4u, r)]) << 16),
         ax03_px(cb[ax_elem(5u, r)]) | (ax03_px(cr[ax_elem(5u, r)]) << 16),
         ax03_px(cb[ax_elem(6u, r)]) | (ax03_px(cr[ax_elem(6u, r)]) << 16),
         ax03_px(cb[ax_elem(7u, r)]) | (ax03_px(cr[ax_elem(7u, r)]) << 16));
      ax_store_32B(dst + (size_t)(y0 + r) * dst_stride_B, x0, out_w, lo, hi);
   }
}

/*
 * Grid: cols * rows * 32 work-items for Y, cols * rows * 8 for UV.
 * data/data_words: plane payload region (cols * rows slots), meta/meta_words:
 * plane metadata region, both clamped by the caller to the bound memory.
 */
KERNEL(32)
libagx_ax03_decode_y(global const uint *data, global const uint *meta,
                     global uchar *dst, uint data_words, uint meta_words,
                     uint dst_stride_B, uint cols, uint rows, uint meta_cols,
                     uint meta_rows, uint out_w, uint out_h)
{
   ax03_decode_y(cl_global_id.x, data, data_words, meta, meta_words, dst,
                 dst_stride_B, cols, rows, meta_cols, meta_rows, out_w, out_h);
}

KERNEL(32)
libagx_ax03_decode_uv(global const uint *data, global const uint *meta,
                      global uchar *dst, uint data_words, uint meta_words,
                      uint dst_stride_B, uint cols, uint rows, uint meta_cols,
                      uint meta_rows, uint out_w, uint out_h)
{
   ax03_decode_uv(cl_global_id.x, data, data_words, meta, meta_words, dst,
                  dst_stride_B, cols, rows, meta_cols, meta_rows, out_w, out_h);
}
