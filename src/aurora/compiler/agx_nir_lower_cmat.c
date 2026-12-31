/*
 * Copyright © 2023 Bas Nieuwenhuizen
 * Copyright © 2024 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */


#include "aurora/lib/agx_abi.h"
#include "agx_nir.h"
#include "agx3_matrix_core.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_range_analysis.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "util/stack_array.h"
#include "util/u_dynarray.h"

static bool fp8_packed(struct glsl_cmat_description desc);

static const struct glsl_type *
remap_matrix_type(struct hash_table *mapping, const struct glsl_type *orig)
{
   struct hash_entry *entry = _mesa_hash_table_search(mapping, orig);

   if (entry)
      return entry->data;

   const struct glsl_type *new_type = orig;

   if (glsl_type_is_cmat(orig)) {
      struct glsl_cmat_description matrix_desc =
         *glsl_get_cmat_description(orig);

      if (fp8_packed(matrix_desc))
         new_type = glsl_vector_type(GLSL_TYPE_UINT16, 4);
      else
         new_type = glsl_vector_type(matrix_desc.element_type,
                                     matrix_desc.rows * matrix_desc.cols / 32);
   } else if (glsl_type_is_array(orig)) {
      const struct glsl_type *elem_type = glsl_get_array_element(orig);
      const struct glsl_type *new_elem_type =
         remap_matrix_type(mapping, elem_type);

      if (elem_type != new_elem_type) {
         new_type = glsl_array_type(new_elem_type, glsl_get_length(orig),
                                    glsl_get_explicit_stride(orig));
      }
   } else if (glsl_type_is_struct(orig)) {
      unsigned i;
      for (i = 0; i < orig->length; i++) {
         const struct glsl_type *field_type = glsl_get_struct_field(orig, i);
         const struct glsl_type *new_field_type =
            remap_matrix_type(mapping, field_type);

         if (field_type != new_field_type) {
            break;
         }
      }

      
      if (i < orig->length) {
         struct glsl_struct_field *fields =
            malloc(sizeof(struct glsl_struct_field) * orig->length);

         
         memcpy(fields, orig->fields.structure,
                sizeof(struct glsl_struct_field) * i);

         
         for (; i < orig->length; i++) {
            fields[i] = *glsl_get_struct_field_data(orig, i);
            fields[i].type = remap_matrix_type(mapping, fields[i].type);
         }

         new_type =
            glsl_struct_type(fields, orig->length, glsl_get_type_name(orig),
                             glsl_struct_type_is_packed(orig));

         free(fields);
      }
   }

   _mesa_hash_table_insert(mapping, orig, (void *)new_type);
   return new_type;
}

static struct glsl_cmat_description
matrix_desc(nir_src src)
{
   return *glsl_get_cmat_description(nir_src_as_deref(src)->type);
}

static nir_def *
load_matrix(nir_builder *b, nir_src src)
{
   struct glsl_cmat_description desc = matrix_desc(src);
   assert((desc.rows == 8 || desc.rows == 16) &&
          desc.cols == desc.rows && desc.scope == SCOPE_SUBGROUP);
   if (fp8_packed(desc))
      return nir_build_load_deref(b, 4, 16, src.ssa, 0);
   return nir_build_load_deref(b, desc.rows * desc.cols / 32, glsl_base_type_bit_size(desc.element_type),
                               src.ssa, 0);
}

static void
store_matrix(nir_builder *b, nir_src dst, nir_def *value)
{
   nir_build_store_deref(b, dst.ssa, value, .write_mask = BITFIELD_MASK(value->num_components));
}

/* Whether the matrix is an A or B operand of a 16x16 GEMM with elements of one
 * of the bit sizes in `sizes` (a mask: 8, 16 or 8 | 16).
 */
static bool
k_relabel_candidate(struct glsl_cmat_description desc, unsigned sizes)
{
   return (desc.use == GLSL_CMAT_USE_A || desc.use == GLSL_CMAT_USE_B) &&
          desc.rows == 16 && desc.cols == 16 && desc.scope == SCOPE_SUBGROUP &&
          (glsl_base_type_bit_size(desc.element_type) & sizes);
}

/* The element sizes K is relabelled for in the 16x16 A and B operands
 * (k_relabel_candidate()) of the shader agx_nir_lower_cmat() is lowering,
 * which k_relabel_legal() decides, the per-instruction set of B loads and
 * products that take the transpose_b layout (layout_16_btk), and the
 * per-instruction set of A loads, C/D loads/stores and products that take the
 * transpose_a + M-relabelled layouts (layout_16_at_mk / layout_16_atm and
 * layout_16_m). Set only while that shader is lowered; every other pass sees
 * the usual layouts.
 */
static bool
fp8_pack_candidate(struct glsl_cmat_description desc)
{
   return (desc.use == GLSL_CMAT_USE_A || desc.use == GLSL_CMAT_USE_B) &&
          desc.rows == 16 && desc.cols == 16 && desc.scope == SCOPE_SUBGROUP &&
          (desc.element_type == GLSL_TYPE_FLOAT_E4M3FN ||
           desc.element_type == GLSL_TYPE_FLOAT_E5M2);
}

static _Thread_local struct {
   unsigned sizes;
   struct set *bt_instrs;
   struct set *m_instrs;
   bool fp8_packed;
} cmatk;

static bool
fp8_packed(struct glsl_cmat_description desc)
{
   return cmatk.fp8_packed && fp8_pack_candidate(desc);
}

static bool
k_relabelled(struct glsl_cmat_description desc)
{
   return k_relabel_candidate(desc, cmatk.sizes);
}

/* Whether the shader being lowered targets hardware without the 16x16 GEMM,
 * where a 16x16 matrix is four 8x8 tiles (layout_16_tiled) multiplied with
 * the 8x8 matmad. Set during agx_nir_lower_cmat(), agx_nir_lower_cmat_calls(),
 * and agx_nir_lower_cmat_tensor() when targeting a tiled16 encoding.
 */
static _Thread_local bool tiled16;

/* Whether the matrix's elements are placed by its layout table alone
 * (layout_coord()), not by the closed forms of matrix_row()/matrix_col().
 */
static bool
layout_from_table(struct glsl_cmat_description desc)
{
   return k_relabelled(desc) || (tiled16 && desc.rows == 16);
}

/* Whether this cmat_load or cmat_muladd uses the transpose_b layout
 * (layout_16_btk) for its K-relabelled B operand.
 */
static bool
b_transposed(const nir_intrinsic_instr *intr)
{
   return cmatk.bt_instrs && _mesa_set_search(cmatk.bt_instrs, intr) != NULL;
}

/* Whether this cmat_load, cmat_store or cmat_muladd belongs to an M-relabelled
 * transpose_a component (layout_16_at_mk / layout_16_atm for A, layout_16_m
 * for C/D, and AGX3_CMAT_MULADD_TRANSPOSE_A on the GEMM).
 */
static bool
m_relabelled(const nir_intrinsic_instr *intr)
{
   return cmatk.m_instrs && _mesa_set_search(cmatk.m_instrs, intr) != NULL;
}

struct cmat_layout;
static const struct cmat_layout *
matrix_layout(struct glsl_cmat_description desc);
static nir_def *
layout_coord(nir_builder *b, const struct cmat_layout *l, nir_def *lane,
             unsigned element, bool col);

static nir_def *
matrix_row(nir_builder *b, nir_def *lane,
           struct glsl_cmat_description desc, unsigned element)
{
   if (layout_from_table(desc))
      return layout_coord(b, matrix_layout(desc), lane, element, false);
   if (desc.rows == 16) {
      nir_def *base = nir_ior(b, nir_iand_imm(b, lane, 6),
                              nir_iand_imm(b, nir_ushr_imm(b, lane, 1), 8));
      return (element >> 2) ? nir_iadd_imm(b, base, element >> 2) : base;
   }
   return nir_ior(b, nir_iand_imm(b, nir_ushr_imm(b, lane, 1), 3),
                    nir_iand_imm(b, nir_ushr_imm(b, lane, 2), 4));
}

static nir_def *
matrix_col(nir_builder *b, nir_def *lane,
           struct glsl_cmat_description desc, unsigned element)
{
   if (layout_from_table(desc))
      return layout_coord(b, matrix_layout(desc), lane, element, true);
   if (desc.cols == 16) {
      if (desc.use == GLSL_CMAT_USE_A) {
         nir_def *base = nir_ior(b,
            nir_iand_imm(b, nir_ushr_imm(b, lane, 3), 1),
            nir_ishl_imm(b, nir_iand_imm(b, lane, 1), 3));
         unsigned off = (element & 3) << 1;
         return off ? nir_iadd_imm(b, base, off) : base;
      }
      nir_def *base = nir_ior(b,
         nir_ishl_imm(b, nir_iand_imm(b, lane, 1), 2),
         nir_iand_imm(b, lane, 8));
      unsigned off = element & 3;
      return off ? nir_iadd_imm(b, base, off) : base;
   }
   nir_def *base = nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, lane, 1), 1),
                           nir_iand_imm(b, nir_ushr_imm(b, lane, 1), 4));
   return element ? nir_iadd_imm(b, base, element) : base;
}

/* Where a matrix's elements are: bit i of an element's index within its lane
 * and bit j of its lane's subgroup invocation each hold one bit of its row
 * (ROW(k)) or of its column (COL(k)), as matrix_row() and matrix_col() place
 * them. The accumulator and B layouts of a 16x16 GEMM matrix are the same;
 * A differs only in where its column bits are. All uses of an 8x8 matrix, and
 * of a 16x16 one without the GEMM (layout_16_tiled), share one layout.
 */
#define ROW(k)       (k)
#define COL(k)       (8 + (k))
#define COORD_BIT(c) ((c) & 7)
#define TRANSPOSED(c) ((c) ^ 8)

struct cmat_layout {
   unsigned element_bits;
   uint8_t element[3];
   uint8_t lane[5];
};

static const struct cmat_layout layout_16_a = {
   3, {COL(1), COL(2), ROW(0)}, {COL(3), ROW(1), ROW(2), COL(0), ROW(3)},
};
static const struct cmat_layout layout_16 = {
   3, {COL(0), COL(1), ROW(0)}, {COL(2), ROW(1), ROW(2), COL(3), ROW(3)},
};
/*
 * The B operand of a 16x16 GEMM with transpose_b set holds, in element e of
 * lane l,
 *
 *    k = ((l >> 3) & 1) | ((e & 3) << 1) | ((l & 1) << 3)
 *    n = ((l >> 1) & 3) | ((l >> 2) & 4) | ((e >> 2) << 3)
 *
 * that is {ROW(1), ROW(2), COL(3)}, {ROW(3), COL(0), COL(1), ROW(0), COL(2)}:
 * K is placed exactly as layout_16_a places it, and N where layout_16_a has
 * its rows, rotated by one. A lane holds K = k0, k0 + 2, k0 + 4, k0 + 6 of
 * columns n0 and n0 + 8, so a column-major B is read like a row-major A.
 * The GEMM reads B the usual way (layout_16) without transpose_b.
 *
 * The layouts with K relabelled (k_relabelled()): the GEMM pairs the K of
 * A's column bits with the K of B's row bits register by register, so
 * renaming the bits of K the same way in both operands leaves every product
 * as it was. Bits 1, 2, 0 and 3 of K become bits 0, 1, 2 and 3, which puts a
 * lane's four K at four consecutive places: a row of a row-major A, a column
 * of a column-major B with transpose_b (layout_16_btk) and a row of a
 * row-major B without it (layout_16_bk) are each one four-element load. For
 * 8-bit elements that load is also one 32-bit word of the operand registers.
 */
static const struct cmat_layout layout_16_ak = {
   3, {COL(0), COL(1), ROW(0)}, {COL(3), ROW(1), ROW(2), COL(2), ROW(3)},
};
static const struct cmat_layout layout_16_bk = {
   3, {COL(0), COL(1), ROW(2)}, {COL(2), ROW(0), ROW(1), COL(3), ROW(3)},
};
static const struct cmat_layout layout_16_btk = {
   3, {ROW(0), ROW(1), COL(3)}, {ROW(3), COL(0), COL(1), ROW(2), COL(2)},
};
/*
 * The A operand of a 16x16 floating-point GEMM with transpose_a set holds the
 * transpose of layout_16_a:
 *
 *    {ROW(1), ROW(2), COL(0)}, {ROW(3), COL(1), COL(2), ROW(0), COL(3)}
 *
 * Renaming bits 1, 2, 0 and 3 of M (A's rows and C/D's rows alike) to 0, 1, 2
 * and 3 preserves (P_m A) B = P_m (A B), puts a lane's four rows of a
 * column-major A at four consecutive elements (two vec4 loads) and keeps a
 * lane's four columns of a row-major C/D consecutive (layout_16_m). Applies
 * both with and without K relabelling (layout_16_at_mk vs layout_16_atm) and
 * orthogonally to transpose_b.
 */
static const struct cmat_layout layout_16_atm = {
   3, {ROW(0), ROW(1), COL(0)}, {ROW(3), COL(1), COL(2), ROW(2), COL(3)},
};
static const struct cmat_layout layout_16_at_mk = {
   3, {ROW(0), ROW(1), COL(2)}, {ROW(3), COL(0), COL(1), ROW(2), COL(3)},
};
static const struct cmat_layout layout_16_m = {
   3, {COL(0), COL(1), ROW(2)}, {COL(2), ROW(0), ROW(1), COL(3), ROW(3)},
};
static const struct cmat_layout layout_8 = {
   1, {COL(0)}, {COL(1), ROW(0), ROW(1), COL(2), ROW(2)},
};
/* A 16x16 matrix without the GEMM (tiled16): tile (ROW(3), COL(3)) is an 8x8
 * matrix in layout_8's lanes, held in elements 2 ROW(3) + 4 COL(3) and the
 * next, the two registers an 8x8 matmad takes. All uses share it, so a 16x16
 * product is eight 8x8 ones on whole tiles, with no exchange between lanes.
 */
static const struct cmat_layout layout_16_tiled = {
   3, {COL(0), ROW(3), COL(3)}, {COL(1), ROW(0), ROW(1), COL(2), ROW(2)},
};

static const struct cmat_layout *
matrix_layout(struct glsl_cmat_description desc)
{
   assert((desc.rows == 8 || desc.rows == 16) && desc.cols == desc.rows);
   if (desc.rows == 8)
      return &layout_8;
   if (tiled16)
      return &layout_16_tiled;
   if (k_relabelled(desc))
      return desc.use == GLSL_CMAT_USE_A ? &layout_16_ak : &layout_16_bk;
   return desc.use == GLSL_CMAT_USE_A ? &layout_16_a : &layout_16;
}

static const struct cmat_layout *
instr_matrix_layout(const nir_intrinsic_instr *intr,
                    struct glsl_cmat_description desc)
{
   if (b_transposed(intr))
      return &layout_16_btk;
   if (m_relabelled(intr)) {
      if (desc.use == GLSL_CMAT_USE_A)
         return k_relabelled(desc) ? &layout_16_at_mk : &layout_16_atm;
      assert(desc.use == GLSL_CMAT_USE_ACCUMULATOR);
      return &layout_16_m;
   }
   return NULL;
}

static int
find_element_bit(const struct cmat_layout *l, unsigned coord)
{
   for (unsigned i = 0; i < l->element_bits; ++i) {
      if (l->element[i] == coord)
         return i;
   }
   return -1;
}

static int
find_lane_bit(const struct cmat_layout *l, unsigned coord)
{
   for (unsigned j = 0; j < 5; ++j) {
      if (l->lane[j] == coord)
         return j;
   }
   return -1;
}

/* The row (or column) of a lane's element `element` */
static nir_def *
layout_coord(nir_builder *b, const struct cmat_layout *l, nir_def *lane,
             unsigned element, bool col)
{
   unsigned imm = 0;
   for (unsigned i = 0; i < l->element_bits; ++i) {
      if ((l->element[i] >= COL(0)) == col && (element & (1 << i)))
         imm |= 1 << COORD_BIT(l->element[i]);
   }
   nir_def *coord = NULL;
   for (unsigned j = 0; j < 5; ++j) {
      if ((l->lane[j] >= COL(0)) != col)
         continue;
      nir_def *bit = nir_iand_imm(b, lane, 1 << j);
      unsigned to = COORD_BIT(l->lane[j]);
      bit = to >= j ? nir_ishl_imm(b, bit, to - j) : nir_ushr_imm(b, bit, j - to);
      coord = coord ? nir_ior(b, coord, bit) : bit;
   }
   if (!coord)
      return nir_imm_int(b, imm);
   return imm ? nir_iadd_imm(b, coord, imm) : coord;
}

/* out[i] = subgroupShuffleXor(in[i], mask). The 16-bit values go two to a
 * 32-bit shuffle, which is one instruction for a constant mask.
 */
static void
shuffle_xor_values(nir_builder *b, nir_def **in, nir_def **out, unsigned count,
                   unsigned mask)
{
   nir_def *m = nir_imm_int(b, mask);
   for (unsigned i = 0; i < count; ++i) {
      if (in[i]->bit_size == 32) {
         out[i] = nir_shuffle_xor(b, in[i], m);
      } else if (in[i]->bit_size == 16) {
         if (i + 1 < count) {
            nir_def *pair = nir_shuffle_xor(b, nir_pack_32_2x16_split(b, in[i], in[i + 1]), m);
            out[i] = nir_unpack_32_2x16_split_x(b, pair);
            out[++i] = nir_unpack_32_2x16_split_y(b, pair);
         } else {
            out[i] = nir_u2u16(b, nir_shuffle_xor(b, nir_u2u32(b, in[i]), m));
         }
      } else {
         assert(in[i]->bit_size == 8);
         unsigned n = MIN2(4u, count - i);
         nir_def *packed = nir_u2u32(b, in[i]);
         for (unsigned k = 1; k < n; ++k)
            packed = nir_ior(b, packed, nir_ishl_imm(b, nir_u2u32(b, in[i + k]), 8 * k));
         nir_def *shuf = nir_shuffle_xor(b, packed, m);
         for (unsigned k = 0; k < n; ++k)
            out[i + k] = nir_u2u8(b, k ? nir_ushr_imm(b, shuf, 8 * k) : shuf);
         i += n - 1;
      }
   }
}

/* Swap what element bit i and lane bit j of the matrix in v hold: of each pair
 * of elements differing in bit i, a lane keeps the one that stays and trades
 * the other with the lane differing in bit j.
 */
static void
exchange_bits(nir_builder *b, nir_def **v, struct cmat_layout *l, unsigned i,
              unsigned j, nir_def *lane)
{
   unsigned count = 1 << l->element_bits, pairs = 0;
   nir_def *upper = nir_i2b(b, nir_iand_imm(b, lane, 1 << j));
   nir_def *send[4], *recv[4];
   for (unsigned e = 0; e < count; ++e) {
      if (!(e & (1 << i)))
         send[pairs++] = nir_bcsel(b, upper, v[e], v[e | (1 << i)]);
   }
   shuffle_xor_values(b, send, recv, pairs, 1 << j);
   pairs = 0;
   for (unsigned e = 0; e < count; ++e) {
      if (e & (1 << i))
         continue;
      v[e] = nir_bcsel(b, upper, recv[pairs], v[e]);
      v[e | (1 << i)] = nir_bcsel(b, upper, v[e | (1 << i)], recv[pairs]);
      pairs++;
   }
   uint8_t tmp = l->element[i];
   l->element[i] = l->lane[j];
   l->lane[j] = tmp;
}

/* Move a matrix's elements from layout `from` to layout `to` (with the same
 * coordinates). Each lane bit that holds the wrong coordinate trades it with
 * the element bit that holds the right one; a coordinate that is in another
 * lane bit goes through an element bit first. What is left is a renaming of
 * the elements within each lane.
 */
static nir_def *
permute_matrix(nir_builder *b, nir_def *value, struct cmat_layout from,
               const struct cmat_layout *to)
{
   nir_def *v[8], *out[8];
   unsigned count = 1 << from.element_bits;
   assert(value->num_components == count && to->element_bits == from.element_bits);
   for (unsigned e = 0; e < count; ++e)
      v[e] = nir_channel(b, value, e);

   nir_def *lane = nir_load_subgroup_invocation(b);
   for (unsigned j = 0; j < 5; ++j) {
      while (from.lane[j] != to->lane[j]) {
         int i = find_element_bit(&from, to->lane[j]);
         if (i >= 0) {
            exchange_bits(b, v, &from, i, j, lane);
            continue;
         }
         /* Bring it in from lane bit k, through the element bit whose
          * coordinate lane bit k wants if there is one.
          */
         int k = find_lane_bit(&from, to->lane[j]);
         assert(k > (int)j);
         i = find_element_bit(&from, to->lane[k]);
         exchange_bits(b, v, &from, i >= 0 ? i : 0, k, lane);
      }
   }
   for (unsigned e = 0; e < count; ++e) {
      unsigned src = 0;
      for (unsigned i = 0; i < from.element_bits; ++i) {
         if (e & (1 << i))
            src |= 1 << find_element_bit(&from, to->element[i]);
      }
      out[e] = v[src];
   }
   return nir_vec(b, out, count);
}

/* The memory of matrix element `element` of this lane, or of the one `skip`
 * elements after it along its row (a column, for a column-major layout).
 */
static nir_deref_instr *
matrix_memory_at(nir_builder *b, nir_intrinsic_instr *intr, unsigned element,
                 unsigned skip, bool robust_ssbo)
{
   const bool store = intr->intrinsic == nir_intrinsic_cmat_store;
   struct glsl_cmat_description desc = matrix_desc(intr->src[store ? 1 : 0]);
   nir_deref_instr *ptr = nir_src_as_deref(intr->src[store ? 0 : 1]);
   nir_def *lane = nir_load_subgroup_invocation(b);
   const struct cmat_layout *override = instr_matrix_layout(intr, desc);
   nir_def *row = override ? layout_coord(b, override, lane, element, false)
                           : matrix_row(b, lane, desc, element);
   nir_def *col = override ? layout_coord(b, override, lane, element, true)
                           : matrix_col(b, lane, desc, element);
   if (nir_intrinsic_matrix_layout(intr) == GLSL_MATRIX_LAYOUT_COLUMN_MAJOR) {
      nir_def *tmp = row; row = col; col = tmp;
   }
   const unsigned bits = ptr->def.bit_size;
   const unsigned ptr_elem_bytes =
      glsl_get_vector_elements(ptr->type) * glsl_get_bit_size(ptr->type) / 8;
   const unsigned elem_bytes = glsl_base_type_bit_size(desc.element_type) / 8;

   /* Storage-buffer bounded addresses carry a 32-bit byte offset; plain 32-bit
    * row * stride * ptr_elem_bytes + col * elem_bytes + base arithmetic can
    * wrap back into bounds for large strides or offsets. Compute the byte
    * offset in 64 bits and saturate overflows to UINT32_MAX - (elem_bytes - 1),
    * which always fails both load and store bounds checks. */
   if (robust_ssbo && bits == 32 && nir_deref_mode_is(ptr, nir_var_mem_ssbo)) {
      nir_def *base32 = nir_deref_buffer_offset(b, 32, &ptr->def);
      nir_def *base64 = nir_u2u64(b, base32);
      nir_def *stride_src = intr->src[2].ssa;
      nir_def *stride64 = nir_u2u64(b, stride_src);
      nir_def *stride_ok =
         stride_src->bit_size > 32
            ? nir_ior(b, nir_ieq_imm(b, row, 0),
                      nir_ule_imm(b, stride64, UINT32_MAX))
            : nir_imm_true(b);
      nir_def *row_bytes =
         nir_imul_imm(b, nir_imul(b, nir_u2u64(b, row), stride64),
                      ptr_elem_bytes);
      nir_def *col_bytes =
         nir_imul_imm(b, nir_u2u64(b, nir_iadd_imm(b, col, skip)), elem_bytes);
      nir_def *delta64 = nir_iadd(b, row_bytes, col_bytes);
      nir_def *total64 = nir_iadd(b, base64, delta64);
      const uint32_t oob_off = UINT32_MAX - (elem_bytes - 1);
      nir_def *in_u32 =
         nir_iand(b, stride_ok, nir_ule_imm(b, total64, oob_off));
      /* base32 <= oob_off holds for any valid storage-buffer binding offset,
       * so oob_off - base32 does not underflow and lands at exactly oob_off
       * after nir_lower_explicit_io adds base32 back. */
      nir_def *delta32 =
         nir_bcsel(b, in_u32, nir_u2u32(b, delta64),
                   nir_isub(b, nir_imm_int(b, oob_off), base32));
      ptr = nir_build_deref_cast(b, &ptr->def, ptr->modes, glsl_uint8_t_type(),
                                 1);
      ptr = nir_build_deref_ptr_as_array(b, ptr, delta32);
      return nir_build_deref_cast_with_alignment(
         b, &ptr->def, ptr->modes, glsl_scalar_type(desc.element_type), 0,
         elem_bytes, 0);
   }

   nir_def *stride = nir_u2uN(b, intr->src[2].ssa, bits);
   nir_def *row_offset = nir_imul(b, nir_u2uN(b, row, bits), stride);
   ptr = nir_build_deref_cast(b, &ptr->def, ptr->modes, ptr->type,
                              ptr_elem_bytes);
   ptr = nir_build_deref_ptr_as_array(b, ptr, row_offset);
   ptr = nir_build_deref_cast(b, &ptr->def, ptr->modes,
                              glsl_scalar_type(desc.element_type),
                              elem_bytes);
   return nir_build_deref_ptr_as_array(
      b, ptr, nir_u2uN(b, nir_iadd_imm(b, col, skip), bits));
}

/* Whether every row of the matrix memory of a load starts `bytes` aligned.
 * Rows are a whole number of elements of the pointer type apart
 * (matrix_memory_at), so this holds when that type is a multiple of `bytes`
 * and so are the strides of the arrays it is in, up to a pointer cast that
 * is as aligned, or up to a shared variable, which this then aligns. Other
 * variables, and members of structures, may not be.
 */
static bool
matrix_rows_aligned(nir_shader *nir, nir_intrinsic_instr *intr, unsigned bytes)
{
   nir_deref_instr *ptr = nir_src_as_deref(intr->src[1]);
   if (!glsl_type_is_vector_or_scalar(ptr->type) ||
       (glsl_get_vector_elements(ptr->type) * glsl_get_bit_size(ptr->type) / 8) %
          bytes)
      return false;
   while (ptr->deref_type == nir_deref_type_array ||
          ptr->deref_type == nir_deref_type_ptr_as_array) {
      if (nir_deref_instr_array_stride(ptr) % bytes)
         return false;
      ptr = nir_deref_instr_parent(ptr);
   }
   if (ptr->deref_type == nir_deref_type_cast)
      return ptr->cast.align_mul >= bytes && ptr->cast.align_offset % bytes == 0;
   if (ptr->deref_type != nir_deref_type_var ||
       ptr->var->data.mode != nir_var_mem_shared ||
       nir->info.shared_memory_explicit_layout ||
       glsl_type_is_struct_or_ifc(glsl_without_array(ptr->var->type)))
      return false;
   ptr->var->data.alignment = MAX2(ptr->var->data.alignment, bytes);
   return true;
}

/* Whether def * scale is known to be a multiple of `bytes`, a power of two. */
static bool
known_multiple(nir_num_lsb_cache *cache, nir_def *def, unsigned scale,
               unsigned bytes)
{
   return nir_def_num_lsb_zero_cached(cache, nir_get_scalar(def, 0)) +
             ffs(scale) - 1 >= util_logbase2(bytes);
}

/* The shared variable without an explicit layout that holds the matrix `ptr`
 * points to, if its rows (columns), `stride` pointer elements apart, all start
 * a known multiple of `bytes` into it, or NULL. For that the pointer must be
 * reached from the variable through arrays alone, by a multiple of `bytes` at
 * each step. The arrays have no strides yet: elements are going to be packed,
 * as hk's shared_var_info() lays them out.
 */
static nir_variable *
shared_rows_variable(nir_deref_instr *ptr, nir_def *stride, unsigned bytes)
{
   if (!glsl_type_is_vector_or_scalar(ptr->type))
      return NULL;
   nir_num_lsb_cache cache = {0};
   bool aligned = known_multiple(
      &cache, stride,
      glsl_get_vector_elements(ptr->type) * glsl_get_bit_size(ptr->type) / 8,
      bytes);
   while (aligned && (ptr->deref_type == nir_deref_type_array ||
                      ptr->deref_type == nir_deref_type_ptr_as_array)) {
      unsigned size, align;
      glsl_get_natural_size_align_bytes(ptr->type, &size, &align);
      aligned = known_multiple(&cache, ptr->arr.index.ssa,
                               ALIGN_POT(size, align), bytes);
      ptr = nir_deref_instr_parent(ptr);
   }
   nir_num_lsb_cache_fini(&cache);
   return aligned && ptr->deref_type == nir_deref_type_var ? ptr->var : NULL;
}

/* The alignment of the runs of `width` elements a matrix is loaded or stored
 * in, which start a multiple of their length into a row (column).
 * coopMatLoad's pointer and stride are aligned to 16 bytes, so each run is
 * aligned to its size, but where a shared variable without an explicit layout
 * and the arrays in it start is up to the driver. There a run has the
 * alignment of its elements, unless it is known to start a multiple of its
 * size, or of the four bytes the widest access needs, into the variable, which
 * is then aligned to match.
 */
static unsigned
matrix_run_alignment(nir_shader *nir, nir_intrinsic_instr *intr,
                     unsigned elem_bytes, unsigned width)
{
   const bool store = intr->intrinsic == nir_intrinsic_cmat_store;
   nir_deref_instr *ptr = nir_src_as_deref(intr->src[store ? 0 : 1]);
   if (!nir_deref_mode_may_be(ptr, nir_var_mem_shared) ||
       nir->info.shared_memory_explicit_layout)
      return width * elem_bytes;
   const unsigned bytes = MIN2(width * elem_bytes, 4);
   nir_variable *var = bytes > elem_bytes
      ? shared_rows_variable(ptr, intr->src[2].ssa, bytes) : NULL;
   if (!var)
      return elem_bytes;
   var->data.alignment = MAX2(var->data.alignment, bytes);
   return bytes;
}

static nir_deref_instr *
matrix_memory(nir_builder *b, nir_intrinsic_instr *intr, unsigned element,
              bool robust_ssbo)
{
   return matrix_memory_at(b, intr, element, 0, robust_ssbo);
}

static nir_def *
convert_matrix_value(nir_builder *b, nir_def *value,
                     enum glsl_base_type src, enum glsl_base_type dst,
                     bool sat)
{
   if (src == dst)
      return value;
   if (src == GLSL_TYPE_BFLOAT16) {
      value = nir_bf2f(b, value);
      src = GLSL_TYPE_FLOAT;
   } else if (src == GLSL_TYPE_FLOAT_E4M3FN) {
      value = nir_e4m3fn2f(b, value);
      src = GLSL_TYPE_FLOAT;
   } else if (src == GLSL_TYPE_FLOAT_E5M2) {
      value = nir_e5m22f(b, value);
      src = GLSL_TYPE_FLOAT;
   }
   if (src == dst)
      return value;
   if (dst == GLSL_TYPE_BFLOAT16) {
      if (src != GLSL_TYPE_FLOAT)
         value = convert_matrix_value(b, value, src, GLSL_TYPE_FLOAT, false);
      return nir_f2bf(b, value);
   }
   if (dst == GLSL_TYPE_FLOAT_E4M3FN) {
      if (src != GLSL_TYPE_FLOAT)
         value = convert_matrix_value(b, value, src, GLSL_TYPE_FLOAT, false);
      return sat ? nir_f2e4m3fn_sat(b, value) : nir_f2e4m3fn(b, value);
   }
   if (dst == GLSL_TYPE_FLOAT_E5M2) {
      if (src != GLSL_TYPE_FLOAT)
         value = convert_matrix_value(b, value, src, GLSL_TYPE_FLOAT, false);
      return sat ? nir_f2e5m2_sat(b, value) : nir_f2e5m2(b, value);
   }
   nir_op op = nir_type_conversion_op(nir_get_nir_type_for_glsl_base_type(src),
                                      nir_get_nir_type_for_glsl_base_type(dst),
                                      nir_rounding_mode_undef);
   return nir_build_alu1(b, op, value);
}

/* The run of a lane's elements along memory of a layout_from_table() one: the
 * element bit that holds bit 0 of the coordinate memory runs along, and the
 * next one if it holds bit 1, as `width` elements `step` apart.
 */
static void
layout_run(const struct cmat_layout *l, bool row_major, unsigned *width,
           unsigned *step)
{
   const unsigned inner = row_major ? COL(0) : ROW(0);
   *width = 1;
   *step = 1;
   int i = find_element_bit(l, inner);
   if (i < 0)
      return;
   *width = 2;
   *step = 1 << i;
   if (i == 0 && l->element[1] == inner + 1)
      *width = 4;
}

static bool
type_has_k_candidate(const struct glsl_type *type, unsigned sizes)
{
   type = glsl_without_array(type);
   if (glsl_type_is_struct(type)) {
      for (unsigned i = 0; i < glsl_get_length(type); ++i) {
         if (type_has_k_candidate(glsl_get_struct_field(type, i), sizes))
            return true;
      }
      return false;
   }
   return glsl_type_is_cmat(type) &&
          k_relabel_candidate(*glsl_get_cmat_description(type), sizes);
}

struct k_candidate_search {
   unsigned sizes;
   bool found;
};

static bool
src_has_k_candidate(nir_src *src, void *data)
{
   struct k_candidate_search *search = data;
   if (nir_src_is_deref(*src) &&
       type_has_k_candidate(nir_src_as_deref(*src)->type, search->sizes)) {
      search->found = true;
      return false;
   }
   return true;
}

/*
 * Whether K may be relabelled in the 16x16 A and B operands of a shader with
 * elements of the bit sizes in `sizes` (k_relabelled()), and which of those
 * bit sizes have any column-major B load (*b_col_out).
 *
 * A relabelling of K is a renaming of the bits of K in the layouts, so every
 * access that goes through matrix_layout() still finds each element where it
 * is. What the layouts cannot carry is the pairing of A's columns with B's
 * rows inside the GEMM: that holds only where every product's A and B are
 * relabelled alike, so the shader takes the relabelling for all of its
 * candidates or for none. Beyond that it is taken only where a candidate is
 * reached by nothing but coopMatLoad, products, construction, copies and
 * elementwise operations, none of which tells K order: no store, element
 * access, conversion, transpose, bitcast, reduction, tensor access or call,
 * and every product has both operands candidates or neither.
 */
static bool
k_relabel_legal(nir_shader *nir, unsigned sizes, unsigned *b_col_out)
{
   bool any = false;
   unsigned b_col = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            struct k_candidate_search search = {.sizes = sizes};
            if (instr->type == nir_instr_type_deref)
               continue;
            nir_foreach_src(instr, src_has_k_candidate, &search);
            if (!search.found)
               continue;
            any = true;
            if (instr->type != nir_instr_type_intrinsic)
               return false;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_cmat_load: {
               struct glsl_cmat_description d = matrix_desc(intr->src[0]);
               if (d.use == GLSL_CMAT_USE_B &&
                   nir_intrinsic_matrix_layout(intr) ==
                      GLSL_MATRIX_LAYOUT_COLUMN_MAJOR)
                  b_col |= glsl_base_type_bit_size(d.element_type);
               break;
            }
            case nir_intrinsic_cmat_muladd:
               if (k_relabel_candidate(matrix_desc(intr->src[1]), sizes) !=
                   k_relabel_candidate(matrix_desc(intr->src[2]), sizes))
                  return false;
               break;
            case nir_intrinsic_cmat_construct:
            case nir_intrinsic_cmat_copy:
            case nir_intrinsic_cmat_length:
            case nir_intrinsic_cmat_unary_op:
            case nir_intrinsic_cmat_binary_op:
            case nir_intrinsic_cmat_scalar_op:
            case nir_intrinsic_load_deref:
            case nir_intrinsic_store_deref:
            case nir_intrinsic_copy_deref:
               break;
            default:
               return false;
            }
         }
      }
   }
   *b_col_out = b_col;
   return any;
}

static bool
type_has_fp8_pack_candidate(const struct glsl_type *type)
{
   type = glsl_without_array(type);
   if (glsl_type_is_struct(type)) {
      for (unsigned i = 0; i < glsl_get_length(type); ++i) {
         if (type_has_fp8_pack_candidate(glsl_get_struct_field(type, i)))
            return true;
      }
      return false;
   }
   return glsl_type_is_cmat(type) &&
          fp8_pack_candidate(*glsl_get_cmat_description(type));
}

static bool
src_has_fp8_pack_candidate(nir_src *src, void *data)
{
   bool *found = data;
   if (nir_src_is_deref(*src) &&
       type_has_fp8_pack_candidate(nir_src_as_deref(*src)->type)) {
      *found = true;
      return false;
   }
   return true;
}

/*
 * Whether 16x16 FP8 A and B cooperative matrices may stay packed as u16vec4
 * (four 16-bit halves, two FP8 elements per half) across loads, copies, and
 * loop phis, unpacking directly to FP16 only at cmat_muladd. Keeping A/B
 * packed halves live register pressure in double-buffered FP8 GEMM loops,
 * avoids 32-bit pair alignment/liveness coupling, and eliminates load-time
 * byte-unpack ALU when paired with agx_nir_lower_float8()'s packed-half
 * conversion path.
 */
static bool
fp8_pack_legal(nir_shader *nir, bool robust_ssbo)
{
   bool any = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_deref)
               continue;
            bool found = false;
            nir_foreach_src(instr, src_has_fp8_pack_candidate, &found);
            if (!found)
               continue;
            any = true;
            if (instr->type != nir_instr_type_intrinsic)
               return false;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_cmat_load: {
               nir_deref_instr *mem_ptr = nir_src_as_deref(intr->src[1]);
               if (robust_ssbo && nir_deref_mode_is(mem_ptr, nir_var_mem_ssbo))
                  return false;
               break;
            }
            case nir_intrinsic_cmat_muladd:
            case nir_intrinsic_cmat_construct:
            case nir_intrinsic_cmat_copy:
            case nir_intrinsic_cmat_length:
            case nir_intrinsic_copy_deref:
               break;
            default:
               return false;
            }
         }
      }
   }
   return any;
}

static bool
cmat_b_candidate(struct glsl_cmat_description desc, unsigned sizes)
{
   return desc.use == GLSL_CMAT_USE_B && k_relabel_candidate(desc, sizes);
}

static bool
type_has_b_candidate(const struct glsl_type *type, unsigned sizes)
{
   type = glsl_without_array(type);
   if (glsl_type_is_struct(type)) {
      for (unsigned i = 0; i < glsl_get_length(type); ++i) {
         if (type_has_b_candidate(glsl_get_struct_field(type, i), sizes))
            return true;
      }
      return false;
   }
   return glsl_type_is_cmat(type) &&
          cmat_b_candidate(*glsl_get_cmat_description(type), sizes);
}

static nir_variable *
cmat_b_deref_var(nir_deref_instr *deref, bool *whole)
{
   *whole = true;
   while (deref->deref_type == nir_deref_type_array ||
          deref->deref_type == nir_deref_type_struct) {
      *whole = false;
      deref = nir_deref_instr_parent(deref);
   }
   if (deref->deref_type != nir_deref_type_var)
      return NULL;
   if (!(deref->var->data.mode & (nir_var_function_temp | nir_var_shader_temp)))
      return NULL;
   return deref->var;
}

static int
cmat_b_src_var_id(nir_src src, struct hash_table *var_ids, bool *whole)
{
   nir_variable *var = cmat_b_deref_var(nir_src_as_deref(src), whole);
   if (!var)
      return -1;
   struct hash_entry *e = _mesa_hash_table_search(var_ids, var);
   return e ? (int)((uintptr_t)e->data - 1) : -1;
}

struct b_var_collect {
   unsigned sizes;
   struct hash_table *var_ids;
   unsigned num_vars;
   bool invalid;
};

static bool
collect_b_var_src(nir_src *src, void *data)
{
   struct b_var_collect *c = data;
   if (!nir_src_is_deref(*src))
      return true;
   nir_deref_instr *deref = nir_src_as_deref(*src);
   if (!type_has_b_candidate(deref->type, c->sizes))
      return true;
   bool whole;
   nir_variable *var = cmat_b_deref_var(deref, &whole);
   if (!var) {
      c->invalid = true;
      return false;
   }
   if (!_mesa_hash_table_search(c->var_ids, var)) {
      _mesa_hash_table_insert(c->var_ids, var,
                              (void *)(uintptr_t)(++c->num_vars));
   }
   return true;
}

enum cmat_b_layout_state {
   CMAT_B_BTK = 1,
   CMAT_B_BK = 2,
};

static void
step_b_fwd_instr(nir_instr *instr, unsigned b_sizes,
                 struct hash_table *var_ids, struct hash_table *load_ids,
                 const bool *use_btk, uint8_t *cur, struct set *bk_uses)
{
   if (instr->type != nir_instr_type_intrinsic)
      return;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   bool wd, ws;
   switch (intr->intrinsic) {
   case nir_intrinsic_cmat_load: {
      if (!cmat_b_candidate(matrix_desc(intr->src[0]), b_sizes))
         break;
      int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
      struct hash_entry *le = _mesa_hash_table_search(load_ids, intr);
      uint8_t lay =
         (le && use_btk[(uintptr_t)le->data - 1]) ? CMAT_B_BTK : CMAT_B_BK;
      if (wd)
         cur[vd] = lay;
      else
         cur[vd] |= lay;
      break;
   }
   case nir_intrinsic_cmat_construct: {
      if (!cmat_b_candidate(matrix_desc(intr->src[0]), b_sizes))
         break;
      int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
      if (wd)
         cur[vd] = 0;
      break;
   }
   case nir_intrinsic_cmat_copy:
   case nir_intrinsic_cmat_unary_op:
   case nir_intrinsic_cmat_scalar_op: {
      if (!cmat_b_candidate(matrix_desc(intr->src[0]), b_sizes))
         break;
      int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
      int vs = cmat_b_src_var_id(intr->src[1], var_ids, &ws);
      uint8_t lay = cur[vs];
      if (wd)
         cur[vd] = lay;
      else
         cur[vd] |= lay;
      break;
   }
   case nir_intrinsic_cmat_binary_op: {
      if (!cmat_b_candidate(matrix_desc(intr->src[0]), b_sizes))
         break;
      int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
      int vs1 = cmat_b_src_var_id(intr->src[1], var_ids, &ws);
      int vs2 = cmat_b_src_var_id(intr->src[2], var_ids, &ws);
      uint8_t lay = cur[vs1] | cur[vs2];
      if (bk_uses && lay == (CMAT_B_BTK | CMAT_B_BK))
         _mesa_set_add(bk_uses, intr);
      if (wd)
         cur[vd] = lay;
      else
         cur[vd] |= lay;
      break;
   }
   case nir_intrinsic_copy_deref: {
      nir_deref_instr *dst_d = nir_src_as_deref(intr->src[0]);
      if (!type_has_b_candidate(dst_d->type, b_sizes))
         break;
      int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
      int vs = cmat_b_src_var_id(intr->src[1], var_ids, &ws);
      if (glsl_type_is_cmat(dst_d->type)) {
         uint8_t lay = cur[vs];
         if (wd)
            cur[vd] = lay;
         else
            cur[vd] |= lay;
      } else {
         if (bk_uses)
            _mesa_set_add(bk_uses, intr);
         cur[vd] |= CMAT_B_BK;
      }
      break;
   }
   case nir_intrinsic_store_deref: {
      nir_deref_instr *dst_d = nir_src_as_deref(intr->src[0]);
      if (!type_has_b_candidate(dst_d->type, b_sizes))
         break;
      int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
      if (wd)
         cur[vd] = CMAT_B_BK;
      else
         cur[vd] |= CMAT_B_BK;
      break;
   }
   case nir_intrinsic_cmat_muladd: {
      if (!bk_uses || !cmat_b_candidate(matrix_desc(intr->src[2]), b_sizes))
         break;
      int vs = cmat_b_src_var_id(intr->src[2], var_ids, &ws);
      if (cur[vs] != CMAT_B_BTK)
         _mesa_set_add(bk_uses, intr);
      break;
   }
   case nir_intrinsic_load_deref: {
      if (!bk_uses)
         break;
      nir_deref_instr *src_d = nir_src_as_deref(intr->src[0]);
      if (type_has_b_candidate(src_d->type, b_sizes))
         _mesa_set_add(bk_uses, intr);
      break;
   }
   default:
      break;
   }
}

/*
 * Decide per-def/use which K-relabelled B cmat_loads and cmat_muladds take the
 * transpose_b layout (layout_16_btk) independently of row-major B loads
 * elsewhere in the same shader (or even in disjoint live ranges of the same
 * local variable, such as QMat reused between K*Q^T and P*V in flash
 * attention).
 *
 * Iterated forward/backward reaching-layout dataflow over B variables:
 *   - Forward pass tracks per variable whether reaching defs are BTK (1),
 *     BK (2), both (3), or layout-neutral/undef (0). Whole-variable writes
 *     kill prior state; array/struct writes OR into it.
 *   - Backward pass propagates demand for BK from any cmat_muladd whose
 *     forward state is not strictly BTK, any load_deref, any conflicting
 *     cmat_binary_op, or any whole-aggregate copy_deref, demoting any
 *     column-major cmat_load that reaches such a use back to BK.
 *   - Repeats until no column-major load is demoted (guaranteed monotone).
 */
static void
collect_bt_instrs_impl(nir_function_impl *impl, unsigned b_sizes,
                       struct set *bt_instrs)
{
   void *memctx = ralloc_context(NULL);
   struct hash_table *var_ids = _mesa_pointer_hash_table_create(memctx);
   struct hash_table *load_ids = _mesa_pointer_hash_table_create(memctx);
   struct util_dynarray col_loads;
   util_dynarray_init(&col_loads, memctx);

   struct b_var_collect vc = {.sizes = b_sizes, .var_ids = var_ids};
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_deref)
            continue;
         nir_foreach_src(instr, collect_b_var_src, &vc);
         if (vc.invalid) {
            ralloc_free(memctx);
            return;
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_cmat_load &&
             cmat_b_candidate(matrix_desc(intr->src[0]), b_sizes) &&
             nir_intrinsic_matrix_layout(intr) ==
                GLSL_MATRIX_LAYOUT_COLUMN_MAJOR) {
            util_dynarray_append(&col_loads, intr);
            _mesa_hash_table_insert(
               load_ids, intr,
               (void *)(uintptr_t)util_dynarray_num_elements(
                  &col_loads, nir_intrinsic_instr *));
         }
      }
   }

   const unsigned num_vars = vc.num_vars;
   const unsigned num_loads =
      util_dynarray_num_elements(&col_loads, nir_intrinsic_instr *);
   if (!num_vars || !num_loads) {
      ralloc_free(memctx);
      return;
   }

   nir_index_blocks(impl);
   const unsigned num_blocks = impl->num_blocks;
   nir_intrinsic_instr **loads = util_dynarray_begin(&col_loads);
   bool *use_btk = rzalloc_array(memctx, bool, num_loads);
   for (unsigned i = 0; i < num_loads; ++i)
      use_btk[i] = true;

   uint8_t *fwd_in = rzalloc_array(memctx, uint8_t, num_blocks * num_vars);
   uint8_t *fwd_out = rzalloc_array(memctx, uint8_t, num_blocks * num_vars);
   uint8_t *cur = rzalloc_array(memctx, uint8_t, num_vars);
   bool *need_in = rzalloc_array(memctx, bool, num_blocks * num_vars);
   bool *need_out = rzalloc_array(memctx, bool, num_blocks * num_vars);
   bool *ncur = rzalloc_array(memctx, bool, num_vars);
   struct set *bk_uses = _mesa_pointer_set_create(memctx);

   bool demoted;
   do {
      demoted = false;
      memset(fwd_in, 0, num_blocks * num_vars * sizeof(uint8_t));
      memset(fwd_out, 0, num_blocks * num_vars * sizeof(uint8_t));

      bool changed = true;
      while (changed) {
         changed = false;
         nir_foreach_block(block, impl) {
            memset(cur, 0, num_vars * sizeof(uint8_t));
            util_dynarray_foreach(&block->predecessors, nir_block *, pred_ptr) {
               const nir_block *pred = *pred_ptr;
               const uint8_t *pout = &fwd_out[pred->index * num_vars];
               for (unsigned v = 0; v < num_vars; ++v)
                  cur[v] |= pout[v];
            }
            memcpy(&fwd_in[block->index * num_vars], cur,
                   num_vars * sizeof(uint8_t));

            nir_foreach_instr(instr, block)
               step_b_fwd_instr(instr, b_sizes, var_ids, load_ids, use_btk, cur,
                                NULL);

            uint8_t *bout = &fwd_out[block->index * num_vars];
            if (memcmp(bout, cur, num_vars * sizeof(uint8_t)) != 0) {
               memcpy(bout, cur, num_vars * sizeof(uint8_t));
               changed = true;
            }
         }
      }

      /* Identify every use whose converged forward state cannot take BTK. */
      _mesa_set_clear(bk_uses, NULL);
      nir_foreach_block(block, impl) {
         memcpy(cur, &fwd_in[block->index * num_vars],
                num_vars * sizeof(uint8_t));
         nir_foreach_instr(instr, block)
            step_b_fwd_instr(instr, b_sizes, var_ids, load_ids, use_btk, cur,
                             bk_uses);
      }

      /* Propagate BK demand backwards and demote any reaching BTK load. */
      memset(need_in, 0, num_blocks * num_vars * sizeof(bool));
      memset(need_out, 0, num_blocks * num_vars * sizeof(bool));

      changed = true;
      while (changed) {
         changed = false;
         nir_foreach_block_reverse(block, impl) {
            memset(ncur, 0, num_vars * sizeof(bool));
            for (unsigned s = 0; s < 2; ++s) {
               nir_block *succ = block->successors[s];
               if (!succ || succ == impl->end_block)
                  continue;
               const bool *sin = &need_in[succ->index * num_vars];
               for (unsigned v = 0; v < num_vars; ++v)
                  ncur[v] |= sin[v];
            }
            memcpy(&need_out[block->index * num_vars], ncur,
                   num_vars * sizeof(bool));

            nir_foreach_instr_reverse(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               bool wd, ws;
               switch (intr->intrinsic) {
               case nir_intrinsic_cmat_muladd: {
                  if (!cmat_b_candidate(matrix_desc(intr->src[2]), b_sizes))
                     break;
                  if (_mesa_set_search(bk_uses, intr)) {
                     int vs = cmat_b_src_var_id(intr->src[2], var_ids, &ws);
                     ncur[vs] = true;
                  }
                  break;
               }
               case nir_intrinsic_load_deref: {
                  if (_mesa_set_search(bk_uses, intr)) {
                     int vs = cmat_b_src_var_id(intr->src[0], var_ids, &ws);
                     ncur[vs] = true;
                  }
                  break;
               }
               case nir_intrinsic_cmat_copy:
               case nir_intrinsic_cmat_unary_op:
               case nir_intrinsic_cmat_scalar_op: {
                  if (!cmat_b_candidate(matrix_desc(intr->src[0]), b_sizes))
                     break;
                  int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
                  int vs = cmat_b_src_var_id(intr->src[1], var_ids, &ws);
                  bool dn = ncur[vd];
                  if (wd)
                     ncur[vd] = false;
                  if (dn)
                     ncur[vs] = true;
                  break;
               }
               case nir_intrinsic_cmat_binary_op: {
                  if (!cmat_b_candidate(matrix_desc(intr->src[0]), b_sizes))
                     break;
                  int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
                  int vs1 = cmat_b_src_var_id(intr->src[1], var_ids, &ws);
                  int vs2 = cmat_b_src_var_id(intr->src[2], var_ids, &ws);
                  bool dn = ncur[vd] || _mesa_set_search(bk_uses, intr) != NULL;
                  if (wd)
                     ncur[vd] = false;
                  if (dn) {
                     ncur[vs1] = true;
                     ncur[vs2] = true;
                  }
                  break;
               }
               case nir_intrinsic_copy_deref: {
                  nir_deref_instr *dst_d = nir_src_as_deref(intr->src[0]);
                  if (!type_has_b_candidate(dst_d->type, b_sizes))
                     break;
                  int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
                  int vs = cmat_b_src_var_id(intr->src[1], var_ids, &ws);
                  if (glsl_type_is_cmat(dst_d->type)) {
                     bool dn = ncur[vd];
                     if (wd)
                        ncur[vd] = false;
                     if (dn)
                        ncur[vs] = true;
                  } else {
                     ncur[vs] = true;
                  }
                  break;
               }
               case nir_intrinsic_cmat_load: {
                  if (!cmat_b_candidate(matrix_desc(intr->src[0]), b_sizes))
                     break;
                  int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
                  if (ncur[vd]) {
                     struct hash_entry *le =
                        _mesa_hash_table_search(load_ids, intr);
                     if (le && use_btk[(uintptr_t)le->data - 1]) {
                        use_btk[(uintptr_t)le->data - 1] = false;
                        demoted = true;
                     }
                  }
                  if (wd)
                     ncur[vd] = false;
                  break;
               }
               case nir_intrinsic_cmat_construct:
               case nir_intrinsic_store_deref: {
                  nir_deref_instr *dst_d = nir_src_as_deref(intr->src[0]);
                  if (!type_has_b_candidate(dst_d->type, b_sizes))
                     break;
                  int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
                  if (wd)
                     ncur[vd] = false;
                  break;
               }
               default:
                  break;
               }
            }

            bool *bin = &need_in[block->index * num_vars];
            if (memcmp(bin, ncur, num_vars * sizeof(bool)) != 0) {
               memcpy(bin, ncur, num_vars * sizeof(bool));
               changed = true;
            }
         }
      }
   } while (demoted);

   for (unsigned i = 0; i < num_loads; ++i) {
      if (use_btk[i])
         _mesa_set_add(bt_instrs, loads[i]);
   }
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_cmat_muladd &&
             cmat_b_candidate(matrix_desc(intr->src[2]), b_sizes) &&
             !_mesa_set_search(bk_uses, intr))
            _mesa_set_add(bt_instrs, intr);
      }
   }

   ralloc_free(memctx);
}

static struct set *
collect_bt_instrs(nir_shader *nir, unsigned b_sizes)
{
   struct set *bt_instrs = _mesa_pointer_set_create(NULL);
   nir_foreach_function_impl(impl, nir)
      collect_bt_instrs_impl(impl, b_sizes, bt_instrs);
   return bt_instrs;
}

static bool
cmat_a_ta_candidate(struct glsl_cmat_description desc)
{
   return desc.use == GLSL_CMAT_USE_A && desc.rows == 16 && desc.cols == 16 &&
          desc.scope == SCOPE_SUBGROUP &&
          (desc.element_type == GLSL_TYPE_FLOAT16 ||
           desc.element_type == GLSL_TYPE_BFLOAT16 ||
           desc.element_type == GLSL_TYPE_FLOAT_E4M3FN ||
           desc.element_type == GLSL_TYPE_FLOAT_E5M2);
}

static bool
cmat_cd_m_candidate(struct glsl_cmat_description desc)
{
   return desc.use == GLSL_CMAT_USE_ACCUMULATOR && desc.rows == 16 &&
          desc.cols == 16 && desc.scope == SCOPE_SUBGROUP;
}

static bool
cmat_m_candidate(struct glsl_cmat_description desc)
{
   return cmat_a_ta_candidate(desc) || cmat_cd_m_candidate(desc);
}

static bool
type_has_m_candidate(const struct glsl_type *type)
{
   type = glsl_without_array(type);
   if (glsl_type_is_struct(type)) {
      for (unsigned i = 0; i < glsl_get_length(type); ++i) {
         if (type_has_m_candidate(glsl_get_struct_field(type, i)))
            return true;
      }
      return false;
   }
   return glsl_type_is_cmat(type) &&
          cmat_m_candidate(*glsl_get_cmat_description(type));
}

struct m_var_collect {
   struct hash_table *var_ids;
   unsigned num_vars;
   bool invalid;
   bool touched;
};

static bool
collect_m_var_src(nir_src *src, void *data)
{
   struct m_var_collect *c = data;
   if (!nir_src_is_deref(*src))
      return true;
   nir_deref_instr *deref = nir_src_as_deref(*src);
   if (!type_has_m_candidate(deref->type))
      return true;
   c->touched = true;
   bool whole;
   nir_variable *var = cmat_b_deref_var(deref, &whole);
   if (!var) {
      c->invalid = true;
      return false;
   }
   if (!_mesa_hash_table_search(c->var_ids, var)) {
      _mesa_hash_table_insert(c->var_ids, var,
                              (void *)(uintptr_t)(++c->num_vars));
   }
   return true;
}

enum cmat_m_layout_state {
   CMAT_M_RELABEL = 1,
   CMAT_M_STD = 2,
};

struct m_mark_std {
   struct hash_table *var_ids;
   uint8_t *cur;
   bool *ncur;
   bool touched;
};

static bool
mark_m_src_std_fwd(nir_src *src, void *data)
{
   struct m_mark_std *m = data;
   if (!nir_src_is_deref(*src))
      return true;
   nir_deref_instr *d = nir_src_as_deref(*src);
   if (!type_has_m_candidate(d->type))
      return true;
   m->touched = true;
   bool w;
   int v = cmat_b_src_var_id(*src, m->var_ids, &w);
   if (v >= 0)
      m->cur[v] |= CMAT_M_STD;
   return true;
}

static bool
mark_m_src_std_bwd(nir_src *src, void *data)
{
   struct m_mark_std *m = data;
   if (!nir_src_is_deref(*src))
      return true;
   nir_deref_instr *d = nir_src_as_deref(*src);
   if (!type_has_m_candidate(d->type))
      return true;
   bool w;
   int v = cmat_b_src_var_id(*src, m->var_ids, &w);
   if (v >= 0)
      m->ncur[v] = true;
   return true;
}

static void
step_m_fwd_instr(nir_instr *instr, struct hash_table *var_ids,
                 struct hash_table *load_ids, const bool *use_m_load,
                 struct hash_table *muladd_ids, const bool *use_m_muladd,
                 uint8_t *cur, struct set *std_uses, struct set *m_muladds,
                 struct set *m_stores)
{
   if (instr->type != nir_instr_type_intrinsic)
      return;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   bool wd, ws;
   switch (intr->intrinsic) {
   case nir_intrinsic_cmat_load: {
      if (!cmat_m_candidate(matrix_desc(intr->src[0])))
         break;
      int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
      struct hash_entry *le = _mesa_hash_table_search(load_ids, intr);
      uint8_t lay = (le && use_m_load[(uintptr_t)le->data - 1])
                       ? CMAT_M_RELABEL
                       : CMAT_M_STD;
      if (wd)
         cur[vd] = lay;
      else
         cur[vd] |= lay;
      break;
   }
   case nir_intrinsic_cmat_store: {
      struct glsl_cmat_description desc = matrix_desc(intr->src[1]);
      if (!cmat_m_candidate(desc))
         break;
      int vs = cmat_b_src_var_id(intr->src[1], var_ids, &ws);
      const bool allow_m =
         cmat_cd_m_candidate(desc) &&
         nir_intrinsic_matrix_layout(intr) == GLSL_MATRIX_LAYOUT_ROW_MAJOR;
      if (!allow_m || cur[vs] == (CMAT_M_RELABEL | CMAT_M_STD)) {
         if (std_uses)
            _mesa_set_add(std_uses, intr);
      } else if (m_stores && cur[vs] == CMAT_M_RELABEL) {
         _mesa_set_add(m_stores, intr);
      }
      break;
   }
   case nir_intrinsic_cmat_construct: {
      if (!cmat_m_candidate(matrix_desc(intr->src[0])))
         break;
      int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
      if (wd)
         cur[vd] = 0;
      break;
   }
   case nir_intrinsic_cmat_copy:
   case nir_intrinsic_cmat_unary_op:
   case nir_intrinsic_cmat_scalar_op: {
      if (!cmat_m_candidate(matrix_desc(intr->src[0])))
         break;
      int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
      int vs = cmat_b_src_var_id(intr->src[1], var_ids, &ws);
      uint8_t lay = cur[vs];
      if (wd)
         cur[vd] = lay;
      else
         cur[vd] |= lay;
      break;
   }
   case nir_intrinsic_cmat_binary_op: {
      if (!cmat_m_candidate(matrix_desc(intr->src[0])))
         break;
      int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
      int vs1 = cmat_b_src_var_id(intr->src[1], var_ids, &ws);
      int vs2 = cmat_b_src_var_id(intr->src[2], var_ids, &ws);
      uint8_t lay = cur[vs1] | cur[vs2];
      if (std_uses && lay == (CMAT_M_RELABEL | CMAT_M_STD))
         _mesa_set_add(std_uses, intr);
      if (wd)
         cur[vd] = lay;
      else
         cur[vd] |= lay;
      break;
   }
   case nir_intrinsic_copy_deref: {
      nir_deref_instr *dst_d = nir_src_as_deref(intr->src[0]);
      if (!type_has_m_candidate(dst_d->type))
         break;
      int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
      int vs = cmat_b_src_var_id(intr->src[1], var_ids, &ws);
      if (glsl_type_is_cmat(dst_d->type)) {
         uint8_t lay = cur[vs];
         if (wd)
            cur[vd] = lay;
         else
            cur[vd] |= lay;
      } else {
         if (std_uses)
            _mesa_set_add(std_uses, intr);
         cur[vd] |= CMAT_M_STD;
      }
      break;
   }
   case nir_intrinsic_cmat_muladd: {
      const bool has_a = cmat_a_ta_candidate(matrix_desc(intr->src[1]));
      const bool has_cd = cmat_cd_m_candidate(matrix_desc(intr->src[0]));
      if (!has_a && !has_cd)
         break;
      int vD = has_cd ? cmat_b_src_var_id(intr->src[0], var_ids, &wd) : -1;
      int vA = has_a ? cmat_b_src_var_id(intr->src[1], var_ids, &ws) : -1;
      int vC = has_cd ? cmat_b_src_var_id(intr->src[3], var_ids, &ws) : -1;
      struct hash_entry *me = _mesa_hash_table_search(muladd_ids, intr);
      const bool can_m = has_a && has_cd && me &&
                         use_m_muladd[(uintptr_t)me->data - 1] &&
                         cur[vA] == CMAT_M_RELABEL &&
                         !(cur[vC] & CMAT_M_STD);
      uint8_t lay = can_m ? CMAT_M_RELABEL : CMAT_M_STD;
      if (can_m) {
         if (m_muladds)
            _mesa_set_add(m_muladds, intr);
      } else if (std_uses) {
         _mesa_set_add(std_uses, intr);
      }
      if (vD >= 0) {
         if (wd)
            cur[vD] = lay;
         else
            cur[vD] |= lay;
      }
      break;
   }
   case nir_intrinsic_cmat_length:
      break;
   case nir_intrinsic_store_deref: {
      nir_deref_instr *dst_d = nir_src_as_deref(intr->src[0]);
      if (!type_has_m_candidate(dst_d->type))
         break;
      int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
      if (wd)
         cur[vd] = CMAT_M_STD;
      else
         cur[vd] |= CMAT_M_STD;
      break;
   }
   case nir_intrinsic_load_deref:
   case nir_intrinsic_cmat_extract: {
      nir_deref_instr *src_d = nir_src_as_deref(intr->src[0]);
      if (type_has_m_candidate(src_d->type) && std_uses)
         _mesa_set_add(std_uses, intr);
      break;
   }
   case nir_intrinsic_cmat_insert: {
      nir_deref_instr *dst_d = nir_src_as_deref(intr->src[0]);
      if (!type_has_m_candidate(dst_d->type))
         break;
      int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
      if (wd)
         cur[vd] = CMAT_M_STD;
      else
         cur[vd] |= CMAT_M_STD;
      if (std_uses)
         _mesa_set_add(std_uses, intr);
      break;
   }
   case nir_intrinsic_cmat_convert:
   case nir_intrinsic_cmat_transpose:
   case nir_intrinsic_cmat_bitcast: {
      nir_deref_instr *dst_d = nir_src_as_deref(intr->src[0]);
      nir_deref_instr *src_d = nir_src_as_deref(intr->src[1]);
      if (type_has_m_candidate(dst_d->type)) {
         int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
         if (wd)
            cur[vd] = CMAT_M_STD;
         else
            cur[vd] |= CMAT_M_STD;
      }
      if (type_has_m_candidate(src_d->type) && std_uses)
         _mesa_set_add(std_uses, intr);
      break;
   }
   default: {
      struct m_mark_std m = {.var_ids = var_ids, .cur = cur};
      nir_foreach_src(instr, mark_m_src_std_fwd, &m);
      if (m.touched && std_uses)
         _mesa_set_add(std_uses, intr);
      break;
   }
   }
}

/*
 * Decide per-connected-component which 16x16 floating-point column-major A
 * loads, matching cmat_muladds, and row-major C/D loads/stores take
 * transpose_a + M-relabelling (layout_16_at_mk / layout_16_atm + layout_16_m).
 *
 * Mirrors collect_bt_instrs_impl() over the union of 16x16 float A variables
 * and 16x16 accumulator variables:
 *   - Column-major A loads, row-major C/D loads, and candidate cmat_muladds
 *     start optimistically M-relabelled (CMAT_M_RELABEL).
 *   - Any cmat_muladd whose A is not strictly M-relabelled or whose C may be
 *     standard, any conflicting cmat_binary_op or cmat_store, any column-major
 *     C/D store, or any layout-observing op (cmat_extract, cmat_insert,
 *     cmat_convert, cmat_transpose, cmat_bitcast, load_deref, aggregate
 *     copy_deref) propagates standard-layout demand backwards, demoting every
 *     reaching candidate load and cmat_muladd back to standard layout.
 *   - Independent components (including disjoint live ranges of a reused local
 *     A variable such as KMat between K*Q^T and P*V in flash_attn_cm1) keep
 *     transpose_a + M-relabelling.
 */
static void
collect_m_relabel_instrs_impl(nir_function_impl *impl, struct set *m_instrs)
{
   void *memctx = ralloc_context(NULL);
   struct hash_table *var_ids = _mesa_pointer_hash_table_create(memctx);
   struct hash_table *load_ids = _mesa_pointer_hash_table_create(memctx);
   struct hash_table *muladd_ids = _mesa_pointer_hash_table_create(memctx);
   struct util_dynarray cand_loads;
   struct util_dynarray cand_muladds;
   util_dynarray_init(&cand_loads, memctx);
   util_dynarray_init(&cand_muladds, memctx);

   bool has_col_a_load = false;
   struct m_var_collect vc = {.var_ids = var_ids};
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_deref)
            continue;
         vc.touched = false;
         nir_foreach_src(instr, collect_m_var_src, &vc);
         if (vc.invalid ||
             (vc.touched && instr->type != nir_instr_type_intrinsic)) {
            ralloc_free(memctx);
            return;
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_cmat_load) {
            struct glsl_cmat_description d = matrix_desc(intr->src[0]);
            const enum glsl_matrix_layout lay =
               nir_intrinsic_matrix_layout(intr);
            const bool is_col_a =
               cmat_a_ta_candidate(d) && lay == GLSL_MATRIX_LAYOUT_COLUMN_MAJOR;
            const bool is_row_cd =
               cmat_cd_m_candidate(d) && lay == GLSL_MATRIX_LAYOUT_ROW_MAJOR;
            if (is_col_a || is_row_cd) {
               has_col_a_load |= is_col_a;
               util_dynarray_append(&cand_loads, intr);
               _mesa_hash_table_insert(
                  load_ids, intr,
                  (void *)(uintptr_t)util_dynarray_num_elements(
                     &cand_loads, nir_intrinsic_instr *));
            }
         } else if (intr->intrinsic == nir_intrinsic_cmat_muladd &&
                    cmat_a_ta_candidate(matrix_desc(intr->src[1])) &&
                    cmat_cd_m_candidate(matrix_desc(intr->src[0])) &&
                    cmat_cd_m_candidate(matrix_desc(intr->src[3]))) {
            util_dynarray_append(&cand_muladds, intr);
            _mesa_hash_table_insert(
               muladd_ids, intr,
               (void *)(uintptr_t)util_dynarray_num_elements(
                  &cand_muladds, nir_intrinsic_instr *));
         }
      }
   }

   const unsigned num_vars = vc.num_vars;
   const unsigned num_loads =
      util_dynarray_num_elements(&cand_loads, nir_intrinsic_instr *);
   const unsigned num_muladds =
      util_dynarray_num_elements(&cand_muladds, nir_intrinsic_instr *);
   if (!num_vars || !has_col_a_load || !num_muladds) {
      ralloc_free(memctx);
      return;
   }

   nir_index_blocks(impl);
   const unsigned num_blocks = impl->num_blocks;
   nir_intrinsic_instr **loads = util_dynarray_begin(&cand_loads);
   bool *use_m_load = rzalloc_array(memctx, bool, num_loads);
   bool *use_m_muladd = rzalloc_array(memctx, bool, num_muladds);
   for (unsigned i = 0; i < num_loads; ++i)
      use_m_load[i] = true;
   for (unsigned i = 0; i < num_muladds; ++i)
      use_m_muladd[i] = true;

   uint8_t *fwd_in = rzalloc_array(memctx, uint8_t, num_blocks * num_vars);
   uint8_t *fwd_out = rzalloc_array(memctx, uint8_t, num_blocks * num_vars);
   uint8_t *cur = rzalloc_array(memctx, uint8_t, num_vars);
   bool *need_in = rzalloc_array(memctx, bool, num_blocks * num_vars);
   bool *need_out = rzalloc_array(memctx, bool, num_blocks * num_vars);
   bool *ncur = rzalloc_array(memctx, bool, num_vars);
   struct set *std_uses = _mesa_pointer_set_create(memctx);

   bool demoted;
   do {
      demoted = false;
      memset(fwd_in, 0, num_blocks * num_vars * sizeof(uint8_t));
      memset(fwd_out, 0, num_blocks * num_vars * sizeof(uint8_t));

      bool changed = true;
      while (changed) {
         changed = false;
         nir_foreach_block(block, impl) {
            memset(cur, 0, num_vars * sizeof(uint8_t));
            util_dynarray_foreach(&block->predecessors, nir_block *, pred_ptr) {
               const nir_block *pred = *pred_ptr;
               const uint8_t *pout = &fwd_out[pred->index * num_vars];
               for (unsigned v = 0; v < num_vars; ++v)
                  cur[v] |= pout[v];
            }
            memcpy(&fwd_in[block->index * num_vars], cur,
                   num_vars * sizeof(uint8_t));

            nir_foreach_instr(instr, block) {
               step_m_fwd_instr(instr, var_ids, load_ids, use_m_load,
                                muladd_ids, use_m_muladd, cur, NULL, NULL,
                                NULL);
            }

            uint8_t *bout = &fwd_out[block->index * num_vars];
            if (memcmp(bout, cur, num_vars * sizeof(uint8_t)) != 0) {
               memcpy(bout, cur, num_vars * sizeof(uint8_t));
               changed = true;
            }
         }
      }

      _mesa_set_clear(std_uses, NULL);
      nir_foreach_block(block, impl) {
         memcpy(cur, &fwd_in[block->index * num_vars],
                num_vars * sizeof(uint8_t));
         nir_foreach_instr(instr, block) {
            step_m_fwd_instr(instr, var_ids, load_ids, use_m_load, muladd_ids,
                             use_m_muladd, cur, std_uses, NULL, NULL);
         }
      }

      memset(need_in, 0, num_blocks * num_vars * sizeof(bool));
      memset(need_out, 0, num_blocks * num_vars * sizeof(bool));
      changed = true;
      while (changed) {
         changed = false;
         nir_foreach_block_reverse(block, impl) {
            memset(ncur, 0, num_vars * sizeof(bool));
            for (unsigned s = 0; s < 2; ++s) {
               const nir_block *succ = block->successors[s];
               if (!succ || succ == impl->end_block)
                  continue;
               const bool *sin = &need_in[succ->index * num_vars];
               for (unsigned v = 0; v < num_vars; ++v)
                  ncur[v] |= sin[v];
            }
            memcpy(&need_out[block->index * num_vars], ncur,
                   num_vars * sizeof(bool));

            nir_foreach_instr_reverse(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               bool wd, ws;
               switch (intr->intrinsic) {
               case nir_intrinsic_cmat_load: {
                  if (!cmat_m_candidate(matrix_desc(intr->src[0])))
                     break;
                  int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
                  if (ncur[vd]) {
                     struct hash_entry *le =
                        _mesa_hash_table_search(load_ids, intr);
                     if (le && use_m_load[(uintptr_t)le->data - 1]) {
                        use_m_load[(uintptr_t)le->data - 1] = false;
                        demoted = true;
                     }
                  }
                  if (wd)
                     ncur[vd] = false;
                  break;
               }
               case nir_intrinsic_cmat_store: {
                  if (!cmat_m_candidate(matrix_desc(intr->src[1])))
                     break;
                  if (_mesa_set_search(std_uses, intr)) {
                     int vs = cmat_b_src_var_id(intr->src[1], var_ids, &ws);
                     ncur[vs] = true;
                  }
                  break;
               }
               case nir_intrinsic_cmat_construct:
               case nir_intrinsic_store_deref: {
                  nir_deref_instr *dst_d = nir_src_as_deref(intr->src[0]);
                  if (!type_has_m_candidate(dst_d->type))
                     break;
                  int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
                  if (wd)
                     ncur[vd] = false;
                  break;
               }
               case nir_intrinsic_cmat_copy:
               case nir_intrinsic_cmat_unary_op:
               case nir_intrinsic_cmat_scalar_op: {
                  if (!cmat_m_candidate(matrix_desc(intr->src[0])))
                     break;
                  int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
                  int vs = cmat_b_src_var_id(intr->src[1], var_ids, &ws);
                  bool need = ncur[vd];
                  if (wd)
                     ncur[vd] = false;
                  if (need)
                     ncur[vs] = true;
                  break;
               }
               case nir_intrinsic_cmat_binary_op: {
                  if (!cmat_m_candidate(matrix_desc(intr->src[0])))
                     break;
                  int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
                  int vs1 = cmat_b_src_var_id(intr->src[1], var_ids, &ws);
                  int vs2 = cmat_b_src_var_id(intr->src[2], var_ids, &ws);
                  bool need = ncur[vd] || _mesa_set_search(std_uses, intr);
                  if (wd)
                     ncur[vd] = false;
                  if (need) {
                     ncur[vs1] = true;
                     ncur[vs2] = true;
                  }
                  break;
               }
               case nir_intrinsic_copy_deref: {
                  nir_deref_instr *dst_d = nir_src_as_deref(intr->src[0]);
                  if (!type_has_m_candidate(dst_d->type))
                     break;
                  int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
                  int vs = cmat_b_src_var_id(intr->src[1], var_ids, &ws);
                  bool need = ncur[vd] || _mesa_set_search(std_uses, intr);
                  if (wd)
                     ncur[vd] = false;
                  if (need)
                     ncur[vs] = true;
                  break;
               }
               case nir_intrinsic_cmat_muladd: {
                  const bool has_a =
                     cmat_a_ta_candidate(matrix_desc(intr->src[1]));
                  const bool has_cd =
                     cmat_cd_m_candidate(matrix_desc(intr->src[0]));
                  if (!has_a && !has_cd)
                     break;
                  int vD =
                     has_cd ? cmat_b_src_var_id(intr->src[0], var_ids, &wd) : -1;
                  int vA =
                     has_a ? cmat_b_src_var_id(intr->src[1], var_ids, &ws) : -1;
                  int vC =
                     has_cd ? cmat_b_src_var_id(intr->src[3], var_ids, &ws) : -1;
                  bool need =
                     (vD >= 0 && ncur[vD]) || _mesa_set_search(std_uses, intr);
                  if (vD >= 0 && wd)
                     ncur[vD] = false;
                  if (need) {
                     struct hash_entry *me =
                        _mesa_hash_table_search(muladd_ids, intr);
                     if (me && use_m_muladd[(uintptr_t)me->data - 1]) {
                        use_m_muladd[(uintptr_t)me->data - 1] = false;
                        demoted = true;
                     }
                     if (vA >= 0)
                        ncur[vA] = true;
                     if (vC >= 0)
                        ncur[vC] = true;
                  }
                  break;
               }
               case nir_intrinsic_cmat_length:
                  break;
               case nir_intrinsic_load_deref:
               case nir_intrinsic_cmat_extract: {
                  nir_deref_instr *src_d = nir_src_as_deref(intr->src[0]);
                  if (type_has_m_candidate(src_d->type)) {
                     int vs = cmat_b_src_var_id(intr->src[0], var_ids, &ws);
                     ncur[vs] = true;
                  }
                  break;
               }
               case nir_intrinsic_cmat_insert: {
                  nir_deref_instr *dst_d = nir_src_as_deref(intr->src[0]);
                  if (!type_has_m_candidate(dst_d->type))
                     break;
                  int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
                  int vs = cmat_b_src_var_id(intr->src[2], var_ids, &ws);
                  if (wd)
                     ncur[vd] = false;
                  ncur[vs] = true;
                  break;
               }
               case nir_intrinsic_cmat_convert:
               case nir_intrinsic_cmat_transpose:
               case nir_intrinsic_cmat_bitcast: {
                  nir_deref_instr *dst_d = nir_src_as_deref(intr->src[0]);
                  nir_deref_instr *src_d = nir_src_as_deref(intr->src[1]);
                  if (type_has_m_candidate(dst_d->type)) {
                     int vd = cmat_b_src_var_id(intr->src[0], var_ids, &wd);
                     if (wd)
                        ncur[vd] = false;
                  }
                  if (type_has_m_candidate(src_d->type)) {
                     int vs = cmat_b_src_var_id(intr->src[1], var_ids, &ws);
                     ncur[vs] = true;
                  }
                  break;
               }
               default: {
                  if (_mesa_set_search(std_uses, intr)) {
                     struct m_mark_std m = {.var_ids = var_ids, .ncur = ncur};
                     nir_foreach_src(instr, mark_m_src_std_bwd, &m);
                  }
                  break;
               }
               }
            }

            bool *bin = &need_in[block->index * num_vars];
            if (memcmp(bin, ncur, num_vars * sizeof(bool)) != 0) {
               memcpy(bin, ncur, num_vars * sizeof(bool));
               changed = true;
            }
         }
      }
   } while (demoted);

   struct set *m_muladds = _mesa_pointer_set_create(memctx);
   struct set *m_stores = _mesa_pointer_set_create(memctx);
   nir_foreach_block(block, impl) {
      memcpy(cur, &fwd_in[block->index * num_vars], num_vars * sizeof(uint8_t));
      nir_foreach_instr(instr, block) {
         step_m_fwd_instr(instr, var_ids, load_ids, use_m_load, muladd_ids,
                          use_m_muladd, cur, NULL, m_muladds, m_stores);
      }
   }

   if (m_muladds->entries > 0) {
      for (unsigned i = 0; i < num_loads; ++i) {
         if (use_m_load[i])
            _mesa_set_add(m_instrs, loads[i]);
      }
      set_foreach(m_muladds, entry)
         _mesa_set_add(m_instrs, entry->key);
      set_foreach(m_stores, entry)
         _mesa_set_add(m_instrs, entry->key);
   }

   ralloc_free(memctx);
}

static struct set *
collect_m_relabel_instrs(nir_shader *nir)
{
   struct set *m_instrs = _mesa_pointer_set_create(NULL);
   nir_foreach_function_impl(impl, nir)
      collect_m_relabel_instrs_impl(impl, m_instrs);
   if (m_instrs->entries == 0) {
      _mesa_set_destroy(m_instrs, NULL);
      return NULL;
   }
   return m_instrs;
}

/* How many elements of a matrix each of the 32 lanes holds. */
static unsigned
lane_elements(struct glsl_cmat_description desc)
{
   return desc.rows * desc.cols / 32;
}

static nir_def *
pack_8x8_to_2x32(nir_builder *b, nir_def *v)
{
   assert(v->bit_size == 8 && v->num_components == 8);
   nir_def *w[2];
   for (unsigned i = 0; i < 2; ++i)
      w[i] = nir_pack_32_4x8(b, nir_channels(b, v, 0xfu << (4 * i)));
   return nir_vec2(b, w[0], w[1]);
}

static nir_def *
pack_8x8_to_4x16(nir_builder *b, nir_def *v)
{
   assert(v->bit_size == 8 && v->num_components == 8);
   nir_def *h[4];
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *lo = nir_u2u16(b, nir_channel(b, v, 2 * i));
      nir_def *hi = nir_u2u16(b, nir_channel(b, v, 2 * i + 1));
      h[i] = nir_ior(b, lo, nir_ishl_imm(b, hi, 8));
   }
   return nir_vec(b, h, 4);
}

static nir_def *
unpack_4x16_to_8x8(nir_builder *b, nir_def *v)
{
   assert(v->bit_size == 16 && v->num_components == 4);
   nir_def *elems[8];
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *h = nir_channel(b, v, i);
      elems[2 * i + 0] = nir_u2u8(b, h);
      elems[2 * i + 1] = nir_u2u8(b, nir_ushr_imm(b, h, 8));
   }
   return nir_vec(b, elems, 8);
}

/* A 16x16 product in layout_16_tiled: C(i, j) += A(i, k) B(k, j) over the
 * tiles, one 8x8 matmad each, summed over k in order.
 */
static nir_def *
tiled_muladd(nir_builder *b, nir_def *a, nir_def *bb, nir_def *c,
             nir_alu_type src_type, nir_alu_type src_type2)
{
   nir_def *out[8];
   for (unsigned i = 0; i < 2; ++i) {
      for (unsigned j = 0; j < 2; ++j) {
         nir_def *acc = nir_channels(b, c, 3u << (2 * i + 4 * j));
         for (unsigned k = 0; k < 2; ++k) {
            acc = nir_cmat_muladd_agx(
               b, nir_channels(b, a, 3u << (2 * i + 4 * k)),
               nir_channels(b, bb, 3u << (2 * k + 4 * j)), acc,
               .src_type = src_type, .src_type2 = src_type2);
         }
         out[2 * i + 4 * j] = nir_channel(b, acc, 0);
         out[2 * i + 4 * j + 1] = nir_channel(b, acc, 1);
      }
   }
   return nir_vec(b, out, 8);
}

static bool
lower_matrix_instr(nir_builder *b, nir_instr *instr, struct hash_table *types,
                   bool native_f16_accum8, bool widen_bf16_inputs,
                   bool robust_ssbo)
{
   if (instr->type == nir_instr_type_deref) {
      nir_deref_instr *deref = nir_instr_as_deref(instr);
      const glsl_type *type = remap_matrix_type(types, deref->type);
      bool changed = type != deref->type;
      deref->type = type;
      return changed;
   }
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   b->cursor = nir_before_instr(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_cmat_construct: {
      struct glsl_cmat_description desc = matrix_desc(intr->src[0]);
      if (fp8_packed(desc)) {
         nir_def *u = nir_u2u16(b, intr->src[1].ssa);
         nir_def *h = nir_ior(b, u, nir_ishl_imm(b, u, 8));
         store_matrix(b, intr->src[0], nir_replicate(b, h, 4));
      } else {
         store_matrix(b, intr->src[0], nir_replicate(b, intr->src[1].ssa,
            desc.rows * desc.cols / 32));
      }
      break;
   }
   case nir_intrinsic_cmat_load:
   case nir_intrinsic_cmat_store: {
      bool store = intr->intrinsic == nir_intrinsic_cmat_store;
      struct glsl_cmat_description desc = matrix_desc(intr->src[store ? 1 : 0]);
      nir_deref_instr *mem_ptr = nir_src_as_deref(intr->src[store ? 0 : 1]);
      nir_variable *mem_var = nir_deref_instr_get_variable(mem_ptr);
      const enum gl_access_qualifier access =
         nir_intrinsic_access(intr) |
         (mem_var ? (enum gl_access_qualifier)mem_var->data.access : 0);
      const bool ssbo_robust =
         robust_ssbo && nir_deref_mode_is(mem_ptr, nir_var_mem_ssbo);
      nir_def *data = store ? load_matrix(b, intr->src[1]) : NULL;
      nir_def *values[8];
      unsigned count = desc.rows * desc.cols / 32;
      bool row_major = nir_intrinsic_matrix_layout(intr) == GLSL_MATRIX_LAYOUT_ROW_MAJOR;
      const struct cmat_layout *override = instr_matrix_layout(intr, desc);
      /* A lane's elements of a row of a row-major 16x16 A operand are every
       * other one of seven consecutive columns (the loads below), unless K
       * is relabelled.
       */
      const bool alternate = desc.rows == 16 && row_major &&
                             desc.use == GLSL_CMAT_USE_A &&
                             !override && !layout_from_table(desc);
      unsigned width = desc.rows == 8 ? (row_major ? 2 : 1)
         : (!row_major ? 2 : desc.use == GLSL_CMAT_USE_A ? 1 : 4);
      unsigned component_step = desc.rows == 16 && !row_major ? 4 : 1;
      /* A K-relabelled layout (k_relabelled()) loads its runs along memory
       * as they are: four consecutive elements of each of two rows of a
       * row-major A, of each of two columns of a column-major B with
       * transpose_b, and of each of two rows of a row-major B in the usual
       * layout. An M-relabelled transpose_a layout likewise loads four
       * consecutive elements of each of two columns of a column-major A
       * (layout_16_at_mk / layout_16_atm) and of each of two rows of a
       * row-major C/D (layout_16_m). The runs start a multiple of their length
       * into a row (column), and coopMatLoad's pointer and stride are aligned
       * to 16 bytes, so each run is aligned to its size, as the loop below
       * already takes for a row-major B in the usual layout. layout_16_tiled
       * loads pairs of a row like layout_8 does.
       */
      if (override || layout_from_table(desc))
         layout_run(override ? override : matrix_layout(desc),
                    row_major, &width, &component_step);
      /* With robust storage buffer access, keep every SSBO load/store scalar
       * in the matrix element type so nir_lower_explicit_io bounds-checks each
       * element individually and never widens a 16-bit pair to a 32-bit word
       * check across an odd 2-byte buffer end. */
      if (ssbo_robust) {
         width = 1;
         component_step = 1;
      }
      unsigned component_mask = (width - 1) * component_step;
      /* Where rows start 4-byte aligned, the seven columns a lane reads of a
       * row (below) are among the eight elements of four 32-bit words that
       * start at its first column rounded down to even: one load, which reads
       * no column outside the lane's eight-column half of the row
       * (matrix_col). The lane's elements are then the low halves of the
       * words, or the high halves where its first column is odd, already in
       * the order of the operand registers: half the loads of the 16-bit
       * loads below.
       */
      if (!store && alternate && !ssbo_robust &&
          glsl_base_type_bit_size(desc.element_type) == 16 &&
          matrix_rows_aligned(b->shader, intr, 4)) {
         nir_def *lane = nir_load_subgroup_invocation(b);
         for (unsigned i = 0; i < count; i += 4) {
            nir_deref_instr *first = matrix_memory(b, intr, i, false);
            nir_def *col = matrix_col(b, lane, desc, i);
            /* Index the row in words, so the byte offset is a multiple of
             * the word size term by term: the shared offset then divides
             * into a word index exactly, and the constant offsets of the
             * other rows and steps stay foldable into the load.
             */
            nir_deref_instr *row = nir_deref_instr_parent(first);
            nir_deref_instr *ptr = nir_build_deref_cast_with_alignment(
               b, &row->def, row->modes, glsl_uint_type(), 4, 4, 0);
            ptr = nir_build_deref_ptr_as_array(
               b, ptr, nir_u2uN(b, nir_ushr_imm(b, col, 1), row->def.bit_size));
            ptr = nir_build_deref_cast_with_alignment(
               b, &ptr->def, ptr->modes, glsl_vector_type(GLSL_TYPE_UINT, 4),
               0, 4, 0);
            nir_def *words = nir_load_deref_with_access(b, ptr, access);
            /* A select of a half per element, never a shift of the word. */
            nir_def *odd = nir_ine_imm(b, nir_iand_imm(b, col, 1), 0);
            for (unsigned e = 0; e < 4; ++e) {
               nir_def *word = nir_channel(b, words, e);
               values[i + e] = nir_bcsel(b, odd,
                                         nir_unpack_32_2x16_split_y(b, word),
                                         nir_unpack_32_2x16_split_x(b, word));
            }
         }
         store_matrix(b, intr->src[0], nir_vec(b, values, count));
         break;
      }
      /* A lane's four elements of a row of a 16x16 A operand are every other
       * one of seven consecutive columns (matrix_col), so they are in two
       * four-element loads that start at the first and at the fourth of the
       * seven: the first load's elements 0 and 2, the second's 1 and 3.
       * Neither reads outside the lane's seven columns. A store cannot
       * overlap its neighbours' columns and stays scalar.
       */
      if (!store && alternate && !ssbo_robust) {
         unsigned bytes = glsl_base_type_bit_size(desc.element_type) / 8;
         for (unsigned i = 0; i < count; i += 4) {
            for (unsigned half = 0; half < 2; ++half) {
               nir_deref_instr *ptr = matrix_memory_at(b, intr, i, half * 3, false);
               ptr = nir_build_deref_cast_with_alignment(
                  b, &ptr->def, ptr->modes,
                  glsl_vector_type(desc.element_type, 4), 0, bytes, 0);
               nir_def *loaded = nir_load_deref_with_access(b, ptr, access);
               values[i + half * 2] = nir_channel(b, loaded, half);
               values[i + half * 2 + 1] = nir_channel(b, loaded, half + 2);
            }
         }
         nir_def *vec = nir_vec(b, values, count);
         store_matrix(b, intr->src[0],
                      fp8_packed(desc) ? pack_8x8_to_4x16(b, vec) : vec);
         break;
      }

      const unsigned run_align = matrix_run_alignment(
         b->shader, intr, glsl_base_type_bit_size(desc.element_type) / 8, width);
      if (!store && fp8_packed(desc) && !ssbo_robust && component_step == 1 &&
          ((width == 4 && run_align == 4) || (width == 2 && run_align >= 2))) {
         nir_def *halves[4];
         if (width == 4) {
            for (unsigned i = 0; i < 2; ++i) {
               nir_deref_instr *ptr = matrix_memory(b, intr, i * 4, false);
               ptr = nir_build_deref_cast_with_alignment(
                  b, &ptr->def, ptr->modes, glsl_uint_type(), 0, 4, 0);
               nir_def *w = nir_load_deref_with_access(b, ptr, access);
               halves[2 * i + 0] = nir_unpack_32_2x16_split_x(b, w);
               halves[2 * i + 1] = nir_unpack_32_2x16_split_y(b, w);
            }
         } else {
            for (unsigned i = 0; i < 4; ++i) {
               nir_deref_instr *ptr = matrix_memory(b, intr, i * 2, false);
               ptr = nir_build_deref_cast_with_alignment(
                  b, &ptr->def, ptr->modes, glsl_uint16_t_type(), 0, run_align,
                  0);
               halves[i] = nir_load_deref_with_access(b, ptr, access);
            }
         }
         store_matrix(b, intr->src[0], nir_vec(b, halves, 4));
         break;
      }
      /* Four 8-bit elements are loaded as the 32-bit word they are: INT8 GEMM
       * operands fold unpack against pack_8x8_to_2x32, and FP8 operands fuse
       * unpack directly in agx_nir_lower_float8() without load-time byte
       * splitting.
       */
      const bool word = !store && width == 4 && run_align == 4 &&
                        glsl_base_type_bit_size(desc.element_type) == 8;
      for (unsigned i = 0; i < count; ++i) {
         if (i & component_mask)
            continue;
         nir_deref_instr *ptr = matrix_memory(b, intr, i, ssbo_robust);
         if (width > 1) {
            ptr = nir_build_deref_cast_with_alignment(b, &ptr->def, ptr->modes,
               word ? glsl_uint_type()
                    : glsl_vector_type(desc.element_type, width),
               0, run_align, 0);
         }
         if (store) {
            nir_def *channels[4];
            for (unsigned j = 0; j < width; ++j)
               channels[j] = nir_channel(b, data, i + j * component_step);
            nir_store_deref_with_access(b, ptr, nir_vec(b, channels, width),
                                        ~0, access);
         } else {
            nir_def *loaded = nir_load_deref_with_access(b, ptr, access);
            if (word)
               loaded = nir_unpack_32_4x8(b, loaded);
            for (unsigned j = 0; j < width; ++j)
               values[i + j * component_step] = nir_channel(b, loaded, j);
         }
      }
      if (!store) {
         nir_def *vec = nir_vec(b, values, count);
         store_matrix(b, intr->src[0],
                      fp8_packed(desc) ? pack_8x8_to_4x16(b, vec) : vec);
      }
      break;
   }
   case nir_intrinsic_cmat_length:
      nir_def_replace(&intr->def,
                      nir_imm_int(b, lane_elements(nir_intrinsic_cmat_desc(intr))));
      return true;
   case nir_intrinsic_cmat_muladd: {
      const nir_cmat_signed signed_mask = nir_intrinsic_cmat_signed_mask(intr);
      enum glsl_base_type input = glsl_apply_signedness_to_base_type(
         matrix_desc(intr->src[1]).element_type, signed_mask & NIR_CMAT_A_SIGNED);
      enum glsl_base_type input_b = glsl_apply_signedness_to_base_type(
         matrix_desc(intr->src[2]).element_type, signed_mask & NIR_CMAT_B_SIGNED);
      enum glsl_base_type accum = glsl_apply_signedness_to_base_type(
         matrix_desc(intr->src[3]).element_type, signed_mask & NIR_CMAT_C_SIGNED);
      enum glsl_base_type result = glsl_apply_signedness_to_base_type(
         matrix_desc(intr->src[0]).element_type, signed_mask & NIR_CMAT_RESULT_SIGNED);
      const unsigned rows = matrix_desc(intr->src[1]).rows;
      if (input == GLSL_TYPE_INT8 || input == GLSL_TYPE_UINT8) {
         assert(rows == 16 && !tiled16 &&
                (input_b == GLSL_TYPE_INT8 || input_b == GLSL_TYPE_UINT8) &&
                (accum == GLSL_TYPE_INT || accum == GLSL_TYPE_UINT) &&
                result == accum &&
                (!nir_intrinsic_saturate(intr) || accum == GLSL_TYPE_INT));
         nir_def *a = pack_8x8_to_2x32(b, load_matrix(b, intr->src[1]));
         nir_def *bb = pack_8x8_to_2x32(b, load_matrix(b, intr->src[2]));
         nir_def *c = load_matrix(b, intr->src[3]);
         nir_def *value = nir_cmat_muladd_agx(
            b, a, bb, c,
            .src_type = input == GLSL_TYPE_INT8 ? nir_type_int8 : nir_type_uint8,
            .src_type2 = input_b == GLSL_TYPE_INT8 ? nir_type_int8 : nir_type_uint8,
            .saturate = nir_intrinsic_saturate(intr) |
                        (b_transposed(intr)
                            ? AGX3_CMAT_MULADD_TRANSPOSE_B : 0));
         store_matrix(b, intr->src[0], value);
         break;
      }
      assert(!nir_intrinsic_saturate(intr));
      nir_def *a = load_matrix(b, intr->src[1]);
      nir_def *bb = load_matrix(b, intr->src[2]);
      /* Every E4M3FN and E5M2 value is exactly representable in FP16, so widen
       * FP8 operands to FP16 and execute on the native FP16 matrix hardware. */
      if (input == GLSL_TYPE_FLOAT_E4M3FN || input == GLSL_TYPE_FLOAT_E5M2) {
         b->fp_math_ctrl = nir_fp_exact;
         if (fp8_packed(matrix_desc(intr->src[1])))
            a = unpack_4x16_to_8x8(b, a);
         a = convert_matrix_value(b, a, input, GLSL_TYPE_FLOAT16, false);
         b->fp_math_ctrl = nir_fp_fast_math;
         input = GLSL_TYPE_FLOAT16;
      }
      if (input_b == GLSL_TYPE_FLOAT_E4M3FN || input_b == GLSL_TYPE_FLOAT_E5M2) {
         b->fp_math_ctrl = nir_fp_exact;
         if (fp8_packed(matrix_desc(intr->src[2])))
            bb = unpack_4x16_to_8x8(b, bb);
         bb = convert_matrix_value(b, bb, input_b, GLSL_TYPE_FLOAT16, false);
         b->fp_math_ctrl = nir_fp_fast_math;
         input_b = GLSL_TYPE_FLOAT16;
      }
      /* Whether the product is made of 8x8 matmads: an 8x8 one, or a 16x16
       * one in tiles (tiled16). */
      const bool mma8 = rows == 8 || tiled16;
      /* 8x8 matmad has a single input-type field, so mixed A/B types
       * cannot be encoded. f16 and bf16 both widen to f32 exactly;
       * promote both operands to f32 and use that form. 16x16 gemm
       * keeps mixed f16/bf16 (it has separate type fields). */
      const bool mixed_8x8 = mma8 && input != input_b;
      assert((input == GLSL_TYPE_FLOAT16 || input == GLSL_TYPE_BFLOAT16 ||
              (input == GLSL_TYPE_FLOAT && mma8)) &&
             (input_b == GLSL_TYPE_FLOAT16 || input_b == GLSL_TYPE_BFLOAT16 ||
              (input_b == GLSL_TYPE_FLOAT && mma8)) &&
             (input_b == input || mixed_8x8 ||
              (rows == 16 &&
                ((input == GLSL_TYPE_FLOAT16 && input_b == GLSL_TYPE_BFLOAT16) ||
                 (input == GLSL_TYPE_BFLOAT16 && input_b == GLSL_TYPE_FLOAT16)))) &&
             (accum == GLSL_TYPE_FLOAT || accum == GLSL_TYPE_FLOAT16 ||
              accum == GLSL_TYPE_BFLOAT16 || accum == GLSL_TYPE_FLOAT_E4M3FN ||
              accum == GLSL_TYPE_FLOAT_E5M2) && result == accum);
      const bool widen_bf16 =
         widen_bf16_inputs && mma8 &&
         (input == GLSL_TYPE_BFLOAT16 || input_b == GLSL_TYPE_BFLOAT16);
      if (mixed_8x8 || widen_bf16) {
         a = convert_matrix_value(b, a, input, GLSL_TYPE_FLOAT, false);
         bb = convert_matrix_value(b, bb, input_b, GLSL_TYPE_FLOAT, false);
         input = input_b = GLSL_TYPE_FLOAT;
      }
      /* f32matmad8x8 and the 16x16 GEMM accumulate in f32: a narrower
       * accumulator is widened into them and the result rounded back once
       * per product. Keep the conversion exact during lowering so generic
       * algebraic folding does not carry wider f32 accumulators across loops
       * or multiple live tiles; agx_nir_opt_cmat_f16_accum_chain() selectively
       * folds strictly consecutive single-consumer 16x16 chains within a block. */
      b->fp_math_ctrl = nir_fp_exact;
      /* AGX2's simd_matrix_fmadd16 and AGX3B's f16matmad8x8 take an f16
       * accumulator as it is */
      const bool native = native_f16_accum8 && mma8 &&
                          input == GLSL_TYPE_FLOAT16 &&
                          input_b == GLSL_TYPE_FLOAT16 &&
                          accum == GLSL_TYPE_FLOAT16;
      nir_def *c = load_matrix(b, intr->src[3]);
      if (!native)
         c = convert_matrix_value(b, c, accum, GLSL_TYPE_FLOAT, false);
      const nir_alu_type src_type =
         input == GLSL_TYPE_BFLOAT16 ? nir_type_uint16 :
         input == GLSL_TYPE_FLOAT ? nir_type_float32 : nir_type_float16;
      const nir_alu_type src_type2 =
         input_b == GLSL_TYPE_BFLOAT16 ? nir_type_uint16 :
         input_b == GLSL_TYPE_FLOAT ? nir_type_float32 : nir_type_float16;
      const unsigned trans_flags =
         (b_transposed(intr) ? AGX3_CMAT_MULADD_TRANSPOSE_B : 0) |
         (m_relabelled(intr) ? AGX3_CMAT_MULADD_TRANSPOSE_A : 0);
      nir_def *value = rows == 16 && tiled16
         ? tiled_muladd(b, a, bb, c, src_type, src_type2)
         : nir_cmat_muladd_agx(b, a, bb, c, .src_type = src_type,
                               .src_type2 = src_type2,
                               .saturate = trans_flags);
      if (!native)
         value = convert_matrix_value(b, value, GLSL_TYPE_FLOAT, result, false);
      store_matrix(b, intr->src[0], value);
      b->fp_math_ctrl = nir_fp_fast_math;
      break;
   }
   case nir_intrinsic_cmat_unary_op:
   case nir_intrinsic_cmat_binary_op:
   case nir_intrinsic_cmat_scalar_op: {
      b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
      nir_op op = nir_intrinsic_alu_op(intr);
      enum glsl_base_type type = matrix_desc(intr->src[1]).element_type;
      const bool widen_f32 = type == GLSL_TYPE_BFLOAT16 ||
                             type == GLSL_TYPE_FLOAT_E4M3FN ||
                             type == GLSL_TYPE_FLOAT_E5M2;
      nir_def *a = load_matrix(b, intr->src[1]);
      if (widen_f32)
         a = convert_matrix_value(b, a, type, GLSL_TYPE_FLOAT, false);
      nir_def *value;
      if (intr->intrinsic == nir_intrinsic_cmat_unary_op) {
         value = nir_build_alu1(b, op, a);
      } else {
         nir_def *bb = intr->intrinsic == nir_intrinsic_cmat_scalar_op
            ? intr->src[2].ssa : load_matrix(b, intr->src[2]);
         if (widen_f32)
            bb = convert_matrix_value(b, bb, type, GLSL_TYPE_FLOAT, false);
         value = nir_build_alu2(b, op, a, bb);
      }
      if (widen_f32)
         value = convert_matrix_value(b, value, GLSL_TYPE_FLOAT, type, false);
      store_matrix(b, intr->src[0], value);
      b->fp_math_ctrl = nir_fp_fast_math;
      break;
   }
   case nir_intrinsic_cmat_convert:
   case nir_intrinsic_cmat_transpose: {
      struct glsl_cmat_description src = matrix_desc(intr->src[1]);
      struct glsl_cmat_description dst = matrix_desc(intr->src[0]);
      struct cmat_layout from = *matrix_layout(src);
      const struct cmat_layout *to = matrix_layout(dst);
      bool transpose = intr->intrinsic == nir_intrinsic_cmat_transpose;
      if (transpose) {
         for (unsigned i = 0; i < from.element_bits; ++i)
            from.element[i] = TRANSPOSED(from.element[i]);
         for (unsigned j = 0; j < 5; ++j)
            from.lane[j] = TRANSPOSED(from.lane[j]);
      }
      bool move = memcmp(&from, to, sizeof(from)) != 0;
      /* Convert where the elements are narrower */
      bool convert_first = glsl_base_type_bit_size(dst.element_type) <
                           glsl_base_type_bit_size(src.element_type);
      const nir_cmat_signed signed_mask = nir_intrinsic_cmat_signed_mask(intr);
      const bool sat = nir_intrinsic_saturate(intr);
      enum glsl_base_type src_type = glsl_apply_signedness_to_base_type(
         src.element_type, signed_mask & NIR_CMAT_A_SIGNED);
      enum glsl_base_type dst_type = glsl_apply_signedness_to_base_type(
         dst.element_type, signed_mask & NIR_CMAT_RESULT_SIGNED);
      b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
      nir_def *value = load_matrix(b, intr->src[1]);
      if (convert_first)
         value = convert_matrix_value(b, value, src_type, dst_type, sat);
      if (move)
         value = permute_matrix(b, value, from, to);
      if (!convert_first)
         value = convert_matrix_value(b, value, src_type, dst_type, sat);
      store_matrix(b, intr->src[0], value);
      b->fp_math_ctrl = nir_fp_fast_math;
      break;
   }
   case nir_intrinsic_cmat_bitcast:
      store_matrix(b, intr->src[0], load_matrix(b, intr->src[1]));
      break;
   case nir_intrinsic_cmat_extract:
      nir_def_replace(&intr->def, nir_vector_extract(b, load_matrix(b, intr->src[0]), intr->src[1].ssa));
      return true;
   case nir_intrinsic_cmat_insert:
      store_matrix(b, intr->src[0], nir_vector_insert(b, load_matrix(b, intr->src[2]),
                                                     intr->src[1].ssa, intr->src[3].ssa));
      break;
   case nir_intrinsic_cmat_copy:
      store_matrix(b, intr->src[0], load_matrix(b, intr->src[1]));
      break;
   default:
      return false;
   }
   nir_instr_remove(instr);
   return true;
}

/* gemm16: whether the hardware has the 16x16 GEMM; without it a 16x16 matrix
 * is four 8x8 tiles (tiled16).
 */
bool
agx_nir_lower_cmat(nir_shader *nir, bool native_f16_accum8,
                   bool widen_bf16_inputs, bool gemm16, bool robust_ssbo)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE || !nir->info.cs.has_cooperative_matrix)
      return false;
   tiled16 = !gemm16;
   /* Every candidate if possible, else those of one element size: matrices of
    * the other size that need the usual layout do not hold these back. */
   static const uint8_t k_sizes[] = {8 | 16, 16, 8};
   for (unsigned i = 0; gemm16 && !cmatk.sizes && i < ARRAY_SIZE(k_sizes); ++i) {
      unsigned b_col;
      if (k_relabel_legal(nir, k_sizes[i], &b_col)) {
         cmatk.sizes = k_sizes[i];
         if (b_col)
            cmatk.bt_instrs = collect_bt_instrs(nir, b_col);
      }
   }
   if (gemm16)
      cmatk.m_instrs = collect_m_relabel_instrs(nir);
   cmatk.fp8_packed = fp8_pack_legal(nir, robust_ssbo);
   struct hash_table *types = _mesa_pointer_hash_table_create(NULL);
   nir_foreach_variable_with_modes(var, nir, nir_var_shader_temp)
      var->type = remap_matrix_type(types, var->type);
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_function_temp_variable(var, impl)
         var->type = remap_matrix_type(types, var->type);
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block_reverse_safe(block, impl) {
         nir_foreach_instr_reverse_safe(instr, block)
            lower_matrix_instr(&b, instr, types, native_f16_accum8,
                               widen_bf16_inputs, robust_ssbo);
      }
      nir_progress(true, impl, nir_metadata_control_flow);
   }
   cmatk.sizes = 0;
   cmatk.fp8_packed = false;
   if (cmatk.bt_instrs) {
      _mesa_set_destroy(cmatk.bt_instrs, NULL);
      cmatk.bt_instrs = NULL;
   }
   if (cmatk.m_instrs) {
      _mesa_set_destroy(cmatk.m_instrs, NULL);
      cmatk.m_instrs = NULL;
   }
   tiled16 = false;
   _mesa_hash_table_destroy(types, NULL);
   return true;
}

/* Replaces the length of every matrix agx_nir_lower_cmat() will take with the
 * constant it lowers it to, so that loops over a matrix's elements, such as
 * the ones dxil-spirv writes for element-wise operations and for copies
 * between uses, have a known trip count while the matrices are still whole.
 * They can then be unrolled before the lowering, which leaves the matrices
 * that their indices select from SSA values instead of arrays indexed in a
 * loop. Only for drivers that lower every matrix with agx_nir_lower_cmat().
 */
bool
agx_nir_fold_cmat_length(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE || !nir->info.cs.has_cooperative_matrix)
      return false;

   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      bool impl_progress = false;
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_cmat_length)
               continue;
            struct glsl_cmat_description desc = nir_intrinsic_cmat_desc(intr);
            if (desc.scope != SCOPE_SUBGROUP ||
                (desc.rows != 8 && desc.rows != 16) || desc.cols != desc.rows)
               continue;
            b.cursor = nir_before_instr(instr);
            nir_def_replace(&intr->def, nir_imm_int(&b, lane_elements(desc)));
            impl_progress = true;
         }
      }
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }
   return progress;
}

/* Calls `callee`, whose first parameter is where it returns a value of type
 * `type`, with the rest of `args`.
 */
static nir_def *
call_returning(nir_builder *b, nir_function *callee, const struct glsl_type *type,
               nir_def **args, unsigned count)
{
   nir_variable *ret = nir_local_variable_create(b->impl, type, "cmat_call_ret");
   nir_deref_instr *deref = nir_build_deref_var(b, ret);
   nir_call_instr *call = nir_call_instr_create(b->shader, callee);
   call->params[0] = nir_src_for_ssa(&deref->def);
   for (unsigned i = 0; i < count; ++i)
      call->params[i + 1] = nir_src_for_ssa(args[i]);
   nir_builder_instr_insert(b, &call->instr);
   return nir_load_deref(b, deref);
}

/* Store the elements in `values` as the matrix `dst` */
static void
build_matrix(nir_builder *b, nir_deref_instr *dst, nir_def **values, unsigned count)
{
   nir_cmat_construct(b, &dst->def, values[0]);
   for (unsigned e = 1; e < count; ++e)
      nir_cmat_insert(b, &dst->def, values[e], &dst->def, nir_imm_int(b, e));
}

/* coopMatPerElementNV: the function of each element, its row, its column and
 * the same element of any matrix among the extra arguments.
 */
static void
lower_per_element(nir_builder *b, nir_cmat_call_instr *call)
{
   nir_deref_instr *dst = nir_src_as_deref(call->params[0]);
   nir_deref_instr *src = nir_src_as_deref(call->params[3]);
   struct glsl_cmat_description desc = *glsl_get_cmat_description(src->type);
   const struct cmat_layout *l = matrix_layout(desc);
   unsigned count = 1 << l->element_bits;
   unsigned bits = glsl_base_type_bit_size(desc.element_type);
   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_def *values[8];
   STACK_ARRAY(nir_def *, args, call->num_params - 1);

   for (unsigned e = 0; e < count; ++e) {
      args[0] = nir_iadd(b, layout_coord(b, l, lane, e, false), call->params[1].ssa);
      args[1] = nir_iadd(b, layout_coord(b, l, lane, e, true), call->params[2].ssa);
      args[2] = nir_cmat_extract(b, bits, &src->def, nir_imm_int(b, e));
      for (unsigned p = 4; p < call->num_params; ++p) {
         nir_deref_instr *arg = nir_src_as_deref(call->params[p]);
         if (arg && glsl_type_is_cmat(arg->type)) {
            struct glsl_cmat_description arg_desc = *glsl_get_cmat_description(arg->type);
            args[p - 1] = nir_cmat_extract(b, glsl_base_type_bit_size(arg_desc.element_type),
                                           &arg->def, nir_imm_int(b, e));
         } else {
            args[p - 1] = call->params[p].ssa;
         }
      }
      values[e] = call_returning(b, call->callee, glsl_scalar_type(desc.element_type),
                                 args, call->num_params - 1);
   }
   build_matrix(b, dst, values, count);
   STACK_ARRAY_FINISH(args);
}

/* Combine with `callee` the elements of the matrix `src` (layout `sl`) whose
 * coordinates differ only in the bits of `combined`: partly element bits,
 * combined within the lane, and partly lane bits, combined with the lane
 * across each in turn. Element e of v then holds the result for every
 * element of every lane that differs from it only in those bits, for each e
 * with none of the returned element bits set.
 */
static unsigned
reduce_elements(nir_builder *b, nir_function *callee, nir_deref_instr *src,
                const struct cmat_layout *sl, uint32_t combined, nir_def **v)
{
   struct glsl_cmat_description sd = *glsl_get_cmat_description(src->type);
   const struct glsl_type *type = glsl_scalar_type(sd.element_type);
   unsigned bits = glsl_base_type_bit_size(sd.element_type);
   unsigned count = 1 << sl->element_bits;

   for (unsigned e = 0; e < count; ++e)
      v[e] = nir_cmat_extract(b, bits, &src->def, nir_imm_int(b, e));

   /* Within the lane */
   unsigned done = 0;
   for (unsigned i = 0; i < sl->element_bits; ++i) {
      if (!(combined & BITFIELD_BIT(sl->element[i])))
         continue;
      for (unsigned e = 0; e < count; ++e) {
         if (!(e & (done | (1 << i)))) {
            nir_def *args[2] = {v[e], v[e | (1 << i)]};
            v[e] = call_returning(b, callee, type, args, 2);
         }
      }
      done |= 1 << i;
   }

   /* Across lanes */
   for (unsigned j = 0; j < 5; ++j) {
      if (!(combined & BITFIELD_BIT(sl->lane[j])))
         continue;
      nir_def *mine[8], *other[8];
      unsigned n = 0;
      for (unsigned e = 0; e < count; ++e) {
         if (!(e & done))
            mine[n++] = v[e];
      }
      shuffle_xor_values(b, mine, other, n, 1 << j);
      n = 0;
      for (unsigned e = 0; e < count; ++e) {
         if (!(e & done)) {
            nir_def *args[2] = {mine[n], other[n]};
            v[e] = call_returning(b, callee, type, args, 2);
            n++;
         }
      }
   }
   return done;
}

/* coopMatReduceNV. Each lane has the result of every row (column, 2x2
 * block) it holds elements of, and holds the same ones in the result matrix
 * (the result of a 2x2 reduction is half the size, its row k and column k
 * bits where the source's k + 1 bits are).
 */
static void
lower_reduce(nir_builder *b, nir_cmat_call_instr *call)
{
   nir_deref_instr *dst = nir_src_as_deref(call->params[0]);
   nir_deref_instr *src = nir_src_as_deref(call->params[1]);
   struct glsl_cmat_description sd = *glsl_get_cmat_description(src->type);
   struct glsl_cmat_description dd = *glsl_get_cmat_description(dst->type);
   const struct cmat_layout *sl = matrix_layout(sd), *dl = matrix_layout(dd);
   nir_cmat_reduce reduce = nir_cmat_call_reduce_flags(call);

   /* The source coordinates combined, and the shift from a result
    * coordinate's bit to its source's.
    */
   uint32_t combined = 0;
   unsigned shift = 0;
   if (reduce & NIR_CMAT_REDUCE_2X2) {
      combined = BITFIELD_BIT(ROW(0)) | BITFIELD_BIT(COL(0));
      shift = 1;
   }
   if (reduce & NIR_CMAT_REDUCE_ROW)
      combined |= BITFIELD_RANGE(COL(0), util_logbase2(sd.cols));
   if (reduce & NIR_CMAT_REDUCE_COLUMN)
      combined |= BITFIELD_RANGE(ROW(0), util_logbase2(sd.rows));

   nir_def *v[8];
   unsigned done = reduce_elements(b, call->callee, src, sl, combined, v);

   if ((reduce & NIR_CMAT_REDUCE_2X2) && tiled16 && sd.rows == 16 &&
       dd.rows == 8) {
      /* layout_16_tiled: element = {COL(0), ROW(3), COL(3)},
       * lane = {COL(1), ROW(0), ROW(1), COL(2), ROW(2)}.
       * After reducing ROW(0) and COL(0), lane bit 1 is redundant; carry dst
       * ROW(2) (from src ROW(3)) in lane bit 1 and dst COL(2) (from src
       * COL(3)) in element bit 0, then permute into layout_8.
       */
      nir_def *lane = nir_load_subgroup_invocation(b);
      nir_def *row2 = nir_i2b(b, nir_iand_imm(b, lane, 1 << 1));
      nir_def *pair[2] = {
         nir_bcsel(b, row2, v[2], v[0]),
         nir_bcsel(b, row2, v[6], v[4]),
      };
      struct cmat_layout reduced = {
         .element_bits = 1,
         .element = {COL(2)},
         .lane = {COL(0), ROW(2), ROW(0), COL(1), ROW(1)},
      };
      nir_def *value = permute_matrix(b, nir_vec(b, pair, 2), reduced, dl);
      nir_def *values[2] = {
         nir_channel(b, value, 0),
         nir_channel(b, value, 1),
      };
      build_matrix(b, dst, values, 2);
      return;
   }

   unsigned dst_count = 1 << dl->element_bits;
   nir_def *values[8] = {NULL};
   for (unsigned e = 0; e < dst_count; ++e) {
      unsigned from = 0;
      for (unsigned i = 0; i < dl->element_bits; ++i) {
         unsigned coord = dl->element[i] + shift;
         if (!(e & (1 << i)) || (combined & BITFIELD_BIT(coord)))
            continue;
         int k = find_element_bit(sl, coord);
         if (k >= 0)
            from |= 1 << k;
      }
      values[e] = v[from & ~done];
   }
   build_matrix(b, dst, values, dst_count);
}

/* What nir_lower_cooperative_matrix_flexible_dimensions() makes of a
 * reduction of a matrix it splits into 16x16 pieces: each piece is reduced
 * alone, then a reduce_finish combines two pieces' results element by
 * element (same type: an element of each holds the reduction of its row or
 * column over its own piece).
 */
static void
lower_reduce_finish(nir_builder *b, nir_cmat_call_instr *call)
{
   nir_deref_instr *dst = nir_src_as_deref(call->params[0]);
   nir_deref_instr *x = nir_src_as_deref(call->params[1]);
   nir_deref_instr *y = nir_src_as_deref(call->params[2]);
   struct glsl_cmat_description desc = *glsl_get_cmat_description(x->type);
   unsigned count = 1 << matrix_layout(desc)->element_bits;
   unsigned bits = glsl_base_type_bit_size(desc.element_type);
   nir_def *values[8];

   for (unsigned e = 0; e < count; ++e) {
      nir_def *args[2] = {
         nir_cmat_extract(b, bits, &x->def, nir_imm_int(b, e)),
         nir_cmat_extract(b, bits, &y->def, nir_imm_int(b, e)),
      };
      values[e] = call_returning(b, call->callee, glsl_scalar_type(desc.element_type),
                                 args, 2);
   }
   build_matrix(b, dst, values, count);
}

/* The split's 2x2 reduction: four 16x16 pieces, top left, top right, bottom
 * left, bottom right, into one 16x16 result. Each piece reduces 2x2 into an
 * 8x8 quarter of the result held as lower_reduce() holds it (its lane bits
 * those of the piece, one coordinate down; one element bit left); the four
 * quarters' elements together are a matrix whose other two element bits are
 * the result's row 3 and column 3, moved to the result's layout.
 */
static void
lower_reduce_2x2(nir_builder *b, nir_cmat_call_instr *call)
{
   nir_deref_instr *dst = nir_src_as_deref(call->params[0]);
   struct glsl_cmat_description sd =
      *glsl_get_cmat_description(nir_src_as_deref(call->params[1])->type);
   const struct cmat_layout *sl = matrix_layout(sd);
   const struct cmat_layout *dl =
      matrix_layout(*glsl_get_cmat_description(dst->type));
   uint32_t combined = BITFIELD_BIT(ROW(0)) | BITFIELD_BIT(COL(0));

   if (sd.rows == 8) {
      nir_def *w[4];
      for (unsigned q = 0; q < 4; ++q) {
         nir_def *v[8];
         reduce_elements(b, call->callee,
                         nir_src_as_deref(call->params[1 + q]),
                         sl, combined, v);
         w[q] = v[0];
      }
      /* layout_8: element[0] = COL(0), lane = {COL(1), ROW(0), ROW(1), COL(2), ROW(2)}.
       * After reducing ROW(0) and COL(0), lane bit 1 is redundant; carry dst
       * ROW(2) in lane bit 1 and dst COL(2) in element bit 0, then permute.
       */
      nir_def *lane = nir_load_subgroup_invocation(b);
      nir_def *row2 = nir_i2b(b, nir_iand_imm(b, lane, 1 << 1));
      nir_def *pair[2] = {
         nir_bcsel(b, row2, w[2], w[0]),
         nir_bcsel(b, row2, w[3], w[1]),
      };
      struct cmat_layout quarters = {
         .element_bits = 1,
         .element = {COL(2)},
         .lane = {COL(0), ROW(2), ROW(0), COL(1), ROW(1)},
      };
      nir_def *value = permute_matrix(b, nir_vec(b, pair, 2), quarters, dl);
      nir_def *values[2] = {
         nir_channel(b, value, 0),
         nir_channel(b, value, 1),
      };
      build_matrix(b, dst, values, 2);
      return;
   }

   if (sd.rows == 16 && tiled16) {
      /* Each 16x16 tiled quarter reduces 2x2 like lower_reduce() above: lane
       * bit 1 is redundant after reducing ROW(0), so carry dst ROW(2) (from
       * src ROW(3)) in lane bit 1 and dst COL(2) (from src COL(3)) in element
       * bit 0, with quarter index q supplying dst COL(3) and dst ROW(3).
       */
      nir_def *lane = nir_load_subgroup_invocation(b);
      nir_def *row2 = nir_i2b(b, nir_iand_imm(b, lane, 1 << 1));
      nir_def *w[8];
      for (unsigned q = 0; q < 4; ++q) {
         nir_def *v[8];
         reduce_elements(b, call->callee,
                         nir_src_as_deref(call->params[1 + q]),
                         sl, combined, v);
         w[2 * q] = nir_bcsel(b, row2, v[2], v[0]);
         w[2 * q + 1] = nir_bcsel(b, row2, v[6], v[4]);
      }
      struct cmat_layout quarters = {
         .element_bits = 3,
         .element = {COL(2), COL(3), ROW(3)},
         .lane = {COL(0), ROW(2), ROW(0), COL(1), ROW(1)},
      };
      nir_def *value = permute_matrix(b, nir_vec(b, w, 8), quarters, dl);
      nir_def *values[8];
      for (unsigned e = 0; e < 8; ++e)
         values[e] = nir_channel(b, value, e);
      build_matrix(b, dst, values, 8);
      return;
   }

   struct cmat_layout quarters = {.element_bits = 3};
   nir_def *w[8];

   for (unsigned q = 0; q < 4; ++q) {
      nir_def *v[8];
      unsigned done = reduce_elements(b, call->callee,
                                      nir_src_as_deref(call->params[1 + q]),
                                      sl, combined, v);
      unsigned k = ffs(~done & BITFIELD_MASK(sl->element_bits)) - 1;
      w[2 * q] = v[0];
      w[2 * q + 1] = v[1 << k];
      quarters.element[0] = sl->element[k] - 1;
   }
   quarters.element[1] = COL(3);
   quarters.element[2] = ROW(3);
   for (unsigned j = 0; j < 5; ++j)
      quarters.lane[j] = sl->lane[j] - 1;

   nir_def *value = permute_matrix(b, nir_vec(b, w, 8), quarters, dl);
   nir_def *values[8];
   for (unsigned e = 0; e < 8; ++e)
      values[e] = nir_channel(b, value, e);
   build_matrix(b, dst, values, 8);
}

static bool
type_is_supported(const struct glsl_type *type)
{
   if (glsl_type_is_cmat(type)) {
      const struct glsl_cmat_description *desc = glsl_get_cmat_description(type);
      return (desc->rows == 8 || desc->rows == 16) && desc->cols == desc->rows &&
             desc->scope == SCOPE_SUBGROUP;
   } else if (glsl_type_is_array(type)) {
      return type_is_supported(glsl_get_array_element(type));
   } else if (glsl_type_is_struct(type)) {
      for (unsigned i = 0; i < glsl_get_length(type); i++) {
         if (!type_is_supported(glsl_get_struct_field(type, i)))
            return false;
      }
   }
   return true;
}

static bool
matrices_supported(nir_cmat_call_instr *call)
{
   for (unsigned i = 0; i < call->num_params; ++i) {
      nir_deref_instr *deref = nir_src_as_deref(call->params[i]);
      if (deref && !type_is_supported(deref->type))
         return false;
   }
   return true;
}

/* Whether the lowering can take every cooperative matrix of the shader: only
 * subgroup-scope 8x8 and 16x16 ones, and no matrix call left
 * (agx_nir_lower_cmat_calls() leaves those it cannot lower, and none of the
 * others is lowered at all).
 */
bool
agx_nir_cmat_supported(nir_shader *nir)
{
   if (!nir->info.cs.has_cooperative_matrix)
      return true;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_deref &&
                !type_is_supported(nir_instr_as_deref(instr)->type))
               return false;
            if (instr->type == nir_instr_type_cmat_call)
               return false;
         }
      }
   }
   return true;
}

/* coopMatPerElementNV passes element e of each matrix argument with element
 * e of the source, so every matrix of the call must lie over the lanes as the
 * source does.
 */
static bool
per_element_layouts_match(nir_cmat_call_instr *call)
{
   const struct cmat_layout *l =
      matrix_layout(*glsl_get_cmat_description(nir_src_as_deref(call->params[3])->type));
   for (unsigned p = 0; p < call->num_params; ++p) {
      nir_deref_instr *deref = nir_src_as_deref(call->params[p]);
      if (deref && glsl_type_is_cmat(deref->type) &&
          matrix_layout(*glsl_get_cmat_description(deref->type)) != l)
         return false;
   }
   return true;
}

static bool
reduce_layouts_match(nir_cmat_call_instr *call)
{
   nir_deref_instr *dst = nir_src_as_deref(call->params[0]);
   nir_deref_instr *src = nir_src_as_deref(call->params[1]);
   struct glsl_cmat_description sd = *glsl_get_cmat_description(src->type);
   struct glsl_cmat_description dd = *glsl_get_cmat_description(dst->type);
   const struct cmat_layout *sl = matrix_layout(sd);
   const struct cmat_layout *dl = matrix_layout(dd);
   nir_cmat_reduce reduce = nir_cmat_call_reduce_flags(call);
   if ((reduce & NIR_CMAT_REDUCE_ROW) && (reduce & NIR_CMAT_REDUCE_COLUMN))
      return true;
   if ((reduce & NIR_CMAT_REDUCE_2X2) && tiled16 && sd.rows == 16 &&
       dd.rows == 8)
      return true;

   /* What the result needs is where it goes: each lane bit of the result
    * matrix holds the coordinate it holds in the source, after reduction.
    */
   unsigned shift = (reduce & NIR_CMAT_REDUCE_2X2) ? 1 : 0;
   for (unsigned j = 0; j < 5; ++j) {
      bool src_kept = (reduce & NIR_CMAT_REDUCE_2X2)
         ? COORD_BIT(sl->lane[j]) != 0
         : (reduce & NIR_CMAT_REDUCE_ROW) ? sl->lane[j] < COL(0)
                                          : sl->lane[j] >= COL(0);
      bool dst_kept = (reduce & NIR_CMAT_REDUCE_2X2) ||
         ((reduce & NIR_CMAT_REDUCE_ROW) ? dl->lane[j] < COL(0)
                                         : dl->lane[j] >= COL(0));
      if (src_kept != dst_kept || (src_kept && dl->lane[j] + shift != sl->lane[j]))
         return false;
   }
   return true;
}

/* reduce_finish combines the same element of two pieces of one type */
static bool
reduce_finish_layouts_match(nir_cmat_call_instr *call)
{
   const struct glsl_type *type = nir_src_as_deref(call->params[1])->type;
   return nir_src_as_deref(call->params[0])->type == type &&
          nir_src_as_deref(call->params[2])->type == type;
}

/* reduce_2x2 takes four 16x16 pieces of one layout whose 2x2 reduction
 * lower_reduce_2x2() can place: none of their lane bits holds row 0 or
 * column 0, and one element bit is left after them.
 */
static bool
reduce_2x2_layouts_match(nir_cmat_call_instr *call)
{
   const struct glsl_type *type = nir_src_as_deref(call->params[1])->type;
   struct glsl_cmat_description sd = *glsl_get_cmat_description(type);
   struct glsl_cmat_description dd =
      *glsl_get_cmat_description(nir_src_as_deref(call->params[0])->type);
   if (sd.rows != dd.rows || (sd.rows != 16 && sd.rows != 8))
      return false;
   for (unsigned q = 2; q < 5; ++q) {
      if (nir_src_as_deref(call->params[q])->type != type)
         return false;
   }
   if (sd.rows == 8 || (sd.rows == 16 && tiled16))
      return true;
   const struct cmat_layout *sl = matrix_layout(sd);
   unsigned left = 0;
   for (unsigned i = 0; i < sl->element_bits; ++i)
      left += COORD_BIT(sl->element[i]) != 0;
   for (unsigned j = 0; j < 5; ++j) {
      if (COORD_BIT(sl->lane[j]) == 0)
         return false;
   }
   return left == 1;
}

/* The butterfly adds the same pairs in opposite operand orders on
 * different lanes. Regrouping FP16 additions when combining the pieces
 * can then round the same sum differently on each lane. Preserve
 * the tree for whole-matrix sums, which must replicate a single scalar.
 * Other calls may share the combine function, so specialize a copy.
 */
static nir_function *
ordered_sum(nir_shader *nir, nir_function *callee)
{
   nir_function *fn = nir_function_clone(nir, callee);
   nir_function_set_impl(fn, nir_function_impl_clone(nir, callee->impl));
   nir_foreach_block(block, fn->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_fadd && alu->def.bit_size == 16)
            alu->fp_math_ctrl |= nir_fp_no_reassoc | nir_fp_no_transform;
      }
   }
   return fn;
}

/* Lower coopMatPerElementNV and coopMatReduceNV (and the partial reductions
 * of split matrices) to calls of their functions on the elements, and inline
 * those. This runs before anything else lowers the
 * shader, while the functions are still separate.
 */
bool
agx_nir_lower_cmat_calls(nir_shader *nir, bool use_tiled16)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE || !nir->info.cs.has_cooperative_matrix)
      return false;

   tiled16 = use_tiled16;
   bool progress = false;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_function *original = NULL, *ordered = NULL;
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block_safe(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_cmat_call)
            continue;
         nir_cmat_call_instr *call = nir_instr_as_cmat_call(instr);
         b.cursor = nir_before_instr(instr);
         if (!matrices_supported(call)) {
            continue;
         } else if (call->op == nir_cmat_call_op_per_element_op &&
                    per_element_layouts_match(call)) {
            lower_per_element(&b, call);
         } else if (call->op == nir_cmat_call_op_reduce ||
                    call->op == nir_cmat_call_op_reduce_finish) {
            bool finish = call->op == nir_cmat_call_op_reduce_finish;
            if (!(finish ? reduce_finish_layouts_match(call) : reduce_layouts_match(call)))
               continue;

            const struct glsl_type *type = nir_src_as_deref(call->params[1])->type;
            const nir_cmat_reduce all = NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN;
            if (nir_cmat_call_reduce_flags(call) == all &&
                glsl_get_cmat_description(type)->element_type == GLSL_TYPE_FLOAT16) {
               /* Reuse the specialized function across pieces of a split. */
               if (original != call->callee) {
                  original = call->callee;
                  ordered = ordered_sum(nir, original);
               }
               call->callee = ordered;
            }

            if (finish)
               lower_reduce_finish(&b, call);
            else
               lower_reduce(&b, call);
         } else if (call->op == nir_cmat_call_op_reduce_2x2 &&
                    reduce_2x2_layouts_match(call)) {
            lower_reduce_2x2(&b, call);
         } else {
            continue;
         }
         nir_instr_remove(instr);
         progress = true;
      }
   }
   tiled16 = false;
   if (!progress)
      return nir_no_progress(impl);

   nir_progress(true, impl, nir_metadata_none);
   nir_inline_functions(nir);

   /* Keep only the functions other matrix calls still name */
   struct set *live = _mesa_pointer_set_create(NULL);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_cmat_call) {
            nir_cmat_call_instr *call = nir_instr_as_cmat_call(instr);
            if (call->callee)
               _mesa_set_add(live, call->callee);
            if (call->decode_vec_fn)
               _mesa_set_add(live, call->decode_vec_fn);
         }
      }
   }
   nir_foreach_function_safe(func, nir) {
      if (!func->is_entrypoint && !_mesa_set_search(live, func))
         exec_node_remove(&func->node);
   }
   _mesa_set_destroy(live, NULL);
   return true;
}

/*
 * Tensor loads and stores of VK_NV_cooperative_matrix2 (cmat_call
 * tensor_load/tensor_store), lowered to memory accesses and cmat_insert or
 * cmat_extract while the matrices are still cooperative matrix types, so that
 * a decode function's calls can be inlined before the shader's other lowering.
 *
 * The common case, a 2D tensor layout with element strides (1 along the inner
 * dimension), unit blocks and either no view or a view that only transposes,
 * reads a lane's elements as runs along the tensor's inner dimension: a lane
 * holds four consecutive columns of each of two rows of an accumulator or B
 * operand (two loads of four), every other one of seven columns of each of
 * two rows of an A operand (two loads of three per row), or a pair of
 * consecutive rows of each of four columns of a transposed operand (four
 * loads of two).
 * A lane whose elements reach past the tensor's edge reads each of them at
 * its clamped coordinates, so no address outside the tensor is read; with the
 * clamp mode undefined there is no bounds test. An element index is 32 bits
 * wide and wraps, which a run's does not: a lane with a run across the wrap
 * reads each element at its own index too. With a constant clamp, a lane
 * whose rows are all past the tensor reads the zero page instead (global
 * memory). Everything else goes through the common per-element addressing
 * (nir_calc_tensor_derefs).
 *
 * K paired 64 deep. A product's sum over K may be taken in any order, so the
 * 16-deep pieces of an A (M x K) or B (K x N) matrix of flexible dimensions
 * whose K is a multiple of 64 need not each hold 16 consecutive K: piece
 * 4 g + s holds, for its column (A) or row (B) c,
 *
 *    k = 64 g + 8 (c >> 1) + 2 s + (c & 1),
 *
 * the same for A and B, so their products pair as before. A lane's elements
 * of the four pieces of a 64-deep group then lie in whole 8-element vectors
 * of K: a transposed B operand (B^T row-major, K contiguous) is one 16-byte
 * load per column for four multiplies where K order needs four 4-byte loads
 * for each, an A operand one 16-byte load per row for each multiply, all of
 * it used, and a decoded block of eight codes along K is one block per lane
 * and column for four multiplies. The pieces' tensor loads are lowered
 * together. The pairing is only taken where nothing can tell it from K order
 * (agx_nir_lower_cmat_flexible): no coopMatLoad or coopMatStore of such a
 * matrix, no operation that gives an element's place.
 */

/* The offset of element e of a lane from its element 0, in matrix rows and
 * columns (matrix_row, matrix_col).
 */
static void
element_offset(struct glsl_cmat_description desc, unsigned e,
               unsigned *dr, unsigned *dc)
{
   if (desc.rows == 16) {
      if (tiled16) {
         *dr = (e & 2) ? 8 : 0;
         *dc = (e & 1) | ((e & 4) ? 8 : 0);
      } else {
         *dr = e >> 2;
         *dc = (desc.use == GLSL_CMAT_USE_A ? 2 : 1) * (e & 3);
      }
   } else {
      *dr = 0;
      *dc = e;
   }
}

/* The K of a piece's column (A) or row (B) c, less 64 g + 2 s (above). */
static nir_def *
paired_k(nir_builder *b, nir_def *c)
{
   return nir_ior(b, nir_ishl_imm(b, nir_ushr_imm(b, c, 1), 3),
                  nir_iand_imm(b, c, 1));
}

/* Whether a piece of a matrix of K paired 64 deep, and its group and step. */
static bool
piece_paired(nir_cmat_call_instr *call, struct glsl_cmat_description piece,
             bool pairing, unsigned *g, unsigned *s)
{
   struct glsl_cmat_description whole = nir_cmat_call_cmat_desc(call);
   if (!pairing || piece.rows != 16 || piece.cols != 16 ||
       !((whole.use == GLSL_CMAT_USE_A && whole.cols % 64 == 0) ||
         (whole.use == GLSL_CMAT_USE_B && whole.rows % 64 == 0)))
      return false;
   struct nir_cmat_tensor_load tl = nir_cmat_call_tensor_load_info(call);
   unsigned t = whole.use == GLSL_CMAT_USE_A ? tl.split_col_index
                                             : tl.split_row_index;
   *g = t / 4;
   *s = t % 4;
   return true;
}

/* A clamp mode applied to tensor coordinate c of a dimension of size dim.
 * A coordinate is signed and a dimension unsigned, so the dimension may be
 * longer than any coordinate, and the repeating modes divide the
 * coordinate's magnitude (2^31 for INT32_MIN).
 */
static nir_def *
clamp_coord(nir_builder *b, nir_tensor_clamp_mode mode, nir_def *c,
            nir_def *dim)
{
   nir_def *negative = nir_ilt_imm(b, c, 0);
   nir_def *magnitude = nir_bcsel(b, negative, nir_ineg(b, c), c);

   switch (mode) {
   case NIR_TENSOR_CLAMP_EDGE:
      return nir_umin(b, nir_imax_imm(b, c, 0), nir_iadd_imm(b, dim, -1));
   case NIR_TENSOR_CLAMP_REPEAT: {
      /* The remainder of the floored division: dim - rem below zero. */
      nir_def *rem = nir_umod(b, magnitude, dim);
      nir_def *below = nir_iand(b, negative, nir_ine_imm(b, rem, 0));
      return nir_bcsel(b, below, nir_isub(b, dim, rem), rem);
   }
   case NIR_TENSOR_CLAMP_REPEAT_MIRRORED: {
      /* The period, 2 dim - 2, may not fit in 32 bits. The reflection of c
       * is that of -c, and |c| lies in pass |c| / (dim - 1) over the
       * dimension: forwards in the even passes, backwards in the odd ones.
       * A dimension of one repeats its only element.
       */
      nir_def *last = nir_iadd_imm(b, dim, -1);
      nir_def *length = nir_umax_imm(b, last, 1);
      nir_def *pass = nir_udiv(b, magnitude, length);
      nir_def *rem = nir_isub(b, magnitude, nir_imul(b, pass, length));
      return nir_bcsel(b, nir_ine_imm(b, nir_iand_imm(b, pass, 1), 0),
                       nir_isub(b, last, rem), rem);
   }
   default:
      /* Constant: any address inside the tensor; the value is replaced. */
      return nir_imm_int(b, 0);
   }
}

/* Whether coordinate c is inside a dimension of size dim: not negative, and
 * then less than the dimension, which is unsigned.
 */
static nir_def *
coord_inside(nir_builder *b, nir_def *c, nir_def *dim)
{
   return nir_iand(b, nir_ige_imm(b, c, 0), nir_ult(b, c, dim));
}

/* Whether the coordinates c + lo to c + hi (lo <= hi) are all inside a
 * dimension of size dim. The sums wrap, so c is first held to where they do
 * not: a coordinate past INT32_MAX is outside the tensor.
 */
static nir_def *
coords_inside(nir_builder *b, nir_def *c, unsigned lo, unsigned hi,
              nir_def *dim)
{
   nir_def *no_wrap = nir_ult_imm(b, nir_iadd_imm(b, c, lo),
                                  (uint64_t)INT32_MAX - hi + lo + 1);
   return nir_iand(b, no_wrap, nir_ult(b, nir_iadd_imm(b, c, hi), dim));
}

/* The deref of `count` elements at element index idx of the tensor. A byte
 * offset in 32-bit non-global memory is 32 bits wide: where the elements'
 * end in the binding (with the offset of the tensor's pointer in it) passes
 * 2^32, idx is replaced by one past any binding (nir_cap_tensor_index), so
 * that they do not wrap into the binding. 64-bit pointers (global memory and
 * 64-bit-indexed storage buffers) widen the offset to 64 bits and do not wrap
 * at 2^32.
 */
static nir_deref_instr *
tensor_elements(nir_builder *b, nir_deref_instr *ptr,
                struct glsl_cmat_description desc, nir_def *idx,
                unsigned count)
{
   unsigned bytes = glsl_base_type_bit_size(desc.element_type) / 8;
   if (!nir_deref_mode_is(ptr, nir_var_mem_global) && ptr->def.bit_size == 32)
      idx = nir_cap_tensor_index(b, ptr, idx, bytes, count);
   nir_deref_instr *d =
      nir_build_deref_cast(b, &ptr->def, ptr->modes,
                           glsl_scalar_type(desc.element_type), bytes);
   d = nir_build_deref_ptr_as_array(b, d, nir_u2uN(b, idx, ptr->def.bit_size));
   if (count > 1) {
      d = nir_build_deref_cast_with_alignment(
         b, &d->def, d->modes, glsl_vector_type(desc.element_type, count), 0,
         bytes, 0);
   }
   return d;
}

/* The address of a deref of global memory. */
static nir_def *
global_address(nir_builder *b, nir_deref_instr *deref)
{
   if (deref->deref_type == nir_deref_type_cast &&
       !nir_src_is_deref(deref->parent))
      return deref->parent.ssa;
   return nir_explicit_io_address_from_deref(
      b, deref, global_address(b, nir_deref_instr_parent(deref)),
      nir_address_format_64bit_global);
}

/* Where an element at clamped coordinates must not be read, given whether
 * its own coordinates are inside the tensor: with a constant clamp, outside
 * it; with the other clamp modes, in a tensor with a dimension of zero,
 * which has no element to clamp to. NULL with the clamp mode undefined.
 */
static nir_def *
clamp_skip(nir_builder *b, struct nir_calc_tensor_info *info, nir_def *in,
           nir_def *dim0, nir_def *dim1)
{
   switch (info->clamp_mode) {
   case NIR_TENSOR_CLAMP_UNDEFINED:
      return NULL;
   case NIR_TENSOR_CLAMP_CONSTANT:
      return nir_inot(b, in);
   default:
      return nir_ior(b, nir_ieq_imm(b, dim0, 0), nir_ieq_imm(b, dim1, 0));
   }
}

/* A load's value where it reads nothing: the clamp value, or zero. */
static nir_def *
clamp_skip_value(nir_builder *b, struct nir_calc_tensor_info *info,
                 unsigned bits)
{
   return info->clamp_mode == NIR_TENSOR_CLAMP_CONSTANT
             ? nir_u2uN(b, info->clamp_value, bits)
             : nir_imm_intN_t(b, 0, bits);
}

/* The element at d, or `skipped` without a read where skip is true: global
 * memory reads the zero page instead, other memory reads under a branch.
 */
static nir_def *
load_unless(nir_builder *b, nir_deref_instr *d, nir_def *skip,
            nir_def *skipped, enum gl_access_qualifier access)
{
   if (!skip)
      return nir_load_deref_with_access(b, d, access);
   if (nir_deref_mode_is(d, nir_var_mem_global)) {
      unsigned bytes = skipped->bit_size / 8;
      nir_def *addr = nir_bcsel(b, skip, nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS),
                                global_address(b, d));
      d = nir_build_deref_cast_with_alignment(b, addr, nir_var_mem_global,
                                              d->type, 0, bytes, 0);
      return nir_bcsel(b, skip, skipped, nir_load_deref_with_access(b, d, access));
   }
   nir_if *nif = nir_push_if(b, nir_inot(b, skip));
   nir_def *v = nir_load_deref_with_access(b, d, access);
   nir_pop_if(b, nif);
   return nir_if_phi(b, v, skipped);
}

struct tensor_fast {
   bool transposed;
   unsigned row_offset, col_offset;
   nir_def *stride, *dim0, *dim1;
};

/* Whether the common case applies, as a condition that folds when the
 * layout's spans, strides and block sizes are constants; NULL if it cannot.
 */
static nir_def *
tensor_fast_condition(nir_builder *b, struct nir_calc_tensor_info *info,
                      struct glsl_cmat_description desc,
                      struct tensor_fast *fast)
{
   if (info->spans->num_components != 2)
      return NULL;

   fast->transposed = false;
   fast->row_offset = info->row_imm_offset;
   fast->col_offset = info->col_imm_offset;
   nir_def *cond = nir_imm_true(b);
   if (info->view) {
      if (info->view_has_dims)
         return NULL;
      if (info->view_permutations[0] == 1 && info->view_permutations[1] == 0)
         fast->transposed = true;
      else if (info->view_permutations[0] != 0 || info->view_permutations[1] != 1)
         return NULL;
      cond = nir_iand(b, cond, nir_ieq_imm(b, info->clip_row_offset, 0));
      cond = nir_iand(b, cond, nir_ieq_imm(b, info->clip_col_offset, 0));
      cond = nir_iand(b, cond, nir_uge_imm(b, info->clip_row_span, desc.rows));
      cond = nir_iand(b, cond, nir_uge_imm(b, info->clip_col_span, desc.cols));
   }

   /* A row of the matrix lies along the span's inner dimension (its outer
    * one, transposed), which must be exactly a row long; the other must hold
    * all of the matrix's rows.
    */
   unsigned inner = fast->transposed ? 0 : 1;
   cond = nir_iand(b, cond, nir_ieq_imm(b, nir_channel(b, info->spans, inner),
                                        desc.cols));
   cond = nir_iand(b, cond, nir_uge_imm(b, nir_channel(b, info->spans, 1 - inner),
                                        desc.rows));
   /* A transposed element's index in the span, its column times the span's
    * inner dimension plus its row, is 32 bits wide: it must not wrap.
    */
   if (fast->transposed && desc.cols > 1) {
      uint32_t longest = (UINT32_MAX - (desc.rows - 1)) / (desc.cols - 1);
      cond = nir_iand(b, cond, nir_ult_imm(b, nir_channel(b, info->spans, 1),
                                           (uint64_t)longest + 1));
   }
   /* Runs of elements need unit blocks and strides; decoded elements are
    * addressed one by one, through their blocks.
    */
   if (!info->decode_fnptr) {
      cond = nir_iand(b, cond, nir_ieq_imm(b, nir_channel(b, info->block_sizes, 0), 1));
      cond = nir_iand(b, cond, nir_ieq_imm(b, nir_channel(b, info->block_sizes, 1), 1));
      cond = nir_iand(b, cond, nir_ieq_imm(b, nir_channel(b, info->strides, 1), 1));
   }
   fast->stride = nir_channel(b, info->strides, 0);
   if (info->layout_dims) {
      fast->dim0 = nir_channel(b, info->layout_dims, 0);
      fast->dim1 = nir_channel(b, info->layout_dims, 1);
   }
   return cond;
}

/* A lane's elements of one load (of the four pieces of a group, with K
 * paired), in tensor coordinates: element i at (y0 + dy[i], x0 + dx[i]), x
 * along the tensor's inner dimension. Element i is element i % per_piece of
 * piece i / per_piece.
 */
#define TENSOR_MAX_ELEMENTS 32

struct tensor_items {
   unsigned count, per_piece;
   unsigned dy[TENSOR_MAX_ELEMENTS], dx[TENSOR_MAX_ELEMENTS];
   unsigned min_dx, max_dx, max_dy;
   nir_def *y0, *x0, *x_even;
   /* An A operand's lane holds every other column from an odd or an even
    * one: 1 if x0 is the odd one, for loads that begin at the even one.
    */
   nir_def *parity;
};

static void
tensor_items(nir_builder *b, struct nir_calc_tensor_info *info,
             struct tensor_fast *fast, struct glsl_cmat_description desc,
             unsigned pieces, unsigned group, nir_def *wg_row_off,
             nir_def *wg_col_off, struct tensor_items *it)
{
   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_def *r0 = matrix_row(b, lane, desc, 0), *c0 = matrix_col(b, lane, desc, 0);
   bool a = desc.use == GLSL_CMAT_USE_A;
   nir_def *row, *col;
   if (pieces > 1 && a) {
      row = nir_iadd_imm(b, r0, fast->row_offset);
      col = nir_iadd_imm(b, paired_k(b, c0), 64 * group);
   } else if (pieces > 1) {
      row = nir_iadd_imm(b, paired_k(b, r0), 64 * group);
      col = nir_iadd_imm(b, c0, fast->col_offset);
   } else {
      row = nir_iadd_imm(b, r0, fast->row_offset);
      col = nir_iadd_imm(b, c0, fast->col_offset);
   }
   if (wg_row_off)
      row = nir_iadd(b, row, wg_row_off);
   if (wg_col_off)
      col = nir_iadd(b, col, wg_col_off);

   it->per_piece = desc.rows * desc.cols / 32;
   it->count = pieces * it->per_piece;
   it->min_dx = ~0u;
   it->max_dx = it->max_dy = 0;
   for (unsigned p = 0; p < pieces; ++p) {
      for (unsigned e = 0; e < it->per_piece; ++e) {
         unsigned dr, dc, i = p * it->per_piece + e;
         element_offset(desc, e, &dr, &dc);
         /* A's columns c0 + dc, dc even, and B's rows r0 + dr, r0 even. */
         if (pieces > 1 && a)
            dc = 2 * p + 4 * dc;
         else if (pieces > 1)
            dr = 2 * p + dr;
         it->dy[i] = fast->transposed ? dc : dr;
         it->dx[i] = fast->transposed ? dr : dc;
         it->min_dx = MIN2(it->min_dx, it->dx[i]);
         it->max_dx = MAX2(it->max_dx, it->dx[i]);
         it->max_dy = MAX2(it->max_dy, it->dy[i]);
      }
   }
   it->y0 = nir_iadd(b, nir_channel(b, info->offsets, 0),
                     fast->transposed ? col : row);
   it->x0 = nir_iadd(b, nir_channel(b, info->offsets, 1),
                     fast->transposed ? row : col);
   it->parity = !tiled16 && a && !fast->transposed && desc.rows == 16
                   ? nir_iand_imm(b, c0, 1) : NULL;
   if (it->parity) {
      nir_def *col_even =
         pieces > 1
            ? nir_iadd_imm(b, nir_ishl_imm(b, nir_iand_imm(b, lane, 1), 5),
                           64 * group)
            : nir_iadd_imm(b, nir_ishl_imm(b, nir_iand_imm(b, lane, 1), 3),
                           fast->col_offset);
      if (wg_col_off)
         col_even = nir_iadd(b, col_even, wg_col_off);
      it->x_even = nir_iadd(b, nir_channel(b, info->offsets, 1), col_even);
   } else {
      it->x_even = it->x0;
   }
}

/* A run: the lane's unread elements of one tensor row within four columns of
 * the lowest of them, which need not include `first` (with K paired a row's
 * elements interleave the pieces'): callers take runs until `first` is read.
 */
static unsigned
next_run(struct tensor_items *it, unsigned first, uint32_t *done,
         unsigned *members, unsigned *places, unsigned *start, unsigned *width)
{
   *start = ~0u;
   for (unsigned i = first; i < it->count; ++i) {
      if (it->dy[i] == it->dy[first] && !(*done & BITFIELD_BIT(i)))
         *start = MIN2(*start, it->dx[i]);
   }
   unsigned n = 0;
   *width = 0;
   for (unsigned i = first; i < it->count; ++i) {
      if (it->dy[i] == it->dy[first] && !(*done & BITFIELD_BIT(i)) &&
          it->dx[i] < *start + 4) {
         members[n] = i;
         places[n++] = it->dx[i] - *start;
         *width = MAX2(*width, it->dx[i] - *start + 1);
         *done |= BITFIELD_BIT(i);
      }
   }
   return n;
}

static unsigned
count_runs(struct tensor_items *it)
{
   uint32_t done = 0;
   unsigned runs = 0, members[4], places[4], start, width;
   for (unsigned i = 0; i < it->count;) {
      if (done & BITFIELD_BIT(i)) {
         ++i;
         continue;
      }
      next_run(it, i, &done, members, places, &start, &width);
      runs++;
   }
   return runs;
}

/* The 16-byte vectors (eight 16-bit elements) holding the lane's elements,
 * from the even column at or before x0, or 0 if one of them cannot be read
 * so: a lane with odd columns takes the high halves of the vectors' words.
 * Returns their count and the highest vector.
 */
static unsigned
count_vectors(struct tensor_items *it, unsigned *last)
{
   uint32_t seen[TENSOR_MAX_ELEMENTS] = {0};
   unsigned vectors = 0;
   *last = 0;
   for (unsigned i = 0; i < it->count; ++i) {
      if (it->parity && (it->dx[i] & 1))
         return 0;
      unsigned v = it->dx[i] / 8;
      if (it->dy[i] >= TENSOR_MAX_ELEMENTS || v >= 32)
         return 0;
      if (!(seen[it->dy[i]] & BITFIELD_BIT(v))) {
         seen[it->dy[i]] |= BITFIELD_BIT(v);
         vectors++;
      }
      *last = MAX2(*last, v);
   }
   return vectors;
}

/* Whether the element indices of the lane's elements of each tensor row
 * count up from the row's first without wrapping, so that they can be read
 * or written as runs (as the 16-byte vectors of count_vectors, with
 * `vectors`): an index is 32 bits wide, and each element's wraps alone. One
 * comparison, of the highest of the rows' first indices with the last index
 * that leaves room for the longest row.
 */
static nir_def *
rows_unwrapped(nir_builder *b, struct tensor_items *it, nir_def *stride,
               bool vectors)
{
   nir_def *x = vectors && it->parity ? nir_isub(b, it->x0, it->parity) : it->x0;
   nir_def *highest = NULL;
   unsigned longest = 0;
   uint32_t done = 0;
   for (unsigned first = 0; first < it->count; ++first) {
      if (done & BITFIELD_BIT(first))
         continue;
      unsigned lo = ~0u, hi = 0;
      for (unsigned i = first; i < it->count; ++i) {
         if (it->dy[i] != it->dy[first])
            continue;
         done |= BITFIELD_BIT(i);
         lo = MIN2(lo, vectors ? it->dx[i] & ~7u : it->dx[i]);
         hi = MAX2(hi, vectors ? it->dx[i] | 7u : it->dx[i]);
      }
      if (hi == lo)
         continue;
      nir_def *y = nir_iadd_imm(b, it->y0, it->dy[first]);
      nir_def *idx = nir_iadd(b, nir_imul(b, y, stride), nir_iadd_imm(b, x, lo));
      highest = highest ? nir_umax(b, highest, idx) : idx;
      longest = MAX2(longest, hi - lo);
   }
   if (!highest)
      return nir_imm_true(b);
   return nir_ult_imm(b, highest, (uint64_t)UINT32_MAX - longest + 1);
}

/* The lane's elements one by one, each at its own index. */
static void
load_each(nir_builder *b, struct tensor_items *it, nir_def *stride,
          nir_deref_instr *ptr, struct glsl_cmat_description desc,
          enum gl_access_qualifier access, nir_def **values)
{
   for (unsigned i = 0; i < it->count; ++i) {
      nir_def *y = nir_iadd_imm(b, it->y0, it->dy[i]);
      nir_def *x = nir_iadd_imm(b, it->x0, it->dx[i]);
      nir_def *idx = nir_iadd(b, nir_imul(b, y, stride), x);
      values[i] = nir_load_deref_with_access(
         b, tensor_elements(b, ptr, desc, idx, 1), access);
   }
}

/* The lane's elements in runs of up to four along the tensor's rows. */
static void
load_runs(nir_builder *b, struct tensor_items *it, nir_def *stride,
          nir_deref_instr *ptr, struct glsl_cmat_description desc,
          enum gl_access_qualifier access, nir_def **values)
{
   uint32_t done = 0;
   unsigned members[4], places[4], start, width;
   for (unsigned first = 0; first < it->count;) {
      if (done & BITFIELD_BIT(first)) {
         ++first;
         continue;
      }
      unsigned n = next_run(it, first, &done, members, places, &start, &width);
      nir_def *y = nir_iadd_imm(b, it->y0, it->dy[first]);
      nir_def *idx = nir_iadd(b, nir_imul(b, y, stride),
                              nir_iadd_imm(b, it->x0, start));
      nir_def *v = nir_load_deref_with_access(
         b, tensor_elements(b, ptr, desc, idx, width), access);
      for (unsigned i = 0; i < n; ++i)
         values[members[i]] = nir_channel(b, v, places[i]);
   }
}

/* The lane's 16-bit elements by 16-byte loads (count_vectors), the tensor's
 * rows 4-byte aligned. All loads are issued before any element is taken
 * from them: a thread waits at the first use of a loaded value.
 */
static void
load_vectors(nir_builder *b, struct tensor_items *it, nir_def *stride,
             nir_deref_instr *ptr, enum gl_access_qualifier access,
             nir_def **values)
{
   nir_def *x = it->parity ? nir_isub(b, it->x0, it->parity) : it->x0;
   nir_def *shift = it->parity ? nir_ishl_imm(b, it->parity, 4) : NULL;
   nir_def *words[TENSOR_MAX_ELEMENTS];
   unsigned vector_of[TENSOR_MAX_ELEMENTS], vectors = 0;
   uint32_t done = 0;
   for (unsigned first = 0; first < it->count; ++first) {
      if (done & BITFIELD_BIT(first))
         continue;
      unsigned v = it->dx[first] / 8;
      /* Indexed by words, as the load scales its index. */
      nir_def *y = nir_iadd_imm(b, it->y0, it->dy[first]);
      nir_def *idx = nir_iadd(b, nir_imul(b, y, stride), nir_iadd_imm(b, x, 8 * v));
      nir_deref_instr *d =
         nir_build_deref_cast(b, &ptr->def, ptr->modes, glsl_uint_type(), 4);
      d = nir_build_deref_ptr_as_array(
         b, d, nir_u2uN(b, nir_ushr_imm(b, idx, 1), ptr->def.bit_size));
      d = nir_build_deref_cast_with_alignment(b, &d->def, d->modes,
                                              glsl_vector_type(GLSL_TYPE_UINT, 4),
                                              0, 4, 0);
      words[vectors] = nir_load_deref_with_access(b, d, access);
      for (unsigned i = first; i < it->count; ++i) {
         if (it->dy[i] == it->dy[first] && it->dx[i] / 8 == v) {
            done |= BITFIELD_BIT(i);
            vector_of[i] = vectors;
         }
      }
      vectors++;
   }
   /* Vector by vector, so that each is dead once taken apart. */
   for (unsigned v = 0; v < vectors; ++v) {
      for (unsigned i = 0; i < it->count; ++i) {
         if (vector_of[i] != v)
            continue;
         nir_def *word = nir_channel(b, words[v], (it->dx[i] % 8) / 2);
         if (shift)
            values[i] = nir_unpack_32_2x16_split_x(b, nir_ushr(b, word, shift));
         else if (it->dx[i] & 1)
            values[i] = nir_unpack_32_2x16_split_y(b, word);
         else
            values[i] = nir_unpack_32_2x16_split_x(b, word);
      }
   }
}

/* The common case's loads: a lane inside the tensor reads its runs, a lane
 * reaching past the tensor's edge each element at its clamped coordinates.
 * One test covers all of a lane's elements, so that its loads issue
 * together. Where 16-byte vectors take fewer loads, a lane reads them if the
 * tensor's rows are 4-byte aligned (the same test), its runs otherwise. A
 * lane whose indices wrap within a row (the same test again) reads each
 * element at its own index.
 */
static void
tensor_fast_load(nir_builder *b, struct nir_calc_tensor_info *info,
                 struct tensor_fast *fast, nir_deref_instr *ptr,
                 struct glsl_cmat_description desc, struct tensor_items *it,
                 enum gl_access_qualifier access, nir_def **values)
{
   unsigned bits = glsl_base_type_bit_size(desc.element_type);
   bool checked = info->clamp_mode != NIR_TENSOR_CLAMP_UNDEFINED;

   unsigned last_vector = 0;
   unsigned vectors = bits == 16 && nir_deref_mode_is(ptr, nir_var_mem_global)
                         ? count_vectors(it, &last_vector) : 0;
   /* Only a group's vectors are all used: a lane of an A operand in K order
    * uses half of each, and two loads of three elements are faster.
    */
   bool wide = it->count > it->per_piece && vectors && vectors < count_runs(it);

   nir_def *fast_ok = nir_imm_true(b);
   if (checked) {
      fast_ok = nir_iand(b, coords_inside(b, it->y0, 0, it->max_dy, fast->dim0),
                         coords_inside(b, it->x0, it->min_dx, it->max_dx, fast->dim1));
   }
   if (wide) {
      /* The vectors begin at the even column at or before x0, and end
       * within the tensor where it has bounds (with none, within the slice
       * the load reads, by the vectors' place in it).
       */
      nir_def *x = it->parity ? nir_isub(b, it->x0, it->parity) : it->x0;
      nir_def *addr = global_address(b, ptr);
      fast_ok = nir_iand(b, fast_ok, nir_ieq_imm(
         b, nir_iand_imm(b, nir_ior(b, nir_unpack_64_2x32_split_x(b, addr),
                                    nir_ishl_imm(b, nir_ior(b, fast->stride, x), 1)),
                         3), 0));
      if (checked) {
         fast_ok = nir_iand(b, fast_ok,
                            coords_inside(b, x, 0, 8 * last_vector + 7,
                                          fast->dim1));
      }
   }
   fast_ok = nir_iand(b, fast_ok, rows_unwrapped(b, it, fast->stride, wide));

   /* With a constant clamp in global memory, a lane whose rows are all past
    * the tensor's (the rows of a tile past a matrix's) takes the clamp value
    * where its runs read the zero page, instead of each element apart: its
    * first row is at or after the tensor's last, or its last row before the
    * tensor's first.
    */
   struct tensor_items read = *it;
   nir_deref_instr *tensor = ptr;
   nir_def *stride = fast->stride, *rows_out = NULL;
   if (info->clamp_mode == NIR_TENSOR_CLAMP_CONSTANT &&
       nir_deref_mode_is(ptr, nir_var_mem_global)) {
      nir_def *reads = fast_ok;
      rows_out = nir_ior(b, nir_iand(b, nir_ige_imm(b, it->y0, 0),
                                     nir_uge(b, it->y0, fast->dim0)),
                         nir_ilt_imm(b, it->y0, -(int)it->max_dy));
      fast_ok = nir_ior(b, fast_ok, rows_out);
      nir_def *zero = nir_imm_int(b, 0);
      tensor = nir_build_deref_cast(
         b, nir_bcsel(b, reads, global_address(b, ptr),
                      nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS)),
         nir_var_mem_global, glsl_scalar_type(desc.element_type), bits / 8);
      stride = nir_bcsel(b, reads, stride, zero);
      read.y0 = nir_bcsel(b, reads, it->y0, zero);
      read.x0 = nir_bcsel(b, reads, it->x0, it->parity ? it->parity : zero);
   }

   nir_def *fast_values[TENSOR_MAX_ELEMENTS], *other_values[TENSOR_MAX_ELEMENTS];
   nir_if *nif = nir_push_if(b, fast_ok);
   if (wide)
      load_vectors(b, &read, stride, tensor, access, fast_values);
   else
      load_runs(b, &read, stride, tensor, desc, access, fast_values);
   if (rows_out) {
      nir_def *replace = nir_iand(b, rows_out, nir_ine_imm(b, info->clamp_value, 0));
      for (unsigned i = 0; i < it->count; ++i) {
         fast_values[i] = nir_bcsel(b, replace, nir_u2uN(b, info->clamp_value, bits),
                                    fast_values[i]);
      }
   }
   nir_push_else(b, nif);
   if (!checked && wide) {
      /* Rows not 4-byte aligned, or indices that wrap within a vector. */
      nir_def *run_values[TENSOR_MAX_ELEMENTS];
      nir_if *runs = nir_push_if(b, rows_unwrapped(b, it, fast->stride, false));
      load_runs(b, it, fast->stride, ptr, desc, access, run_values);
      nir_push_else(b, runs);
      load_each(b, it, fast->stride, ptr, desc, access, other_values);
      nir_pop_if(b, runs);
      for (unsigned i = 0; i < it->count; ++i)
         other_values[i] = nir_if_phi(b, run_values[i], other_values[i]);
   } else if (!checked) {
      load_each(b, it, fast->stride, ptr, desc, access, other_values);
   } else {
      for (unsigned i = 0; i < it->count; ++i) {
         nir_def *y = nir_iadd_imm(b, it->y0, it->dy[i]);
         nir_def *x = nir_iadd_imm(b, it->x0, it->dx[i]);
         nir_def *in = nir_iand(b, coord_inside(b, y, fast->dim0),
                                coord_inside(b, x, fast->dim1));
         nir_def *cy = nir_bcsel(b, in, y, clamp_coord(b, info->clamp_mode, y, fast->dim0));
         nir_def *cx = nir_bcsel(b, in, x, clamp_coord(b, info->clamp_mode, x, fast->dim1));
         nir_deref_instr *d = tensor_elements(
            b, ptr, desc, nir_iadd(b, nir_imul(b, cy, fast->stride), cx), 1);
         other_values[i] = load_unless(
            b, d, clamp_skip(b, info, in, fast->dim0, fast->dim1),
            clamp_skip_value(b, info, bits), access);
      }
   }
   nir_pop_if(b, nif);
   for (unsigned i = 0; i < it->count; ++i)
      values[i] = nir_if_phi(b, fast_values[i], other_values[i]);
}

/* The common case's store: inside the tensor, the lane's runs; past its
 * edge, each element inside it. A lane whose indices wrap within a row
 * stores each element at its own index too.
 */
static void
tensor_fast_store(nir_builder *b, struct nir_calc_tensor_info *info,
                  struct tensor_fast *fast, nir_deref_instr *ptr,
                  struct glsl_cmat_description desc, struct tensor_items *it,
                  enum gl_access_qualifier access, nir_def **values)
{
   unsigned bits = glsl_base_type_bit_size(desc.element_type);
   bool checked = info->clamp_mode != NIR_TENSOR_CLAMP_UNDEFINED;

   nir_def *runs_ok = rows_unwrapped(b, it, fast->stride, false);
   if (checked) {
      nir_def *inside =
         nir_iand(b, coords_inside(b, it->y0, 0, it->max_dy, fast->dim0),
                  coords_inside(b, it->x0, it->min_dx, it->max_dx, fast->dim1));
      runs_ok = nir_iand(b, inside, runs_ok);
   }
   nir_if *edge = nir_push_if(b, runs_ok);

   uint32_t done = 0;
   unsigned members[4], places[4], start, width;
   for (unsigned first = 0; first < it->count;) {
      if (done & BITFIELD_BIT(first)) {
         ++first;
         continue;
      }
      unsigned n = next_run(it, first, &done, members, places, &start, &width);
      nir_def *y = nir_iadd_imm(b, it->y0, it->dy[first]);
      nir_def *idx = nir_iadd(b, nir_imul(b, y, fast->stride),
                              nir_iadd_imm(b, it->x0, start));
      nir_deref_instr *d = tensor_elements(b, ptr, desc, idx, width);
      nir_def *channels[4];
      unsigned mask = 0;
      for (unsigned i = 0; i < width; ++i)
         channels[i] = nir_undef(b, 1, bits);
      for (unsigned i = 0; i < n; ++i) {
         channels[places[i]] = values[members[i]];
         mask |= BITFIELD_BIT(places[i]);
      }
      nir_store_deref_with_access(b, d, nir_vec(b, channels, width), mask,
                                  access);
   }

   nir_push_else(b, edge);
   for (unsigned i = 0; i < it->count; ++i) {
      nir_def *y = nir_iadd_imm(b, it->y0, it->dy[i]);
      nir_def *x = nir_iadd_imm(b, it->x0, it->dx[i]);
      nir_if *in = NULL;
      if (checked) {
         in = nir_push_if(b, nir_iand(b, coord_inside(b, y, fast->dim0),
                                      coord_inside(b, x, fast->dim1)));
      }
      nir_deref_instr *d = tensor_elements(
         b, ptr, desc, nir_iadd(b, nir_imul(b, y, fast->stride), x), 1);
      nir_store_deref_with_access(b, d, values[i], 1, access);
      if (checked)
         nir_pop_if(b, in);
   }
   nir_pop_if(b, edge);
}

/* The cast of the decode function's block pointer parameter
 * (nir_calc_tensor_derefs does the same), whose type is the block's.
 */
static nir_deref_instr *
decode_block_deref(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *deref = nir_instr_as_deref(instr);
         if (deref->deref_type == nir_deref_type_cast &&
             nir_def_is_intrinsic(deref->parent.ssa)) {
            nir_intrinsic_instr *param = nir_def_as_intrinsic(deref->parent.ssa);
            if (param->intrinsic == nir_intrinsic_load_param &&
                nir_intrinsic_param_idx(param) == 1)
               return deref;
         }
      }
   }
   return NULL;
}

/* One call of the decode function, for the element at `at` in the block at
 * block coordinates `block`, whose index in the tensor is idx.
 */
static nir_def *
decode_element(nir_builder *b, nir_function *fn, nir_deref_instr *param,
               nir_deref_instr *ptr, nir_def *idx, nir_def **block,
               nir_def **at)
{
   unsigned stride = fn->cmat_decode_stride;
   if (!stride && param)
      stride = glsl_get_explicit_size(param->type, true);

   nir_def *block_ptr;
   if (stride) {
      const struct glsl_type *type =
         param ? param->type : glsl_uint8_t_type();
      nir_deref_instr *d = nir_build_deref_cast(
         b, &ptr->def, ptr->modes, type, stride);
      d = nir_build_deref_ptr_as_array(b, d, nir_u2uN(b, idx, ptr->def.bit_size));
      block_ptr = &d->def;
   } else {
      block_ptr = nir_undef(b, fn->params[1].num_components,
                            fn->params[1].bit_size);
   }

   nir_variable *out = nir_local_variable_create(
      b->impl, glsl_get_bare_type(fn->params[0].type), "decoded");
   nir_deref_instr *out_deref = nir_build_deref_var(b, out);
   nir_call_instr *call = nir_call_instr_create(b->shader, fn);
   call->params[0] = nir_src_for_ssa(&out_deref->def);
   call->params[1] = nir_src_for_ssa(block_ptr);
   for (unsigned dim = 0; dim < 2; ++dim) {
      call->params[2 + dim] = nir_src_for_ssa(block[dim]);
      call->params[4 + dim] = nir_src_for_ssa(at[dim]);
   }
   nir_builder_instr_insert(b, &call->instr);
   return nir_load_deref(b, out_deref);
}

struct decode_vec_group {
   unsigned dy;
   unsigned start_dx;
   unsigned members[8];
};

/* Partition the lane's elements into groups covered by DecodeVectorFunc of
 * width vec_width along the tensor's inner dimension. Without parity, each
 * group is vec_width consecutive columns; with parity (A operands on 16x16
 * GEMM where lanes l and l^8 hold interleaved even/odd columns), each lane's
 * group is vec_width even-strided columns paired with l^8 over 2*vec_width
 * consecutive columns. Returns 0 if the lane's elements do not partition so.
 */
static unsigned
build_decode_vec_groups(const struct tensor_items *it, unsigned vec_width,
                        struct decode_vec_group *groups)
{
   if (it->parity && vec_width != 2 && vec_width != 4)
      return 0;
   if (it->count % vec_width != 0)
      return 0;

   unsigned step = it->parity ? 2 : 1;
   unsigned span = step * vec_width;
   uint32_t done = 0;
   unsigned count = 0;

   for (unsigned first = 0; first < it->count; ++first) {
      if (done & BITFIELD_BIT(first))
         continue;

      unsigned dy = it->dy[first];
      unsigned start = it->dx[first];
      for (unsigned i = first + 1; i < it->count; ++i) {
         if (!(done & BITFIELD_BIT(i)) && it->dy[i] == dy)
            start = MIN2(start, it->dx[i]);
      }
      if ((start - it->min_dx) % span != 0)
         return 0;

      struct decode_vec_group *g = &groups[count++];
      g->dy = dy;
      g->start_dx = start;
      for (unsigned k = 0; k < vec_width; ++k) {
         unsigned want = start + k * step;
         bool found = false;
         for (unsigned i = first; i < it->count; ++i) {
            if (!(done & BITFIELD_BIT(i)) && it->dy[i] == dy &&
                it->dx[i] == want) {
               done |= BITFIELD_BIT(i);
               g->members[k] = i;
               found = true;
               break;
            }
         }
         if (!found)
            return 0;
      }
   }
   return count;
}

static void
decode_vec_group_emit(nir_builder *b, nir_function *vec_fn,
                      nir_deref_instr *vec_param, nir_deref_instr *ptr,
                      const struct tensor_items *it, unsigned vec_width,
                      const struct decode_vec_group *g, nir_def *idx,
                      nir_def *by, nir_def *bx, nir_def *ay, nir_def *ix,
                      nir_def **out_vals)
{
   nir_def *block[2] = {by, bx};
   nir_def *ax = nir_iadd_imm(b, ix, g->start_dx - it->min_dx);
   if (it->parity)
      ax = nir_iadd(b, ax, nir_ishl_imm(b, it->parity, util_logbase2(vec_width)));
   nir_def *at[2] = {ay, ax};
   nir_def *v = decode_element(b, vec_fn, vec_param, ptr, idx, block, at);

   if (!it->parity) {
      for (unsigned k = 0; k < vec_width; ++k)
         out_vals[g->members[k]] = nir_channel(b, v, k);
      return;
   }

   /* Even lane (l) decoded [g .. g+V-1] and odd lane (l^8) decoded
    * [g+V .. g+2V-1]. Exchange the interleaved half so l holds even offsets
    * and l^8 holds odd offsets.
    */
   unsigned half = vec_width / 2;
   nir_def *is_odd = nir_ine_imm(b, it->parity, 0);
   nir_def *keep[2], *send[2], *recv[2];
   for (unsigned k = 0; k < half; ++k) {
      nir_def *ev = nir_channel(b, v, 2 * k);
      nir_def *od = nir_channel(b, v, 2 * k + 1);
      keep[k] = nir_bcsel(b, is_odd, od, ev);
      send[k] = nir_bcsel(b, is_odd, ev, od);
   }
   shuffle_xor_values(b, send, recv, half, 8);
   for (unsigned k = 0; k < half; ++k) {
      out_vals[g->members[k]] = nir_bcsel(b, is_odd, recv[k], keep[k]);
      out_vals[g->members[half + k]] = nir_bcsel(b, is_odd, keep[k], recv[k]);
   }
}

static bool
eval_const_u32(nir_def *def, unsigned comp, uint32_t *out, unsigned depth)
{
   if (depth >= 8 || def->bit_size != 32)
      return false;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const) {
      *out = nir_instr_as_load_const(instr)->value[comp].u32;
      return true;
   }
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_mov)
         return eval_const_u32(alu->src[0].src.ssa, alu->src[0].swizzle[comp],
                               out, depth + 1);
      if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 ||
          alu->op == nir_op_vec4)
         return eval_const_u32(alu->src[comp].src.ssa, alu->src[comp].swizzle[0],
                               out, depth + 1);
   }
   return false;
}

/* Sound lower bound on trailing zero bits of component `comp` of a 32-bit
 * NIR value (guaranteed divisible by 2^ret mod 2^32). Walks arithmetic and
 * loop phis (via greatest fixed point on monotone trailing-zero-preserving
 * ops) so statically aligned tile/block offsets fold away scalar fallbacks.
 */
static unsigned
known_zero_low_bits_rec(nir_def *def, unsigned comp, nir_def **vis,
                        unsigned nvis, unsigned depth)
{
   if (def->bit_size != 32 || depth >= 16)
      return 0;

   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const) {
      uint32_t v = nir_instr_as_load_const(instr)->value[comp].u32;
      return v ? (unsigned)(ffs(v) - 1) : 32;
   }

   if (instr->type == nir_instr_type_phi) {
      if (comp != 0 || def->num_components != 1)
         return 0;
      for (unsigned i = 0; i < nvis; ++i) {
         if (vis[i] == def)
            return 32;
      }
      if (nvis >= 16)
         return 0;
      vis[nvis] = def;
      unsigned tz = 32;
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      nir_foreach_phi_src(src, phi) {
         tz = MIN2(tz, known_zero_low_bits_rec(src->src.ssa, 0, vis, nvis + 1,
                                               depth + 1));
         if (tz == 0)
            break;
      }
      return tz;
   }

   if (instr->type != nir_instr_type_alu)
      return 0;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_mov:
      return known_zero_low_bits_rec(alu->src[0].src.ssa,
                                     alu->src[0].swizzle[comp], vis, nvis,
                                     depth + 1);
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
      return known_zero_low_bits_rec(alu->src[comp].src.ssa,
                                     alu->src[comp].swizzle[0], vis, nvis,
                                     depth + 1);
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_ior:
   case nir_op_ixor: {
      unsigned a = known_zero_low_bits_rec(alu->src[0].src.ssa,
                                           alu->src[0].swizzle[comp], vis, nvis,
                                           depth + 1);
      if (a == 0)
         return 0;
      unsigned b = known_zero_low_bits_rec(alu->src[1].src.ssa,
                                           alu->src[1].swizzle[comp], vis, nvis,
                                           depth + 1);
      return MIN2(a, b);
   }
   case nir_op_iand: {
      unsigned a = known_zero_low_bits_rec(alu->src[0].src.ssa,
                                           alu->src[0].swizzle[comp], vis, nvis,
                                           depth + 1);
      unsigned b = known_zero_low_bits_rec(alu->src[1].src.ssa,
                                           alu->src[1].swizzle[comp], vis, nvis,
                                           depth + 1);
      if (a > 0 && nir_src_is_const(alu->src[1].src)) {
         uint32_t m = nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[comp]);
         uint32_t low = a >= 32 ? ~0u : BITFIELD_MASK(a);
         if ((m & ~low) == 0)
            return 32;
      }
      if (b > 0 && nir_src_is_const(alu->src[0].src)) {
         uint32_t m = nir_src_comp_as_uint(alu->src[0].src, alu->src[0].swizzle[comp]);
         uint32_t low = b >= 32 ? ~0u : BITFIELD_MASK(b);
         if ((m & ~low) == 0)
            return 32;
      }
      return MAX2(a, b);
   }
   case nir_op_ishl: {
      unsigned a = known_zero_low_bits_rec(alu->src[0].src.ssa,
                                           alu->src[0].swizzle[comp], vis, nvis,
                                           depth + 1);
      if (nir_src_is_const(alu->src[1].src)) {
         unsigned s = nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[comp]) & 31;
         return MIN2(32u, a + s);
      }
      return a;
   }
   case nir_op_umod: {
      uint32_t m = 0;
      if (eval_const_u32(alu->src[1].src.ssa, alu->src[1].swizzle[comp], &m, 0) &&
          util_is_power_of_two_nonzero(m)) {
         unsigned b_bits = util_logbase2(m);
         unsigned a = known_zero_low_bits_rec(alu->src[0].src.ssa,
                                              alu->src[0].swizzle[comp], vis,
                                              nvis, depth + 1);
         return a >= b_bits ? 32u : a;
      }
      return 0;
   }
   case nir_op_imul: {
      unsigned a = known_zero_low_bits_rec(alu->src[0].src.ssa,
                                           alu->src[0].swizzle[comp], vis, nvis,
                                           depth + 1);
      unsigned b = known_zero_low_bits_rec(alu->src[1].src.ssa,
                                           alu->src[1].swizzle[comp], vis, nvis,
                                           depth + 1);
      return MIN2(32u, a + b);
   }
   case nir_op_bcsel: {
      unsigned a = known_zero_low_bits_rec(alu->src[1].src.ssa,
                                           alu->src[1].swizzle[comp], vis, nvis,
                                           depth + 1);
      if (a == 0)
         return 0;
      unsigned b = known_zero_low_bits_rec(alu->src[2].src.ssa,
                                           alu->src[2].swizzle[comp], vis, nvis,
                                           depth + 1);
      return MIN2(a, b);
   }
   default:
      return 0;
   }
}

static unsigned
known_zero_low_bits(nir_def *def)
{
   nir_def *vis[16];
   return known_zero_low_bits_rec(def, 0, vis, 0, 0);
}

static bool
match_div_pow2(nir_def *def, unsigned comp, nir_def **base_out,
               unsigned *shift_out)
{
   if (def->bit_size != 32)
      return false;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op == nir_op_mov)
      return match_div_pow2(alu->src[0].src.ssa, alu->src[0].swizzle[comp],
                            base_out, shift_out);
   uint32_t c = 0;
   if (alu->op == nir_op_udiv &&
       alu->src[0].src.ssa->num_components == 1 &&
       eval_const_u32(alu->src[1].src.ssa, alu->src[1].swizzle[comp], &c, 0) &&
       util_is_power_of_two_nonzero(c)) {
      *base_out = alu->src[0].src.ssa;
      *shift_out = util_logbase2(c);
      return true;
   }
   if (alu->op == nir_op_ushr &&
       alu->src[0].src.ssa->num_components == 1 &&
       eval_const_u32(alu->src[1].src.ssa, alu->src[1].swizzle[comp], &c, 0) &&
       c < 32) {
      *base_out = alu->src[0].src.ssa;
      *shift_out = c;
      return true;
   }
   return false;
}

static bool
match_add_const(nir_def *sum, nir_def *target, uint32_t *delta_out)
{
   nir_instr *instr = nir_def_instr(sum);
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_iadd)
      return false;
   for (unsigned i = 0; i < 2; ++i) {
      if (alu->src[i].src.ssa == target &&
          eval_const_u32(alu->src[1 - i].src.ssa, alu->src[1 - i].swizzle[0],
                         delta_out, 0))
         return true;
   }
   return false;
}

/* Fold same-block checks `udiv(x, 2^B) == udiv(x + delta, 2^B)` and
 * zero-masked low-bit checks `iand(v, mask)` when `known_zero_low_bits`
 * proves them constant, so dead scalar decode fallbacks are eliminated
 * before decode functions are inlined.
 */
static bool
fold_cmat_block_checks(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      if (!impl->function->is_entrypoint) {
         nir_no_progress(impl);
         continue;
      }
      bool impl_progress = false;
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->def.num_components != 1)
               continue;
            if (alu->op == nir_op_iand && alu->def.bit_size == 32) {
               if (known_zero_low_bits(&alu->def) == 32) {
                  b.cursor = nir_before_instr(instr);
                  nir_def_replace(&alu->def, nir_imm_int(&b, 0));
                  impl_progress = true;
               }
               continue;
            }
            if (alu->op != nir_op_ieq)
               continue;
            nir_def *a_base = NULL, *b_base = NULL;
            unsigned a_shift = 0, b_shift = 0;
            if (!match_div_pow2(alu->src[0].src.ssa, alu->src[0].swizzle[0],
                                &a_base, &a_shift) ||
                !match_div_pow2(alu->src[1].src.ssa, alu->src[1].swizzle[0],
                                &b_base, &b_shift) ||
                a_shift != b_shift || a_shift == 0)
               continue;
            nir_def *x = NULL;
            uint32_t delta = 0;
            if (match_add_const(b_base, a_base, &delta))
               x = a_base;
            else if (match_add_const(a_base, b_base, &delta))
               x = b_base;
            else
               continue;
            unsigned gran = MIN2(known_zero_low_bits(x), a_shift);
            if ((uint64_t)delta < (1ull << gran)) {
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&alu->def, nir_imm_true(&b));
               impl_progress = true;
            }
         }
      }
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }
   return progress;
}

/* The common case with a decode function: each element's block found
 * directly from its tensor coordinates, with no branch around its call.
 * When the lane's elements are inside the tensor and those of each tensor
 * row fall in one block, they share the block's address and coordinates, so
 * the decode function's loads of the block, and of what it finds by the
 * block's coordinates (a scale, say), are the same loads, which the optimizer
 * merges when the memory is read-only: with K paired, the eight elements of
 * a lane's column of a 64-deep group are one block of eight. When a vector
 * decode function is supplied and the lane's elements partition into aligned
 * vector groups, decode each group with one vector call. Otherwise each
 * element is clamped as the layout says and finds its own block.
 */
static void
tensor_fast_decode(nir_builder *b, struct nir_calc_tensor_info *info,
                   struct tensor_fast *fast, nir_deref_instr *ptr,
                   struct glsl_cmat_description desc, struct tensor_items *it,
                   nir_def **values)
{
   nir_function *fn = info->decode_fnptr;
   nir_deref_instr *param =
      fn->cmat_decode_stride ? NULL : decode_block_deref(fn->impl);
   unsigned bits = glsl_base_type_bit_size(desc.element_type);
   bool checked = info->clamp_mode != NIR_TENSOR_CLAMP_UNDEFINED;
   nir_def *bs0 = nir_channel(b, info->block_sizes, 0);
   nir_def *bs1 = nir_channel(b, info->block_sizes, 1);
   nir_def *stride1 = nir_channel(b, info->strides, 1);

   nir_function *vec_fn = info->decode_vec_fnptr;
   unsigned vec_width = 0;
   struct decode_vec_group groups[TENSOR_MAX_ELEMENTS / 2];
   unsigned num_groups = 0;
   if (vec_fn) {
      const struct glsl_type *vtype = glsl_get_bare_type(vec_fn->params[0].type);
      unsigned vw = glsl_get_vector_elements(vtype);
      if (vw >= 2 && vw <= 8 && util_is_power_of_two_nonzero(vw) &&
          glsl_base_type_bit_size(glsl_get_base_type(vtype)) == bits) {
         num_groups = build_decode_vec_groups(it, vw, groups);
         if (num_groups)
            vec_width = vw;
      }
   }

   nir_def *shared_values[TENSOR_MAX_ELEMENTS], *own_values[TENSOR_MAX_ELEMENTS];
   nir_if *nif;
   if (num_groups) {
      nir_deref_instr *vec_param =
         vec_fn->cmat_decode_stride ? NULL : decode_block_deref(vec_fn->impl);
      nir_def *x_base = it->x_even;
      unsigned lo_dx = it->min_dx;
      unsigned hi_dx = it->parity ? (it->max_dx | 1u) : it->max_dx;
      nir_def *x_first = lo_dx ? nir_iadd_imm(b, x_base, lo_dx) : x_base;
      nir_def *x_last = nir_iadd_imm(b, x_first, hi_dx - lo_dx);
      nir_def *bx = nir_udiv(b, x_first, bs1);
      nir_def *ix = nir_umod(b, x_first, bs1);
      nir_def *vec_ok = nir_iand(
         b, nir_ieq(b, bx, nir_udiv(b, x_last, bs1)),
         nir_iand(b, nir_ieq_imm(b, nir_iand_imm(b, bs1, vec_width - 1), 0),
                  nir_ieq_imm(b, nir_iand_imm(b, ix, vec_width - 1), 0)));
      if (checked) {
         vec_ok = nir_iand(b, vec_ok,
                           coords_inside(b, x_base, lo_dx, hi_dx, fast->dim1));
      }

      nif = nir_push_if(b, vec_ok);
      uint32_t row_done = 0;
      for (unsigned gi = 0; gi < num_groups; ++gi) {
         if (row_done & BITFIELD_BIT(gi))
            continue;
         unsigned dy = groups[gi].dy;
         nir_def *y = nir_iadd_imm(b, it->y0, dy);
         nir_def *skip = NULL;
         if (checked) {
            nir_def *in_y = coord_inside(b, y, fast->dim0);
            y = nir_bcsel(b, in_y, y,
                          clamp_coord(b, info->clamp_mode, y, fast->dim0));
            skip = clamp_skip(b, info, in_y, fast->dim0, fast->dim1);
         }
         nir_def *by = nir_udiv(b, y, bs0);
         nir_def *ay = nir_umod(b, y, bs0);
         nir_def *idx = nir_iadd(b, nir_imul(b, by, fast->stride),
                                 nir_imul(b, bx, stride1));
         if (skip) {
            nir_def *skipped = clamp_skip_value(b, info, bits);
            nir_def *row_vals[TENSOR_MAX_ELEMENTS] = {NULL};
            nir_if *call_if = nir_push_if(b, nir_inot(b, skip));
            for (unsigned gj = gi; gj < num_groups; ++gj) {
               if (groups[gj].dy != dy)
                  continue;
               row_done |= BITFIELD_BIT(gj);
               decode_vec_group_emit(b, vec_fn, vec_param, ptr, it, vec_width,
                                     &groups[gj], idx, by, bx, ay, ix, row_vals);
            }
            nir_pop_if(b, call_if);
            for (unsigned gj = gi; gj < num_groups; ++gj) {
               if (groups[gj].dy != dy)
                  continue;
               for (unsigned k = 0; k < vec_width; ++k) {
                  unsigned m = groups[gj].members[k];
                  shared_values[m] = nir_if_phi(b, row_vals[m], skipped);
               }
            }
         } else {
            for (unsigned gj = gi; gj < num_groups; ++gj) {
               if (groups[gj].dy != dy)
                  continue;
               row_done |= BITFIELD_BIT(gj);
               decode_vec_group_emit(b, vec_fn, vec_param, ptr, it, vec_width,
                                     &groups[gj], idx, by, bx, ay, ix,
                                     shared_values);
            }
         }
      }
   } else {
      nir_def *x_first = it->min_dx ? nir_iadd_imm(b, it->x0, it->min_dx) : it->x0;
      nir_def *x_last = nir_iadd_imm(b, x_first, it->max_dx - it->min_dx);
      nir_def *bx = nir_udiv(b, x_first, bs1);
      nir_def *shared = nir_ieq(b, bx, nir_udiv(b, x_last, bs1));
      if (checked) {
         shared = nir_iand(b, shared,
                           coords_inside(b, it->y0, 0, it->max_dy, fast->dim0));
         shared = nir_iand(b, shared,
                           coords_inside(b, it->x0, it->min_dx, it->max_dx, fast->dim1));
      }

      nif = nir_push_if(b, shared);
      nir_def *ix = nir_umod(b, x_first, bs1);
      for (unsigned i = 0; i < it->count; ++i) {
         nir_def *y = nir_iadd_imm(b, it->y0, it->dy[i]);
         nir_def *block[2] = {nir_udiv(b, y, bs0), bx};
         nir_def *at[2] = {nir_umod(b, y, bs0),
                           nir_iadd_imm(b, ix, it->dx[i] - it->min_dx)};
         nir_def *idx = nir_iadd(b, nir_imul(b, block[0], fast->stride),
                                 nir_imul(b, bx, stride1));
         shared_values[i] = decode_element(b, fn, param, ptr, idx, block, at);
      }
   }
   nir_push_else(b, nif);
   for (unsigned i = 0; i < it->count; ++i) {
      nir_def *y = nir_iadd_imm(b, it->y0, it->dy[i]);
      nir_def *x = nir_iadd_imm(b, it->x0, it->dx[i]);
      nir_def *in = NULL;
      if (checked) {
         in = nir_iand(b, coord_inside(b, y, fast->dim0),
                       coord_inside(b, x, fast->dim1));
         y = nir_bcsel(b, in, y, clamp_coord(b, info->clamp_mode, y, fast->dim0));
         x = nir_bcsel(b, in, x, clamp_coord(b, info->clamp_mode, x, fast->dim1));
      }
      nir_def *block[2] = {nir_udiv(b, y, bs0), nir_udiv(b, x, bs1)};
      nir_def *at[2] = {nir_umod(b, y, bs0), nir_umod(b, x, bs1)};
      nir_def *idx = nir_iadd(b, nir_imul(b, block[0], fast->stride),
                              nir_imul(b, block[1], stride1));
      nir_def *skip = checked ? clamp_skip(b, info, in, fast->dim0, fast->dim1) : NULL;
      if (skip) {
         /* No call: the decode function would read the block. */
         nir_def *skipped = clamp_skip_value(b, info, bits);
         nir_if *call = nir_push_if(b, nir_inot(b, skip));
         nir_def *v = decode_element(b, fn, param, ptr, idx, block, at);
         nir_pop_if(b, call);
         own_values[i] = nir_if_phi(b, v, skipped);
      } else {
         own_values[i] = decode_element(b, fn, param, ptr, idx, block, at);
      }
   }
   nir_pop_if(b, nif);
   for (unsigned i = 0; i < it->count; ++i)
      values[i] = nir_if_phi(b, shared_values[i], own_values[i]);
}

/* Any other layout: each element through the common addressing. A piece of
 * a matrix of K paired 64 deep (step s of group g) gives the common
 * addressing its elements' whole coordinates.
 */
static void
tensor_generic_access(nir_builder *b, struct nir_calc_tensor_info *info,
                      nir_deref_instr *ptr, nir_deref_instr *clip,
                      struct glsl_cmat_description desc, bool load,
                      enum gl_access_qualifier access, nir_def **values,
                      unsigned count, bool paired, unsigned g, unsigned s,
                      nir_def *wg_row_off, nir_def *wg_col_off)
{
   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_def *r0 = matrix_row(b, lane, desc, 0), *c0 = matrix_col(b, lane, desc, 0);
   unsigned bits = glsl_base_type_bit_size(desc.element_type);
   bool a = desc.use == GLSL_CMAT_USE_A;
   if (paired) {
      if (a)
         info->col_imm_offset = 0;
      else
         info->row_imm_offset = 0;
   }

   for (unsigned e = 0; e < count; ++e) {
      unsigned dr, dc;
      element_offset(desc, e, &dr, &dc);
      nir_def *clip_value = load && info->view
         ? nir_cmat_extract(b, bits, &clip->def, nir_imm_int(b, e)) : NULL;
      nir_def *row = nir_iadd_imm(b, r0, dr), *col = nir_iadd_imm(b, c0, dc);
      if (paired && a)
         col = nir_iadd_imm(b, paired_k(b, col), 64 * g + 2 * s);
      else if (paired)
         row = nir_iadd_imm(b, paired_k(b, row), 64 * g + 2 * s);
      if (wg_row_off)
         row = nir_iadd(b, row, wg_row_off);
      if (wg_col_off)
         col = nir_iadd(b, col, wg_col_off);

      info->clipped_if = NULL;
      nir_deref_instr *d = ptr;
      nir_def *v = nir_calc_tensor_derefs(b, info, row, col, &d);
      if (load) {
         /* A decoded element is skipped by the common addressing. */
         if (!info->decode_fnptr) {
            v = load_unless(b, d, info->skip,
                            info->skip ? nir_u2uN(b, info->skip_value, bits) : NULL,
                            access);
         }
      } else {
         nir_push_if(b, nir_inot(b, info->do_clamp));
         nir_store_deref_with_access(b, d, values[e], 1, access);
         nir_pop_if(b, NULL);
      }

      if (info->clipped_if) {
         nir_push_else(b, info->clipped_if);
         nir_pop_if(b, info->clipped_if);
         if (load)
            v = nir_if_phi(b, v, clip_value);
      }
      if (load)
         values[e] = v;
   }
}

/* A tensor load or store, of one matrix or (K paired) of the four pieces
 * calls[0..pieces) of one 64-deep group of a matrix, steps 0 to 3 in order:
 * lowered at the last call.
 */
static bool
lower_tensor_calls(nir_builder *b, nir_cmat_call_instr **calls,
                   unsigned pieces, bool pairing, unsigned wg_sg_m,
                   unsigned wg_sg_n)
{
   nir_cmat_call_instr *call = calls[pieces - 1];
   const bool load = call->op == nir_cmat_call_op_tensor_load;
   nir_deref_instr *mats[TENSOR_MAX_ELEMENTS / 8], *clips[TENSOR_MAX_ELEMENTS / 8];
   for (unsigned p = 0; p < pieces; ++p) {
      mats[p] = nir_src_as_deref(calls[p]->params[load ? 0 : 1]);
      clips[p] = load ? nir_src_as_deref(calls[p]->params[4]) : NULL;
   }
   nir_deref_instr *ptr = nir_src_as_deref(call->params[load ? 1 : 0]);
   struct nir_cmat_tensor_load tl = nir_cmat_call_tensor_load_info(call);
   nir_variable *mem_var = nir_deref_instr_get_variable(ptr);
   const enum gl_access_qualifier access =
      (enum gl_access_qualifier)tl.access |
      (mem_var ? (enum gl_access_qualifier)mem_var->data.access : 0);
   struct glsl_cmat_description desc = *glsl_get_cmat_description(mats[0]->type);
   unsigned count = desc.rows * desc.cols / 32;
   unsigned bits = glsl_base_type_bit_size(desc.element_type);
   unsigned g = 0, s = 0;
   bool paired = piece_paired(calls[0], desc, pairing, &g, &s);

   b->cursor = nir_before_instr(&call->instr);

   struct nir_calc_tensor_info info = {0};
   nir_calc_tensor_derefs_init(b, &info, calls[0]);

   /* A decode function takes a global pointer to its block. */
   if (info.decode_fnptr && nir_deref_mode_is(ptr, nir_var_mem_ssbo)) {
      nir_def *addr = nir_deref_buffer_address(b, 1, 64, &ptr->def);
      ptr = nir_build_deref_cast(b, addr, nir_var_mem_global, ptr->type,
                                 bits / 8);
   }

   nir_def *values[TENSOR_MAX_ELEMENTS] = {NULL};
   if (!load) {
      for (unsigned p = 0; p < pieces; ++p) {
         for (unsigned e = 0; e < count; ++e) {
            values[p * count + e] =
               nir_cmat_extract(b, bits, &mats[p]->def, nir_imm_int(b, e));
         }
      }
   }

   /* The shape tests are of the whole matrix; desc is this piece's. */
   struct glsl_cmat_description whole = nir_cmat_call_cmat_desc(call);
   nir_def *wg_row_off = NULL, *wg_col_off = NULL;
   nir_if *store_guard = NULL;
   if (whole.scope == SCOPE_WORKGROUP && (wg_sg_m > 1 || wg_sg_n > 1)) {
      nir_def *sg = nir_load_subgroup_id(b);
      nir_def *sg_m_idx = wg_sg_n > 1 ? nir_udiv_imm(b, sg, wg_sg_n) : sg;
      nir_def *sg_n_idx = wg_sg_n > 1 ? nir_umod_imm(b, sg, wg_sg_n) : nir_imm_int(b, 0);
      if (whole.use != GLSL_CMAT_USE_B && wg_sg_m > 1)
         wg_row_off = nir_imul_imm(b, sg_m_idx, whole.rows / wg_sg_m);
      if (whole.use != GLSL_CMAT_USE_A && wg_sg_n > 1)
         wg_col_off = nir_imul_imm(b, sg_n_idx, whole.cols / wg_sg_n);
      if (!load) {
         if (whole.use == GLSL_CMAT_USE_A && wg_sg_n > 1)
            store_guard = nir_push_if(b, nir_ieq_imm(b, sg_n_idx, 0));
         else if (whole.use == GLSL_CMAT_USE_B && wg_sg_m > 1)
            store_guard = nir_push_if(b, nir_ieq_imm(b, sg_m_idx, 0));
      }
   }
   struct tensor_fast fast = {0};
   nir_def *cond = tensor_fast_condition(b, &info, whole, &fast);
   /* A piece of K paired 64 deep has the common case only with its group. */
   if (cond && (paired ? load && pieces == 4 : true)) {
      struct tensor_items it;
      tensor_items(b, &info, &fast, desc, pieces, g, wg_row_off, wg_col_off, &it);
      nir_def *fast_values[TENSOR_MAX_ELEMENTS], *slow_values[TENSOR_MAX_ELEMENTS];
      memcpy(fast_values, values, sizeof(values));
      memcpy(slow_values, values, sizeof(values));
      nir_if *nif = nir_push_if(b, cond);
      if (!load)
         tensor_fast_store(b, &info, &fast, ptr, desc, &it, access, fast_values);
      else if (info.decode_fnptr)
         tensor_fast_decode(b, &info, &fast, ptr, desc, &it, fast_values);
      else
         tensor_fast_load(b, &info, &fast, ptr, desc, &it, access, fast_values);
      nir_push_else(b, nif);
      for (unsigned p = 0; p < pieces; ++p) {
         struct nir_calc_tensor_info piece_info = info;
         nir_calc_tensor_derefs_init(b, &piece_info, calls[p]);
         piece_paired(calls[p], desc, pairing, &g, &s);
         tensor_generic_access(b, &piece_info, ptr, clips[p], desc, load,
                               access, slow_values + p * count, count, paired,
                               g, s, wg_row_off, wg_col_off);
      }
      nir_pop_if(b, nif);
      if (load) {
         for (unsigned i = 0; i < pieces * count; ++i)
            values[i] = nir_if_phi(b, fast_values[i], slow_values[i]);
      }
   } else {
      for (unsigned p = 0; p < pieces; ++p) {
         struct nir_calc_tensor_info piece_info = info;
         if (p > 0)
            nir_calc_tensor_derefs_init(b, &piece_info, calls[p]);
         piece_paired(calls[p], desc, pairing, &g, &s);
         tensor_generic_access(b, &piece_info, ptr, clips[p], desc, load,
                               access, values + p * count, count, paired, g, s,
                               wg_row_off, wg_col_off);
      }
   }
   if (store_guard)
      nir_pop_if(b, store_guard);

   if (load) {
      for (unsigned p = 0; p < pieces; ++p) {
         for (unsigned e = 0; e < count; ++e) {
            nir_cmat_insert(b, &mats[p]->def, values[p * count + e],
                            &mats[p]->def, nir_imm_int(b, e));
         }
      }
   }

   for (unsigned p = 0; p < pieces; ++p)
      nir_instr_remove(&calls[p]->instr);
   return true;
}

static bool
function_is_called(nir_shader *nir, nir_function *func)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_cmat_call) {
               nir_cmat_call_instr *call = nir_instr_as_cmat_call(instr);
               if (call->callee == func || call->decode_vec_fn == func)
                  return true;
            }
         }
      }
   }
   return false;
}

/* Whether two tensor loads are pieces of one load (of a matrix split into
 * 16x16 pieces), differing only in their piece.
 */
static bool
same_tensor_load(nir_cmat_call_instr *a, nir_cmat_call_instr *b)
{
   if (a->op != nir_cmat_call_op_tensor_load || b->op != a->op ||
       a->callee != b->callee || a->decode_vec_fn != b->decode_vec_fn)
      return false;
   for (unsigned i = 1; i <= 3; ++i) {
      if (a->params[i].ssa != b->params[i].ssa)
         return false;
   }
   struct nir_cmat_tensor_load ta = nir_cmat_call_tensor_load_info(a);
   struct nir_cmat_tensor_load tb = nir_cmat_call_tensor_load_info(b);
   ta.split_row_index = tb.split_row_index = 0;
   ta.split_col_index = tb.split_col_index = 0;
   ta.pad = tb.pad = 0;
   struct glsl_cmat_description da = nir_cmat_call_cmat_desc(a);
   struct glsl_cmat_description db = nir_cmat_call_cmat_desc(b);
   return !memcmp(&ta, &tb, sizeof(ta)) && !memcmp(&da, &db, sizeof(da));
}

/* Whether only derefs and arithmetic lie between two instructions of a
 * block: nothing that reads a matrix or touches memory.
 */
static bool
only_addressing_between(nir_instr *from, nir_instr *to)
{
   for (nir_instr *instr = nir_instr_next(from); instr != to;
        instr = nir_instr_next(instr)) {
      if (!instr || (instr->type != nir_instr_type_deref &&
                     instr->type != nir_instr_type_alu &&
                     instr->type != nir_instr_type_load_const &&
                     instr->type != nir_instr_type_undef))
         return false;
   }
   return true;
}

/* The piece's index across K (with g and s) and along the other dimension. */
static bool
paired_piece(nir_cmat_call_instr *call, bool pairing, unsigned *g, unsigned *s,
             unsigned *other)
{
   if (call->op != nir_cmat_call_op_tensor_load)
      return false;
   nir_deref_instr *mat = nir_src_as_deref(call->params[0]);
   struct glsl_cmat_description desc = *glsl_get_cmat_description(mat->type);
   if (!piece_paired(call, desc, pairing, g, s))
      return false;
   struct nir_cmat_tensor_load tl = nir_cmat_call_tensor_load_info(call);
   *other = desc.use == GLSL_CMAT_USE_A ? tl.split_row_index : tl.split_col_index;
   return true;
}

static bool
lower_tensor_block(nir_builder *b, nir_block *block, bool pairing,
                   unsigned wg_sg_m, unsigned wg_sg_n)
{
   struct util_dynarray calls;
   util_dynarray_init(&calls, NULL);
   nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_cmat_call)
         continue;
      nir_cmat_call_instr *call = nir_instr_as_cmat_call(instr);
      /* A matrix of a size the lowering lacks stays a call, which
       * agx_nir_cmat_supported() refuses.
       */
      if ((call->op == nir_cmat_call_op_tensor_load ||
           call->op == nir_cmat_call_op_tensor_store) &&
          matrices_supported(call))
         util_dynarray_append(&calls, call);
   }
   unsigned n = util_dynarray_num_elements(&calls, nir_cmat_call_instr *);
   nir_cmat_call_instr **list = util_dynarray_begin(&calls);

   for (unsigned i = 0; i < n;) {
      /* The run of pieces of one load from list[i]. */
      unsigned end = i + 1;
      while (pairing && end < n && same_tensor_load(list[i], list[end]) &&
             only_addressing_between(&list[end - 1]->instr, &list[end]->instr))
         end++;

      /* The four steps of each 64-deep group, together. */
      bool done[64] = {false};
      if (end - i > 64)
         end = i + 64;
      for (unsigned j = i; j < end; ++j) {
         unsigned g, s, other;
         if (!paired_piece(list[j], pairing, &g, &s, &other) || s != 0)
            continue;
         nir_cmat_call_instr *group[4] = {list[j]};
         unsigned found = 1, at[4] = {j};
         for (unsigned k = j + 1; k < end && found < 4; ++k) {
            unsigned g2, s2, other2;
            if (!done[k - i] && paired_piece(list[k], pairing, &g2, &s2, &other2) &&
                g2 == g && other2 == other && s2 == found) {
               group[found] = list[k];
               at[found++] = k;
            }
         }
         if (found == 4) {
            lower_tensor_calls(b, group, 4, pairing, wg_sg_m, wg_sg_n);
            for (unsigned p = 0; p < 4; ++p)
               done[at[p] - i] = true;
         }
      }
      for (unsigned j = i; j < end; ++j) {
         if (!done[j - i])
            lower_tensor_calls(b, &list[j], 1, pairing, wg_sg_m, wg_sg_n);
      }
      i = end;
   }

   util_dynarray_fini(&calls);
   return n > 0;
}

bool
agx_nir_lower_cmat_tensor(nir_shader *nir, bool pairing, unsigned wg_sg_m,
                          unsigned wg_sg_n, bool use_tiled16)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE || !nir->info.cs.has_cooperative_matrix)
      return false;

   tiled16 = use_tiled16;
   bool progress = false;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block_safe(block, impl)
      progress |= lower_tensor_block(&b, block, pairing && !use_tiled16, wg_sg_m,
                                     wg_sg_n);
   tiled16 = false;
   if (!progress)
      return nir_no_progress(impl);

   nir_progress(true, impl, nir_metadata_none);

   /* Lower tensor layout/view temporaries to SSA and fold statically-known
    * layout/block-alignment guards so dead scalar decode fallbacks and
    * generic paths are dropped before decode functions are inlined.
    */
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   bool folded = false;
   NIR_PASS(folded, nir, fold_cmat_block_checks);
   if (folded)
      NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dead_cf);

   /* Inline the decode functions' calls, then drop the functions no
    * cooperative matrix call refers to any more.
    */
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   nir_foreach_function_safe(func, nir) {
      if (!func->is_entrypoint && !function_is_called(nir, func))
         exec_node_remove(&func->node);
   }
   return true;
}

/* Whether a type holds a matrix larger than 16x16, and whether its matrices
 * split into 16x16 pieces (*splittable) or into 8x8 ones (*splittable_8).
 */
static bool
type_needs_split(const struct glsl_type *type, bool *splittable,
                 bool *splittable_8)
{
   type = glsl_without_array(type);
   if (glsl_type_is_struct(type)) {
      bool split = false;
      for (unsigned i = 0; i < glsl_get_length(type); ++i)
         split |= type_needs_split(glsl_get_struct_field(type, i), splittable,
                                   splittable_8);
      return split;
   }
   if (!glsl_type_is_cmat(type))
      return false;
   struct glsl_cmat_description desc = *glsl_get_cmat_description(type);
   /* 8x8 pieces split every dimension longer than 8. */
   if ((desc.rows > 8 && desc.rows % 8) || (desc.cols > 8 && desc.cols % 8))
      *splittable_8 = false;
   /* Only square 8x8 and 16x16 matrices need no split of their own. */
   if ((desc.rows == 8 && desc.cols == 8) ||
       (desc.rows == 16 && desc.cols == 16))
      return false;
   if (desc.rows % 16 || desc.cols % 16)
      *splittable = false;
   return true;
}

/* Whether a type holds an A or B matrix whose K is a multiple of 64. */
static bool
type_pairs_k(const struct glsl_type *type)
{
   type = glsl_without_array(type);
   if (glsl_type_is_struct(type)) {
      for (unsigned i = 0; i < glsl_get_length(type); ++i) {
         if (type_pairs_k(glsl_get_struct_field(type, i)))
            return true;
      }
      return false;
   }
   if (!glsl_type_is_cmat(type))
      return false;
   struct glsl_cmat_description desc = *glsl_get_cmat_description(type);
   return (desc.use == GLSL_CMAT_USE_A && desc.cols % 64 == 0) ||
          (desc.use == GLSL_CMAT_USE_B && desc.rows % 64 == 0);
}

static bool
src_pairs_k(nir_src *src, void *data)
{
   if (nir_src_is_deref(*src) && type_pairs_k(nir_src_as_deref(*src)->type)) {
      *(bool *)data = true;
      return false;
   }
   return true;
}

/* Whether the shader could tell K paired 64 deep (the tensor loads' comment)
 * from K in order: a matrix of such a K loaded or stored by coopMatLoad or
 * coopMatStore, or under an operation that gives an element's place or moves
 * elements between places. Elementwise operations, element access by index,
 * products and tensor loads and stores cannot.
 */
static bool
k_order_visible(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            bool visible = false;
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               switch (intr->intrinsic) {
               case nir_intrinsic_cmat_convert:
                  /* A conversion between uses (an accumulator to an A
                   * operand, say) puts its source's elements in K order.
                   */
                  if (matrix_desc(intr->src[0]).use != matrix_desc(intr->src[1]).use)
                     nir_foreach_src(instr, src_pairs_k, &visible);
                  break;
               case nir_intrinsic_cmat_construct:
               case nir_intrinsic_cmat_copy:
               case nir_intrinsic_cmat_length:
               case nir_intrinsic_cmat_insert:
               case nir_intrinsic_cmat_extract:
               case nir_intrinsic_cmat_unary_op:
               case nir_intrinsic_cmat_binary_op:
               case nir_intrinsic_cmat_scalar_op:
               case nir_intrinsic_cmat_bitcast:
               case nir_intrinsic_cmat_muladd:
               case nir_intrinsic_load_deref:
               case nir_intrinsic_store_deref:
               case nir_intrinsic_copy_deref:
                  break;
               default:
                  nir_foreach_src(instr, src_pairs_k, &visible);
                  break;
               }
            } else if (instr->type == nir_instr_type_cmat_call) {
               nir_cmat_call_instr *call = nir_instr_as_cmat_call(instr);
               if (call->op != nir_cmat_call_op_tensor_load &&
                   call->op != nir_cmat_call_op_tensor_store)
                  nir_foreach_src(instr, src_pairs_k, &visible);
            } else if (instr->type == nir_instr_type_call) {
               nir_foreach_src(instr, src_pairs_k, &visible);
            }
            if (visible)
               return true;
         }
      }
   }
   return false;
}

/* Only integer products and 2x2 reductions require 16x16 pieces.
 * For 8x8 products, lower_cmat widens FP8 inputs to FP16 and mixed
 * FP16/BF16 inputs to FP32 before emitting matmad.
 */
static bool
needs_16x16_pieces(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_cmat_call &&
                nir_instr_as_cmat_call(instr)->op == nir_cmat_call_op_reduce_2x2)
               return true;
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_cmat_muladd) {
               enum glsl_base_type a_type = matrix_desc(intr->src[1]).element_type;
               enum glsl_base_type b_type = matrix_desc(intr->src[2]).element_type;
               if (a_type == GLSL_TYPE_INT8 || a_type == GLSL_TYPE_UINT8 ||
                   b_type == GLSL_TYPE_INT8 || b_type == GLSL_TYPE_UINT8)
                  return true;
            }
         }
      }
   }
   return false;
}

/*
 * Matrices of flexible dimensions (VK_NV_cooperative_matrix2
 * cooperativeMatrixFlexibleDimensions), multiples of 16 in each dimension at
 * subgroup scope, as 16x16 pieces (nir_lower_cooperative_matrix_flexible_
 * dimensions). A shader whose matrices are all 16x16 or 8x8 is left alone,
 * and with 16x16 pieces such matrices stay whole beside larger ones.
 * A shader with a larger matrix that is a multiple of 8 but not of 16 (the
 * result of a reduction of an 8x8 matrix that changes its dimensions, say)
 * is split into 8x8 pieces instead, unless it has integer products or
 * 2x2 reductions, which need 16x16 matrices.
 * *pairing is whether the pieces of A and B matrices whose K is a multiple of
 * 64 take K paired 64 deep (the tensor loads' comment).
 */
bool
agx_nir_lower_cmat_flexible(nir_shader *nir, bool *pairing, bool allow_pairing,
                            bool robust_ssbo)
{
   *pairing = false;
   if (nir->info.stage != MESA_SHADER_COMPUTE || !nir->info.cs.has_cooperative_matrix)
      return false;

   bool split = false, splittable = true, splittable_8 = true;
   nir_foreach_variable_in_shader(var, nir)
      split |= type_needs_split(var->type, &splittable, &splittable_8);
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_function_temp_variable(var, impl)
         split |= type_needs_split(var->type, &splittable, &splittable_8);
   }
   if (!split)
      return false;

   unsigned gran = 16;
   if (!splittable) {
      if (!splittable_8 || needs_16x16_pieces(nir))
         return false;
      gran = 8;
   }

   *pairing = allow_pairing && gran == 16 && !k_order_visible(nir);

   const struct nir_lower_coopmat_args args = {
      .m_gran = gran,
      .n_gran = gran,
      .k_gran = gran,
      .robust_ssbo = robust_ssbo,
   };
   return nir_lower_cooperative_matrix_flexible_dimensions(nir, &args);
}

/*
 * Workgroup-scope cooperative matrices (VK_NV_cooperative_matrix2
 * cooperativeMatrixWorkgroupScope).
 *
 * A workgroup of W = workgroup_size / 32 subgroups is arranged as an
 * (sg_m x sg_n) grid (sg_m * sg_n == W), where subgroup sg has coordinates
 * (sg_m_idx = sg / sg_n, sg_n_idx = sg % sg_n):
 *  - Accumulator (M x N): subgroup (sg_m_idx, sg_n_idx) owns the disjoint
 *    (M / sg_m) x (N / sg_n) sub-matrix at (sg_m_idx * M_sub, sg_n_idx * N_sub).
 *  - A (M x K): subgroup (sg_m_idx, sg_n_idx) holds (M / sg_m) x K at row
 *    sg_m_idx * M_sub (replicated across sg_n).
 *  - B (K x N): subgroup (sg_m_idx, sg_n_idx) holds K x (N / sg_n) at col
 *    sg_n_idx * N_sub (replicated across sg_m).
 *
 * Every cmat_muladd, same-use cmat_convert, elementwise op, tensor_load, and
 * tensor_store runs locally per subgroup with zero shared memory and zero
 * barriers. Cross-use cmat_convert, cmat_transpose, and cross-subgroup
 * cmat_reduce exchange partial tiles through a single shared scratch array.
 * After this pass, every matrix has SCOPE_SUBGROUP so agx_nir_lower_cmat_flexible,
 * agx_nir_lower_cmat_tensor (using the original whole workgroup cmat_desc and
 * (sg_m, sg_n)), agx_nir_lower_cmat_calls, and agx_nir_lower_cmat lower the rest.
 */

static struct glsl_cmat_description
wg_sub_desc(struct glsl_cmat_description desc, unsigned sg_m, unsigned sg_n)
{
   assert(desc.scope == SCOPE_WORKGROUP);
   desc.scope = SCOPE_SUBGROUP;
   if (desc.use != GLSL_CMAT_USE_B) {
      assert(desc.rows % sg_m == 0);
      desc.rows /= sg_m;
   }
   if (desc.use != GLSL_CMAT_USE_A) {
      assert(desc.cols % sg_n == 0);
      desc.cols /= sg_n;
   }
   return desc;
}

static bool
wg_desc_fits(struct glsl_cmat_description desc, unsigned sg_m, unsigned sg_n,
             unsigned gran)
{
   if (desc.scope != SCOPE_WORKGROUP)
      return true;
   unsigned rows = desc.rows, cols = desc.cols;
   if (desc.use != GLSL_CMAT_USE_B) {
      if (rows % sg_m)
         return false;
      rows /= sg_m;
   }
   if (desc.use != GLSL_CMAT_USE_A) {
      if (cols % sg_n)
         return false;
      cols /= sg_n;
   }
   return rows >= gran && (rows % gran == 0) &&
          cols >= gran && (cols % gran == 0);
}

static bool
wg_type_collect(const struct glsl_type *type, struct util_dynarray *descs)
{
   type = glsl_without_array(type);
   if (glsl_type_is_struct(type)) {
      bool found = false;
      for (unsigned i = 0; i < glsl_get_length(type); ++i)
         found |= wg_type_collect(glsl_get_struct_field(type, i), descs);
      return found;
   }
   if (!glsl_type_is_cmat(type))
      return false;
   struct glsl_cmat_description desc = *glsl_get_cmat_description(type);
   if (desc.scope != SCOPE_WORKGROUP)
      return false;
   util_dynarray_append(descs, desc);
   return true;
}

static const struct glsl_type *
wg_remap_type(const struct glsl_type *type, unsigned sg_m, unsigned sg_n)
{
   if (glsl_type_is_cmat(type)) {
      struct glsl_cmat_description desc = *glsl_get_cmat_description(type);
      if (desc.scope != SCOPE_WORKGROUP)
         return type;
      return glsl_cmat_type(&((struct glsl_cmat_description){
         .element_type = desc.element_type,
         .scope = SCOPE_SUBGROUP,
         .rows = desc.use != GLSL_CMAT_USE_B ? desc.rows / sg_m : desc.rows,
         .cols = desc.use != GLSL_CMAT_USE_A ? desc.cols / sg_n : desc.cols,
         .use = desc.use,
      }));
   } else if (glsl_type_is_array(type)) {
      const struct glsl_type *elem = glsl_get_array_element(type);
      const struct glsl_type *mapped = wg_remap_type(elem, sg_m, sg_n);
      if (mapped == elem)
         return type;
      return glsl_array_type(mapped, glsl_get_length(type),
                             glsl_get_explicit_stride(type));
   } else if (glsl_type_is_struct(type)) {
      unsigned n = glsl_get_length(type);
      bool changed = false;
      STACK_ARRAY(struct glsl_struct_field, fields, n);
      for (unsigned i = 0; i < n; ++i) {
         fields[i] = *glsl_get_struct_field_data(type, i);
         fields[i].type = wg_remap_type(fields[i].type, sg_m, sg_n);
         changed |= fields[i].type != glsl_get_struct_field_data(type, i)->type;
      }
      const struct glsl_type *res = changed
         ? glsl_struct_type(fields, n, glsl_get_type_name(type),
                            glsl_struct_type_is_packed(type))
         : type;
      STACK_ARRAY_FINISH(fields);
      return res;
   }
   return type;
}

static void
wg_sg_coords(nir_builder *b, unsigned sg_m, unsigned sg_n,
             nir_def **sg_m_idx, nir_def **sg_n_idx)
{
   nir_def *sg = nir_load_subgroup_id(b);
   *sg_m_idx = sg_n > 1 ? nir_udiv_imm(b, sg, sg_n) : sg;
   *sg_n_idx = sg_n > 1 ? nir_umod_imm(b, sg, sg_n) : nir_imm_int(b, 0);
}

static void
wg_slice_offset(nir_builder *b, struct glsl_cmat_description orig,
                unsigned sg_m, unsigned sg_n,
                nir_def **row_off, nir_def **col_off)
{
   nir_def *sg_m_idx = NULL, *sg_n_idx = NULL;
   if (sg_m > 1 || sg_n > 1)
      wg_sg_coords(b, sg_m, sg_n, &sg_m_idx, &sg_n_idx);
   *row_off = (orig.use != GLSL_CMAT_USE_B && sg_m > 1)
                 ? nir_imul_imm(b, sg_m_idx, orig.rows / sg_m)
                 : nir_imm_int(b, 0);
   *col_off = (orig.use != GLSL_CMAT_USE_A && sg_n > 1)
                 ? nir_imul_imm(b, sg_n_idx, orig.cols / sg_n)
                 : nir_imm_int(b, 0);
}

static nir_if *
wg_push_store_guard(nir_builder *b, struct glsl_cmat_description orig,
                    unsigned sg_m, unsigned sg_n)
{
   if (orig.use == GLSL_CMAT_USE_A && sg_n > 1) {
      nir_def *sg_m_idx, *sg_n_idx;
      wg_sg_coords(b, sg_m, sg_n, &sg_m_idx, &sg_n_idx);
      return nir_push_if(b, nir_ieq_imm(b, sg_n_idx, 0));
   }
   if (orig.use == GLSL_CMAT_USE_B && sg_m > 1) {
      nir_def *sg_m_idx, *sg_n_idx;
      wg_sg_coords(b, sg_m, sg_n, &sg_m_idx, &sg_n_idx);
      return nir_push_if(b, nir_ieq_imm(b, sg_m_idx, 0));
   }
   return NULL;
}

static nir_intrinsic_instr *
wg_barrier(nir_builder *b)
{
   return nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
                      .memory_scope = SCOPE_WORKGROUP,
                      .memory_semantics = NIR_MEMORY_ACQ_REL,
                      .memory_modes = nir_var_mem_shared);
}

static nir_deref_instr *
wg_scratch_ptr(nir_builder *b, nir_variable *scratch,
               enum glsl_base_type elem_type, nir_def *elem_offset)
{
   const struct glsl_type *scalar_type = glsl_scalar_type(elem_type);
   unsigned elem_bytes = glsl_base_type_bit_size(elem_type) / 8;
   nir_deref_instr *base = nir_build_deref_var(b, scratch);
   nir_deref_instr *cast = nir_build_deref_cast(
      b, &base->def, nir_var_mem_shared, scalar_type, elem_bytes);
   return nir_build_deref_ptr_as_array(
      b, cast, nir_u2uN(b, elem_offset, cast->def.bit_size));
}

static bool
wg_cross_use_needs_exchange(struct glsl_cmat_description dst,
                            struct glsl_cmat_description src,
                            unsigned sg_m, unsigned sg_n)
{
   if (dst.use == src.use)
      return false;
   bool dst_split_m = dst.use != GLSL_CMAT_USE_B && sg_m > 1;
   bool src_split_m = src.use != GLSL_CMAT_USE_B && sg_m > 1;
   bool dst_split_n = dst.use != GLSL_CMAT_USE_A && sg_n > 1;
   bool src_split_n = src.use != GLSL_CMAT_USE_A && sg_n > 1;
   return dst_split_m != src_split_m || dst_split_n != src_split_n;
}

static nir_deref_instr *
wg_build_ssbo_byte_ptr(nir_builder *b, nir_deref_instr *addr_deref,
                       enum glsl_base_type elem_type, nir_def *delta32)
{
   const struct glsl_type *scalar_type = glsl_scalar_type(elem_type);
   unsigned elem_size = glsl_base_type_bit_size(elem_type) / 8;
   nir_deref_instr *ptr = nir_build_deref_cast(
      b, &addr_deref->def, addr_deref->modes, glsl_uint8_t_type(), 1);
   ptr = nir_build_deref_ptr_as_array(b, ptr, delta32);
   return nir_build_deref_cast_with_alignment(
      b, &ptr->def, addr_deref->modes, scalar_type, elem_size, elem_size, 0);
}

static nir_deref_instr *
wg_offset_cmat_ptr(nir_builder *b, nir_deref_instr *addr_deref,
                   enum glsl_base_type elem_type, nir_def *stride,
                   enum glsl_matrix_layout layout,
                   nir_def *row_off, nir_def *col_off, bool robust_ssbo,
                   nir_def **stride_out, nir_def **in_bounds_out,
                   nir_def **delta32_out)
{
   const struct glsl_type *scalar_type = glsl_scalar_type(elem_type);
   unsigned elem_size = glsl_base_type_bit_size(elem_type) / 8;
   unsigned deref_bytes_size = glsl_get_explicit_size(addr_deref->type, false);
   if (!deref_bytes_size) {
      if (glsl_type_is_vector_or_scalar(addr_deref->type))
         deref_bytes_size = glsl_get_vector_elements(addr_deref->type) *
                            (glsl_get_bit_size(addr_deref->type) / 8);
      else
         deref_bytes_size = elem_size;
   }
   nir_def *stride64 = nir_u2u64(b, stride);
   nir_def *stride_elems64;
   if (deref_bytes_size == elem_size) {
      stride_elems64 = stride64;
   } else if (deref_bytes_size % elem_size == 0) {
      stride_elems64 = nir_imul_imm(b, stride64, deref_bytes_size / elem_size);
   } else if (elem_size % deref_bytes_size == 0) {
      stride_elems64 = nir_udiv_imm(b, stride64, elem_size / deref_bytes_size);
   } else {
      stride_elems64 =
         nir_udiv_imm(b, nir_imul_imm(b, stride64, deref_bytes_size), elem_size);
   }
   nir_def *major_off =
      nir_u2u64(b, layout == GLSL_MATRIX_LAYOUT_ROW_MAJOR ? row_off : col_off);
   nir_def *minor_off =
      nir_u2u64(b, layout == GLSL_MATRIX_LAYOUT_ROW_MAJOR ? col_off : row_off);

   /* Robust 32-bit storage-buffer addresses carry a 32-bit byte offset;
    * narrowing a 64-bit element offset to 32 bits wraps large subgroup-slice
    * offsets back inside the buffer. Compute the slice byte offset in 64 bits
    * and return in_u32 + delta32 so lower_workgroup() guards the slice load
    * and store and builds the offset deref only on the in-bounds branch. */
   if (robust_ssbo && addr_deref->def.bit_size == 32 &&
       nir_deref_mode_is(addr_deref, nir_var_mem_ssbo)) {
      nir_def *base32 = nir_deref_buffer_offset(b, 32, &addr_deref->def);
      nir_def *base64 = nir_u2u64(b, base32);
      nir_def *stride_ok =
         stride->bit_size > 32
            ? nir_ior(b, nir_ieq_imm(b, major_off, 0),
                      nir_ule_imm(b, stride64, UINT32_MAX))
            : nir_imm_true(b);
      nir_def *major_bytes =
         nir_imul_imm(b, nir_imul(b, major_off, stride64), deref_bytes_size);
      nir_def *minor_bytes = nir_imul_imm(b, minor_off, elem_size);
      nir_def *delta64 = nir_iadd(b, major_bytes, minor_bytes);
      nir_def *total64 = nir_iadd(b, base64, delta64);
      const uint32_t oob_off = UINT32_MAX - (elem_size - 1);
      nir_def *in_u32 =
         nir_iand(b, stride_ok, nir_ule_imm(b, total64, oob_off));
      /* Clamp any >UINT32_MAX 64-bit stride to UINT32_MAX + 1 so neither
       * stride scaling here nor downstream flexible tile splitting can wrap
       * an out-of-bounds 64-bit stride back into <=UINT32_MAX. */
      if (stride->bit_size > 32) {
         stride_elems64 =
            nir_bcsel(b, nir_ule_imm(b, stride64, UINT32_MAX), stride_elems64,
                      nir_imm_int64(b, (uint64_t)UINT32_MAX + 1));
      }
      *stride_out = (stride->bit_size > 32 || deref_bytes_size > elem_size)
                       ? stride_elems64
                       : nir_u2u32(b, stride_elems64);
      *in_bounds_out = in_u32;
      *delta32_out = nir_u2u32(b, delta64);
      return NULL;
   }

   nir_def *elem_off =
      nir_iadd(b, nir_imul(b, major_off, stride_elems64), minor_off);

   nir_deref_instr *ptr = nir_build_deref_cast(
      b, &addr_deref->def, addr_deref->modes, scalar_type, elem_size);
   ptr = nir_build_deref_ptr_as_array(
      b, ptr, nir_u2uN(b, elem_off, ptr->def.bit_size));
   /* Preserve 64-bit stride when the pointer or input stride is 64-bit, or
    * when scaling from a wider deref type can overflow 32 bits. */
   *stride_out = (ptr->def.bit_size == 64 || stride->bit_size > 32 ||
                  deref_bytes_size > elem_size)
                    ? stride_elems64
                    : nir_u2u32(b, stride_elems64);
   *in_bounds_out = NULL;
   *delta32_out = NULL;
   return ptr;
}

static bool
wg_lookup_orig_desc(struct hash_table *orig_descs, nir_src src,
                    struct glsl_cmat_description *out)
{
   nir_deref_instr *deref = nir_src_as_deref(src);
   if (!deref)
      return false;
   struct hash_entry *e = _mesa_hash_table_search(orig_descs, deref);
   if (!e)
      return false;
   *out = *(struct glsl_cmat_description *)e->data;
   return true;
}

/* For an exchange larger than the shared budget, keep the two ends until
 * flexible lowering has exposed each subgroup's 8x8 or 16x16 tiles. The
 * accumulator is not replicated, so its stores and the operand loads are
 * in one block. Both offsets are in the source matrix's coordinates.
 */
struct wg_exchange {
   nir_instr *begin, *end;
   nir_variable *scratch;
   nir_def *store_row, *store_col, *load_row, *load_col;
   struct glsl_cmat_description src, dst;
   unsigned rows, cols;
   bool transpose;
};

static void
wg_exchange_strip(nir_builder *b, const struct wg_exchange *ex,
                  nir_def **tiles, bool load, unsigned gran,
                  unsigned first, unsigned height)
{
   const bool transpose = load && ex->transpose;
   struct glsl_cmat_description sub = load ? ex->dst : ex->src;
   unsigned rows = transpose ? sub.cols : sub.rows;
   unsigned cols = transpose ? sub.rows : sub.cols;
   nir_def *r0 = load ? ex->load_row : ex->store_row;
   nir_def *c0 = load ? ex->load_col : ex->store_col;
   nir_def *stride = nir_imm_int(b, ex->cols);

   /* A slice can span several strips or be contained in just one. Only
    * guard the subgroup-local accesses, never the workgroup barriers.
    */
   for (unsigned r = 0; r < rows; r += gran) {
      unsigned start = (first / rows) * rows + r;
      if (start < first)
         start += rows;
      if (start >= first + height)
         continue;

      nir_def *row = nir_iadd_imm(b, r0, (int)r - (int)first);
      nir_if *guard = NULL;
      if (rows < ex->rows)
         guard = nir_push_if(b, nir_ult_imm(b, row, height));
      nir_def *offset = nir_iadd(b, nir_imul_imm(b, row, ex->cols), c0);
      for (unsigned c = 0; c < cols; c += gran) {
         unsigned i = transpose ? (c / gran) * (rows / gran) + r / gran
                                : (r / gran) * (cols / gran) + c / gran;
         nir_deref_instr *ptr = wg_scratch_ptr(
            b, ex->scratch, sub.element_type, nir_iadd_imm(b, offset, c));
         if (load)
            nir_cmat_load(b, tiles[i], &ptr->def, stride,
                          .matrix_layout = transpose ? GLSL_MATRIX_LAYOUT_COLUMN_MAJOR
                                                     : GLSL_MATRIX_LAYOUT_ROW_MAJOR);
         else
            nir_cmat_store(b, &ptr->def, tiles[i], stride,
                           .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      }
      if (guard)
         nir_pop_if(b, guard);
   }
}

/* Flexible lowering emits the tiles of each load or store in row-major
 * order. Keep their derefs, but exchange only whole tile rows at a time.
 */
static void
wg_split_exchange(struct wg_exchange *ex)
{
   nir_builder b = nir_builder_at(nir_before_instr(ex->end));
   struct util_dynarray stores, loads;
   util_dynarray_init(&stores, NULL);
   util_dynarray_init(&loads, NULL);
   unsigned gran = 0;
   assert(ex->begin->block == ex->end->block);
   for (nir_instr *instr = nir_instr_next(ex->begin), *next;
        instr != ex->end; instr = next) {
      next = nir_instr_next(instr);
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_cmat_store) {
         gran = matrix_desc(intr->src[1]).rows;
         util_dynarray_append(&stores, intr->src[1].ssa);
      } else if (intr->intrinsic == nir_intrinsic_cmat_load) {
         util_dynarray_append(&loads, intr->src[0].ssa);
      } else if (intr->intrinsic != nir_intrinsic_barrier) {
         continue;
      }
      nir_instr_remove(instr);
   }
   assert(gran == 8 || gran == 16);
   assert(util_dynarray_num_elements(&stores, nir_def *) ==
          ex->src.rows * ex->src.cols / (gran * gran));
   assert(util_dynarray_num_elements(&loads, nir_def *) ==
          ex->dst.rows * ex->dst.cols / (gran * gran));
   unsigned bytes = glsl_base_type_bit_size(ex->src.element_type) / 8;
   unsigned step = AGX_CMAT_WG_SHARED_BYTES / (gran * ex->cols * bytes) * gran;
   assert(step > 0);
   for (unsigned r = 0; r < ex->rows; r += step) {
      unsigned height = MIN2(step, ex->rows - r);
      wg_exchange_strip(&b, ex, stores.data, false, gran, r, height);
      wg_barrier(&b);
      wg_exchange_strip(&b, ex, loads.data, true, gran, r, height);
      /* The original trailing barrier protects the last strip. */
      if (r + height < ex->rows)
         wg_barrier(&b);
   }
   util_dynarray_fini(&stores);
   util_dynarray_fini(&loads);
   nir_progress(true, b.impl, nir_metadata_none);
}

static bool
lower_workgroup(nir_shader *nir, unsigned *sg_m_out, unsigned *sg_n_out,
                struct util_dynarray *exchanges, bool robust_ssbo)
{
   *sg_m_out = 1;
   *sg_n_out = 1;
   if (nir->info.stage != MESA_SHADER_COMPUTE ||
       !nir->info.cs.has_cooperative_matrix ||
       nir->info.workgroup_size_variable)
      return false;

   struct util_dynarray descs;
   util_dynarray_init(&descs, NULL);
   bool has_wg = false;
   nir_foreach_variable_in_shader(var, nir)
      has_wg |= wg_type_collect(var->type, &descs);

   /* An unused private matrix can rule out a finer partition of the
    * matrices actually loaded. Only revisit the shader variables when
    * there are workgroup matrices among them and we removed something.
    */
   bool progress = false;
   if (has_wg && nir_remove_dead_variables(nir, nir_var_shader_temp, NULL)) {
      progress = true;
      util_dynarray_clear(&descs);
      has_wg = false;
      nir_foreach_variable_in_shader(var, nir)
         has_wg |= wg_type_collect(var->type, &descs);
   }

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_function_temp_variable(var, impl)
         has_wg |= wg_type_collect(var->type, &descs);
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_cmat_length ||
                   intr->intrinsic == nir_intrinsic_cmat_get_coordinate) {
                  struct glsl_cmat_description d = nir_intrinsic_cmat_desc(intr);
                  if (d.scope == SCOPE_WORKGROUP) {
                     util_dynarray_append(&descs, d);
                     has_wg = true;
                  }
               }
            }
         }
      }
   }
   if (!has_wg) {
      util_dynarray_fini(&descs);
      return progress;
   }

   uint64_t wg_size = (uint64_t)nir->info.workgroup_size[0] *
                      nir->info.workgroup_size[1] *
                      nir->info.workgroup_size[2];
   if (wg_size < 32 || (wg_size % 32) != 0) {
      util_dynarray_fini(&descs);
      return progress;
   }
   unsigned num_sg = (unsigned)(wg_size / 32);

   bool has_2x2 = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_cmat_call &&
                nir_instr_as_cmat_call(instr)->op == nir_cmat_call_op_reduce_2x2)
               has_2x2 = true;
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_cmat_muladd) {
                  enum glsl_base_type t = matrix_desc(intr->src[1]).element_type;
                  if (t == GLSL_TYPE_INT8 || t == GLSL_TYPE_UINT8)
                     has_2x2 = true;
               }
            }
         }
      }
   }

   /* A is replicated across subgroup columns and B across rows. For
    * shaders using only one operand, split its distributed dimension as
    * far as the tile permits instead of duplicating a large live matrix.
    * Keep the balanced grid for multiply-adds and accumulators.
    */
   bool only_a = true, only_b = true;
   util_dynarray_foreach(&descs, struct glsl_cmat_description, d) {
      only_a &= d->use == GLSL_CMAT_USE_A;
      only_b &= d->use == GLSL_CMAT_USE_B;
   }

   /* Choose (sg_m, sg_n) with sg_m * sg_n == num_sg: prefer 16x16 tiles,
    * falling back to 8x8 tiles when needed (e.g. 32x16@128 or 32x32@256).
    */
   unsigned best_sg_m = 0, best_sg_n = 0, tile_gran = 0;
   for (unsigned pass = 0; pass < 2 && !best_sg_m; ++pass) {
      unsigned gran = pass == 0 ? 16 : 8;
      if (gran == 8 && has_2x2)
         continue;
      unsigned best_cost = UINT32_MAX;
      for (unsigned m = 1; m <= num_sg; ++m) {
         if (num_sg % m)
            continue;
         unsigned n = num_sg / m;
         bool ok = true;
         util_dynarray_foreach(&descs, struct glsl_cmat_description, d) {
            if (!wg_desc_fits(*d, m, n, gran)) {
               ok = false;
               break;
            }
         }
         if (!ok)
            continue;
         unsigned cost = m >= n ? m - n : n - m;
         if (only_a || only_b)
            cost = only_a ? n : m;
         if (cost < best_cost || (cost == best_cost && m > best_sg_m)) {
            best_cost = cost;
            best_sg_m = m;
            best_sg_n = n;
            tile_gran = gran;
         }
      }
   }
   util_dynarray_fini(&descs);
   if (!best_sg_m)
      return progress;

   unsigned sg_m = best_sg_m, sg_n = best_sg_n;
   *sg_m_out = sg_m;
   *sg_n_out = sg_n;

   /* Record original SCOPE_WORKGROUP descriptions for every cmat deref and
    * compute the maximum shared scratch size needed across the shader.
    */
   void *mem_ctx = ralloc_context(NULL);
   struct hash_table *orig_descs = _mesa_pointer_hash_table_create(mem_ctx);
   unsigned max_scratch_bytes = 0;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            if (glsl_type_is_cmat(deref->type)) {
               const struct glsl_cmat_description *d =
                  glsl_get_cmat_description(deref->type);
               if (d->scope == SCOPE_WORKGROUP) {
                  struct glsl_cmat_description *copy =
                     ralloc(mem_ctx, struct glsl_cmat_description);
                  *copy = *d;
                  _mesa_hash_table_insert(orig_descs, deref, copy);
               }
            }
         }
      }
   }

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               bool transpose = intr->intrinsic == nir_intrinsic_cmat_transpose;
               if (transpose || intr->intrinsic == nir_intrinsic_cmat_convert) {
                  struct glsl_cmat_description dst_d, src_d;
                  if (wg_lookup_orig_desc(orig_descs, intr->src[0], &dst_d) &&
                      wg_lookup_orig_desc(orig_descs, intr->src[1], &src_d) &&
                      (transpose ? num_sg > 1 :
                       wg_cross_use_needs_exchange(dst_d, src_d, sg_m, sg_n))) {
                     /* Narrow before the exchange, widen afterwards. */
                     unsigned elem_bytes =
                        MIN2(glsl_base_type_bit_size(dst_d.element_type),
                             glsl_base_type_bit_size(src_d.element_type)) / 8;
                     /* A strip must hold at least one tile row. Even the
                      * widest exposed input fits (16 * 256 * 2 bytes).
                      * Flexible lowering only splits the entry point.
                      */
                     unsigned bytes = src_d.rows * src_d.cols * elem_bytes;
                     if (bytes > AGX_CMAT_WG_SHARED_BYTES &&
                         (!impl->function->is_entrypoint ||
                          src_d.use != GLSL_CMAT_USE_ACCUMULATOR ||
                          tile_gran * src_d.cols * elem_bytes > AGX_CMAT_WG_SHARED_BYTES)) {
                        ralloc_free(mem_ctx);
                        return progress;
                     }
                     max_scratch_bytes = MAX2(max_scratch_bytes, bytes);
                  }
               }
            } else if (instr->type == nir_instr_type_cmat_call) {
               nir_cmat_call_instr *call = nir_instr_as_cmat_call(instr);
               if (call->op == nir_cmat_call_op_reduce) {
                  struct glsl_cmat_description dst_d, src_d;
                  if (wg_lookup_orig_desc(orig_descs, call->params[0], &dst_d) &&
                      wg_lookup_orig_desc(orig_descs, call->params[1], &src_d)) {
                     nir_cmat_reduce flags = nir_cmat_call_reduce_flags(call);
                     unsigned elem_bytes =
                        glsl_base_type_bit_size(dst_d.element_type) / 8;
                     if ((flags & (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN)) ==
                         (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN)) {
                        if (num_sg > 1)
                           max_scratch_bytes = MAX2(max_scratch_bytes,
                                                    num_sg * elem_bytes);
                     } else if ((flags & NIR_CMAT_REDUCE_ROW) && sg_n > 1) {
                        unsigned full = dst_d.rows * sg_n * tile_gran * elem_bytes;
                        unsigned bytes = full <= AGX_CMAT_WG_SHARED_BYTES
                                            ? full : dst_d.rows * sg_n * elem_bytes;
                        /* The compact layout fits at the advertised workgroup
                         * size (256 * 8 subgroups * 4 bytes). Reductions are
                         * not done in strips, so refuse a larger one rather
                         * than run past the bounded scratch.
                         */
                        if (bytes > AGX_CMAT_WG_SHARED_BYTES) {
                           ralloc_free(mem_ctx);
                           return progress;
                        }
                        max_scratch_bytes = MAX2(max_scratch_bytes, bytes);
                     } else if ((flags & NIR_CMAT_REDUCE_COLUMN) && sg_m > 1) {
                        unsigned full = dst_d.cols * sg_m * tile_gran * elem_bytes;
                        unsigned bytes = full <= AGX_CMAT_WG_SHARED_BYTES
                                            ? full : dst_d.cols * sg_m * elem_bytes;
                        if (bytes > AGX_CMAT_WG_SHARED_BYTES) {
                           ralloc_free(mem_ctx);
                           return progress;
                        }
                        max_scratch_bytes = MAX2(max_scratch_bytes, bytes);
                     }
                  }
               }
            }
         }
      }
   }

   nir_variable *scratch = NULL;
   if (max_scratch_bytes > 0) {
      unsigned bytes = MIN2(max_scratch_bytes, AGX_CMAT_WG_SHARED_BYTES);
      unsigned dwords = DIV_ROUND_UP(bytes, 4);
      scratch = nir_variable_create(
         nir, nir_var_mem_shared,
         glsl_array_type(glsl_uint_type(), dwords, 4), "cmat_wg_scratch");
      scratch->data.how_declared = nir_var_hidden;
   }

   /* Rewrite all SCOPE_WORKGROUP variable and deref types to SCOPE_SUBGROUP. */
   nir_foreach_variable_in_shader(var, nir)
      var->type = wg_remap_type(var->type, sg_m, sg_n);
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_function_temp_variable(var, impl)
         var->type = wg_remap_type(var->type, sg_m, sg_n);
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_deref) {
               nir_deref_instr *deref = nir_instr_as_deref(instr);
               deref->type = wg_remap_type(deref->type, sg_m, sg_n);
            }
         }
      }
   }

   /* Lower instructions operating on SCOPE_WORKGROUP matrices. */
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block_safe(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            b.cursor = nir_before_instr(instr);
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               switch (intr->intrinsic) {
               case nir_intrinsic_cmat_length: {
                  struct glsl_cmat_description d = nir_intrinsic_cmat_desc(intr);
                  if (d.scope == SCOPE_WORKGROUP)
                     nir_intrinsic_set_cmat_desc(intr, wg_sub_desc(d, sg_m, sg_n));
                  break;
               }
               case nir_intrinsic_cmat_get_coordinate: {
                  struct glsl_cmat_description d = nir_intrinsic_cmat_desc(intr);
                  if (d.scope == SCOPE_WORKGROUP) {
                     nir_intrinsic_set_cmat_desc(intr, wg_sub_desc(d, sg_m, sg_n));
                     if (sg_m > 1 || sg_n > 1) {
                        b.cursor = nir_after_instr(instr);
                        nir_def *row_off, *col_off;
                        wg_slice_offset(&b, d, sg_m, sg_n, &row_off, &col_off);
                        nir_def *shifted = nir_iadd(&b, &intr->def,
                                                    nir_vec2(&b, row_off, col_off));
                        nir_def_rewrite_uses_after(&intr->def, shifted);
                     }
                  }
                  break;
               }
               case nir_intrinsic_cmat_load:
               case nir_intrinsic_cmat_store: {
                  const bool is_load = intr->intrinsic == nir_intrinsic_cmat_load;
                  struct glsl_cmat_description orig;
                  if (!wg_lookup_orig_desc(orig_descs, intr->src[!is_load], &orig))
                     break;
                  if (sg_m == 1 && sg_n == 1)
                     break;
                  nir_def *row_off, *col_off;
                  wg_slice_offset(&b, orig, sg_m, sg_n, &row_off, &col_off);
                  nir_deref_instr *addr_deref = nir_src_as_deref(intr->src[is_load]);
                  nir_def *stride_elems = NULL;
                  nir_def *in_bounds = NULL;
                  nir_def *delta32 = NULL;
                  nir_deref_instr *ptr = wg_offset_cmat_ptr(
                     &b, addr_deref, orig.element_type, intr->src[2].ssa,
                     nir_intrinsic_matrix_layout(intr),
                     row_off, col_off, robust_ssbo, &stride_elems, &in_bounds,
                     &delta32);
                  if (is_load) {
                     if (in_bounds) {
                        nir_if *bounds_guard = nir_push_if(&b, in_bounds);
                        ptr = wg_build_ssbo_byte_ptr(&b, addr_deref,
                                                     orig.element_type,
                                                     delta32);
                        nir_cmat_load(&b, intr->src[0].ssa, &ptr->def,
                                      stride_elems,
                                      .matrix_layout =
                                         nir_intrinsic_matrix_layout(intr),
                                      .access = nir_intrinsic_access(intr));
                        nir_push_else(&b, bounds_guard);
                        nir_cmat_construct(
                           &b, intr->src[0].ssa,
                           nir_imm_zero(
                              &b, 1,
                              glsl_base_type_bit_size(orig.element_type)));
                        nir_pop_if(&b, bounds_guard);
                        nir_instr_remove(instr);
                     } else {
                        nir_src_rewrite(&intr->src[1], &ptr->def);
                        nir_src_rewrite(&intr->src[2], stride_elems);
                     }
                  } else {
                     nir_if *guard = wg_push_store_guard(&b, orig, sg_m, sg_n);
                     nir_if *bounds_guard =
                        in_bounds ? nir_push_if(&b, in_bounds) : NULL;
                     if (in_bounds) {
                        ptr = wg_build_ssbo_byte_ptr(&b, addr_deref,
                                                     orig.element_type,
                                                     delta32);
                     }
                     nir_cmat_store(&b, &ptr->def, intr->src[1].ssa, stride_elems,
                                    .matrix_layout = nir_intrinsic_matrix_layout(intr),
                                    .access = nir_intrinsic_access(intr));
                     if (bounds_guard)
                        nir_pop_if(&b, bounds_guard);
                     if (guard)
                        nir_pop_if(&b, guard);
                     nir_instr_remove(instr);
                  }
                  break;
               }
               case nir_intrinsic_cmat_convert:
               case nir_intrinsic_cmat_transpose: {
                  bool transpose = intr->intrinsic == nir_intrinsic_cmat_transpose;
                  struct glsl_cmat_description dst_orig, src_orig;
                  if (!wg_lookup_orig_desc(orig_descs, intr->src[0], &dst_orig) ||
                      !wg_lookup_orig_desc(orig_descs, intr->src[1], &src_orig))
                     break;
                  if (transpose ? num_sg == 1 :
                      !wg_cross_use_needs_exchange(dst_orig, src_orig, sg_m, sg_n))
                     break;
                  unsigned dst_bits = glsl_base_type_bit_size(dst_orig.element_type);
                  unsigned src_bits = glsl_base_type_bit_size(src_orig.element_type);
                  bool conv_before = dst_orig.element_type != src_orig.element_type &&
                                     dst_bits < src_bits;
                  bool conv_after = dst_orig.element_type != src_orig.element_type &&
                                    !conv_before;
                  enum glsl_base_type xfer_type =
                     conv_before ? dst_orig.element_type : src_orig.element_type;

                  nir_deref_instr *src_deref = nir_src_as_deref(intr->src[1]);
                  nir_deref_instr *dst_deref = nir_src_as_deref(intr->src[0]);
                  nir_deref_instr *store_deref = src_deref;
                  if (conv_before) {
                     struct glsl_cmat_description tmp_d =
                        wg_sub_desc(src_orig, sg_m, sg_n);
                     tmp_d.element_type = xfer_type;
                     nir_variable *tmp = nir_local_variable_create(
                        impl, glsl_cmat_type(&tmp_d), "cmat_wg_conv_pre");
                     store_deref = nir_build_deref_var(&b, tmp);
                     nir_cmat_convert(
                        &b, &store_deref->def, &src_deref->def,
                        .saturate = nir_intrinsic_saturate(intr),
                        .cmat_signed_mask = nir_intrinsic_cmat_signed_mask(intr),
                        .fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr));
                  }

                  nir_def *s_row, *s_col, *d_row, *d_col;
                  wg_slice_offset(&b, src_orig, sg_m, sg_n, &s_row, &s_col);
                  wg_slice_offset(&b, dst_orig, sg_m, sg_n, &d_row, &d_col);
                  if (transpose)
                     SWAP(d_row, d_col);
                  nir_def *stride = nir_imm_int(&b, src_orig.cols);
                  nir_def *s_off = nir_iadd(&b, nir_imul(&b, s_row, stride), s_col);
                  nir_def *d_off = nir_iadd(&b, nir_imul(&b, d_row, stride), d_col);

                  nir_if *guard = wg_push_store_guard(&b, src_orig, sg_m, sg_n);
                  nir_deref_instr *s_ptr =
                     wg_scratch_ptr(&b, scratch, xfer_type, s_off);
                  nir_cmat_store(&b, &s_ptr->def, &store_deref->def, stride,
                                 .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                  if (guard)
                     nir_pop_if(&b, guard);
                  wg_barrier(&b);

                  nir_deref_instr *load_deref = dst_deref;
                  if (conv_after) {
                     struct glsl_cmat_description tmp_d =
                        wg_sub_desc(dst_orig, sg_m, sg_n);
                     tmp_d.element_type = xfer_type;
                     nir_variable *tmp = nir_local_variable_create(
                        impl, glsl_cmat_type(&tmp_d), "cmat_wg_conv_post");
                     load_deref = nir_build_deref_var(&b, tmp);
                  }
                  nir_deref_instr *d_ptr =
                     wg_scratch_ptr(&b, scratch, xfer_type, d_off);
                  nir_cmat_load(&b, &load_deref->def, &d_ptr->def, stride,
                                .matrix_layout = transpose ? GLSL_MATRIX_LAYOUT_COLUMN_MAJOR
                                                           : GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                  nir_intrinsic_instr *end = wg_barrier(&b);
                  unsigned bytes = glsl_base_type_bit_size(xfer_type) / 8;
                  if (src_orig.rows * src_orig.cols * bytes > AGX_CMAT_WG_SHARED_BYTES) {
                     struct wg_exchange ex = {
                        .begin = &s_ptr->instr, .end = &end->instr, .scratch = scratch,
                        .store_row = s_row, .store_col = s_col,
                        .load_row = d_row, .load_col = d_col,
                        .src = *glsl_get_cmat_description(store_deref->type),
                        .dst = *glsl_get_cmat_description(load_deref->type),
                        .rows = src_orig.rows, .cols = src_orig.cols,
                        .transpose = transpose,
                     };
                     util_dynarray_append(exchanges, ex);
                  }
                  if (conv_after) {
                     nir_cmat_convert(
                        &b, &dst_deref->def, &load_deref->def,
                        .saturate = nir_intrinsic_saturate(intr),
                        .cmat_signed_mask = nir_intrinsic_cmat_signed_mask(intr),
                        .fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr));
                  }
                  nir_instr_remove(instr);
                  break;
               }
               default:
                  break;
               }
            } else if (instr->type == nir_instr_type_cmat_call) {
               nir_cmat_call_instr *call = nir_instr_as_cmat_call(instr);
               if (call->op == nir_cmat_call_op_per_element_op) {
                  struct glsl_cmat_description src_orig;
                  if (!wg_lookup_orig_desc(orig_descs, call->params[3], &src_orig))
                     continue;
                  if (sg_m == 1 && sg_n == 1)
                     continue;
                  nir_def *row_off, *col_off;
                  wg_slice_offset(&b, src_orig, sg_m, sg_n, &row_off, &col_off);
                  nir_src_rewrite(&call->params[1],
                                  nir_iadd(&b, call->params[1].ssa, row_off));
                  nir_src_rewrite(&call->params[2],
                                  nir_iadd(&b, call->params[2].ssa, col_off));
               } else if (call->op == nir_cmat_call_op_reduce) {
                  struct glsl_cmat_description dst_orig, src_orig;
                  if (!wg_lookup_orig_desc(orig_descs, call->params[0], &dst_orig) ||
                      !wg_lookup_orig_desc(orig_descs, call->params[1], &src_orig))
                     continue;
                  nir_cmat_reduce flags = nir_cmat_call_reduce_flags(call);
                  bool red_row = flags & NIR_CMAT_REDUCE_ROW;
                  bool red_col = flags & NIR_CMAT_REDUCE_COLUMN;
                  if (!red_row && !red_col)
                     continue;
                  if (red_row && red_col) {
                     if (num_sg == 1)
                        continue;
                     struct glsl_cmat_description tile_d = {
                        .element_type = dst_orig.element_type,
                        .scope = SCOPE_SUBGROUP,
                        .rows = tile_gran,
                        .cols = tile_gran,
                        .use = dst_orig.use,
                     };
                     nir_variable *local_v = nir_local_variable_create(
                        impl, glsl_cmat_type(&tile_d), "cmat_wg_red_all");
                     nir_deref_instr *local_d = nir_build_deref_var(&b, local_v);
                     nir_cmat_call_instr *lred = nir_cmat_call_instr_create(
                        nir, nir_cmat_call_op_reduce, call->callee, NULL);
                     lred->params[0] = nir_src_for_ssa(&local_d->def);
                     lred->params[1] = call->params[1];
                     lred->const_index[0] = flags;
                     nir_builder_instr_insert(&b, &lred->instr);

                     unsigned bits = glsl_base_type_bit_size(dst_orig.element_type);
                     nir_def *val = nir_cmat_extract(&b, bits, &local_d->def,
                                                     nir_imm_int(&b, 0));
                     nir_if *lane0 = nir_push_if(
                        &b, nir_ieq_imm(&b, nir_load_subgroup_invocation(&b), 0));
                     nir_deref_instr *wptr = wg_scratch_ptr(
                        &b, scratch, dst_orig.element_type,
                        nir_load_subgroup_id(&b));
                     nir_store_deref(&b, wptr, val, 1);
                     nir_pop_if(&b, lane0);
                     wg_barrier(&b);

                     nir_variable *acc_v = nir_local_variable_create(
                        impl, glsl_cmat_type(&tile_d), "cmat_wg_red_acc");
                     nir_deref_instr *acc_d = nir_build_deref_var(&b, acc_v);
                     nir_deref_instr *r0 = wg_scratch_ptr(
                        &b, scratch, dst_orig.element_type, nir_imm_int(&b, 0));
                     nir_cmat_construct(&b, &acc_d->def, nir_load_deref(&b, r0));
                     for (unsigned k = 1; k < num_sg; ++k) {
                        nir_variable *pk_v = nir_local_variable_create(
                           impl, glsl_cmat_type(&tile_d), "cmat_wg_red_pk");
                        nir_deref_instr *pk_d = nir_build_deref_var(&b, pk_v);
                        nir_deref_instr *rk = wg_scratch_ptr(
                           &b, scratch, dst_orig.element_type, nir_imm_int(&b, k));
                        nir_cmat_construct(&b, &pk_d->def, nir_load_deref(&b, rk));
                        nir_cmat_call_instr *fin = nir_cmat_call_instr_create(
                           nir, nir_cmat_call_op_reduce_finish, call->callee, NULL);
                        fin->params[0] = nir_src_for_ssa(&acc_d->def);
                        fin->params[1] = nir_src_for_ssa(&acc_d->def);
                        fin->params[2] = nir_src_for_ssa(&pk_d->def);
                        fin->const_index[0] = flags;
                        nir_builder_instr_insert(&b, &fin->instr);
                     }
                     wg_barrier(&b);
                     nir_def *tot = nir_cmat_extract(&b, bits, &acc_d->def,
                                                     nir_imm_int(&b, 0));
                     nir_cmat_construct(&b, call->params[0].ssa, tot);
                     nir_instr_remove(instr);
                  } else if (red_row && sg_n > 1) {
                     unsigned m_sub = dst_orig.rows / sg_m;
                     unsigned elem_bytes =
                        glsl_base_type_bit_size(dst_orig.element_type) / 8;
                     bool stride0 =
                        dst_orig.rows * sg_n * tile_gran * elem_bytes > AGX_CMAT_WG_SHARED_BYTES;
                     unsigned slot_elems = stride0 ? m_sub : m_sub * tile_gran;

                     struct glsl_cmat_description local_d_desc = {
                        .element_type = dst_orig.element_type,
                        .scope = SCOPE_SUBGROUP,
                        .rows = m_sub,
                        .cols = tile_gran,
                        .use = dst_orig.use,
                     };
                     nir_variable *local_v = nir_local_variable_create(
                        impl, glsl_cmat_type(&local_d_desc), "cmat_wg_red_row");
                     nir_deref_instr *local_d = nir_build_deref_var(&b, local_v);
                     nir_cmat_call_instr *lred = nir_cmat_call_instr_create(
                        nir, nir_cmat_call_op_reduce, call->callee, NULL);
                     lred->params[0] = nir_src_for_ssa(&local_d->def);
                     lred->params[1] = call->params[1];
                     lred->const_index[0] = flags;
                     nir_builder_instr_insert(&b, &lred->instr);

                     nir_def *sg_m_idx, *sg_n_idx;
                     wg_sg_coords(&b, sg_m, sg_n, &sg_m_idx, &sg_n_idx);
                     nir_def *my_slot = nir_imul_imm(
                        &b, nir_iadd(&b, nir_imul_imm(&b, sg_m_idx, sg_n), sg_n_idx),
                        slot_elems);
                     nir_deref_instr *sptr = wg_scratch_ptr(
                        &b, scratch, dst_orig.element_type, my_slot);
                     nir_cmat_store(&b, &sptr->def, &local_d->def,
                                    nir_imm_int(&b, stride0 ? 0 : m_sub),
                                    .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
                     wg_barrier(&b);

                     struct glsl_cmat_description dst_sub_d =
                        wg_sub_desc(dst_orig, sg_m, sg_n);
                     nir_deref_instr *dst_deref = nir_src_as_deref(call->params[0]);
                     nir_variable *acc_v = nir_local_variable_create(
                        impl, glsl_cmat_type(&dst_sub_d), "cmat_wg_row_acc");
                     nir_deref_instr *acc_d = nir_build_deref_var(&b, acc_v);
                     for (unsigned k = 0; k < sg_n; ++k) {
                        nir_def *k_slot = nir_imul_imm(
                           &b, nir_iadd_imm(&b, nir_imul_imm(&b, sg_m_idx, sg_n), k),
                           slot_elems);
                        nir_deref_instr *rptr = wg_scratch_ptr(
                           &b, scratch, dst_orig.element_type, k_slot);
                        if (k == 0) {
                           nir_cmat_load(&b, &acc_d->def, &rptr->def,
                                         nir_imm_int(&b, 0),
                                         .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
                        } else {
                           nir_variable *pk_v = nir_local_variable_create(
                              impl, glsl_cmat_type(&dst_sub_d), "cmat_wg_row_pk");
                           nir_deref_instr *pk_d = nir_build_deref_var(&b, pk_v);
                           nir_cmat_load(&b, &pk_d->def, &rptr->def,
                                         nir_imm_int(&b, 0),
                                         .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
                           nir_deref_instr *out_d =
                              (k == sg_n - 1) ? dst_deref : acc_d;
                           nir_cmat_call_instr *fin = nir_cmat_call_instr_create(
                              nir, nir_cmat_call_op_reduce_finish, call->callee, NULL);
                           fin->params[0] = nir_src_for_ssa(&out_d->def);
                           fin->params[1] = nir_src_for_ssa(&acc_d->def);
                           fin->params[2] = nir_src_for_ssa(&pk_d->def);
                           fin->const_index[0] = flags;
                           nir_builder_instr_insert(&b, &fin->instr);
                        }
                     }
                     wg_barrier(&b);
                     nir_instr_remove(instr);
                  } else if (red_col && sg_m > 1) {
                     unsigned n_sub = dst_orig.cols / sg_n;
                     unsigned elem_bytes =
                        glsl_base_type_bit_size(dst_orig.element_type) / 8;
                     bool stride0 =
                        dst_orig.cols * sg_m * tile_gran * elem_bytes > AGX_CMAT_WG_SHARED_BYTES;
                     unsigned slot_elems = stride0 ? n_sub : n_sub * tile_gran;

                     struct glsl_cmat_description local_d_desc = {
                        .element_type = dst_orig.element_type,
                        .scope = SCOPE_SUBGROUP,
                        .rows = tile_gran,
                        .cols = n_sub,
                        .use = dst_orig.use,
                     };
                     nir_variable *local_v = nir_local_variable_create(
                        impl, glsl_cmat_type(&local_d_desc), "cmat_wg_red_col");
                     nir_deref_instr *local_d = nir_build_deref_var(&b, local_v);
                     nir_cmat_call_instr *lred = nir_cmat_call_instr_create(
                        nir, nir_cmat_call_op_reduce, call->callee, NULL);
                     lred->params[0] = nir_src_for_ssa(&local_d->def);
                     lred->params[1] = call->params[1];
                     lred->const_index[0] = flags;
                     nir_builder_instr_insert(&b, &lred->instr);

                     nir_def *sg_m_idx, *sg_n_idx;
                     wg_sg_coords(&b, sg_m, sg_n, &sg_m_idx, &sg_n_idx);
                     nir_def *my_slot = nir_imul_imm(
                        &b, nir_iadd(&b, nir_imul_imm(&b, sg_m_idx, sg_n), sg_n_idx),
                        slot_elems);
                     nir_deref_instr *sptr = wg_scratch_ptr(
                        &b, scratch, dst_orig.element_type, my_slot);
                     nir_cmat_store(&b, &sptr->def, &local_d->def,
                                    nir_imm_int(&b, stride0 ? 0 : n_sub),
                                    .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                     wg_barrier(&b);

                     struct glsl_cmat_description dst_sub_d =
                        wg_sub_desc(dst_orig, sg_m, sg_n);
                     nir_deref_instr *dst_deref = nir_src_as_deref(call->params[0]);
                     nir_variable *acc_v = nir_local_variable_create(
                        impl, glsl_cmat_type(&dst_sub_d), "cmat_wg_col_acc");
                     nir_deref_instr *acc_d = nir_build_deref_var(&b, acc_v);
                     for (unsigned k = 0; k < sg_m; ++k) {
                        nir_def *k_slot = nir_imul_imm(
                           &b, nir_iadd_imm(&b, sg_n_idx, k * sg_n), slot_elems);
                        nir_deref_instr *rptr = wg_scratch_ptr(
                           &b, scratch, dst_orig.element_type, k_slot);
                        if (k == 0) {
                           nir_cmat_load(&b, &acc_d->def, &rptr->def,
                                         nir_imm_int(&b, 0),
                                         .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                        } else {
                           nir_variable *pk_v = nir_local_variable_create(
                              impl, glsl_cmat_type(&dst_sub_d), "cmat_wg_col_pk");
                           nir_deref_instr *pk_d = nir_build_deref_var(&b, pk_v);
                           nir_cmat_load(&b, &pk_d->def, &rptr->def,
                                         nir_imm_int(&b, 0),
                                         .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                           nir_deref_instr *out_d =
                              (k == sg_m - 1) ? dst_deref : acc_d;
                           nir_cmat_call_instr *fin = nir_cmat_call_instr_create(
                              nir, nir_cmat_call_op_reduce_finish, call->callee, NULL);
                           fin->params[0] = nir_src_for_ssa(&out_d->def);
                           fin->params[1] = nir_src_for_ssa(&acc_d->def);
                           fin->params[2] = nir_src_for_ssa(&pk_d->def);
                           fin->const_index[0] = flags;
                           nir_builder_instr_insert(&b, &fin->instr);
                        }
                     }
                     wg_barrier(&b);
                     nir_instr_remove(instr);
                  }
               }
            }
         }
      }
      nir_progress(true, impl, nir_metadata_none);
   }

   ralloc_free(mem_ctx);
   return true;
}

bool
agx_nir_lower_cmat_dimensions(nir_shader *nir, unsigned *sg_m, unsigned *sg_n,
                              bool *pairing, bool allow_pairing,
                              bool robust_ssbo)
{
   struct util_dynarray exchanges;
   util_dynarray_init(&exchanges, NULL);
   bool wg = lower_workgroup(nir, sg_m, sg_n, &exchanges, robust_ssbo);
   bool split =
      agx_nir_lower_cmat_flexible(nir, pairing, allow_pairing, robust_ssbo);
   /* An unsplittable matrix is rejected by agx_nir_cmat_supported.
    * Only visit the per-tile accesses if splitting actually ran.
    */
   if (split) {
      util_dynarray_foreach(&exchanges, struct wg_exchange, ex)
         wg_split_exchange(ex);
   }
   util_dynarray_fini(&exchanges);
   return wg || split;
}

static bool
def_only_used_by(nir_def *def, nir_instr *const *allowed, unsigned count)
{
   nir_foreach_use_including_if(u, def) {
      if (nir_src_is_if(u))
         return false;
      nir_instr *ui = nir_src_use_instr(u);
      bool matched = false;
      for (unsigned i = 0; i < count; ++i) {
         if (ui == allowed[i]) {
            matched = true;
            break;
         }
      }
      if (!matched)
         return false;
   }
   return true;
}

/* Fold consecutive same-block 16x16 floating-point GEMM chains whose f16
 * accumulator was narrowed to f16 and immediately widened back to f32 for the
 * very next cmat_muladd_agx. Requiring no intervening cmat_muladd_agx or
 * barrier and single-chain ownership guarantees the live f32 accumulator count
 * never increases, while eliminating 16 f32<->f16 conversion instructions per
 * K-step (e.g. FlashAttention P*V accumulation chains). */
bool
agx_nir_opt_cmat_f16_accum_chain(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE)
      return false;

   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      bool impl_progress = false;
      nir_foreach_block(block, impl) {
         nir_intrinsic_instr *last_muladd = NULL;
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_barrier) {
               last_muladd = NULL;
               continue;
            }
            if (intr->intrinsic != nir_intrinsic_cmat_muladd_agx)
               continue;

            nir_intrinsic_instr *prev = last_muladd;
            last_muladd = intr;

            if (!prev || intr->def.bit_size != 32 ||
                intr->def.num_components != 8 || prev->def.bit_size != 32 ||
                prev->def.num_components != 8)
               continue;

            const nir_alu_type ta = nir_intrinsic_src_type(intr);
            const nir_alu_type prev_ta = nir_intrinsic_src_type(prev);
            if (ta == nir_type_int8 || ta == nir_type_uint8 ||
                prev_ta == nir_type_int8 || prev_ta == nir_type_uint8)
               continue;

            nir_def *c_def = intr->src[2].ssa;
            nir_def *mid_defs[8] = {0};
            nir_instr *widen_instrs[8] = {0};
            bool ok = true;

            for (unsigned k = 0; k < 8; ++k) {
               nir_scalar w = nir_scalar_resolved(c_def, k);
               if (!nir_scalar_is_alu(w) ||
                   nir_scalar_alu_op(w) != nir_op_f2f32) {
                  ok = false;
                  break;
               }
               nir_scalar h = nir_scalar_chase_alu_src(w, 0);
               if (!nir_scalar_is_alu(h) || h.def->bit_size != 16) {
                  ok = false;
                  break;
               }
               nir_op hop = nir_scalar_alu_op(h);
               if (hop != nir_op_f2f16 && hop != nir_op_f2f16_rtne &&
                   hop != nir_op_f2f16_rtz) {
                  ok = false;
                  break;
               }
               nir_scalar p = nir_scalar_chase_alu_src(h, 0);
               if (p.def != &prev->def || p.comp != k) {
                  ok = false;
                  break;
               }
               mid_defs[k] = h.def;
               widen_instrs[k] = nir_def_instr(w.def);
            }
            if (!ok)
               continue;

            nir_instr *c_instr = nir_def_instr(c_def);
            nir_instr *intr_ptr = &intr->instr;
            if (!def_only_used_by(c_def, &intr_ptr, 1))
               continue;

            for (unsigned k = 0; k < 8 && ok; ++k) {
               if (!def_only_used_by(mid_defs[k], widen_instrs, 8))
                  ok = false;
               nir_def *w_def = nir_instr_def(widen_instrs[k]);
               if (w_def != c_def && !def_only_used_by(w_def, &c_instr, 1))
                  ok = false;
            }
            if (!ok)
               continue;

            nir_src_rewrite(&intr->src[2], &prev->def);
            impl_progress = true;
         }
      }
      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }
   return progress;
}
